"""Modular Retrieval-Augmented Generation (RAG) engine for Gemini Chatbot.

Supports PDF, Markdown, TXT, CSV, JSON, and code files, hybrid retrieval
(Gemini embeddings + local TF-IDF cosine similarity), persistent JSON storage,
and multi-turn grounded chat via either the official `google-genai` SDK or
the Gemini REST API over `httpx`.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import operator
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from media_engine import fetch_wikipedia_context, resolve_images_for_turn

try:
    from google import genai
    from google.genai import types as genai_types

    HAS_GENAI_SDK = True
except ImportError:
    genai = None
    genai_types = None
    HAS_GENAI_SDK = False


GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]
EMBEDDING_MODELS = ["gemini-embedding-001", "text-embedding-004"]
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".json", ".py", ".log", ".yaml", ".yml"}


@dataclass
class RAGConfig:
    """Runtime configuration for retrieval and generation."""

    model: str = "gemini-2.5-flash"
    top_k: int = 4
    chunk_size: int = 800
    chunk_overlap: int = 150
    retrieval_mode: str = "hybrid"  # "hybrid" | "tfidf" | "semantic"
    strict_rag: bool = False
    temperature: float = 0.3
    demo_mode: bool = True
    include_images: bool = True


@dataclass
class ChunkRecord:
    """Single indexed text chunk with provenance and optional dense vector."""

    chunk_id: str
    doc_id: str
    source_name: str
    chunk_index: int
    text: str
    page: int | None = None
    embedding: list[float] | None = None


@dataclass
class DocumentRecord:
    """Metadata for an ingested document."""

    doc_id: str
    name: str
    doc_type: str
    size_bytes: int
    chunk_count: int
    char_count: int
    has_embeddings: bool
    created_at: str


@dataclass
class RetrievedChunk:
    """Chunk returned by retrieval with normalized relevance scores."""

    rank: int
    chunk_id: str
    doc_id: str
    source_name: str
    chunk_index: int
    page: int | None
    text: str
    score: float
    tfidf_score: float = 0.0
    semantic_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _decode_bytes(content: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def extract_pages_from_bytes(filename: str, content: bytes) -> list[tuple[int | None, str]]:
    """Extract (page_number, text) segments from supported file bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = _normalize_whitespace(raw)
            if cleaned:
                pages.append((idx, cleaned))
        if not pages:
            raise ValueError(f"No extractable text found in PDF '{filename}'.")
        return pages

    raw_text = _decode_bytes(content)

    if ext == ".json":
        try:
            parsed = json.loads(raw_text)
            raw_text = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    elif ext == ".csv":
        try:
            rows = list(csv.reader(io.StringIO(raw_text)))
            if rows:
                header = rows[0]
                formatted_lines = []
                for row in rows[1:]:
                    pairs = [
                        f"{header[i] if i < len(header) else f'col_{i}'}: {val}"
                        for i, val in enumerate(row)
                        if val.strip()
                    ]
                    if pairs:
                        formatted_lines.append(" | ".join(pairs))
                if formatted_lines:
                    raw_text = "\n".join(formatted_lines)
        except csv.Error:
            pass

    cleaned = _normalize_whitespace(raw_text)
    if not cleaned:
        raise ValueError(f"File '{filename}' appears to be empty.")
    return [(None, cleaned)]


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks preferring paragraph and sentence boundaries."""
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []

    chunk_size = max(150, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size // 2))

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            window = cleaned[start:end]
            split_pos = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
                pos = window.rfind(sep)
                if pos >= chunk_size // 3:
                    split_pos = pos + len(sep)
                    break
            if split_pos > 0:
                end = start + split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks


class GeminiClient:
    """Thin wrapper supporting both `google-genai` SDK and Gemini REST API."""

    def __init__(self, api_key: str | None = None, timeout: float = 45.0):
        self.api_key = (api_key or "").strip() or None
        self.timeout = timeout
        self._sdk_client: Any = None
        self._active_embed_model: str | None = None
        self._refresh_sdk_client()

    def set_api_key(self, api_key: str | None) -> None:
        self.api_key = (api_key or "").strip() or None
        self._active_embed_model = None
        self._refresh_sdk_client()

    def _refresh_sdk_client(self) -> None:
        if HAS_GENAI_SDK and self.api_key:
            self._sdk_client = genai.Client(api_key=self.api_key)
        else:
            self._sdk_client = None

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def list_models(self) -> list[str]:
        """Return available generative model IDs, falling back to curated defaults."""
        if not self.api_key:
            return list(DEFAULT_MODELS)

        try:
            if self._sdk_client is not None:
                names = []
                for m in self._sdk_client.models.list():
                    name = getattr(m, "name", "")
                    methods = getattr(m, "supported_generation_methods", None) or []
                    if "gemini" in name.lower() and (not methods or "generateContent" in methods):
                        names.append(name.removeprefix("models/"))
                if names:
                    return list(dict.fromkeys(names))

            resp = httpx.get(
                f"{GEMINI_REST_BASE}/models",
                params={"key": self.api_key},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            names = []
            for m in data.get("models", []):
                name = m.get("name", "")
                methods = m.get("supportedGenerationMethods", [])
                if "gemini" in name.lower() and "generateContent" in methods:
                    names.append(name.removeprefix("models/"))
            return list(dict.fromkeys(names)) if names else list(DEFAULT_MODELS)
        except Exception:
            return list(DEFAULT_MODELS)

    def embed_texts(self, texts: list[str]) -> list[list[float]] | None:
        """Compute embedding vectors for texts, returning None if unavailable."""
        if not self.api_key or not texts:
            return None

        candidate_models = (
            [self._active_embed_model] + [m for m in EMBEDDING_MODELS if m != self._active_embed_model]
            if self._active_embed_model
            else list(EMBEDDING_MODELS)
        )

        for model_name in candidate_models:
            try:
                vectors = self._embed_with_model(model_name, texts)
                if vectors and len(vectors) == len(texts):
                    self._active_embed_model = model_name
                    return vectors
            except Exception:
                continue
        return None

    def _embed_with_model(self, model_name: str, texts: list[str]) -> list[list[float]]:
        if self._sdk_client is not None:
            result = self._sdk_client.models.embed_content(model=model_name, contents=texts)
            return [list(emb.values) for emb in result.embeddings]

        # REST batchEmbedContents (batches of up to 50)
        vectors: list[list[float]] = []
        full_model = model_name if model_name.startswith("models/") else f"models/{model_name}"
        for i in range(0, len(texts), 50):
            batch = texts[i : i + 50]
            payload = {
                "requests": [
                    {
                        "model": full_model,
                        "content": {"parts": [{"text": t}]},
                    }
                    for t in batch
                ]
            }
            resp = httpx.post(
                f"{GEMINI_REST_BASE}/{full_model}:batchEmbedContents",
                params={"key": self.api_key},
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            for emb in data.get("embeddings", []):
                vectors.append(emb["values"])
        return vectors

    def generate_chat(
        self,
        model: str,
        system_instruction: str,
        history: list[dict[str, str]],
        user_prompt: str,
        temperature: float = 0.3,
    ) -> str:
        """Generate a chat response using conversation history and current prompt."""
        if not self.api_key:
            raise RuntimeError(
                "Gemini API key is not configured. Add your GEMINI_API_KEY in Settings or .env."
            )

        clean_model = model.removeprefix("models/")

        if self._sdk_client is not None and genai_types is not None:
            contents = []
            for turn in history:
                role = "model" if turn["role"] == "assistant" else "user"
                contents.append(
                    genai_types.Content(
                        role=role,
                        parts=[genai_types.Part.from_text(text=turn["content"])],
                    )
                )
            contents.append(
                genai_types.Content(
                    role="user",
                    parts=[genai_types.Part.from_text(text=user_prompt)],
                )
            )
            config = genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
            )
            response = self._sdk_client.models.generate_content(
                model=clean_model,
                contents=contents,
                config=config,
            )
            return (response.text or "").strip()

        contents_json = []
        for turn in history:
            role = "model" if turn["role"] == "assistant" else "user"
            contents_json.append({"role": role, "parts": [{"text": turn["content"]}]})
        contents_json.append({"role": "user", "parts": [{"text": user_prompt}]})

        payload = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": contents_json,
            "generationConfig": {"temperature": temperature},
        }
        resp = httpx.post(
            f"{GEMINI_REST_BASE}/models/{clean_model}:generateContent",
            params={"key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                err_msg = resp.text
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {err_msg}")

        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini returned no response candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        return text or "No text was returned by the model."


class VectorKnowledgeBase:
    """Persistent hybrid knowledge base combining TF-IDF and dense embeddings."""

    def __init__(self, storage_path: str | Path = "knowledge_base/store.json"):
        self.storage_path = Path(storage_path)
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: list[ChunkRecord] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None
        self.load()

    def load(self) -> None:
        if not self.storage_path.exists():
            self._rebuild_tfidf()
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self.documents = {
                doc_id: DocumentRecord(**doc_data)
                for doc_id, doc_data in raw.get("documents", {}).items()
            }
            self.chunks = [ChunkRecord(**c) for c in raw.get("chunks", [])]
        except Exception:
            self.documents = {}
            self.chunks = []
        self._rebuild_tfidf()

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": {doc_id: asdict(doc) for doc_id, doc in self.documents.items()},
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        self.storage_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _rebuild_tfidf(self) -> None:
        if not self.chunks:
            self._vectorizer = None
            self._tfidf_matrix = None
            return
        corpus = [c.text for c in self.chunks]
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        try:
            self._tfidf_matrix = self._vectorizer.fit_transform(corpus)
        except ValueError:
            # Fallback when corpus contains only stop words or single tokens
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 1))
            self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

    def add_document(
        self,
        filename: str,
        content: bytes,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        gemini_client: GeminiClient | None = None,
    ) -> DocumentRecord:
        pages = extract_pages_from_bytes(filename, content)
        return self._index_pages(
            name=Path(filename).name,
            doc_type=Path(filename).suffix.lower().lstrip(".") or "txt",
            size_bytes=len(content),
            pages=pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            gemini_client=gemini_client,
        )

    def add_text(
        self,
        title: str,
        text: str,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        gemini_client: GeminiClient | None = None,
    ) -> DocumentRecord:
        cleaned = _normalize_whitespace(text)
        if not cleaned:
            raise ValueError("Cannot index empty text.")
        safe_title = title.strip() or f"Note-{_utc_now_iso()}"
        return self._index_pages(
            name=safe_title,
            doc_type="note",
            size_bytes=len(cleaned.encode("utf-8")),
            pages=[(None, cleaned)],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            gemini_client=gemini_client,
        )

    def _index_pages(
        self,
        name: str,
        doc_type: str,
        size_bytes: int,
        pages: list[tuple[int | None, str]],
        chunk_size: int,
        chunk_overlap: int,
        gemini_client: GeminiClient | None,
    ) -> DocumentRecord:
        doc_id = uuid.uuid4().hex[:12]
        new_chunks: list[ChunkRecord] = []
        total_chars = 0
        running_idx = 0

        for page_num, page_text in pages:
            total_chars += len(page_text)
            for piece in chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                new_chunks.append(
                    ChunkRecord(
                        chunk_id=f"{doc_id}_{running_idx}",
                        doc_id=doc_id,
                        source_name=name,
                        chunk_index=running_idx,
                        text=piece,
                        page=page_num,
                    )
                )
                running_idx += 1

        if not new_chunks:
            raise ValueError(f"No chunks could be generated from '{name}'.")

        has_embeddings = False
        if gemini_client and gemini_client.is_configured:
            vectors = gemini_client.embed_texts([c.text for c in new_chunks])
            if vectors:
                for chunk, vec in zip(new_chunks, vectors):
                    chunk.embedding = vec
                has_embeddings = True

        doc = DocumentRecord(
            doc_id=doc_id,
            name=name,
            doc_type=doc_type,
            size_bytes=size_bytes,
            chunk_count=len(new_chunks),
            char_count=total_chars,
            has_embeddings=has_embeddings,
            created_at=_utc_now_iso(),
        )
        self.documents[doc_id] = doc
        self.chunks.extend(new_chunks)
        self._rebuild_tfidf()
        self.save()
        return doc

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        del self.documents[doc_id]
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self._rebuild_tfidf()
        self.save()
        return True

    def clear(self) -> None:
        self.documents.clear()
        self.chunks.clear()
        self._rebuild_tfidf()
        self.save()

    def list_documents(self) -> list[dict[str, Any]]:
        docs = [asdict(d) for d in self.documents.values()]
        docs.sort(key=lambda d: d["created_at"], reverse=True)
        return docs

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
        gemini_client: GeminiClient | None = None,
    ) -> tuple[list[RetrievedChunk], str]:
        """Retrieve top-k chunks using TF-IDF, Gemini semantic embeddings, or hybrid fusion."""
        if not self.chunks or not query.strip():
            return [], mode

        top_k = max(1, min(int(top_k), len(self.chunks)))
        n_chunks = len(self.chunks)

        tfidf_scores = np.zeros(n_chunks, dtype=float)
        if self._vectorizer is not None and self._tfidf_matrix is not None:
            query_vec = self._vectorizer.transform([query])
            tfidf_scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        semantic_scores = np.zeros(n_chunks, dtype=float)
        used_semantic = False

        if mode in ("hybrid", "semantic") and gemini_client and gemini_client.is_configured:
            embedded_indices = [i for i, c in enumerate(self.chunks) if c.embedding is not None]
            if embedded_indices:
                q_embs = gemini_client.embed_texts([query])
                if q_embs:
                    q_vec = np.asarray(q_embs[0], dtype=float)
                    q_norm = np.linalg.norm(q_vec)
                    if q_norm > 0:
                        for i in embedded_indices:
                            c_vec = np.asarray(self.chunks[i].embedding, dtype=float)
                            c_norm = np.linalg.norm(c_vec)
                            if c_norm > 0 and c_vec.shape == q_vec.shape:
                                sim = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
                                semantic_scores[i] = max(0.0, sim)
                        used_semantic = True

        if mode == "semantic" and used_semantic:
            combined = semantic_scores
            effective_mode = "semantic"
        elif mode == "hybrid" and used_semantic:
            # Weight semantic similarity higher while keeping exact-term TF-IDF boosts
            combined = 0.65 * semantic_scores + 0.35 * tfidf_scores
            effective_mode = "hybrid"
        else:
            combined = tfidf_scores
            effective_mode = "tfidf"

        ranked_indices = np.argsort(combined)[::-1][:top_k]
        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    rank=rank,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    source_name=chunk.source_name,
                    chunk_index=chunk.chunk_index,
                    page=chunk.page,
                    text=chunk.text,
                    score=round(float(combined[int(idx)]), 4),
                    tfidf_score=round(float(tfidf_scores[int(idx)]), 4),
                    semantic_score=round(float(semantic_scores[int(idx)]), 4),
                )
            )
        return results, effective_mode


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


def _try_eval_math(query: str) -> str | None:
    expr = query.strip().rstrip("?=").strip()
    expr = re.sub(r"^(what is|calculate|compute|solve)\s+", "", expr, flags=re.IGNORECASE).strip()
    if not expr or not re.fullmatch(r"[\d\s+\-*/().%]+", expr):
        return None
    try:
        node = ast.parse(expr, mode="eval").body
        def _eval(n: ast.AST) -> float:
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                val = _eval(n.operand)
                return val if isinstance(n.op, ast.UAdd) else -val
            if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_BINOPS:
                return float(_SAFE_BINOPS[type(n.op)](_eval(n.left), _eval(n.right)))
            raise ValueError("Unsupported expression")
        res = _eval(node)
        formatted = int(res) if res.is_integer() else round(res, 6)
        return f"`{expr}` = **{formatted}**"
    except Exception:
        return None


class RAGChatbot:
    """Orchestrates retrieval-augmented conversation with Gemini."""

    def __init__(
        self,
        api_key: str | None = None,
        storage_path: str | Path = "knowledge_base/store.json",
        config: RAGConfig | None = None,
        images_dir: str | Path | None = None,
    ):
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip() or None
        self.client = GeminiClient(api_key=resolved_key)
        self.kb = VectorKnowledgeBase(storage_path=storage_path)
        self.config = config or RAGConfig()
        self.images_dir = Path(images_dir) if images_dir else Path(storage_path).resolve().parent.parent / "generated_images"
        self.sessions: dict[str, list[dict[str, str]]] = {}

    def set_api_key(self, api_key: str | None) -> None:
        self.client.set_api_key(api_key)

    def clear_session(self, session_id: str = "default") -> None:
        self.sessions.pop(session_id, None)

    def _build_system_instruction(self, has_context: bool) -> str:
        if has_context and self.config.strict_rag:
            return (
                "You are a precise, helpful RAG (Retrieval-Augmented Generation) assistant. "
                "Answer the user's question using the provided Context Excerpts below. "
                "Cite supporting sources inline using bracketed numbers like [1] or [2]. "
                "If the context does not contain enough information to answer, clearly say so "
                "instead of fabricating facts."
            )
        if has_context:
            return (
                "You are a helpful AI assistant with access to retrieved knowledge base excerpts. "
                "Use the Context Excerpts when relevant and cite them inline as [1], [2], etc. "
                "If the user asks a general question not covered by the documents, answer helpfully "
                "and completely from general knowledge."
            )
        return (
            "You are a helpful, knowledgeable AI assistant. Answer any question clearly and concisely "
            "using Markdown formatting."
        )

    def _format_rag_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return query

        context_blocks = []
        for c in chunks:
            loc = f"Page {c.page}, Chunk {c.chunk_index + 1}" if c.page else f"Chunk {c.chunk_index + 1}"
            context_blocks.append(
                f"[{c.rank}] Source: {c.source_name} ({loc})\n{c.text}"
            )
        joined_context = "\n\n---\n\n".join(context_blocks)
        return (
            f"Context Excerpts:\n{joined_context}\n\n"
            f"User Question:\n{query}\n\n"
            "Respond clearly using Markdown and cite any used excerpts with [1], [2], etc."
        )

    def _build_demo_response(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> tuple[str, dict[str, Any] | None]:
        """Build a helpful local/general answer when running without a Gemini API key."""
        low = query.lower().strip(" ?!.")
        if low in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}:
            return (
                "Hello! Ask me **any question** (science, history, coding, math, or general topics) "
                "or upload documents in the sidebar—I'll answer and attach relevant images too.",
                None,
            )

        math_ans = _try_eval_math(query)
        if math_ans:
            return math_ans, None

        if chunks:
            lines = [f"Based on your indexed documents, here is what I found for **\"{query}\"**:\n"]
            for c in chunks:
                snippet = c.text.replace("\n", " ").strip()
                if len(snippet) > 280:
                    snippet = snippet[:277].rstrip() + "..."
                lines.append(f"- **[{c.rank}] {c.source_name}**: {snippet} [{c.rank}]")
            return "\n".join(lines), None

        wiki = fetch_wikipedia_context(query)
        if wiki:
            desc = f" — *{wiki['description']}*" if wiki.get("description") else ""
            answer = f"### {wiki['title']}{desc}\n\n{wiki['extract']}"
            if wiki.get("page_url"):
                answer += f"\n\nSource: [Wikipedia]({wiki['page_url']})"
            return answer, wiki

        return (
            f"Here is a visual summary for **\"{query}\"**.\n\n"
            "- I checked your uploaded Knowledge Base and public reference lookup, and no direct text article matched that exact phrasing.\n"
            "- Try rephrasing with key topic terms (for example: *\"Solar System\"*, *\"Photosynthesis\"*, *\"Python programming\"*), "
            "or upload relevant documents in the sidebar for grounded answers."
        ), None

    def chat(self, query: str, session_id: str = "default") -> dict[str, Any]:
        started = time.perf_counter()
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Message cannot be empty.")

        raw_chunks, effective_mode = self.kb.retrieve(
            query=clean_query,
            top_k=self.config.top_k,
            mode=self.config.retrieval_mode,
            gemini_client=self.client,
        )
        # Keep only chunks with non-trivial match score so unrelated general questions stay clean
        chunks = [c for c in raw_chunks if c.score > 0.02]
        for new_rank, chunk in enumerate(chunks, start=1):
            chunk.rank = new_rank

        history = self.sessions.setdefault(session_id, [])
        recent_history = history[-10:]
        wiki_ctx: dict[str, Any] | None = None

        if not self.client.is_configured and self.config.demo_mode:
            answer, wiki_ctx = self._build_demo_response(clean_query, chunks)
            model_label = "local-demo"
        else:
            system_instruction = self._build_system_instruction(has_context=bool(chunks))
            augmented_prompt = self._format_rag_prompt(clean_query, chunks)

            answer = self.client.generate_chat(
                model=self.config.model,
                system_instruction=system_instruction,
                history=recent_history,
                user_prompt=augmented_prompt,
                temperature=self.config.temperature,
            )
            model_label = self.config.model

        images = []
        if self.config.include_images:
            resolved_imgs = resolve_images_for_turn(
                query=clean_query,
                answer_text=answer,
                sources=[c.to_dict() for c in chunks],
                output_dir=self.images_dir,
                api_key=self.client.api_key,
                wiki_image_url=wiki_ctx.get("image_url") if wiki_ctx else None,
                wiki_title=wiki_ctx.get("title") if wiki_ctx else None,
                wiki_link=wiki_ctx.get("page_url") if wiki_ctx else None,
            )
            images = [img.to_dict() for img in resolved_imgs]

        history.append({"role": "user", "content": clean_query})
        history.append({"role": "assistant", "content": answer})

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "answer": answer,
            "sources": [c.to_dict() for c in chunks],
            "images": images,
            "used_retrieval": bool(chunks),
            "retrieval_mode": effective_mode,
            "model": model_label,
            "latency_ms": elapsed_ms,
        }
