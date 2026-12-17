"""Gemini RAG Chatbot with FastAPI Web UI and optional CLI mode.

Run web UI:
    python "chatbot_v2 (1).py"

Run interactive CLI:
    python "chatbot_v2 (1).py" --cli
"""

from __future__ import annotations

import argparse
import os
import threading
import webbrowser
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_engine import DEFAULT_MODELS, RAGChatbot, RAGConfig, SUPPORTED_EXTENSIONS

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STORAGE_PATH = BASE_DIR / "knowledge_base" / "store.json"
IMAGES_DIR = BASE_DIR / "generated_images"

load_dotenv(BASE_DIR / ".env")


class ConfigUpdateRequest(BaseModel):
    api_key: str | None = None
    model: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=12)
    chunk_size: int | None = Field(default=None, ge=150, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)
    retrieval_mode: str | None = Field(default=None, pattern="^(hybrid|tfidf|semantic)$")
    strict_rag: bool | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    demo_mode: bool | None = None
    include_images: bool | None = None


class TextIngestRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = "default"


class ClearChatRequest(BaseModel):
    session_id: str = "default"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=12)


def create_app(bot: RAGChatbot | None = None) -> FastAPI:
    """Create and configure the FastAPI RAG application."""
    rag_bot = bot or RAGChatbot(storage_path=STORAGE_PATH, images_dir=IMAGES_DIR)

    app = FastAPI(
        title="Gemini RAG Chatbot",
        description="Retrieval-Augmented Generation chatbot powered by Gemini & hybrid search.",
        version="2.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    rag_bot.images_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/generated_images", StaticFiles(directory=str(rag_bot.images_dir)), name="generated_images")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI assets not found in static/index.html")
        return FileResponse(index_file)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "api_key_configured": rag_bot.client.is_configured,
            "document_count": len(rag_bot.kb.documents),
            "chunk_count": len(rag_bot.kb.chunks),
            "model": rag_bot.config.model,
            "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        }

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return {
            **asdict(rag_bot.config),
            "api_key_configured": rag_bot.client.is_configured,
        }

    @app.post("/api/config")
    def update_config(payload: ConfigUpdateRequest) -> dict[str, Any]:
        if payload.api_key is not None:
            cleaned_key = payload.api_key.strip()
            rag_bot.set_api_key(cleaned_key or None)
        if payload.model is not None and payload.model.strip():
            rag_bot.config.model = payload.model.strip()
        if payload.top_k is not None:
            rag_bot.config.top_k = payload.top_k
        if payload.chunk_size is not None:
            rag_bot.config.chunk_size = payload.chunk_size
        if payload.chunk_overlap is not None:
            rag_bot.config.chunk_overlap = min(payload.chunk_overlap, rag_bot.config.chunk_size // 2)
        if payload.retrieval_mode is not None:
            rag_bot.config.retrieval_mode = payload.retrieval_mode
        if payload.strict_rag is not None:
            rag_bot.config.strict_rag = payload.strict_rag
        if payload.temperature is not None:
            rag_bot.config.temperature = payload.temperature
        if payload.demo_mode is not None:
            rag_bot.config.demo_mode = payload.demo_mode
        if payload.include_images is not None:
            rag_bot.config.include_images = payload.include_images

        return {
            **asdict(rag_bot.config),
            "api_key_configured": rag_bot.client.is_configured,
        }

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        models = rag_bot.client.list_models()
        for m in DEFAULT_MODELS:
            if m not in models:
                models.append(m)
        return {"models": models, "active": rag_bot.config.model}

    @app.get("/api/documents")
    def list_documents() -> dict[str, Any]:
        return {
            "documents": rag_bot.kb.list_documents(),
            "total_chunks": len(rag_bot.kb.chunks),
        }

    @app.post("/api/documents/upload")
    def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        if not files:
            raise HTTPException(status_code=400, detail="No files provided.")

        indexed: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for file in files:
            filename = file.filename or "untitled.txt"
            content = file.file.read()
            try:
                doc = rag_bot.kb.add_document(
                    filename=filename,
                    content=content,
                    chunk_size=rag_bot.config.chunk_size,
                    chunk_overlap=rag_bot.config.chunk_overlap,
                    gemini_client=rag_bot.client,
                )
                indexed.append(asdict(doc))
            except ValueError as exc:
                errors.append({"filename": filename, "error": str(exc)})
            except Exception as exc:
                errors.append({"filename": filename, "error": f"Failed to process file: {exc}"})

        if not indexed and errors:
            raise HTTPException(status_code=400, detail=errors[0]["error"])

        return {
            "indexed": indexed,
            "errors": errors,
            "total_documents": len(rag_bot.kb.documents),
            "total_chunks": len(rag_bot.kb.chunks),
        }

    @app.post("/api/documents/text")
    def ingest_text(payload: TextIngestRequest) -> dict[str, Any]:
        try:
            doc = rag_bot.kb.add_text(
                title=payload.title,
                text=payload.text,
                chunk_size=rag_bot.config.chunk_size,
                chunk_overlap=rag_bot.config.chunk_overlap,
                gemini_client=rag_bot.client,
            )
            return {
                "document": asdict(doc),
                "total_documents": len(rag_bot.kb.documents),
                "total_chunks": len(rag_bot.kb.chunks),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, Any]:
        removed = rag_bot.kb.delete_document(doc_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {
            "deleted": doc_id,
            "total_documents": len(rag_bot.kb.documents),
            "total_chunks": len(rag_bot.kb.chunks),
        }

    @app.delete("/api/documents")
    def clear_documents() -> dict[str, Any]:
        rag_bot.kb.clear()
        return {"cleared": True, "total_documents": 0, "total_chunks": 0}

    @app.post("/api/search")
    def search_knowledge_base(payload: SearchRequest) -> dict[str, Any]:
        top_k = payload.top_k or rag_bot.config.top_k
        chunks, effective_mode = rag_bot.kb.retrieve(
            query=payload.query,
            top_k=top_k,
            mode=rag_bot.config.retrieval_mode,
            gemini_client=rag_bot.client,
        )
        return {
            "results": [c.to_dict() for c in chunks],
            "retrieval_mode": effective_mode,
        }

    @app.post("/api/chat")
    def chat(payload: ChatRequest) -> dict[str, Any]:
        try:
            return rag_bot.chat(query=payload.message, session_id=payload.session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc

    @app.post("/api/chat/clear")
    def clear_chat(payload: ClearChatRequest) -> dict[str, Any]:
        rag_bot.clear_session(payload.session_id)
        return {"cleared": True, "session_id": payload.session_id}

    return app


app = create_app()


def run_cli() -> None:
    """Run an interactive terminal RAG chat loop."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        api_key = input("Enter your GEMINI_API_KEY: ").strip()
    bot = RAGChatbot(api_key=api_key, storage_path=STORAGE_PATH, config=RAGConfig())

    print(
        f"\nGemini RAG CLI ready | Model: {bot.config.model} | "
        f"Indexed docs: {len(bot.kb.documents)} ({len(bot.kb.chunks)} chunks)"
    )
    print("Commands: /add <file_path>, /docs, /clear, exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bot: Goodbye!")
            break
        if user_input.startswith("/add "):
            path = Path(user_input[5:].strip().strip('"'))
            if not path.exists():
                print(f"File not found: {path}\n")
                continue
            try:
                doc = bot.kb.add_document(path.name, path.read_bytes(), gemini_client=bot.client)
                print(f"Indexed '{doc.name}' ({doc.chunk_count} chunks).\n")
            except Exception as exc:
                print(f"Failed to index file: {exc}\n")
            continue
        if user_input == "/docs":
            docs = bot.kb.list_documents()
            if not docs:
                print("No documents indexed.\n")
            else:
                for d in docs:
                    print(f"- {d['name']} ({d['chunk_count']} chunks)")
                print()
            continue
        if user_input == "/clear":
            bot.clear_session("cli")
            print("Conversation history cleared.\n")
            continue

        try:
            result = bot.chat(user_input, session_id="cli")
            print(f"\nBot ({result['retrieval_mode']} · {result['latency_ms']}ms):\n{result['answer']}")
            if result["sources"]:
                print("\nSources:")
                for src in result["sources"]:
                    loc = f"p.{src['page']}" if src["page"] else f"chunk {src['chunk_index'] + 1}"
                    print(f"  [{src['rank']}] {src['source_name']} ({loc}, score={src['score']})")
            print()
        except Exception as exc:
            print(f"Bot Error: {exc}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini RAG Chatbot")
    parser.add_argument("--cli", action="store_true", help="Run interactive terminal chat instead of web UI")
    parser.add_argument("--demo", action="store_true", help="Enable offline extractive demo mode when no API key is set")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind web server")
    parser.add_argument("--port", type=int, default=8000, help="Port for web server")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    if args.demo:
        active_app = create_app(RAGChatbot(storage_path=STORAGE_PATH, config=RAGConfig(demo_mode=True), images_dir=IMAGES_DIR))
    else:
        active_app = app

    if args.cli:
        run_cli()
        return

    url = f"http://{args.host}:{args.port}"
    print(f"Starting Gemini RAG Studio at {url}" + (" (Local Demo Mode enabled)" if args.demo else ""))
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(active_app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
