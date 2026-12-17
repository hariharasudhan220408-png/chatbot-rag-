"""Visual & General-Knowledge Media Engine for Gemini RAG Studio.

Provides:
1. Live Wikipedia / Wikimedia Commons topic summaries & images (no API key needed).
2. Gemini multimodal image generation when a GEMINI_API_KEY is configured.
3. Offline Pillow-rendered Visual Summary Cards as a guaranteed fallback.
"""

from __future__ import annotations

import base64
import hashlib
import re
import textwrap
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from PIL import Image, ImageDraw, ImageFont

GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta"
IMAGE_GEN_MODELS = [
    "gemini-2.5-flash-image",
    "gemini-2.0-flash-exp-image-generation",
]
WIKI_HEADERS = {
    "User-Agent": "GeminiRAGStudio/2.0 (https://localhost; ragstudio@example.com) httpx/0.28"
}

_FILLER_PATTERN = re.compile(
    r"\b("
    r"what is|what are|who is|who was|where is|when was|why is|how does|how do|how to|"
    r"tell me about|explain|describe|define|show me|give me|find|search for|"
    r"an image of|images of|a picture of|pictures of|photo of|photos of|"
    r"draw|generate|create|make|illustrate|diagram of|chart of|with images?|and images?|"
    r"please|the|a|an"
    r")\b",
    flags=re.IGNORECASE,
)

_IMAGE_GEN_INTENT = re.compile(
    r"\b(draw|sketch|paint|illustrate|generate\s+(?:an?\s+)?image|create\s+(?:an?\s+)?(?:image|picture|art|logo)|make\s+(?:an?\s+)?(?:image|picture))\b",
    flags=re.IGNORECASE,
)


@dataclass
class ImageItem:
    """Represents an image attached to a chatbot reply."""

    url: str
    title: str
    caption: str
    source: str
    link: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_topic_query(query: str) -> str:
    """Distill a conversational question into clean search keywords."""
    cleaned = _FILLER_PATTERN.sub(" ", query)
    cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or query.strip()


def has_image_generation_intent(query: str) -> bool:
    """Detect whether the user explicitly asked to generate/draw an image."""
    return bool(_IMAGE_GEN_INTENT.search(query))


def fetch_wikipedia_context(query: str, timeout: float = 6.0) -> dict[str, Any] | None:
    """Fetch a concise Wikipedia summary and optional thumbnail for a query."""
    topic = extract_topic_query(query)
    if not topic:
        return None

    try:
        search_resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": topic,
                "srlimit": 3,
                "format": "json",
            },
            headers=WIKI_HEADERS,
            timeout=timeout,
        )
        search_resp.raise_for_status()
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return None

        title = hits[0]["title"]
        encoded_title = quote(title.replace(" ", "_"), safe="")
        summary_resp = httpx.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_title}",
            headers=WIKI_HEADERS,
            timeout=timeout,
        )
        summary_resp.raise_for_status()
        data = summary_resp.json()
        extract = (data.get("extract") or "").strip()
        if not extract:
            return None

        thumb = data.get("thumbnail", {}).get("source")
        orig = data.get("originalimage", {}).get("source")
        page_url = data.get("content_urls", {}).get("desktop", {}).get("page")
        return {
            "title": data.get("title", title),
            "extract": extract,
            "description": data.get("description", ""),
            "image_url": thumb or orig,
            "page_url": page_url,
        }
    except Exception:
        return None


def _cache_remote_image(url: str, output_dir: Path, timeout: float = 6.0) -> str:
    """Download a remote Wikimedia image locally so the browser never hits hotlink 403s."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        ext = ".png" if url.lower().endswith(".png") else ".jpg"
        target = output_dir / f"wiki_{digest}{ext}"
        if not target.exists():
            resp = httpx.get(url, headers=WIKI_HEADERS, timeout=timeout, follow_redirects=True)
            resp.raise_for_status()
            target.write_bytes(resp.content)
        return f"/generated_images/{target.name}"
    except Exception:
        return url


def fetch_wikimedia_images(
    query: str,
    limit: int = 2,
    timeout: float = 6.0,
    output_dir: Path | None = None,
) -> list[ImageItem]:
    """Fetch relevant topic images from Wikipedia pageimages search."""
    topic = extract_topic_query(query)
    if not topic:
        return []

    try:
        resp = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": topic,
                "gsrlimit": max(4, limit * 2),
                "prop": "pageimages|info",
                "inprop": "url",
                "piprop": "thumbnail",
                "pithumbsize": 800,
                "format": "json",
            },
            headers=WIKI_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        if not pages:
            return []

        items: list[ImageItem] = []
        ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
        for page in ordered:
            thumb = page.get("thumbnail", {})
            src = thumb.get("source")
            if not src:
                continue
            if src.lower().endswith(".svg") or thumb.get("width", 0) < 160:
                continue
            local_or_remote = _cache_remote_image(src, output_dir, timeout=timeout) if output_dir else src
            title = page.get("title", topic)
            items.append(
                ImageItem(
                    url=local_or_remote,
                    title=title,
                    caption=f"{title} (Wikipedia)",
                    source="Wikipedia / Wikimedia",
                    link=page.get("fullurl"),
                )
            )
            if len(items) >= limit:
                break
        return items
    except Exception:
        return []


def generate_gemini_image(
    api_key: str | None,
    prompt: str,
    output_dir: Path,
    timeout: float = 35.0,
) -> ImageItem | None:
    """Generate a custom PNG image using Gemini image generation models."""
    if not api_key:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    for model_name in IMAGE_GEN_MODELS:
        try:
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
            }
            resp = httpx.post(
                f"{GEMINI_REST_BASE}/models/{model_name}:generateContent",
                params={"key": api_key},
                json=payload,
                timeout=timeout,
            )
            if resp.status_code >= 400:
                continue
            data = resp.json()
            for cand in data.get("candidates", []):
                for part in cand.get("content", {}).get("parts", []):
                    inline = part.get("inlineData") or part.get("inline_data")
                    if not inline or not inline.get("data"):
                        continue
                    img_bytes = base64.b64decode(inline["data"])
                    mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                    ext = "jpg" if "jpeg" in mime else "png"
                    filename = f"gemini_{uuid.uuid4().hex[:10]}.{ext}"
                    (output_dir / filename).write_bytes(img_bytes)
                    return ImageItem(
                        url=f"/generated_images/{filename}",
                        title="Generated Visual",
                        caption=prompt[:100],
                        source=f"Gemini ({model_name})",
                    )
        except Exception:
            continue
    return None


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "DejaVuSans.ttf"]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def create_visual_summary_card(
    query: str,
    answer_text: str,
    sources: list[dict[str, Any]],
    output_dir: Path,
) -> ImageItem:
    """Render a clean, high-contrast PNG visual summary card using Pillow."""
    output_dir.mkdir(parents=True, exist_ok=True)
    width, height = 960, 520
    img = Image.new("RGB", (width, height), color=(15, 21, 34))
    draw = ImageDraw.Draw(img)

    # Top accent bar & header card
    draw.rectangle([0, 0, width, 10], fill=(99, 102, 241))
    draw.rounded_rectangle([32, 34, width - 32, height - 32], radius=20, fill=(23, 29, 43), outline=(56, 68, 94), width=2)

    badge_font = _load_font(15, bold=True)
    title_font = _load_font(28, bold=True)
    body_font = _load_font(19, bold=False)
    meta_font = _load_font(15, bold=False)

    # Badge
    draw.rounded_rectangle([60, 58, 250, 88], radius=14, fill=(49, 54, 110))
    draw.text((76, 64), "VISUAL SUMMARY", font=badge_font, fill=(165, 180, 252))

    # Title
    clean_title = re.sub(r"\s+", " ", query).strip()
    title_lines = textwrap.wrap(clean_title, width=48)[:2]
    y = 108
    for line in title_lines:
        draw.text((60, y), line, font=title_font, fill=(241, 245, 249))
        y += 38

    draw.line([60, y + 10, width - 60, y + 10], fill=(48, 58, 82), width=2)
    y += 28

    # Clean markdown markers from answer for crisp card body
    plain_answer = re.sub(r"\*\*([^*]+)\*\*", r"\1", answer_text)
    plain_answer = re.sub(r"`([^`]+)`", r"\1", plain_answer)
    plain_answer = re.sub(r"^#+\s*", "", plain_answer, flags=re.MULTILINE)
    plain_answer = re.sub(r"\s+", " ", plain_answer).strip()

    body_lines = textwrap.wrap(plain_answer, width=68)[:6]
    for line in body_lines:
        draw.text((60, y), line, font=body_font, fill=(203, 213, 225))
        y += 30

    # Footer sources
    footer_text = (
        "Sources: " + " · ".join(dict.fromkeys(s.get("source_name", "KB") for s in sources[:3]))
        if sources
        else "Generated locally by Gemini RAG Studio"
    )
    draw.text((60, height - 72), footer_text[:85], font=meta_font, fill=(148, 163, 184))

    filename = f"card_{uuid.uuid4().hex[:10]}.png"
    out_path = output_dir / filename
    img.save(out_path, format="PNG")

    return ImageItem(
        url=f"/generated_images/{filename}",
        title=clean_title[:60],
        caption=f"Visual summary for: {clean_title[:80]}",
        source="Visual Summary Card",
    )


def resolve_images_for_turn(
    query: str,
    answer_text: str,
    sources: list[dict[str, Any]],
    output_dir: Path,
    api_key: str | None = None,
    wiki_image_url: str | None = None,
    wiki_title: str | None = None,
    wiki_link: str | None = None,
) -> list[ImageItem]:
    """Select or generate relevant images for a chatbot response."""
    images: list[ImageItem] = []

    if has_image_generation_intent(query) and api_key:
        generated = generate_gemini_image(api_key=api_key, prompt=query, output_dir=output_dir)
        if generated:
            images.append(generated)

    if not images:
        wiki_imgs = fetch_wikimedia_images(query, limit=2, output_dir=output_dir)
        if wiki_imgs:
            images.extend(wiki_imgs)
        elif wiki_image_url:
            cached_url = _cache_remote_image(wiki_image_url, output_dir)
            images.append(
                ImageItem(
                    url=cached_url,
                    title=wiki_title or extract_topic_query(query),
                    caption=f"{wiki_title or extract_topic_query(query)} (Wikipedia)",
                    source="Wikipedia / Wikimedia",
                    link=wiki_link,
                )
            )

    if not images and api_key:
        generated = generate_gemini_image(
            api_key=api_key,
            prompt=f"Clean informative illustration representing: {extract_topic_query(query)}",
            output_dir=output_dir,
        )
        if generated:
            images.append(generated)

    if not images:
        images.append(
            create_visual_summary_card(
                query=query,
                answer_text=answer_text,
                sources=sources,
                output_dir=output_dir,
            )
        )

    return images
