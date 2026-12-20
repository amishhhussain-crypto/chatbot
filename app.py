"""Vercel entry point: hosted Docs Search chatbot.

Vercel's Python runtime cannot run Ollama, PyTorch, or ChromaDB, so this
version uses:
  - keyword (TF-IDF) search over the files in rag-chat/data/
  - an OpenAI-compatible LLM API set with LLM_BASE_URL, LLM_API_KEY, LLM_MODEL

Endpoints:
  GET  /              chat page (rag-chat/static/index.html)
  GET  /api/docs      indexed documents
  POST /api/chat      answer + sources
  POST /api/upload    not available on Vercel (filesystem is read-only)
  POST /api/reindex   not available on Vercel (filesystem is read-only)
"""
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import List, Optional

import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "rag-chat" / "static"
DATA_DIR = BASE_DIR / "rag-chat" / "data"

TEXT_EXTS = (".txt", ".md", ".csv", ".log")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "3"))

app = FastAPI(title="Docs Search")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

STOPWORDS = {
    "a", "about", "after", "also", "an", "and", "are", "as", "at", "be",
    "before", "but", "by", "can", "could", "did", "do", "does", "for", "from",
    "has", "have", "he", "her", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "me", "more", "most", "my", "no", "not", "of", "on",
    "only", "or", "our", "over", "she", "so", "some", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "very", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your",
}

_index = None


class ChatRequest(BaseModel):
    question: Optional[str] = None
    message: Optional[str] = None
    history: List[dict] = []


def normalize_whitespace(text):
    return " ".join((text or "").split())


def load_text(path):
    """Read a .txt, .md, .csv, or .log file as plain text."""
    if path.suffix.lower() == ".csv":
        lines = []
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            for row in __import__("csv").reader(fh):
                cells = [c.strip() for c in row if c and c.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        return "\n".join(lines)
    return path.read_text(encoding="utf-8", errors="ignore")


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into chunks on sentence and word boundaries with overlap."""
    text = normalize_whitespace(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    units = re.split(r"(?<=[.!?])\s+", text)
    parts = []
    for unit in units:
        if len(unit) <= chunk_size:
            parts.append(unit)
            continue
        words = unit.split(" ")
        cur = ""
        for word in words:
            if cur and len(cur) + 1 + len(word) > chunk_size:
                parts.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}".strip()
        if cur:
            parts.append(cur)

    chunks = []
    current = ""
    for part in parts:
        candidate = f"{current} {part}".strip() if current else part
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = ""
            if overlap > 0:
                tail = current[-overlap:]
                space = tail.find(" ")
                if space != -1:
                    tail = tail[space + 1:]
                tail = tail.strip()
            combined = f"{tail} {part}".strip() if tail else part
            current = combined if len(combined) <= chunk_size else part
        else:
            current = part
    if current:
        chunks.append(current)
    return chunks


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]


def build_index():
    """Load data files, split them into chunks, and score terms (TF-IDF)."""
    chunks = []
    if DATA_DIR.is_dir():
        files = sorted(
            p for p in DATA_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in TEXT_EXTS
        )
        for path in files:
            for i, chunk in enumerate(split_text(load_text(path))):
                chunks.append({
                    "text": chunk,
                    "source": path.name,
                    "chunk_index": i,
                    "tokens": tokenize(chunk),
                })

    total = len(chunks)
    df = Counter()
    for c in chunks:
        df.update(set(c["tokens"]))
    idf = {
        term: math.log(1.0 + (total - n + 0.5) / (n + 0.5))
        for term, n in df.items()
    }
    for c in chunks:
        tf = Counter(c["tokens"])
        weights = {t: (1.0 + math.log(n)) * idf.get(t, 0.0) for t, n in tf.items()}
        c["weights"] = weights
        c["norm"] = math.sqrt(sum(w * w for w in weights.values())) or 1.0
    return {"chunks": chunks, "idf": idf}


def get_index():
    global _index
    if _index is None:
        _index = build_index()
    return _index


def retrieve(query, top_k=TOP_K):
    """Return the top_k chunks as dicts with text, source, chunk_index, score."""
    index = get_index()
    chunks = index["chunks"]
    if not chunks:
        return []
    idf = index["idf"]
    q_tokens = tokenize(query) or re.findall(r"[a-z0-9]+", query.lower())
    if not q_tokens:
        return []
    q_tf = Counter(q_tokens)
    q_weights = {t: (1.0 + math.log(n)) * idf.get(t, 0.0) for t, n in q_tf.items()}
    q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

    scored = []
    for c in chunks:
        dot = sum(q_weights.get(t, 0.0) * w for t, w in c["weights"].items())
        score = dot / (q_norm * c["norm"])
        scored.append((score, c))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "text": c["text"],
            "source": c["source"],
            "chunk_index": c["chunk_index"],
            "score": round(score, 4),
        }
        for score, c in scored[:top_k]
    ]


def build_messages(question, sources, history):
    if sources:
        context = "\n\n".join(
            f"[{i + 1}] ({s['source']}) {s['text']}" for i, s in enumerate(sources)
        )
    else:
        context = "(no excerpts found)"
    system_prompt = (
        "You are a helpful, natural assistant. Answer clearly and directly in plain text "
        "without Markdown symbols (no **, ###, or stray bullet syntax). Do not say 'based "
        "on the excerpt', 'the context says', or repeat the user's question. When answering "
        "from the documents, blend the facts naturally and briefly cite like [1] only if "
        "helpful. For greetings or general chat, reply normally.\n\n"
        f"Excerpts:\n{context}"
    )
    messages = [{"role": "system", "content": system_prompt}]
    for item in history[-6:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": question})
    return messages


def call_llm(messages):
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    if not api_key:
        raise RuntimeError(
            "LLM_API_KEY is not set. Add LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL "
            "in the Vercel project environment variables."
        )
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    resp = requests.post(
        url,
        headers=headers,
        json={"model": model, "messages": messages, "temperature": 0.6},
        timeout=55,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/docs")
def docs():
    index_data = get_index()
    counts = {}
    for c in index_data["chunks"]:
        counts[c["source"]] = counts.get(c["source"], 0) + 1
    files = [{"source": name, "chunks": n} for name, n in sorted(counts.items())]
    return {
        "documents": files,
        "total_chunks": len(index_data["chunks"]),
        "embedding_model": "keyword search (hosted)",
        "collection": "rag-chat/data",
        "top_k": TOP_K,
    }


@app.post("/api/upload")
def upload():
    return JSONResponse(
        {"error": "Upload is not available in the hosted version. Run the app locally to add documents."},
        status_code=501,
    )


@app.post("/api/reindex")
def reindex():
    return JSONResponse(
        {"error": "Reindex is not available in the hosted version. Run the app locally to rebuild the index."},
        status_code=501,
    )


@app.post("/api/chat")
def chat(req: ChatRequest):
    sources = []
    try:
        prompt = (req.question or req.message or "").strip()
        if not prompt:
            return {"answer": "Error: Missing question.", "sources": [], "provider": None}
        sources = retrieve(prompt, top_k=TOP_K)
        messages = build_messages(prompt, sources, req.history)
        answer = call_llm(messages)
        answer = re.sub(r"\n{3,}", "\n\n", answer.strip()).replace("**", "")
        return {"answer": answer, "sources": sources, "provider": "openai-compatible"}
    except Exception as exc:
        return {"answer": f"Error: {exc}", "sources": sources, "provider": None}
