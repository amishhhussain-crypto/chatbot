"""FastAPI RAG chatbot server.

Endpoints:
  GET  /              chat page (static/index.html)
  POST /api/chat      answer + sources (text, source, chunk_index, score)
  GET  /api/docs      indexed documents, chunk count, config
  POST /api/upload    upload a document, save to data/, ingest it
  POST /api/reindex   rebuild the index from data/
"""
import contextlib
import os
import re
import sys
from pathlib import Path
from typing import List, Optional

import chromadb
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from ingest import (
    COLLECTION_NAME,
    DATA_DIR,
    EMBEDDING_MODEL,
    SUPPORTED_EXTS,
    get_collection,
    ingest_file,
    run_ingestion,
)

load_dotenv()

if getattr(sys, "frozen", False):
    STATIC_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "static"
else:
    STATIC_DIR = Path(__file__).resolve().parent / "static"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_NUM_GPU = os.getenv("OLLAMA_NUM_GPU", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
TOP_K = int(os.getenv("TOP_K", "3"))

state = {"embedder": None, "collection": None}


@contextlib.asynccontextmanager
async def lifespan(app):
    """Load the embedder and collection once at startup."""
    state["embedder"] = SentenceTransformer(EMBEDDING_MODEL)
    state["collection"] = get_collection()
    yield


app = FastAPI(title="Docs Search", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatRequest(BaseModel):
    question: Optional[str] = None
    message: Optional[str] = None
    history: List[dict] = []


def retrieve(query, top_k=TOP_K):
    """Return the top_k chunks as dicts with text, source, chunk_index, score."""
    embedder = state["embedder"]
    collection = state["collection"]
    count = collection.count()
    if count == 0:
        return []
    embedding = embedder.encode([query], normalize_embeddings=True).tolist()
    result = collection.query(
        query_embeddings=embedding,
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]
    sources = []
    for i, doc in enumerate(docs):
        meta = metas[i] if i < len(metas) and metas[i] else {}
        distance = float(dists[i]) if i < len(dists) else 1.0
        sources.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "chunk_index": int(meta.get("chunk_index", i)),
            "score": round(1.0 - distance, 4),
        })
    return sources


def call_ollama(messages):
    options = {"temperature": 0.6}
    if OLLAMA_NUM_GPU:
        options["num_gpu"] = int(OLLAMA_NUM_GPU)
    payload = {"model": OLLAMA_MODEL, "messages": messages, "stream": False, "options": options}
    resp = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def call_openai_compatible(messages):
    if not LLM_BASE_URL or not LLM_MODEL:
        raise RuntimeError("LLM_BASE_URL and LLM_MODEL are not set.")
    url = LLM_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    resp = requests.post(
        url,
        headers=headers,
        json={"model": LLM_MODEL, "messages": messages, "temperature": 0.6},
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def generate(messages):
    """Use LLM_PROVIDER first, then fall back to the other provider."""
    order = ["openai", "ollama"] if LLM_PROVIDER == "openai" else ["ollama", "openai"]
    errors = []
    for provider in order:
        try:
            if provider == "ollama":
                return call_ollama(messages), "ollama"
            return call_openai_compatible(messages), "openai-compatible"
        except Exception as exc:
            errors.append(f"{provider}: {exc}")
    raise RuntimeError("No LLM available. " + " | ".join(errors))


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


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/docs")
def docs():
    collection = state["collection"]
    counts = {}
    if collection.count() > 0:
        data = collection.get(include=["metadatas"])
        for meta in data.get("metadatas", []):
            if meta and "source" in meta:
                counts[meta["source"]] = counts.get(meta["source"], 0) + 1
    files = [{"source": name, "chunks": n} for name, n in sorted(counts.items())]
    return {
        "documents": files,
        "total_chunks": collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "collection": COLLECTION_NAME,
        "top_k": TOP_K,
    }


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    if not filename:
        return JSONResponse({"error": "Missing file name."}, status_code=400)
    if Path(filename).suffix.lower() not in SUPPORTED_EXTS:
        return JSONResponse(
            {"error": f"Unsupported file type. Allowed: {', '.join(SUPPORTED_EXTS)}"},
            status_code=400,
        )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / filename
    content = await file.read()
    target.write_bytes(content)
    count = ingest_file(target, collection=state["collection"], embedder=state["embedder"])
    return {"source": filename, "chunks": count}


@app.post("/api/reindex")
def reindex():
    summary = run_ingestion()
    return summary


@app.post("/api/chat")
def chat(req: ChatRequest):
    sources = []
    try:
        prompt = (req.question or req.message or "").strip()
        if not prompt:
            return {"answer": "Error: Missing question.", "sources": [], "provider": None}
        sources = retrieve(prompt, top_k=TOP_K)
        messages = build_messages(prompt, sources, req.history)
        answer, provider = generate(messages)
        answer = re.sub(r"\n{3,}", "\n\n", answer.strip()).replace("**", "")
        return {"answer": answer, "sources": sources, "provider": provider}
    except Exception as exc:
        return {"answer": f"Error: {exc}", "sources": sources, "provider": None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
