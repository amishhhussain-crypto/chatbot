"""RAG ingestion pipeline.

Loads .txt, .md, .csv, .log, .pdf and .docx files from data/, normalizes the
text, splits it into chunks with overlap, embeds the chunks with
sentence-transformers, and stores them in a persistent ChromaDB collection.
Re-ingesting a file replaces its previous chunks.
"""
import csv
import os
import re
import shutil
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", BASE_DIR))
else:
    BASE_DIR = Path(__file__).resolve().parent
    BUNDLE_DIR = BASE_DIR
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "knowledge_base"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

SUPPORTED_EXTS = (".txt", ".md", ".csv", ".log", ".pdf", ".docx")

_embedder = None


def get_embedder():
    """Load the sentence-transformers model once."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def get_collection():
    """Return the persistent ChromaDB collection (cosine space)."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def normalize_whitespace(text):
    """Collapse extra whitespace and line breaks to single spaces."""
    return " ".join((text or "").split())


def load_document(path):
    """Read text from a supported file type."""
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if ext == ".docx":
        from docx import Document
        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)

    if ext == ".csv":
        lines = []
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            for row in csv.reader(fh):
                cells = [c.strip() for c in row if c and c.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        return "\n".join(lines)

    # .txt, .md, .log
    return path.read_text(encoding="utf-8", errors="ignore")


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into chunks on sentence and word boundaries with overlap."""
    text = normalize_whitespace(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Split into sentence-like units, then break units that are too long.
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


def ingest_file(path, collection=None, embedder=None):
    """Ingest one file. Replaces prior chunks for the same filename.

    Returns the number of chunks stored.
    """
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    collection = collection or get_collection()
    embedder = embedder or get_embedder()

    text = load_document(path)
    chunks = split_text(text)
    source = path.name

    # Replace previous chunks for this filename.
    collection.delete(where={"source": source})
    if not chunks:
        return 0

    embeddings = embedder.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    ids = [f"{source}-{i}" for i in range(len(chunks))]
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
    return len(chunks)


def _seed_data_dir():
    """Create data/ and copy bundled sample files into it (frozen exe only)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bundled = BUNDLE_DIR / "data"
    if bundled.is_dir() and bundled.resolve() != DATA_DIR.resolve():
        for src in bundled.iterdir():
            dst = DATA_DIR / src.name
            if src.is_file() and not dst.exists():
                shutil.copy2(src, dst)


def run_ingestion():
    """Ingest every supported file in data/. Returns a summary dict."""
    _seed_data_dir()
    files = sorted(
        p for p in DATA_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        return {"files": 0, "chunks": 0, "details": []}

    collection = get_collection()
    embedder = get_embedder()
    details = []
    total_chunks = 0
    for path in files:
        count = ingest_file(path, collection=collection, embedder=embedder)
        total_chunks += count
        details.append({"source": path.name, "chunks": count})
        print(f"Ingested {path.name}: {count} chunk(s)")
    print(f"Total: {len(files)} file(s), {total_chunks} chunk(s) in '{COLLECTION_NAME}'.")
    return {"files": len(files), "chunks": total_chunks, "details": details}


if __name__ == "__main__":
    run_ingestion()
