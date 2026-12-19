# Docs Search - Local RAG Chatbot

A local chatbot that uses the complete RAG pipeline (retrieval-augmented generation) with plain Python, FastAPI, ChromaDB, sentence-transformers, and vanilla HTML/CSS/JS.

## Pipeline

| Stage | Where | What it does |
| --- | --- | --- |
| Data ingestion | `ingest.py` (`run_ingestion`, `ingest_file`) | Runs the pipeline and stores results in ChromaDB |
| Document loading | `ingest.py` (`load_document`) | Reads `.txt`, `.md`, `.csv`, `.log`, `.pdf` (pypdf), and `.docx` (python-docx) from `data/` |
| Text splitting | `ingest.py` (`split_text`) | Normalizes whitespace and splits on sentence/word boundaries with `CHUNK_SIZE` and `CHUNK_OVERLAP` |
| Embeddings | `ingest.py` (`get_embedder`) | Embeds chunks with `SentenceTransformer(EMBEDDING_MODEL)` and `normalize_embeddings=True` |
| Vector database | `ingest.py` (`get_collection`) | Persistent ChromaDB in `chroma_db/`, collection `knowledge_base`, `hnsw:space: cosine`; re-ingesting a file replaces its old chunks |
| Retrieval | `app.py` (`retrieve`) | Embeds the question and fetches the top `TOP_K` chunks with cosine similarity scores |
| Generation | `app.py` (`generate`) | Sends numbered excerpts to Ollama (`llama3.2`) or an OpenAI-compatible API; answers cite `[1]`, `[2]`, ... |

## Files

- `requirements.txt` - Python packages
- `.env.example` / `.env` - configuration values
- `data/` - documents to index (includes `welcome.md`)
- `ingest.py` - ingestion pipeline (`python ingest.py`)
- `app.py` - FastAPI server
- `static/index.html`, `static/style.css`, `static/app.js` - chat page
- `Open-RAG-Chat.bat` - opens VS Code, sets up `.venv` if missing, starts the server, opens the browser
- `build_exe.bat` - builds `RAGChatServer` with PyInstaller (`--onedir`)
- `.vscode/tasks.json` - background task "Run RAG Chatbot"

## API

- `POST /api/chat` - body `{"message": "...", "history": []}`; returns `answer` and `sources` (`text`, `source`, `chunk_index`, `score`)
- `GET /api/docs` - indexed files and chunk count
- `POST /api/upload` - upload a document (multipart form field `file`)
- `POST /api/reindex` - re-ingest everything in `data/`

## Run

```
python -m pip install -r requirements.txt
python ingest.py
uvicorn app:app --host 127.0.0.1 --port 8000
```

Or double-click `Open-RAG-Chat.bat`, or run the "Run RAG Chatbot" task in VS Code.

Then open http://127.0.0.1:8000.
