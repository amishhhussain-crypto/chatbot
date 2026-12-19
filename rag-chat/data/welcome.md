# Welcome to Docs Search

This is a local RAG chatbot. RAG means retrieval-augmented generation. It answers questions from the documents in the `data/` folder.

## How it works

1. Data ingestion: `ingest.py` loads the documents and stores them in ChromaDB.
2. Document loading: it reads `.txt`, `.md`, `.csv`, `.log`, `.pdf`, and `.docx` files from `data/`.
3. Text splitting: each document is split into chunks of about 700 characters with an overlap of 120 characters.
4. Embeddings: each chunk is turned into a vector with the sentence-transformers model `all-MiniLM-L6-v2`.
5. Vector database: ChromaDB stores the chunks, vectors, and metadata in `chroma_db/` using cosine similarity.
6. Retrieval: for each question, the app finds the top 4 most similar chunks.
7. Generation: the retrieved chunks go into the prompt as numbered excerpts. The model answers from them and cites them as [1], [2], and so on.

## Guide

Use **Add document** in the sidebar to upload a new file. Use **Reindex** to rebuild the index from the `data/` folder.

The default language model is `llama3.2` through Ollama. Set `LLM_PROVIDER` and the OpenAI-compatible variables in `.env` to use another provider.
