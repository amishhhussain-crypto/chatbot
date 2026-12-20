# Deploy to Vercel

The local app in `rag-chat/` uses Ollama, ChromaDB, and sentence-transformers.
Those do not run on Vercel. The repo root has a lighter version for Vercel:

- `app.py` - FastAPI app with keyword (TF-IDF) search over `rag-chat/data/`
- `requirements.txt` - `fastapi` and `requests` only
- `vercel.json` - includes `rag-chat/data/` in the function and sets `maxDuration` to 60
- `rag-chat/static/` - the same chat page, served at `/` and `/static/`

The hosted version needs an OpenAI-compatible LLM API. Ollama cannot run on Vercel.

## Steps

1. Push the repo root to GitHub (`app.py`, `requirements.txt`, `vercel.json`).
2. In Vercel, open the project (or create one from the repo).
   Check that **Root Directory** is the repo root (leave it empty), not `rag-chat`.
   The framework preset should show **FastAPI**.
3. Add these Environment Variables in the Vercel project settings:
   - `LLM_BASE_URL` - for example `https://api.openai.com/v1`
   - `LLM_API_KEY` - a real API key from your provider
   - `LLM_MODEL` - for example `gpt-4o-mini`
4. Deploy (or click **Redeploy**).
5. Open the deployment URL. Check `/api/docs` returns JSON with `notes.md` and `welcome.md`.

## Notes

- **Add document** and **Reindex** do not work on Vercel, because the function disk is read-only.
  The page shows an error message for them. Run the app locally to change documents.
- The hosted search uses keywords, not embeddings. The local app still uses embeddings.
- The deployment URL must be `chatbot4321.vercel.app` only if the Vercel project is named `chatbot4321`.
