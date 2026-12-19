# Sample Notes

This project is a small local RAG chatbot. RAG means retrieval-augmented generation. The chatbot reads text files from the data folder, splits them into small chunks, and stores the chunks in ChromaDB with sentence embeddings. When a question arrives, the app finds the three most relevant chunks and sends them to the language model as context. The model then answers with the help of that context. All data stays on the local machine.

## RAG pipeline stages

1. Data ingestion: the ingest.py script starts the process and writes the results to ChromaDB.
2. Document loading: every .txt and .md file in the data folder is read as text.
3. Text splitting: each document is split into 500-character chunks. Each chunk shares 50 characters with the next chunk so no context is lost at the edges.
4. Embeddings: each chunk is turned into a vector with the sentence-transformers model all-MiniLM-L6-v2.
5. Vector database: ChromaDB stores each chunk, its vector, and metadata such as the source file and the chunk number.
6. Retrieval: for a question, the app embeds the question and asks ChromaDB for the top 3 most similar chunks.
7. Generation: the retrieved chunks go into the prompt as context. The language model (Ollama with llama3.2 by default, or an OpenAI-compatible API) generates the final answer from that context.

## Configuration

The chatbot tries Ollama at http://localhost:11434/api/chat with the model llama3.2 first. If Ollama is not available, it falls back to OpenAI-compatible settings from the LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL environment variables (or a .env file).
