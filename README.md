# Local RAG with Ollama

A fully local Retrieval-Augmented Generation (RAG) chat app. Upload PDFs, ask
questions, get answers grounded in your documents — everything runs on your
machine via [Ollama](https://ollama.com). No API keys, no data leaves your computer.

Inspired by the pattern in `local-rag-ollama`, `Ollama-local-ai-assignment`,
and `ollama-assignment`, cleaned up with file upload, error handling, chat
history, and source citations.

## How it works

1. **Load** — PDFs are parsed with `PyPDFLoader`.
2. **Split** — text is chunked with `RecursiveCharacterTextSplitter` (1000
   chars, 200 overlap).
3. **Embed & store** — chunks are embedded with the local `nomic-embed-text`
   model and stored in a `Chroma` vector database.
4. **Retrieve** — on each question, the top-k most similar chunks are pulled
   from Chroma.
5. **Generate** — the retrieved chunks are passed as context to a local
   `llama3.2` model via `ChatOllama`, which answers the question.
6. **Serve** — a Streamlit chat UI ties it all together, with expandable
   source citations under each answer.

## Setup

1. Install [Ollama](https://ollama.com) and make sure it's running:
   ```bash
   ollama serve
   ```
2. Pull the models used by the app:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2
   ```
3. Install Python dependencies (ideally in a virtualenv):
   ```bash
   pip install -r requirements.txt
   ```
4. Run the app:
   ```bash
   streamlit run app.py
   ```
5. Open the local URL Streamlit prints (usually `http://localhost:8501`),
   upload one or more PDFs in the sidebar, click **Build / Rebuild Index**,
   then start asking questions.

## Customizing

- **Swap models**: change `EMBED_MODEL` / `CHAT_MODEL` at the top of `app.py`
  to any models you've pulled with `ollama pull`.
- **Chunking**: tune `CHUNK_SIZE` / `CHUNK_OVERLAP` for longer/shorter
  context windows.
- **Retrieval depth**: change `TOP_K` to retrieve more or fewer chunks per
  question.
- **Other file types**: swap `PyPDFLoader` for another LangChain document
  loader (e.g. `TextLoader`, `Docx2txtLoader`) if you want non-PDF sources.

## Notes

- The vector index is rebuilt from scratch each time you click **Build /
  Rebuild Index**, and is stored in a temp directory — restart the app for a
  clean slate, or point `PERSIST_DIR` somewhere permanent if you want the
  index to survive restarts.
- Everything (embeddings + generation) runs through your local Ollama
  instance, so response quality/speed depends on which models you pull and
  your hardware.
