"""
Local RAG with Ollama + Chroma + Streamlit
--------------------------------------------
Fully local Retrieval-Augmented Generation app.

Pipeline:
  1. User uploads one or more PDFs.
  2. Documents are split into overlapping chunks.
  3. Chunks are embedded locally (Ollama embedding model) and stored in Chroma.
  4. On each question, the most relevant chunks are retrieved.
  5. A local Ollama chat model answers the question using only that context.

Run:
  1. Install & start Ollama:            https://ollama.com
  2. Pull the models used below:
       ollama pull nomic-embed-text
       ollama pull llama3.2
  3. pip install -r requirements.txt
  4. streamlit run app.py
"""

import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
PERSIST_DIR = os.path.join(tempfile.gettempdir(), "local_rag_chroma_db")

st.set_page_config(page_title="Local RAG with Ollama", page_icon="📚", layout="wide")


# --------------------------------------------------------------------------
# Cached helpers
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL)


@st.cache_resource(show_spinner=False)
def get_chat_model():
    return ChatOllama(model=CHAT_MODEL, temperature=0.2)


def load_and_split(uploaded_files):
    """Save uploaded PDFs to temp files, load, and split into chunks."""
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name
        try:
            docs = PyPDFLoader(tmp_path).load()
            for d in docs:
                d.metadata["source"] = uploaded_file.name
            chunks = splitter.split_documents(docs)
            all_chunks.extend(chunks)
        finally:
            os.remove(tmp_path)
    return all_chunks


def build_vectorstore(chunks):
    """Embed chunks and store them in a fresh Chroma collection."""
    embeddings = get_embeddings()
    # Wipe any previous collection so re-uploading gives a clean index.
    vectorstore = Chroma(
        collection_name="local_rag",
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    try:
        existing = vectorstore.get()["ids"]
        if existing:
            vectorstore.delete(ids=existing)
    except Exception:
        pass
    vectorstore.add_documents(chunks)
    return vectorstore


def retrieve(vectorstore, query: str, k: int = TOP_K):
    results = vectorstore.similarity_search(query, k=k)
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}, "
        f"page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in results
    )
    return context, results


def generate_answer(chat_model, query: str, context: str, history):
    system_prompt = (
        "You are a helpful assistant answering questions using ONLY the "
        "context provided below. If the answer isn't in the context, say "
        "you don't know rather than guessing.\n\nContext:\n" + context
    )
    messages = [HumanMessage(content=system_prompt)]
    for msg in history:
        messages.append(msg)
    messages.append(HumanMessage(content=query))
    response = chat_model.invoke(messages)
    return response.content


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of HumanMessage / AIMessage
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# --------------------------------------------------------------------------
# Sidebar — document upload & indexing
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("📄 Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Build / Rebuild Index", type="primary", disabled=not uploaded_files):
        with st.spinner("Reading and chunking PDFs..."):
            chunks = load_and_split(uploaded_files)
        if not chunks:
            st.error("No text could be extracted from the uploaded file(s).")
        else:
            with st.spinner(f"Embedding {len(chunks)} chunks with {EMBED_MODEL}..."):
                try:
                    st.session_state.vectorstore = build_vectorstore(chunks)
                    st.session_state.indexed_files = [f.name for f in uploaded_files]
                    st.session_state.chat_history = []
                except Exception as e:
                    st.error(
                        f"Could not reach Ollama / embedding model. "
                        f"Is `ollama serve` running and is `{EMBED_MODEL}` pulled?\n\n{e}"
                    )
            if st.session_state.vectorstore is not None:
                st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s).")

    if st.session_state.indexed_files:
        st.markdown("**Indexed files:**")
        for name in st.session_state.indexed_files:
            st.markdown(f"- {name}")

    st.divider()
    st.caption(f"Embedding model: `{EMBED_MODEL}`")
    st.caption(f"Chat model: `{CHAT_MODEL}`")
    if st.button("Clear chat history"):
        st.session_state.chat_history = []
        st.rerun()


# --------------------------------------------------------------------------
# Main — chat interface
# --------------------------------------------------------------------------
st.title("📚 Local RAG with Ollama")
st.caption("Ask questions about your documents. Everything runs locally — no data leaves your machine.")

if st.session_state.vectorstore is None:
    st.info("Upload PDF(s) in the sidebar and click **Build / Rebuild Index** to get started.")
else:
    # Replay history
    for msg in st.session_state.chat_history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(msg.content)

    user_query = st.chat_input("Ask a question about your documents...")
    if user_query:
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages..."):
                context, sources = retrieve(st.session_state.vectorstore, user_query)
            with st.spinner("Generating answer..."):
                try:
                    chat_model = get_chat_model()
                    answer = generate_answer(
                        chat_model, user_query, context, st.session_state.chat_history
                    )
                except Exception as e:
                    answer = (
                        f"⚠️ Could not reach Ollama chat model. "
                        f"Is `ollama serve` running and is `{CHAT_MODEL}` pulled?\n\n{e}"
                    )
            st.write(answer)

            if sources:
                with st.expander("📎 Sources used"):
                    for doc in sources:
                        st.markdown(
                            f"**{doc.metadata.get('source', 'unknown')}** "
                            f"— page {doc.metadata.get('page', '?')}"
                        )
                        st.text(doc.page_content[:300] + "...")

        st.session_state.chat_history.append(HumanMessage(content=user_query))
        st.session_state.chat_history.append(AIMessage(content=answer))
