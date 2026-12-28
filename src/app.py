import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure src imports work cleanly whether launched from root or src/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.scraper import scrape_tnau_schemes
from src.indexer import run_indexing_pipeline
from src.hybrid_rag import HybridRAGPipeline

load_dotenv()

st.set_page_config(
    page_title="TN Agri Schemes Hybrid RAG Chatbot",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Tamil Nadu Agricultural Schemes Chatbot")
st.caption(
    "Hybrid RAG (**FAISS Vector Search** + **NetworkX Knowledge Graph**) powered by **OpenAI `gpt-4o-mini`** "
    "| Source: TNAU Agritech Portal"
)


@st.cache_resource
def load_pipeline() -> HybridRAGPipeline:
    return HybridRAGPipeline()


# Verify API Key before initializing
if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "Missing `OPENAI_API_KEY`! Please add it to your `.env` file and restart the app."
    )
    st.stop()

try:
    pipeline = load_pipeline()
except Exception as exc:
    st.error(f"Failed to initialize Hybrid RAG pipeline: {exc}")
    st.stop()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Hybrid RAG Controls")
    use_vector = st.toggle("Enable Vector Retrieval (FAISS)", value=True)
    use_kg = st.toggle("Enable Knowledge Graph Enrichment", value=True)
    top_k = st.slider("Top-K Vector Chunks", min_value=1, max_value=10, value=4)

    st.divider()
    st.subheader("📊 Index Status")
    stats = pipeline.get_stats()
    col1, col2, col3 = st.columns(3)
    col1.metric("Vectors", stats["faiss_vectors"])
    col2.metric("KG Nodes", stats["kg_nodes"])
    col3.metric("KG Edges", stats["kg_edges"])

    st.divider()
    if st.button("🔄 Re-scrape & Rebuild Index", use_container_width=True):
        with st.spinner("Scraping TNAU portal and rebuilding FAISS + Knowledge Graph..."):
            try:
                scrape_tnau_schemes()
                new_stats = run_indexing_pipeline()
                st.cache_resource.clear()
                pipeline = load_pipeline()
                st.success(
                    f"Rebuilt! {new_stats['chunks']} chunks | "
                    f"{new_stats['kg_nodes']} nodes | {new_stats['kg_edges']} edges"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Rebuild failed: {exc}")

    st.divider()
    st.markdown(
        "**Architecture:**\n"
        "- **Embeddings:** `text-embedding-3-small`\n"
        "- **LLM:** `gpt-4o-mini`\n"
        "- **Vector DB:** FAISS (`faiss-cpu`)\n"
        "- **Knowledge Graph:** NetworkX JSON"
    )

# --- Chat Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Quick-Start Sample Questions ---
st.markdown("**Quick-start questions:**")
sample_questions = [
    "What is the subsidy for Paddy SRI demonstration?",
    "Which officer should I contact for the Seed Multiplication Scheme?",
    "What assistance is provided for quality seed production?",
]
q_cols = st.columns(len(sample_questions))
selected_sample = None
for col, question in zip(q_cols, sample_questions):
    if col.button(question, use_container_width=True):
        selected_sample = question

st.divider()

# --- Render Chat History ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and (msg.get("vector_chunks") or msg.get("kg_triples")):
            with st.expander("🔍 Sources & Hybrid Context"):
                if msg.get("kg_triples"):
                    st.markdown("**Knowledge Graph Triples:**")
                    for triple in msg["kg_triples"]:
                        st.markdown(f"- `{triple}`")
                if msg.get("vector_chunks"):
                    st.markdown("**FAISS Vector Chunks:**")
                    for chunk in msg["vector_chunks"]:
                        st.markdown(
                            f"**Chunk #{chunk['chunk_id']}** (L2 Distance: `{chunk['score']}`)"
                        )
                        st.code(chunk["content"], language="markdown")

# --- Handle User Input ---
user_input = st.chat_input("Ask about Tamil Nadu agricultural schemes, subsidies, or officials...")
prompt = selected_sample or user_input

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching FAISS & Knowledge Graph..."):
            result = pipeline.generate_answer(
                query=prompt,
                use_vector=use_vector,
                use_kg=use_kg,
                top_k=top_k,
            )
            st.markdown(result["answer"])

            with st.expander("🔍 Sources & Hybrid Context"):
                if result["kg_triples"]:
                    st.markdown("**Knowledge Graph Triples:**")
                    for triple in result["kg_triples"]:
                        st.markdown(f"- `{triple}`")
                if result["vector_chunks"]:
                    st.markdown("**FAISS Vector Chunks:**")
                    for chunk in result["vector_chunks"]:
                        st.markdown(
                            f"**Chunk #{chunk['chunk_id']}** (L2 Distance: `{chunk['score']}`)"
                        )
                        st.code(chunk["content"], language="markdown")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "vector_chunks": result["vector_chunks"],
            "kg_triples": result["kg_triples"],
        }
    )