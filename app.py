import streamlit as st
import os
from pathlib import Path

st.set_page_config(
    page_title="Tesla 10-K RAG Agent",
    page_icon="⚡",
    layout="wide",
)

CHROMA_DIR = "./chroma_db"

st.markdown("""
<style>
    .stApp { max-width: 1200px; margin: 0 auto; }
    .tool-call { background: #1a1a2e; padding: 0.5rem 1rem; border-radius: 8px;
                 border-left: 3px solid #e94560; margin: 0.5rem 0; font-size: 0.85rem; }
    .source-tag { display: inline-block; background: #0f3460; padding: 2px 8px;
                  border-radius: 4px; font-size: 0.75rem; margin: 2px; }
</style>
""", unsafe_allow_html=True)


def check_api_key():
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        key = st.sidebar.text_input("Groq API Key", type="password", key="groq_key")
        if key:
            os.environ["GROQ_API_KEY"] = key
    return bool(os.environ.get("GROQ_API_KEY"))


def check_index():
    return Path(CHROMA_DIR).exists()


def run_ingest_ui():
    with st.spinner("Indexing Tesla 10-K (this takes ~1 minute)..."):
        from create_memory import run_ingest
        run_ingest()
    st.success("Indexing complete!")
    st.rerun()


def display_stats():
    from agent import get_collection
    import json
    col = get_collection()
    total = col.count()
    sample = col.get(limit=total, include=["metadatas"])
    sections = set()
    pages = set()
    for m in sample["metadatas"]:
        sections.add(m.get("section", "Unknown"))
        pages.add(m.get("page", 0))

    st.sidebar.markdown("### Document Stats")
    st.sidebar.metric("Total Chunks", total)
    st.sidebar.metric("Pages Indexed", len(pages))
    st.sidebar.markdown("**Sections:**")
    for s in sorted(sections):
        st.sidebar.markdown(f"- {s}")


st.title("Tesla Agentic RAG")
st.caption("Ask anything about Tesla's financials, risks, operations, and strategy")

has_key = check_api_key()
has_index = check_index()

if not has_key:
    st.warning("Enter your Groq API key in the sidebar to start.")
    st.stop()

if not has_index:
    st.info("The PDF hasn't been indexed yet.")
    if st.button("Index Tesla Now", type="primary"):
        run_ingest_ui()
    st.stop()

display_stats()

st.sidebar.markdown("---")
st.sidebar.markdown("### Agent Tools")
st.sidebar.markdown("""
- **Semantic Search** — similarity-based retrieval
- **Section Search** — filter by 10-K section
- **Financial Lookup** — targeted metric search
- **Compare Topics** — side-by-side analysis
- **Page Lookup** — specific page content
- **Collection Stats** — document overview
""")

EXAMPLE_QUESTIONS = [
    "What was Tesla's total revenue in 2022?",
    "What are the main risk factors?",
    "Compare automotive and energy segments",
    "What does the MD&A section say about profitability?",
    "How many vehicles did Tesla deliver in 2022?",
    "What are Tesla's key manufacturing facilities?",
]

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_history" not in st.session_state:
    st.session_state.agent_history = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if not st.session_state.messages:
    st.markdown("#### Try these questions:")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 2].button(q, key=f"ex_{i}", use_container_width=True):
            st.session_state.pending_question = q
            st.rerun()

pending = st.session_state.pop("pending_question", None)
user_input = st.chat_input("Ask about Tesla's 10-K filing...")
question = pending or user_input

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking..."):
            from agent import chat
            answer, st.session_state.agent_history = chat(
                question, st.session_state.agent_history
            )
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
