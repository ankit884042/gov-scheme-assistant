"""
Streamlit Web UI for Government Scheme Assistant 2.0
Modern, ChatGPT-style interface for discovering Indian government schemes.
"""

import os
import sys
import time
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.logger import get_logger
from src.rag.pipeline import RAGPipeline

load_dotenv()
logger = get_logger(__name__)


def _bridge_secrets_to_env():
    """On Streamlit Community Cloud, secrets are set via st.secrets. The LLM
    client reads os.getenv, so copy known keys into the environment if present."""
    keys = (
        "OPENROUTER_API_KEY", "OPENAI_API_KEY", "LLM_MODEL", "EMBEDDING_MODEL",
        "VECTOR_DB_BACKEND", "ENABLE_RERANKING", "DEVICE",
    )
    try:
        for k in keys:
            if k in st.secrets and not os.getenv(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:
        # st.secrets raises if no secrets file exists (e.g. local run) - ignore.
        pass


_bridge_secrets_to_env()

CATEGORIES = [
    "Agriculture", "Business", "Education", "Employment",
    "Health", "Housing", "Senior Citizen", "Women Welfare",
]

EXAMPLE_QUERIES = [
    "What is the PM-KISAN scheme and who is eligible?",
    "Show me schemes for women entrepreneurs",
    "How can I get a Kisan Credit Card loan?",
    "Tell me about scholarships for college students",
    "What housing schemes are available for the urban poor?",
    "Explain the Mudra loan scheme for small businesses",
]


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
def inject_css():
    st.markdown(
        """
        <style>
        /* ---- Layout ---- */
        .block-container { padding-top: 2rem; padding-bottom: 6rem; max-width: 1150px; }
        #MainMenu, footer { visibility: hidden; }

        /* ---- Hero header ---- */
        .hero {
            background: linear-gradient(120deg, #ff9933 0%, #ffffff 50%, #138808 100%);
            border-radius: 18px;
            padding: 26px 30px;
            margin-bottom: 8px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.12);
        }
        .hero-inner {
            background: rgba(17, 19, 28, 0.86);
            border-radius: 12px;
            padding: 20px 26px;
        }
        .hero h1 { color: #ffffff; font-size: 2.0rem; margin: 0; font-weight: 800; letter-spacing: -0.5px; }
        .hero p  { color: #d7dbe6; margin: 6px 0 0 0; font-size: 1.02rem; }
        .hero .pills { margin-top: 14px; }
        .hero .pill {
            display: inline-block; background: rgba(255,255,255,0.12); color: #fff;
            border: 1px solid rgba(255,255,255,0.18); border-radius: 999px;
            padding: 4px 12px; font-size: 0.78rem; margin-right: 8px;
        }

        /* ---- Badges ---- */
        .badge-row { display: flex; gap: 10px; flex-wrap: wrap; margin: 6px 0 2px 0; }
        .badge {
            border-radius: 999px; padding: 4px 12px; font-size: 0.78rem;
            font-weight: 600; border: 1px solid transparent;
        }
        .b-green  { background: #0f3d2e; color: #5ee2a0; border-color: #1c6b4e; }
        .b-orange { background: #4a3410; color: #ffce6b; border-color: #7a5613; }
        .b-red    { background: #4a1717; color: #ff8b8b; border-color: #7a2727; }
        .b-blue   { background: #14283f; color: #7fb4ff; border-color: #235687; }
        .b-gray   { background: #21232e; color: #c4c8d4; border-color: #393c4a; }

        /* ---- Source card ---- */
        .src-card {
            background: #1a1c26; border: 1px solid #2c2f3c; border-radius: 12px;
            padding: 14px 16px; margin-bottom: 10px;
        }
        .src-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
        .src-title { font-weight: 700; color: #e9ecf4; font-size: 0.98rem; }
        .src-meta { color: #9aa0b0; font-size: 0.8rem; }
        .src-body { color: #c4c8d4; font-size: 0.88rem; line-height: 1.5; }

        /* ---- Buttons ---- */
        div[data-testid="stButton"] > button {
            border-radius: 10px; border: 1px solid #2c2f3c; background: #1a1c26;
            color: #e9ecf4; font-size: 0.86rem; transition: all .15s ease;
        }
        div[data-testid="stButton"] > button:hover {
            border-color: #138808; color: #5ee2a0; transform: translateY(-1px);
        }

        /* ---- Sidebar ---- */
        section[data-testid="stSidebar"] { background: #11131c; }
        .side-card {
            background: #1a1c26; border: 1px solid #2c2f3c; border-radius: 12px;
            padding: 12px 14px; margin-bottom: 10px; color: #c4c8d4; font-size: 0.85rem;
        }
        .side-card b { color: #e9ecf4; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero():
    st.markdown(
        """
        <div class="hero">
          <div class="hero-inner">
            <h1>🇮🇳 Government Scheme Assistant</h1>
            <p>Discover and understand Indian government schemes in plain language, backed by official documents.</p>
            <div class="pills">
              <span class="pill">⚡ Hybrid Retrieval</span>
              <span class="pill">🔎 Source-cited Answers</span>
              <span class="pill">🧠 Local & Private</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def initialize_session_state():
    st.session_state.setdefault("rag_pipeline", None)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("selected_categories", [])
    st.session_state.setdefault("db_loaded", False)
    st.session_state.setdefault("pending_query", None)


def get_rag_pipeline():
    if st.session_state.rag_pipeline is None:
        with st.spinner("Warming up the assistant (loading models & index)..."):
            try:
                pipeline = RAGPipeline(
                    embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
                    llm_model=os.getenv("LLM_MODEL", "llama3:latest"),
                )
                try:
                    pipeline.load_pipeline_state("./data")
                    st.session_state.db_loaded = True
                except Exception as load_err:
                    logger.warning(f"Could not load vector DB: {load_err}")
                    st.session_state.db_loaded = False
                st.session_state.rag_pipeline = pipeline
            except Exception as e:
                st.error(f"Failed to initialize the assistant: {e}")
                if "OPENROUTER_API_KEY" in str(e) or "API_KEY" in str(e):
                    st.warning(
                        "It looks like the API key is missing. On Streamlit Cloud, open "
                        "**Manage app → Settings → Secrets** and add:\n\n"
                        "```\nOPENROUTER_API_KEY = \"your-key\"\n"
                        "LLM_MODEL = \"meta-llama/llama-3.3-70b-instruct\"\n"
                        "ENABLE_RERANKING = \"false\"\n```"
                    )
                st.stop()
    return st.session_state.rag_pipeline


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown("### ⚙️ Controls")

        pipeline = get_rag_pipeline()

        # Status
        status = "🟢 Knowledge base ready" if st.session_state.db_loaded else "🟠 No index loaded"
        st.markdown(f'<div class="side-card"><b>Status</b><br>{status}</div>', unsafe_allow_html=True)

        # Model info + stats
        try:
            stats = pipeline.get_pipeline_stats()
            st.markdown(
                f'<div class="side-card">'
                f'<b>Models</b><br>'
                f'🔡 {stats.get("embedding_model", "—")}<br>'
                f'💬 {stats.get("llm_model", "—")}'
                f'</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.metric("Indexed chunks", stats.get("total_chunks", 0))
            cats = [c for c in stats.get("categories", []) if c]
            c2.metric("Categories", len(cats))
        except Exception:
            st.info("Statistics unavailable.")

        st.divider()

        # Filters
        st.markdown("#### 🔍 Filters")
        st.session_state.selected_categories = st.multiselect(
            "Limit to categories",
            CATEGORIES,
            default=st.session_state.selected_categories,
        )
        top_k = st.slider("Sources to retrieve", 1, 10, 5)
        max_tokens = st.select_slider(
            "Answer length",
            options=[256, 384, 512, 768, 1024],
            value=512,
            help="Shorter answers generate faster on CPU.",
        )

        st.divider()

        # Document management
        st.markdown("#### 📚 Documents")
        st.caption("The knowledge base loads automatically — you don't normally need this.")
        with st.expander("⚠️ Rebuild index (advanced)"):
            st.caption(
                "Only needed after you add or change PDFs in the folder below. "
                "This re-embeds every document on the CPU and can take a few minutes."
            )
            pdf_dir = st.text_input("PDF folder", value="../raw_pdfs")
            confirm = st.checkbox(
                "Yes, re-index everything (slow)", key="confirm_ingest", value=False
            )
            if st.button("🔄 Ingest PDFs", use_container_width=True, disabled=not confirm):
                with st.spinner("Ingesting and indexing PDFs (this can take a few minutes)..."):
                    try:
                        docs = pipeline.ingest_pdf_directory(pdf_dir)
                        if docs:
                            chunks = pipeline.process_documents(list(docs.values()))
                            pipeline.save_pipeline_state("./data")
                            st.session_state.db_loaded = True
                            st.success(f"Indexed {len(docs)} documents → {len(chunks)} chunks")
                        else:
                            st.warning("No PDFs found in that folder.")
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")

        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.markdown(
            '<div class="side-card">'
            '<b>About</b><br>A production-grade RAG system using FAISS, '
            'Sentence-Transformers and a local LLM via Ollama.</div>',
            unsafe_allow_html=True,
        )

        return {"top_k": top_k, "max_tokens": max_tokens}


# ----------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------
def confidence_badge(score):
    score = score or 0.0
    if score >= 0.6:
        cls = "b-green"
    elif score >= 0.3:
        cls = "b-orange"
    else:
        cls = "b-red"
    return f'<span class="badge {cls}">Confidence {score:.0%}</span>'


def render_answer_meta(response):
    halluc = response.is_hallucinatory
    halluc_badge = (
        '<span class="badge b-red">⚠ Possible hallucination</span>'
        if halluc else '<span class="badge b-green">✓ Grounded</span>'
    )
    latency = response.latency_ms or 0
    badges = (
        '<div class="badge-row">'
        f'{confidence_badge(response.confidence_score)}'
        f'<span class="badge b-blue">📚 {len(response.retrieved_chunks)} sources</span>'
        f'<span class="badge b-gray">⏱ {latency:.0f} ms</span>'
        f'{halluc_badge}'
        '</div>'
    )
    st.markdown(badges, unsafe_allow_html=True)


def render_sources(response):
    if not response.retrieved_chunks:
        return
    with st.expander(f"📚 View {len(response.retrieved_chunks)} retrieved sources"):
        for i, chunk in enumerate(response.retrieved_chunks, 1):
            meta = chunk.metadata or {}
            scheme = meta.get("scheme_name", "Unknown scheme")
            category = meta.get("category", "—")
            page = meta.get("page_number", "—")
            snippet = (chunk.content or "").strip().replace("\n", " ")
            if len(snippet) > 400:
                snippet = snippet[:400] + "…"
            st.markdown(
                f'<div class="src-card">'
                f'<div class="src-head">'
                f'<span class="src-title">{i}. {scheme}</span>'
                f'<span class="src-meta">score {chunk.score:.3f}</span>'
                f'</div>'
                f'<div class="src-meta">Category: {category} · Page: {page}</div>'
                f'<div class="src-body">{snippet}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_history():
    for msg in st.session_state.messages:
        avatar = "🧑‍💻" if msg["role"] == "user" else "🇮🇳"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("response") is not None:
                render_answer_meta(msg["response"])
                render_sources(msg["response"])


def render_welcome():
    st.markdown("##### 👋 Try one of these to get started")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUERIES):
        if cols[i % 2].button(q, key=f"ex_{i}", use_container_width=True):
            st.session_state.pending_query = q
            st.rerun()


# ----------------------------------------------------------------------------
# Query handling
# ----------------------------------------------------------------------------
def handle_query(prompt, settings):
    pipeline = get_rag_pipeline()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🇮🇳"):
        with st.spinner("Searching schemes and composing an answer..."):
            try:
                category_filter = st.session_state.selected_categories or None
                response = pipeline.answer_question(
                    prompt,
                    top_k=settings["top_k"],
                    category_filter=category_filter,
                    enable_hallucination_check=True,
                    max_tokens=settings["max_tokens"],
                )
            except Exception as e:
                err = f"Sorry, something went wrong: {e}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err, "response": None})
                return

        st.markdown(response.answer)
        render_answer_meta(response)
        render_sources(response)

    st.session_state.messages.append(
        {"role": "assistant", "content": response.answer, "response": response}
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Government Scheme Assistant",
        page_icon="🇮🇳",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    initialize_session_state()

    # Render the header first so the user always sees something immediately.
    render_hero()

    # Initialise the pipeline here (main area) so the loading spinner and any
    # startup error are visible even when the sidebar is collapsed.
    status = st.empty()
    with status.container():
        st.info("Loading the assistant (models + knowledge base). First start can take a minute…")
    pipeline = get_rag_pipeline()
    status.empty()

    settings = render_sidebar()

    if not st.session_state.db_loaded:
        st.warning(
            "No knowledge base is loaded yet. Use the **Rebuild index** option in the sidebar, "
            "then ask your questions."
        )

    render_history()

    if not st.session_state.messages:
        render_welcome()

    # Resolve input: example chip click or chat box
    prompt = st.chat_input("Ask about any government scheme…")
    if st.session_state.pending_query:
        prompt = st.session_state.pending_query
        st.session_state.pending_query = None

    if prompt:
        handle_query(prompt, settings)
        st.rerun()


if __name__ == "__main__":
    main()
