"""Streamlit chatbot interface for the Movie Knowledge RAG Chatbot."""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from data_loader import load_and_prepare_documents
from rag_pipeline import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    MovieRAGPipeline,
    create_groq_client,
)
from vector_store import EMBEDDING_MODEL_NAME, MovieVectorStore

DATASET_PATH = Path(__file__).parent / "movie_dataset.csv"

SAMPLE_QUESTIONS = [
    "Who directed Parasite and what awards did it win?",
    "Which animated film features a boy visiting the Land of the Dead?",
    "Who directed Avatar: The Way of Water?",
]


@st.cache_resource(show_spinner="Loading sample dataset and building FAISS vector index...")
def load_rag_resources():
    """Load, clean, embed, and index the sample movie dataset once."""
    cleaned_df, documents, stats = load_and_prepare_documents(DATASET_PATH)
    vector_store = MovieVectorStore(model_name=EMBEDDING_MODEL_NAME)
    vector_store.build_index(documents)
    return cleaned_df, vector_store, stats


def inject_cinematic_styles() -> None:
    """Inject a dark navy, black, and purple cinematic theme into Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --bg-void: #060811;
            --bg-navy: #0B1021;
            --bg-card: rgba(15, 21, 43, 0.84);
            --bg-card-hover: rgba(24, 31, 61, 0.94);
            --purple-primary: #8B5CF6;
            --purple-bright: #A78BFA;
            --purple-deep: #4C1D95;
            --border-subtle: rgba(139, 92, 246, 0.22);
            --border-strong: rgba(167, 139, 250, 0.45);
            --text-main: #F3F4F8;
            --text-muted: #A5B0CC;
        }

        /* Main canvas background with subtle top theatrical spotlight */
        .stApp {
            background:
                radial-gradient(ellipse 80% 45% at 50% -10%, rgba(124, 58, 237, 0.22), transparent 65%),
                radial-gradient(circle at 85% 20%, rgba(59, 130, 246, 0.08), transparent 45%),
                linear-gradient(180deg, #070913 0%, #0A0E1D 55%, #060811 100%);
            color: var(--text-main);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }

        /* Constrain main reading width for comfortable readability */
        .main .block-container {
            max-width: 980px;
            padding-top: 1.75rem;
            padding-bottom: 3rem;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090C18 0%, #0E1428 100%);
            border-right: 1px solid var(--border-subtle);
        }

        [data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }

        /* Hero cinematic header */
        .cinema-hero {
            position: relative;
            padding: 1.6rem 1.8rem;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(17, 24, 48, 0.92) 0%, rgba(36, 20, 68, 0.72) 100%);
            border: 1px solid var(--border-strong);
            box-shadow:
                0 16px 40px rgba(3, 5, 14, 0.65),
                inset 0 1px 0 rgba(255, 255, 255, 0.06);
            margin-bottom: 1.25rem;
            overflow: hidden;
        }

        .cinema-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #DDD6FE;
            background: rgba(139, 92, 246, 0.18);
            border: 1px solid rgba(167, 139, 250, 0.35);
            margin-bottom: 0.75rem;
        }

        .cinema-title {
            font-family: 'Cinzel', Georgia, serif;
            font-size: clamp(1.65rem, 3vw, 2.35rem);
            font-weight: 700;
            line-height: 1.18;
            margin: 0 0 0.5rem 0;
            letter-spacing: 0.02em;
            color: #FFFFFF;
        }

        .cinema-title-text {
            background: linear-gradient(90deg, #FFFFFF 0%, #DDD6FE 55%, #A78BFA 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .cinema-subtitle {
            margin: 0;
            font-size: 0.94rem;
            line-height: 1.55;
            color: var(--text-muted);
            max-width: 760px;
        }

        /* Sidebar cards */
        .sidebar-section-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--purple-bright);
            margin: 0.9rem 0 0.55rem 0;
        }

        .stat-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.55rem;
            margin-bottom: 0.5rem;
        }

        .stat-card {
            background: rgba(17, 23, 46, 0.9);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.65rem 0.75rem;
        }

        .stat-value {
            font-size: 1.2rem;
            font-weight: 700;
            color: #F5F3FF;
            line-height: 1.2;
        }

        .stat-label {
            font-size: 0.72rem;
            color: var(--text-muted);
            margin-top: 0.18rem;
        }

        .rag-pill-list {
            display: flex;
            flex-direction: column;
            gap: 0.42rem;
            margin-bottom: 0.85rem;
        }

        .rag-pill-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.45rem 0.7rem;
            border-radius: 10px;
            background: rgba(15, 21, 43, 0.8);
            border: 1px solid rgba(139, 92, 246, 0.16);
            font-size: 0.8rem;
        }

        .rag-pill-key {
            color: var(--text-muted);
        }

        .rag-pill-val {
            color: #E9D5FF;
            font-weight: 600;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.76rem;
        }

        /* Sample prompt section label */
        .quick-prompts-label {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--purple-bright);
            margin: 0.6rem 0 0.45rem 0;
        }

        /* Styled sample question & sidebar buttons */
        .stButton > button {
            background: linear-gradient(145deg, rgba(18, 25, 52, 0.92), rgba(43, 25, 82, 0.65));
            color: #EEF2FF;
            border: 1px solid rgba(139, 92, 246, 0.34);
            border-radius: 12px;
            padding: 0.7rem 0.9rem;
            min-height: 3.6rem;
            font-size: 0.85rem;
            font-weight: 500;
            line-height: 1.35;
            text-align: left;
            white-space: normal;
            height: auto;
            transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
        }

        .stButton > button:hover {
            background: linear-gradient(145deg, rgba(29, 38, 78, 0.98), rgba(91, 33, 182, 0.78));
            border-color: #A78BFA;
            color: #FFFFFF;
            box-shadow: 0 6px 20px rgba(139, 92, 246, 0.25);
            transform: translateY(-1px);
        }

        .stButton > button:active {
            transform: translateY(0);
        }

        /* Modern chat bubbles */
        [data-testid="stChatMessage"] {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 24px rgba(2, 4, 12, 0.45);
            backdrop-filter: blur(8px);
        }

        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background: linear-gradient(135deg, rgba(76, 29, 149, 0.38) 0%, rgba(23, 30, 62, 0.9) 100%);
            border: 1px solid rgba(167, 139, 250, 0.42);
        }

        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
            background: linear-gradient(180deg, rgba(13, 19, 39, 0.94) 0%, rgba(9, 13, 28, 0.96) 100%);
            border: 1px solid rgba(139, 92, 246, 0.24);
        }

        [data-testid="stChatMessage"] p {
            color: var(--text-main);
            line-height: 1.62;
            font-size: 0.95rem;
        }

        /* Expanders */
        [data-testid="stExpander"] {
            background: rgba(10, 15, 32, 0.86);
            border: 1px solid rgba(139, 92, 246, 0.24);
            border-radius: 14px;
            overflow: hidden;
            margin-top: 0.45rem;
        }

        [data-testid="stExpander"] summary {
            font-weight: 600;
            color: #E2E8F0;
        }

        /* Retrieved movie cards */
        .retrieved-card {
            background: linear-gradient(160deg, rgba(15, 22, 45, 0.96) 0%, rgba(24, 18, 48, 0.92) 100%);
            border: 1px solid rgba(139, 92, 246, 0.28);
            border-radius: 13px;
            padding: 0.95rem 1.05rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 6px 18px rgba(2, 4, 12, 0.4);
        }

        .retrieved-card:last-child {
            margin-bottom: 0;
        }

        .retrieved-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }

        .retrieved-title-group {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }

        .rank-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 0.16rem 0.52rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            color: #F5F3FF;
            background: linear-gradient(135deg, #7C3AED, #5B21B6);
        }

        .movie-heading {
            font-size: 1rem;
            font-weight: 700;
            color: #FFFFFF;
        }

        .movie-year {
            font-size: 0.86rem;
            font-weight: 500;
            color: var(--text-muted);
        }

        .score-badge {
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            background: rgba(139, 92, 246, 0.18);
            border: 1px solid rgba(167, 139, 250, 0.4);
            color: #DDD6FE;
        }

        .score-bar-track {
            width: 100%;
            height: 4px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.16);
            margin-bottom: 0.55rem;
            overflow: hidden;
        }

        .score-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #7C3AED 0%, #A78BFA 100%);
        }

        .retrieved-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-bottom: 0.55rem;
        }

        .meta-chip {
            font-size: 0.75rem;
            color: #CBD5E1;
            background: rgba(30, 41, 59, 0.7);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 8px;
            padding: 0.18rem 0.55rem;
        }

        .retrieved-body {
            font-size: 0.82rem;
            line-height: 1.55;
            color: #CBD5E1;
            white-space: pre-wrap;
            background: rgba(6, 9, 20, 0.6);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 9px;
            padding: 0.65rem 0.8rem;
            margin: 0;
        }

        /* Empty-state welcome panel */
        .empty-chat-hint {
            text-align: center;
            padding: 1.35rem 1.2rem;
            margin: 0.75rem 0 1rem 0;
            border-radius: 14px;
            background: rgba(13, 18, 37, 0.62);
            border: 1px dashed rgba(139, 92, 246, 0.32);
            color: var(--text-muted);
            font-size: 0.9rem;
        }

        /* Chat input styling */
        [data-testid="stChatInput"] textarea {
            color: var(--text-main);
        }

        /* Mobile / narrow screen adjustments */
        @media (max-width: 768px) {
            .main .block-container {
                padding-top: 1rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .cinema-hero {
                padding: 1.2rem 1.15rem;
            }
            .stButton > button {
                min-height: 2.9rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the cinematic hero banner."""
    st.markdown(
        """
        <div class="cinema-hero">
            <div class="cinema-badge">🎞️ Curated Sample Archive · FAISS Top-3 RAG · Groq</div>
            <h1 class="cinema-title">🎬 <span class="cinema-title-text">Movie Knowledge RAG Chatbot</span></h1>
            <p class="cinema-subtitle">
                Ask factual or descriptive questions about films in the local sample dataset
                (<code>movie_dataset.csv</code>). Every response is grounded strictly in the top 3
                records retrieved via <code>all-MiniLM-L6-v2</code> and FAISS.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(stats: dict[str, int]) -> tuple[str, str]:
    """Render Groq configuration, dataset stats, RAG settings, and chat reset."""
    with st.sidebar:
        st.markdown('<div class="sidebar-section-label">Groq Configuration</div>', unsafe_allow_html=True)
        env_key = os.getenv("GROQ_API_KEY", "").strip()
        default_input_key = "" if env_key in ("", "your_groq_api_key_here") else env_key
        api_key_input = st.text_input(
            "Groq API Key",
            value=default_input_key,
            type="password",
            help="Reads GROQ_API_KEY from .env by default, or enter one here for this session.",
        )
        model_name = st.text_input(
            "Groq Model",
            value=os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL,
        )

        duplicates_removed = (
            stats["exact_duplicates_removed"] + stats["title_year_duplicates_removed"]
        )

        st.markdown('<div class="sidebar-section-label">Sample Dataset Stats</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="stat-grid">
                <div class="stat-card">
                    <div class="stat-value">{stats['clean_rows']}</div>
                    <div class="stat-label">Clean Movies</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{stats['raw_rows']}</div>
                    <div class="stat-label">Raw CSV Rows</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{duplicates_removed}</div>
                    <div class="stat-label">Duplicates Removed</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{stats['missing_required_removed']} / {stats['missing_optional_filled']}</div>
                    <div class="stat-label">Dropped / Filled</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">RAG Engine</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="rag-pill-list">
                <div class="rag-pill-row">
                    <span class="rag-pill-key">Embeddings</span>
                    <span class="rag-pill-val">{html.escape(EMBEDDING_MODEL_NAME)}</span>
                </div>
                <div class="rag-pill-row">
                    <span class="rag-pill-key">Vector Index</span>
                    <span class="rag-pill-val">FAISS IndexFlatIP</span>
                </div>
                <div class="rag-pill-row">
                    <span class="rag-pill-key">Top-K Records</span>
                    <span class="rag-pill-val">{DEFAULT_TOP_K}</span>
                </div>
                <div class="rag-pill-row">
                    <span class="rag-pill-key">Min Similarity</span>
                    <span class="rag-pill-val">{DEFAULT_MIN_SIMILARITY:.2f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🗑️ Clear Chat History", width="stretch"):
            st.session_state.messages = []
            st.rerun()

    return api_key_input, model_name


def render_retrieved_cards(retrieved_docs: list[dict[str, Any]]) -> None:
    """Display retrieved movie records as clean expandable cards with similarity scores."""
    if not retrieved_docs:
        return

    with st.expander("🎞️ Top 3 Retrieved Movie Records", expanded=False):
        cards_html: list[str] = []
        for doc in retrieved_docs:
            score = float(doc.get("score", 0.0))
            bar_pct = max(0, min(100, int(round(score * 100))))
            rank = int(doc.get("rank", 0))
            title = html.escape(str(doc.get("title", "Unknown")))
            year = html.escape(str(doc.get("release_year", "")))
            director = html.escape(str(doc.get("director", "Not specified")))
            genre = html.escape(str(doc.get("genre", "Not specified")))
            body_text = html.escape(str(doc.get("text", "")))

            cards_html.append(
                f"""
                <div class="retrieved-card">
                    <div class="retrieved-header">
                        <div class="retrieved-title-group">
                            <span class="rank-badge">#{rank}</span>
                            <span class="movie-heading">{title}</span>
                            <span class="movie-year">({year})</span>
                        </div>
                        <span class="score-badge">Similarity {score:.3f}</span>
                    </div>
                    <div class="score-bar-track">
                        <div class="score-bar-fill" style="width: {bar_pct}%;"></div>
                    </div>
                    <div class="retrieved-meta">
                        <span class="meta-chip">🎬 {director}</span>
                        <span class="meta-chip">🏷️ {genre}</span>
                    </div>
                    <pre class="retrieved-body">{body_text}</pre>
                </div>
                """
            )
        st.markdown("".join(cards_html), unsafe_allow_html=True)


def main() -> None:
    load_dotenv()
    st.set_page_config(
        page_title="Movie Knowledge RAG Chatbot",
        page_icon="🎬",
        layout="wide",
    )

    inject_cinematic_styles()
    render_header()

    try:
        cleaned_df, vector_store, stats = load_rag_resources()
    except Exception as exc:
        st.error(f"Failed to load dataset or build vector index: {exc}")
        st.stop()

    api_key_input, model_name = render_sidebar(stats)

    with st.expander("📂 Preview Curated Sample Movie Dataset", expanded=False):
        st.info(
            "Note: `movie_dataset.csv` is an original sample dataset prepared for this "
            "RAG chatbot project. Answers are strictly grounded in these records."
        )
        st.dataframe(cleaned_df, width="stretch", hide_index=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    st.markdown(
        '<div class="quick-prompts-label">Try a Sample Question</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(len(SAMPLE_QUESTIONS))
    selected_prompt: str | None = None
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if cols[idx].button(sample_q, key=f"sample_{idx}", width="stretch"):
            selected_prompt = sample_q

    if not st.session_state.messages:
        st.markdown(
            '<div class="empty-chat-hint">'
            "Select a sample prompt above or ask your own question below to search "
            "the curated movie archive."
            "</div>",
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_retrieved_cards(msg.get("retrieved_docs") or [])

    user_input = st.chat_input("Ask a question about a movie in the sample dataset...")
    prompt = selected_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                client = create_groq_client(api_key=api_key_input)
                pipeline = MovieRAGPipeline(
                    vector_store=vector_store,
                    groq_client=client,
                    model_name=model_name,
                    top_k=DEFAULT_TOP_K,
                    min_similarity=DEFAULT_MIN_SIMILARITY,
                )
                with st.spinner("Searching top 3 records and generating grounded answer..."):
                    result = pipeline.answer(prompt)

                answer_text = result["answer"]
                retrieved_docs = result["retrieved_docs"]

                st.markdown(answer_text)
                render_retrieved_cards(retrieved_docs)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "retrieved_docs": retrieved_docs,
                    }
                )
            except ValueError as err:
                st.warning(str(err))
            except Exception as err:
                st.error(f"Error generating response: {err}")


if __name__ == "__main__":
    main()
