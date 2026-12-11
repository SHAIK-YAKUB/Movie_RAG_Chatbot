"""Streamlit chatbot interface for the Movie Knowledge RAG Chatbot."""

from __future__ import annotations

import html
import os
import re
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from data_loader import load_and_prepare_documents
from rag_pipeline import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    NOT_FOUND_MESSAGE,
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


def inject_theatre_styles() -> None:
    """Inject a deep black, charcoal, cinema-red, and warm-gold theatre theme."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-black: #08090D;
    --bg-charcoal: #15151C;
    --bg-charcoal-soft: #1B1B24;
    --cinema-red: #C8102E;
    --cinema-red-dark: #8F0A20;
    --warm-gold: #D4AF37;
    --warm-gold-soft: #EBD27B;
    --text-ivory: #F5F0E8;
    --text-grey: #A5A5AE;
    --border-gold: rgba(212, 175, 55, 0.28);
    --border-red: rgba(200, 16, 46, 0.38);
}

/* Deep cinematic black background with subtle red & golden spotlights */
.stApp {
    background:
        radial-gradient(ellipse 75% 42% at 50% -8%, rgba(212, 175, 55, 0.14), transparent 62%),
        radial-gradient(circle at 12% 18%, rgba(200, 16, 46, 0.16), transparent 46%),
        radial-gradient(circle at 88% 24%, rgba(200, 16, 46, 0.10), transparent 48%),
        linear-gradient(180deg, #08090D 0%, #0D0D12 55%, #08090D 100%);
    color: var(--text-ivory);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    overflow-x: hidden;
}

/* Ultra-subtle film-grain texture overlay */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.028;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 160 160' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
}

.main {
    overflow-x: hidden;
}

.main .block-container {
    max-width: 980px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Sidebar cinema-console appearance */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111117 0%, #15151C 60%, #0C0C11 100%);
    border-right: 1px solid rgba(212, 175, 55, 0.22);
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem;
}

.console-header {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.65rem 0.85rem;
    border-radius: 10px;
    background: linear-gradient(135deg, rgba(200, 16, 46, 0.2), rgba(21, 21, 28, 0.95));
    border: 1px solid rgba(212, 175, 55, 0.34);
    margin-bottom: 0.9rem;
}

.console-title {
    font-family: 'Cinzel', Georgia, serif;
    font-size: 0.84rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--warm-gold-soft);
}

.sidebar-section-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--warm-gold);
    margin: 0.95rem 0 0.5rem 0;
}

.groq-console-box {
    background: rgba(8, 9, 13, 0.65);
    border: 1px solid rgba(212, 175, 55, 0.26);
    border-left: 3px solid var(--cinema-red);
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.65rem;
    font-size: 0.78rem;
    color: var(--text-grey);
    line-height: 1.45;
}

/* Sidebar input borders */
[data-testid="stSidebar"] [data-baseweb="input"] > div {
    background-color: #0B0C11;
    border: 1px solid rgba(212, 175, 55, 0.25);
    border-radius: 10px;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}

[data-testid="stSidebar"] [data-baseweb="input"] > div:focus-within {
    border-color: var(--warm-gold);
    box-shadow: 0 0 0 1px rgba(212, 175, 55, 0.35);
}

[data-testid="stSidebar"] label p {
    color: var(--text-ivory);
    font-size: 0.82rem;
    font-weight: 600;
}

/* Compact premium dataset stats cards */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.55rem;
    margin-bottom: 0.55rem;
}

.stat-card {
    background: linear-gradient(160deg, #191922 0%, #111117 100%);
    border: 1px solid rgba(212, 175, 55, 0.22);
    border-radius: 11px;
    padding: 0.65rem 0.75rem;
    transition: border-color 0.18s ease;
}

.stat-card:hover {
    border-color: rgba(212, 175, 55, 0.45);
}

.stat-value-gold {
    font-size: 1.24rem;
    font-weight: 700;
    color: var(--warm-gold-soft);
    line-height: 1.15;
}

.stat-value-red {
    font-size: 1.24rem;
    font-weight: 700;
    color: #F87171;
    line-height: 1.15;
}

.stat-value-ivory {
    font-size: 1.24rem;
    font-weight: 700;
    color: var(--text-ivory);
    line-height: 1.15;
}

.stat-label {
    font-size: 0.71rem;
    color: var(--text-grey);
    margin-top: 0.2rem;
}

.rag-pill-list {
    display: flex;
    flex-direction: column;
    gap: 0.42rem;
    margin-bottom: 0.9rem;
}

.rag-pill-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.44rem 0.7rem;
    border-radius: 9px;
    background: rgba(8, 9, 13, 0.65);
    border: 1px solid rgba(212, 175, 55, 0.18);
    font-size: 0.79rem;
}

.rag-pill-key {
    color: var(--text-grey);
}

.rag-pill-val {
    color: var(--warm-gold-soft);
    font-weight: 600;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.75rem;
}

/* Marquee Hero Header */
.cinema-marquee-frame {
    position: relative;
    padding: 1.65rem 1.85rem 1.5rem 1.85rem;
    border-radius: 16px;
    background:
        radial-gradient(ellipse 70% 80% at 50% 0%, rgba(212, 175, 55, 0.12), transparent 65%),
        radial-gradient(circle at 90% 90%, rgba(200, 16, 46, 0.18), transparent 55%),
        linear-gradient(145deg, #16161F 0%, #0D0E14 60%, #190D12 100%);
    border: 1.5px solid rgba(212, 175, 55, 0.46);
    box-shadow:
        0 18px 44px rgba(0, 0, 0, 0.72),
        0 0 36px rgba(212, 175, 55, 0.08),
        inset 0 0 0 4px rgba(8, 9, 13, 0.65),
        inset 0 0 0 5px rgba(200, 16, 46, 0.28);
    margin-bottom: 1.25rem;
}

.marquee-bulbs {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.85rem;
    opacity: 0.9;
}

.marquee-bulb {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--warm-gold-soft);
    box-shadow: 0 0 8px rgba(212, 175, 55, 0.85);
}

.marquee-bulb.red {
    background: #F43F5E;
    box-shadow: 0 0 8px rgba(200, 16, 46, 0.85);
}

.marquee-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.25rem 0.78rem;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--warm-gold-soft);
    background: rgba(200, 16, 46, 0.2);
    border: 1px solid rgba(212, 175, 55, 0.4);
    margin-bottom: 0.7rem;
}

.cinema-title {
    font-family: 'Cinzel', Georgia, serif;
    font-size: clamp(1.55rem, 3.1vw, 2.3rem);
    font-weight: 800;
    line-height: 1.18;
    margin: 0 0 0.4rem 0;
    letter-spacing: 0.05em;
    color: var(--text-ivory);
    text-shadow: 0 2px 24px rgba(212, 175, 55, 0.25);
}

.cinema-title-text {
    background: linear-gradient(90deg, #F5F0E8 0%, #EBD27B 50%, #D4AF37 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.cinema-subtitle {
    font-family: 'Cinzel', Georgia, serif;
    margin: 0 0 0.6rem 0;
    font-size: 1.03rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: #F3D584;
}

.cinema-description {
    margin: 0;
    font-size: 0.9rem;
    line-height: 1.55;
    color: var(--text-grey);
    max-width: 760px;
}

.marquee-rule {
    height: 1px;
    margin-top: 0.95rem;
    background: linear-gradient(90deg, transparent 0%, rgba(212, 175, 55, 0.55) 25%, rgba(200, 16, 46, 0.65) 50%, rgba(212, 175, 55, 0.55) 75%, transparent 100%);
}

/* Sample question & sidebar buttons */
.quick-prompts-label {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--warm-gold);
    margin: 0.65rem 0 0.45rem 0;
}

.stButton > button {
    background: linear-gradient(155deg, #171720 0%, #111117 100%);
    color: var(--text-ivory);
    border: 1px solid rgba(212, 175, 55, 0.28);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    min-height: 3.7rem;
    height: auto;
    font-size: 0.85rem;
    font-weight: 500;
    line-height: 1.4;
    text-align: left;
    white-space: normal;
    word-break: break-word;
    transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
}

.stButton > button:hover {
    background: linear-gradient(145deg, rgba(200, 16, 46, 0.28) 0%, #1B141A 100%);
    border-color: var(--cinema-red);
    color: #FFFFFF;
    box-shadow: 0 8px 24px rgba(200, 16, 46, 0.28);
    transform: translateY(-1px);
}

.stButton > button:active {
    transform: translateY(0);
}

.stButton > button p {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.4 !important;
}

/* Harmonize info alert inside dataset preview with theatre palette */
[data-testid="stAlert"] {
    background: rgba(21, 21, 28, 0.9) !important;
    border: 1px solid rgba(212, 175, 55, 0.34) !important;
    color: var(--text-ivory) !important;
    border-radius: 10px !important;
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
    background: var(--bg-charcoal);
    border: 1px solid var(--border-gold);
    border-radius: 15px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.48);
    transition: border-color 0.18s ease;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, rgba(200, 16, 46, 0.17) 0%, #16151D 100%);
    border: 1px solid rgba(200, 16, 46, 0.42);
    border-left: 3px solid var(--cinema-red);
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: linear-gradient(180deg, #171720 0%, #121218 100%);
    border: 1px solid rgba(212, 175, 55, 0.28);
    border-left: 3px solid var(--warm-gold);
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: var(--text-ivory);
    line-height: 1.65;
    font-size: 0.95rem;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #121219;
    border: 1px solid rgba(212, 175, 55, 0.26);
    border-radius: 13px;
    overflow: hidden;
    margin-top: 0.55rem;
}

[data-testid="stExpander"] summary {
    font-weight: 600;
    color: var(--warm-gold-soft);
}

/* AI Answer Card */
.ai-answer-card {
    background: #15151C;
    border: 1px solid rgba(200, 16, 46, 0.48);
    border-left: 4px solid #C8102E;
    border-radius: 14px;
    padding: 1.05rem 1.25rem;
    margin-bottom: 1.05rem;
    box-shadow:
        0 12px 28px rgba(0, 0, 0, 0.5),
        0 0 24px rgba(200, 16, 46, 0.08);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.ai-answer-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    padding-bottom: 0.6rem;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid rgba(212, 175, 55, 0.22);
}

.ai-answer-title {
    font-family: 'Cinzel', Georgia, serif;
    font-size: 0.9rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: var(--warm-gold-soft);
}

.ai-answer-status {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    background: rgba(200, 16, 46, 0.18);
    border: 1px solid rgba(200, 16, 46, 0.45);
    color: #FDE8EC;
}

.ai-answer-body {
    color: var(--text-ivory);
    font-size: 0.98rem;
    line-height: 1.7;
}

.ai-answer-paragraph {
    margin: 0 0 0.65rem 0;
    color: var(--text-ivory);
}

.ai-answer-paragraph:last-child {
    margin-bottom: 0;
}

.ai-gold-highlight {
    color: #F3D584;
    font-weight: 600;
    background: rgba(212, 175, 55, 0.1);
    border-bottom: 1px solid rgba(212, 175, 55, 0.35);
    padding: 0.02rem 0.26rem;
    border-radius: 4px;
}

.ai-fallback-text {
    color: #E8DFD1;
    font-style: italic;
}

/* Retrieved Movie Cards Section */
.retrieved-section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 1rem 0 0.65rem 0;
    padding-top: 0.75rem;
    border-top: 1px solid rgba(212, 175, 55, 0.18);
}

.retrieved-section-title {
    font-family: 'Cinzel', Georgia, serif;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--warm-gold);
}

.retrieved-section-count {
    font-size: 0.74rem;
    color: var(--text-grey);
}

/* Retrieved Movie Cards */
.retrieved-card {
    background: #15151C;
    border: 1px solid rgba(212, 175, 55, 0.38);
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    margin-top: 0.35rem;
    margin-bottom: 0.45rem;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.48);
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
}

.retrieved-card:hover {
    border-color: rgba(200, 16, 46, 0.65);
    box-shadow:
        0 12px 30px rgba(0, 0, 0, 0.56),
        0 0 22px rgba(200, 16, 46, 0.24);
    transform: translateY(-1px);
}

.retrieved-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.55rem;
}

.retrieved-title-group {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}

.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0.22rem 0.64rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    color: #FFFDF8;
    background: linear-gradient(135deg, #C8102E 0%, #83091D 100%);
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 3px 10px rgba(200, 16, 46, 0.38);
}

.movie-heading {
    font-family: 'Cinzel', Georgia, serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--warm-gold-soft);
    letter-spacing: 0.02em;
}

.movie-year {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-ivory);
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(212, 175, 55, 0.25);
    border-radius: 999px;
    padding: 0.12rem 0.52rem;
}

.score-badge {
    padding: 0.24rem 0.72rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    background: rgba(212, 175, 55, 0.16);
    border: 1px solid rgba(212, 175, 55, 0.58);
    color: var(--warm-gold-soft);
}

.score-bar-track {
    width: 100%;
    height: 5px;
    border-radius: 999px;
    background: rgba(165, 165, 174, 0.16);
    margin-bottom: 0.7rem;
    overflow: hidden;
}

.score-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #C8102E 0%, #D4AF37 100%);
}

.retrieved-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 0.65rem;
}

.meta-chip {
    font-size: 0.77rem;
    color: var(--text-ivory);
    background: rgba(8, 9, 13, 0.75);
    border: 1px solid rgba(212, 175, 55, 0.24);
    border-radius: 8px;
    padding: 0.22rem 0.6rem;
}

.meta-chip strong {
    color: var(--warm-gold);
    font-weight: 600;
}

.retrieved-plot {
    background: rgba(8, 9, 13, 0.62);
    border: 1px solid rgba(165, 165, 174, 0.14);
    border-radius: 10px;
    padding: 0.72rem 0.9rem;
    font-size: 0.87rem;
    line-height: 1.62;
    color: var(--text-ivory);
}

.retrieved-plot-label {
    color: var(--warm-gold);
    font-weight: 700;
    font-size: 0.75rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    margin-bottom: 0.25rem;
}

/* Welcome box when chat is empty */
.empty-chat-hint {
    text-align: center;
    padding: 1.4rem 1.25rem;
    margin: 0.75rem 0 1rem 0;
    border-radius: 14px;
    background: rgba(21, 21, 28, 0.72);
    border: 1px dashed rgba(212, 175, 55, 0.34);
    color: var(--text-grey);
    font-size: 0.92rem;
    line-height: 1.5;
}

/* Cinema-inspired question input bar */
[data-testid="stChatInput"] > div {
    background-color: #15151C !important;
    border: 1px solid rgba(212, 175, 55, 0.38) !important;
    border-radius: 14px !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}

[data-testid="stChatInput"] > div:focus-within {
    border-color: var(--cinema-red) !important;
    box-shadow: 0 0 0 1px rgba(200, 16, 46, 0.45), 0 12px 30px rgba(0, 0, 0, 0.6) !important;
}

[data-testid="stChatInput"] textarea {
    color: var(--text-ivory) !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: var(--text-grey) !important;
}

[data-testid="stChatInput"] button {
    background-color: var(--cinema-red) !important;
    color: #FFFDF8 !important;
    border-radius: 10px !important;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .main .block-container {
        padding-top: 0.9rem;
        padding-left: 0.85rem;
        padding-right: 0.85rem;
    }
    .cinema-marquee-frame {
        padding: 1.2rem 1.1rem;
    }
    .marquee-bulbs {
        gap: 0.25rem;
    }
    .marquee-bulb {
        width: 5px;
        height: 5px;
    }
    .stButton > button {
        min-height: 3rem;
    }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the cinematic movie-theatre marquee hero banner."""
    bulbs_html = "".join(
        '<span class="marquee-bulb red"></span>' if idx % 2 else '<span class="marquee-bulb"></span>'
        for idx in range(18)
    )
    st.markdown(
        f"""
<div class="cinema-marquee-frame">
    <div class="marquee-bulbs" aria-hidden="true">{bulbs_html}</div>
    <div class="marquee-eyebrow">🎟️ Now Showing · Curated Movie Archive · Top-3 FAISS RAG</div>
    <h1 class="cinema-title">🎬 <span class="cinema-title-text">MOVIE KNOWLEDGE RAG CHATBOT</span></h1>
    <p class="cinema-subtitle">Your Personal AI-Powered Cinema Guide</p>
    <p class="cinema-description">
        Ask factual or descriptive questions about films in the curated sample dataset
        (<code>movie_dataset.csv</code>). Every answer is grounded strictly in the top 3
        records retrieved via <code>all-MiniLM-L6-v2</code> and FAISS.
    </p>
    <div class="marquee-rule"></div>
</div>
        """,
        unsafe_allow_html=True,
    )


def _get_secret_value(key: str) -> str:
    """Safely read a non-placeholder string from st.secrets when available."""
    try:
        if key in st.secrets:
            value = str(st.secrets[key]).strip()
            if value and value != "your_groq_api_key_here":
                return value
    except Exception:
        pass
    return ""


def render_sidebar(stats: dict[str, int]) -> tuple[str, str]:
    """Render the dark charcoal cinema-console sidebar with Groq & dataset controls."""
    with st.sidebar:
        st.markdown(
            '<div class="console-header"><span class="console-title">📽️ Projection Console</span></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Groq API Configuration</div>', unsafe_allow_html=True)
        secret_key = _get_secret_value("GROQ_API_KEY")
        secret_model = _get_secret_value("GROQ_MODEL")

        st.markdown(
            '<div class="groq-console-box">'
            "Reads <code>GROQ_API_KEY</code> from Streamlit Secrets or <code>.env</code> when available, "
            "or enter a key below for this session. Keys remain masked and are never displayed."
            "</div>",
            unsafe_allow_html=True,
        )

        if secret_key:
            st.caption("🔐 Groq API key detected in Streamlit Secrets (optional session override below).")

        manual_api_key = st.text_input(
            "Groq API Key",
            value="",
            type="password",
            placeholder="Enter session Groq API key..." if not secret_key else "Optional session override...",
            help="Uses st.secrets['GROQ_API_KEY'] or .env when available; otherwise enter your key here.",
        )
        effective_api_key = manual_api_key.strip() or secret_key

        default_model = secret_model or os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
        model_name = st.text_input(
            "Groq Model",
            value=default_model,
        )

        duplicates_removed = (
            stats["exact_duplicates_removed"] + stats["title_year_duplicates_removed"]
        )

        st.markdown('<div class="sidebar-section-label">Dataset Statistics</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
<div class="stat-grid">
    <div class="stat-card">
        <div class="stat-value-gold">{stats['clean_rows']}</div>
        <div class="stat-label">Clean Movies</div>
    </div>
    <div class="stat-card">
        <div class="stat-value-ivory">{stats['raw_rows']}</div>
        <div class="stat-label">Raw CSV Rows</div>
    </div>
    <div class="stat-card">
        <div class="stat-value-red">{duplicates_removed}</div>
        <div class="stat-label">Duplicates Removed</div>
    </div>
    <div class="stat-card">
        <div class="stat-value-gold">{stats['missing_required_removed']} / {stats['missing_optional_filled']}</div>
        <div class="stat-label">Dropped / Filled</div>
    </div>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Retrieval & Grounding</div>', unsafe_allow_html=True)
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

    return effective_api_key, model_name


def _parse_document_fields(doc_text: str) -> dict[str, str]:
    """Parse structured `Key: Value` lines from a formatted movie document."""
    fields: dict[str, str] = {}
    for raw_line in doc_text.splitlines():
        line = raw_line.strip()
        if ":" in line:
            key, val = line.split(":", 1)
            fields[key.strip()] = val.strip()
    return fields


def _collect_highlight_terms(retrieved_docs: list[dict[str, Any]]) -> list[str]:
    """Collect escaped entity phrases (titles, directors, award terms) for subtle gold highlights."""
    terms: set[str] = {
        "Academy Awards",
        "Academy Award",
        "Academy Award nominations",
        "Academy Award nomination",
        "Special Achievement Academy Award",
        "Filmfare Awards",
        "Palme d'Or",
        "Best Picture",
        "Best Director",
        "Best Actor",
        "Best Actress",
        "Best Supporting Actor",
        "Best Original Screenplay",
        "Best Adapted Screenplay",
        "Best Animated Feature",
        "Best Visual Effects",
        "Best Cinematography",
        "Best Original Score",
        "Best Original Song",
    }
    for doc in retrieved_docs:
        title = str(doc.get("title", "")).strip()
        director = str(doc.get("director", "")).strip()
        if len(title) >= 3:
            terms.add(title)
        if director:
            for part in re.split(r"\s+and\s+|,", director):
                cleaned = part.strip()
                if len(cleaned) >= 4:
                    terms.add(cleaned)

    escaped_terms = [html.escape(t) for t in terms if t]
    return sorted(escaped_terms, key=len, reverse=True)


def _format_answer_html(answer_text: str, retrieved_docs: list[dict[str, Any]]) -> str:
    """Escape AI answer text safely and apply subtle gold highlights to key entities."""
    if answer_text.strip() == NOT_FOUND_MESSAGE:
        return f'<p class="ai-answer-paragraph ai-fallback-text">{html.escape(NOT_FOUND_MESSAGE)}</p>'

    escaped_text = html.escape(answer_text.strip())
    terms = _collect_highlight_terms(retrieved_docs)
    if terms:
        pattern = re.compile(
            r"(?<!\w)(" + "|".join(re.escape(t) for t in terms) + r")(?!\w)",
            flags=re.IGNORECASE,
        )
        escaped_text = pattern.sub(
            lambda m: f'<span class="ai-gold-highlight">{m.group(0)}</span>',
            escaped_text,
        )

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", escaped_text) if p.strip()]
    if not paragraphs:
        return ""
    return "".join(
        f'<p class="ai-answer-paragraph">{p.replace(chr(10), "<br>")}</p>'
        for p in paragraphs
    )


def render_ai_answer_card(answer_text: str, retrieved_docs: list[dict[str, Any]]) -> None:
    """Render the grounded AI response inside a premium burgundy/charcoal card."""
    is_fallback = answer_text.strip() == NOT_FOUND_MESSAGE
    status_label = "Dataset Fallback" if is_fallback else "Grounded in Context"
    body_html = _format_answer_html(answer_text, retrieved_docs)

    card_html = "".join(
        [
            '<div class="ai-answer-card">',
            '<div class="ai-answer-header">',
            '<span class="ai-answer-title">🎬 CINEMA AI RESPONSE</span>',
            f'<span class="ai-answer-status">{html.escape(status_label)}</span>',
            "</div>",
            f'<div class="ai-answer-body">{body_html}</div>',
            "</div>",
        ]
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_retrieved_cards(retrieved_docs: list[dict[str, Any]]) -> None:
    """Display Top-3 retrieved movie cards with expandable detailed record sections."""
    if not retrieved_docs:
        return

    st.markdown(
        "".join(
            [
                '<div class="retrieved-section-header">',
                '<span class="retrieved-section-title">🎞️ Top-3 Retrieved Archive Records</span>',
                f'<span class="retrieved-section-count">{len(retrieved_docs)} matches via FAISS</span>',
                "</div>",
            ]
        ),
        unsafe_allow_html=True,
    )

    for doc in retrieved_docs:
        score = float(doc.get("score", 0.0))
        bar_pct = max(0, min(100, int(round(score * 100))))
        rank = int(doc.get("rank", 0))
        title_raw = str(doc.get("title", "Unknown"))
        title = html.escape(title_raw)
        year = html.escape(str(doc.get("release_year", "")))
        director = html.escape(str(doc.get("director", "Not specified")))
        genre = html.escape(str(doc.get("genre", "Not specified")))
        fields = _parse_document_fields(str(doc.get("text", "")))
        plot_summary = html.escape(fields.get("Plot Summary", "No plot summary available."))

        card_html = "".join(
            [
                '<div class="retrieved-card">',
                '<div class="retrieved-header">',
                '<div class="retrieved-title-group">',
                f'<span class="rank-badge">TOP {rank:02d}</span>',
                f'<span class="movie-heading">{title}</span>',
                f'<span class="movie-year">{year}</span>',
                "</div>",
                f'<span class="score-badge">Similarity {score:.3f}</span>',
                "</div>",
                '<div class="score-bar-track">',
                f'<div class="score-bar-fill" style="width: {bar_pct}%;"></div>',
                "</div>",
                '<div class="retrieved-meta">',
                f'<span class="meta-chip"><strong>Director:</strong> {director}</span>',
                f'<span class="meta-chip"><strong>Genre:</strong> {genre}</span>',
                "</div>",
                '<div class="retrieved-plot">',
                '<div class="retrieved-plot-label">Plot Summary</div>',
                f"{plot_summary}",
                "</div>",
                "</div>",
            ]
        )
        st.markdown(card_html, unsafe_allow_html=True)

        with st.expander(f"📄 Full Retrieved Details — TOP {rank:02d}: {title_raw}", expanded=False):
            detail_keys = ("Cast", "Runtime", "Language", "Country", "Rating", "Awards")
            for key in detail_keys:
                val = fields.get(key)
                if val:
                    st.markdown(f"**{key}:** {val}")
            st.caption("Raw indexed document:")
            st.text(str(doc.get("text", "")))


def main() -> None:
    load_dotenv()
    st.set_page_config(
        page_title="Movie Knowledge RAG Chatbot",
        page_icon="🎬",
        layout="wide",
    )

    inject_theatre_styles()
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
        '<div class="quick-prompts-label">Featured Box-Office Prompts</div>',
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
            "Take your seat — choose a featured prompt above or ask any question below "
            "about the movies in our archive."
            "</div>",
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                retrieved = msg.get("retrieved_docs") or []
                render_ai_answer_card(msg["content"], retrieved)
                render_retrieved_cards(retrieved)
            else:
                st.markdown(msg["content"])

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

                render_ai_answer_card(answer_text, retrieved_docs)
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
