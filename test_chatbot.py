"""Automated test suite for the Movie Knowledge RAG Chatbot.

Covers:
1. CSV loading and cleaning (missing fields & duplicate records).
2. Document formatting and FAISS + all-MiniLM-L6-v2 top-3 retrieval.
3. Factual, paraphrased, and out-of-dataset queries.
4. Strict RAG grounding and exact fallback message behavior.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from data_loader import load_and_prepare_documents
from rag_pipeline import DEFAULT_GROQ_MODEL, NOT_FOUND_MESSAGE, MovieRAGPipeline
from vector_store import EMBEDDING_MODEL_NAME, MovieVectorStore

DATASET_PATH = Path(__file__).parent / "movie_dataset.csv"


class StubGroqClient:
    """Deterministic stub simulating a strictly grounded Groq LLM for offline tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create_completion)
        )

    def _create_completion(self, model: str, messages: list[dict], **kwargs):
        self.calls.append({"model": model, "messages": messages, **kwargs})
        user_msg = messages[-1]["content"]
        context_part, _, question_part = user_msg.partition("Question:")
        q_lower = question_part.lower()

        # Simulate grounded extraction from retrieved context only.
        if "box office" in q_lower or "avatar" in q_lower or "frozen" in q_lower:
            content = NOT_FOUND_MESSAGE
        elif "who directed inception" in q_lower and "Christopher Nolan" in context_part:
            content = "Inception (2010) was directed by Christopher Nolan."
        elif "awards did parasite win" in q_lower and "4 Academy Awards" in context_part:
            content = "Parasite won 4 Academy Awards including Best Picture and Best Director."
        elif "starred in the godfather" in q_lower and "Marlon Brando" in context_part:
            content = "The Godfather stars Marlon Brando, Al Pacino, James Caan, Robert Duvall, and Diane Keaton."
        elif "runtime of oppenheimer" in q_lower and "180 minutes" in context_part:
            content = "Oppenheimer has a runtime of 180 minutes."
        elif "spirit bathhouse" in q_lower and "Spirited Away" in context_part:
            content = "Spirited Away (2001), directed by Hayao Miyazaki, features Chihiro working in a magical bathhouse."
        elif "engineering friends" in q_lower and "3 Idiots" in context_part:
            content = "3 Idiots (2009) follows Farhan and Raju searching for their former engineering college friend Rancho."
        elif "jazz drummer" in q_lower and "Whiplash" in context_part:
            content = "Whiplash (2014) follows young jazz drummer Andrew Neiman and instructor Terence Fletcher."
        elif "circular written language" in q_lower and "Arrival" in context_part:
            content = "Arrival (2016) follows linguist Louise Banks decoding the alien heptapods' circular written language."
        else:
            content = NOT_FOUND_MESSAGE

        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


@pytest.fixture(scope="module")
def rag_components():
    """Load, clean, embed, and index the sample dataset once for the test module."""
    cleaned_df, documents, stats = load_and_prepare_documents(DATASET_PATH)
    vector_store = MovieVectorStore(model_name=EMBEDDING_MODEL_NAME)
    vector_store.build_index(documents)
    return cleaned_df, documents, stats, vector_store


def test_dataset_loading_and_cleaning(rag_components):
    """Verify CSV loading, duplicate removal, missing field handling, and >=30 rows."""
    cleaned_df, documents, stats, _ = rag_components

    assert stats["raw_rows"] == 37
    assert stats["exact_duplicates_removed"] == 1
    assert stats["title_year_duplicates_removed"] == 1
    assert stats["missing_required_removed"] == 1
    assert stats["missing_optional_filled"] == 1
    assert stats["clean_rows"] == 34
    assert len(cleaned_df) >= 30
    assert len(documents) == 34

    # Confirm optional field was filled cleanly for Grave of the Fireflies.
    grave_row = cleaned_df[cleaned_df["title"] == "Grave of the Fireflies"].iloc[0]
    assert grave_row["awards"] == "None listed"


@pytest.mark.parametrize(
    ("question", "expected_title"),
    [
        ("Who directed Inception and when was it released?", "Inception"),
        ("What awards did Parasite win?", "Parasite"),
        ("Which actors starred in The Godfather?", "The Godfather"),
        ("What is the runtime of Oppenheimer?", "Oppenheimer"),
    ],
)
def test_factual_top3_retrieval(rag_components, question: str, expected_title: str):
    """Factual questions should retrieve top-3 records with the target movie at rank 1."""
    _, _, _, vector_store = rag_components
    results = vector_store.search(question, top_k=3)

    assert len(results) == 3
    retrieved_titles = [doc["title"] for doc in results]
    print(f"\n[FACTUAL] Q: {question}\n  Top-3: {[(d['title'], round(d['score'], 4)) for d in results]}")
    assert expected_title in retrieved_titles
    assert results[0]["title"] == expected_title


@pytest.mark.parametrize(
    ("question", "expected_title"),
    [
        (
            "Tell me about the animated story where a girl works in a spirit bathhouse to save her parents turned into pigs.",
            "Spirited Away",
        ),
        (
            "Which Indian comedy-drama follows engineering friends searching for their former classmate?",
            "3 Idiots",
        ),
        (
            "Which movie is about a jazz drummer pushed to extremes by a ruthless music instructor?",
            "Whiplash",
        ),
        (
            "A linguist decodes an alien circular written language after giant spacecraft land on Earth.",
            "Arrival",
        ),
    ],
)
def test_paraphrased_top3_retrieval(rag_components, question: str, expected_title: str):
    """Paraphrased questions without titles should still retrieve the right movie at rank 1."""
    _, _, _, vector_store = rag_components
    results = vector_store.search(question, top_k=3)

    assert len(results) == 3
    print(f"\n[PARAPHRASED] Q: {question}\n  Top-3: {[(d['title'], round(d['score'], 4)) for d in results]}")
    assert results[0]["title"] == expected_title


@pytest.mark.parametrize(
    "question",
    [
        "Who directed Avatar: The Way of Water?",
        "What is the worldwide box office gross of Inception in dollars?",
        "Explain how photosynthesis works in green plants.",
        "Who composed the soundtrack for Frozen?",
    ],
)
def test_out_of_dataset_exact_fallback(rag_components, question: str):
    """Out-of-dataset questions must return the exact fallback message."""
    _, _, _, vector_store = rag_components
    stub_client = StubGroqClient()
    pipeline = MovieRAGPipeline(vector_store=vector_store, groq_client=stub_client)

    result = pipeline.answer(question)
    top_scores = [(d["title"], round(d["score"], 4)) for d in result["retrieved_docs"]]
    print(
        f"\n[OUT-OF-DATASET] Q: {question}\n"
        f"  Top-3: {top_scores} | used_llm={result['used_llm']} | reason={result['reason']}\n"
        f"  Answer: {result['answer']}"
    )

    assert result["answer"] == NOT_FOUND_MESSAGE


@pytest.mark.parametrize(
    ("question", "expected_substring"),
    [
        ("Who directed Inception and when was it released?", "Christopher Nolan"),
        ("What awards did Parasite win?", "4 Academy Awards"),
        ("Which actors starred in The Godfather?", "Marlon Brando"),
        ("What is the runtime of Oppenheimer?", "180 minutes"),
        (
            "Tell me about the animated story where a girl works in a spirit bathhouse to save her parents turned into pigs.",
            "Spirited Away",
        ),
        (
            "Which Indian comedy-drama follows engineering friends searching for their former classmate?",
            "3 Idiots",
        ),
        (
            "Which movie is about a jazz drummer pushed to extremes by a ruthless music instructor?",
            "Whiplash",
        ),
        (
            "A linguist decodes an alien circular written language after giant spacecraft land on Earth.",
            "Arrival",
        ),
    ],
)
def test_rag_pipeline_grounded_answers(rag_components, question: str, expected_substring: str):
    """Pipeline retrieves top-3 context and produces answers grounded in retrieved records."""
    _, _, _, vector_store = rag_components
    stub_client = StubGroqClient()
    pipeline = MovieRAGPipeline(vector_store=vector_store, groq_client=stub_client)

    result = pipeline.answer(question)
    print(f"\n[GROUNDED] Q: {question}\n  Answer: {result['answer']}")
    assert result["used_llm"] is True
    assert len(result["retrieved_docs"]) == 3
    assert expected_substring in result["answer"]
    assert NOT_FOUND_MESSAGE in stub_client.calls[0]["messages"][0]["content"]


def test_default_groq_model_config(rag_components, monkeypatch):
    """Default Groq model should be openai/gpt-oss-20b when GROQ_MODEL is unset."""
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    _, _, _, vector_store = rag_components
    stub_client = StubGroqClient()
    pipeline = MovieRAGPipeline(vector_store=vector_store, groq_client=stub_client)

    assert DEFAULT_GROQ_MODEL == "openai/gpt-oss-20b"
    assert pipeline.model_name == "openai/gpt-oss-20b"

    pipeline.answer("Who directed Inception?")
    assert stub_client.calls[0]["model"] == "openai/gpt-oss-20b"


def test_live_groq_api_if_configured(rag_components):
    """Optional live Groq API smoke test; skipped when no real GROQ_API_KEY is set."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        pytest.skip("GROQ_API_KEY is not configured; live Groq API test skipped.")

    _, _, _, vector_store = rag_components
    pipeline = MovieRAGPipeline(vector_store=vector_store)

    factual = pipeline.answer("Who directed Parasite?")
    assert "Bong Joon-ho" in factual["answer"]

    out_of_scope = pipeline.answer("Who directed Avatar: The Way of Water?")
    assert out_of_scope["answer"] == NOT_FOUND_MESSAGE
