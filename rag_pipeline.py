"""RAG pipeline combining FAISS top-3 retrieval with strict Groq LLM grounding."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from vector_store import MovieVectorStore

NOT_FOUND_MESSAGE = "I could not find this information in the provided dataset."
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_TOP_K = 3
DEFAULT_MIN_SIMILARITY = 0.25

STRICT_SYSTEM_PROMPT = f"""You are a helpful Movie Knowledge Assistant.
You MUST answer the user's question using ONLY the movie records provided in the Context below.

Strict rules:
1. Do NOT use any outside knowledge, memory, or assumptions beyond the Context.
2. Do NOT guess or extrapolate missing attributes (such as box office, budgets, sequels, or unmentioned actors).
3. If the Context does not contain the exact information needed to answer the question, respond with ONLY this exact sentence and nothing else:
{NOT_FOUND_MESSAGE}
4. Keep factual answers concise, accurate, and grounded in the Context."""


def create_groq_client(api_key: str | None = None) -> Groq:
    """Create a Groq client from an explicit key or environment variable."""
    load_dotenv()
    resolved_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not resolved_key or resolved_key == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and add your Groq API key."
        )
    return Groq(api_key=resolved_key)


def format_retrieved_context(retrieved_docs: list[dict[str, Any]]) -> str:
    """Format top-k retrieved movie documents into a prompt context block."""
    sections: list[str] = []
    for doc in retrieved_docs:
        sections.append(
            f"[Movie Record {doc['rank']} | Similarity: {doc['score']:.3f}]\n{doc['text']}"
        )
    return "\n\n---\n\n".join(sections)


class MovieRAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline for movie Q&A."""

    def __init__(
        self,
        vector_store: MovieVectorStore,
        groq_client: Any | None = None,
        model_name: str | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ) -> None:
        load_dotenv()
        self.vector_store = vector_store
        self.groq_client = groq_client if groq_client is not None else create_groq_client()
        self.model_name = (
            model_name or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        ).strip() or DEFAULT_GROQ_MODEL
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(self, question: str) -> list[dict[str, Any]]:
        """Retrieve the top-k relevant movie records for a question."""
        return self.vector_store.search(question, top_k=self.top_k)

    def answer(self, question: str) -> dict[str, Any]:
        """Retrieve relevant context and generate a strictly grounded answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            return {
                "answer": NOT_FOUND_MESSAGE,
                "retrieved_docs": [],
                "used_llm": False,
                "reason": "empty_question",
            }

        retrieved_docs = self.retrieve(cleaned_question)
        if not retrieved_docs or retrieved_docs[0]["score"] < self.min_similarity:
            return {
                "answer": NOT_FOUND_MESSAGE,
                "retrieved_docs": retrieved_docs,
                "used_llm": False,
                "reason": "below_similarity_threshold",
            }

        context_text = format_retrieved_context(retrieved_docs)
        user_prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question: {cleaned_question}\n\n"
            "Answer using ONLY the Context above:"
        )

        completion = self.groq_client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=300,
        )

        raw_answer = (completion.choices[0].message.content or "").strip()
        if not raw_answer or NOT_FOUND_MESSAGE.lower() in raw_answer.lower():
            final_answer = NOT_FOUND_MESSAGE
        else:
            final_answer = raw_answer

        return {
            "answer": final_answer,
            "retrieved_docs": retrieved_docs,
            "used_llm": True,
            "reason": "ok",
        }
