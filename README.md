# Movie Knowledge RAG Chatbot

A beginner-friendly, modular **Retrieval-Augmented Generation (RAG)** chatbot built with Python 3.12, Pandas, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, Groq LLM, and Streamlit.

The chatbot answers questions strictly from a curated local movie dataset and refuses to hallucinate outside information.

> **Sample Dataset Notice:** `movie_dataset.csv` is an original, curated sample dataset created specifically for this project's RAG pipeline and testing. It contains 37 raw CSV rows (including intentional duplicates and missing fields to exercise cleaning), yielding **34 clean, unique movie records** after preprocessing.

---

## Project Architecture

1. **Data Ingestion & Cleaning (`data_loader.py`)**
   - Loads `movie_dataset.csv` using `pandas.read_csv()`.
   - Trims whitespace, removes exact duplicates and duplicate `(title, release_year)` pairs, drops records missing required fields (`title`, `release_year`, `genre`, `director`, `plot_summary`), and fills missing optional fields (`awards`, `cast`, `language`, `country`).
   - Converts each cleaned record into a structured searchable text document.
2. **Embeddings & Vector Index (`vector_store.py`)**
   - Encodes every movie document using Sentence Transformers (`all-MiniLM-L6-v2`) with L2-normalized embeddings.
   - Indexes vectors in FAISS (`faiss.IndexFlatIP`) for fast cosine similarity search.
   - Retrieves the **top 3** most relevant movie records for each user question.
3. **Grounded RAG Pipeline (`rag_pipeline.py`)**
   - Applies a minimum cosine-similarity threshold (`0.25`) to reject clearly unrelated queries before calling the LLM.
   - Sends only the top 3 retrieved movie records and a strict grounding system prompt to the Groq LLM (`openai/gpt-oss-20b` by default, configurable via `.env`).
   - Returns the exact fallback string when information is unavailable in the dataset:
     `I could not find this information in the provided dataset.`
4. **Streamlit Chat Interface (`app.py`)**
   - Interactive chat UI (`st.chat_message`, `st.chat_input`) with session history, sample prompt buttons, dataset preview, cleaning statistics, and an expandable view of the top 3 retrieved movie records and similarity scores.

---

## Project Files

| File | Purpose |
| :--- | :--- |
| `app.py` | Streamlit chatbot user interface (dark cinematic theme) |
| `.streamlit/config.toml` | Streamlit dark theme palette configuration |
| `data_loader.py` | CSV loading, cleaning, and text document conversion |
| `vector_store.py` | `all-MiniLM-L6-v2` embedding generation and FAISS vector index |
| `rag_pipeline.py` | Top-3 retrieval + strict Groq LLM grounding and fallback logic |
| `movie_dataset.csv` | Original sample movie dataset (37 raw rows / 34 clean records) |
| `test_chatbot.py` | Automated pytest suite covering cleaning, retrieval, and RAG grounding |
| `test_report.md` | Documented 12-question test report from actual test runs |
| `screenshots/` | Real captured screenshots of the running Streamlit chatbot UI |
| `requirements.txt` | Python package dependencies |
| `.env.example` | Template for `GROQ_API_KEY` and `GROQ_MODEL` |
| `.gitignore` | Ignores `.env`, `.env.*`, `*.key`, `.venv/`, caches, and temporary files |

---

## Setup & Run (Windows, Python 3.12)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure your Groq API key:**
   - Copy `.env.example` to `.env`:
     ```powershell
     Copy-Item .env.example .env
     ```
   - Open `.env` and replace `your_groq_api_key_here` with your personal Groq API key. Never commit `.env` to Git.

4. **Launch the Streamlit chatbot:**
   ```powershell
   streamlit run app.py
   ```

5. **Run the automated tests:**
   ```powershell
   pytest -v -s test_chatbot.py
   ```
   *(Note: Core data cleaning, embedding/FAISS retrieval, and grounded pipeline tests run offline using a deterministic Groq stub when `GROQ_API_KEY` is not set; the optional live Groq API test runs automatically if `GROQ_API_KEY` is configured in `.env` or your environment.)*
