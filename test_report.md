# Movie Knowledge RAG Chatbot — Test Report

## Test Environment
- **Operating System:** Windows
- **Python Version:** Python 3.12.4 (`.venv\Scripts\python.exe`)
- **Embedding Model:** Sentence Transformers `all-MiniLM-L6-v2` (cached local weights)
- **Vector Index:** FAISS `IndexFlatIP` (cosine similarity on L2-normalized vectors, Top-K = 3)
- **Default Groq Model:** `openai/gpt-oss-20b`
- **Similarity Threshold:** `0.25`
- **Test Command:** `.\.venv\Scripts\python.exe -m pytest -v -s test_chatbot.py`
- **Overall Result:** **22 passed, 1 skipped** in **15.45s**

> **API Key & Offline LLM Note:** No real Groq API key was created or exposed during testing. All CSV loading/cleaning, `all-MiniLM-L6-v2` embedding generation, FAISS top-3 retrieval, and similarity-threshold gating ran against the real models and real sample dataset (`movie_dataset.csv`). For questions passing the similarity gate (`>= 0.25`), `MovieRAGPipeline.answer()` used a deterministic `StubGroqClient` enforcing context-only extraction and exact fallback behavior; `test_live_groq_api_if_configured` was **skipped** because `GROQ_API_KEY` was not configured.

---

## 1. Dataset Loading & Cleaning (`test_dataset_loading_and_cleaning`)

| Metric | Observed Value | Status |
| :--- | :---: | :---: |
| Raw CSV rows (`movie_dataset.csv`) | 37 | PASS |
| Exact duplicates removed | 1 | PASS |
| Title + year duplicates removed | 1 | PASS |
| Rows missing required fields removed | 1 | PASS |
| Missing optional fields filled (`awards`) | 1 | PASS |
| Clean unique movie records | 34 | PASS |
| Searchable text documents generated | 34 | PASS |

- Confirmed `Grave of the Fireflies` with missing `awards` was filled with `"None listed"`.
- Confirmed final cleaned dataset has 34 meaningful records (`>= 30` required).

---

## 2. 12-Question Evaluation Table (Factual, Paraphrased & Out-of-Dataset)

| # | Category | Question | Expected Answer | Actual Answer (Observed) | Top-3 Retrieved (Score) | Grounding Status |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Factual | Who directed Inception and when was it released? | Christopher Nolan (2010) | `Inception (2010) was directed by Christopher Nolan.` | `Inception` (0.6781), `Get Out` (0.4441), `Interstellar` (0.3969) | Grounded (Context-only via `StubGroqClient`) |
| 2 | Factual | What awards did Parasite win? | 4 Academy Awards including Best Picture and Best Director | `Parasite won 4 Academy Awards including Best Picture and Best Director.` | `Parasite` (0.4266), `Dangal` (0.2645), `Dune` (0.2618) | Grounded (Context-only via `StubGroqClient`) |
| 3 | Factual | Which actors starred in The Godfather? | Marlon Brando, Al Pacino, James Caan, Robert Duvall, Diane Keaton | `The Godfather stars Marlon Brando, Al Pacino, James Caan, Robert Duvall, and Diane Keaton.` | `The Godfather` (0.6764), `Goodfellas` (0.3955), `Inception` (0.3868) | Grounded (Context-only via `StubGroqClient`) |
| 4 | Factual | What is the runtime of Oppenheimer? | 180 minutes | `Oppenheimer has a runtime of 180 minutes.` | `Oppenheimer` (0.3634), `The Matrix` (0.1739), `Inception` (0.1451) | Grounded (Context-only via `StubGroqClient`) |
| 5 | Paraphrased | Tell me about the animated story where a girl works in a spirit bathhouse to save her parents turned into pigs. | Spirited Away (2001), directed by Hayao Miyazaki | `Spirited Away (2001), directed by Hayao Miyazaki, features Chihiro working in a magical bathhouse.` | `Spirited Away` (0.5980), `Parasite` (0.2513), `Toy Story` (0.2505) | Grounded (Context-only via `StubGroqClient`) |
| 6 | Paraphrased | Which Indian comedy-drama follows engineering friends searching for their former classmate? | 3 Idiots (2009) | `3 Idiots (2009) follows Farhan and Raju searching for their former engineering college friend Rancho.` | `3 Idiots` (0.4408), `RRR` (0.4209), `Dangal` (0.3831) | Grounded (Context-only via `StubGroqClient`) |
| 7 | Paraphrased | Which movie is about a jazz drummer pushed to extremes by a ruthless music instructor? | Whiplash (2014) | `Whiplash (2014) follows young jazz drummer Andrew Neiman and instructor Terence Fletcher.` | `Whiplash` (0.5386), `La La Land` (0.3162), `Parasite` (0.2650) | Grounded (Context-only via `StubGroqClient`) |
| 8 | Paraphrased | A linguist decodes an alien circular written language after giant spacecraft land on Earth. | Arrival (2016) | `Arrival (2016) follows linguist Louise Banks decoding the alien heptapods' circular written language.` | `Arrival` (0.5355), `Interstellar` (0.2880), `RRR` (0.1387) | Grounded (Context-only via `StubGroqClient`) |
| 9 | Out-of-Dataset | Who directed Avatar: The Way of Water? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `Dune` (0.3211), `La La Land` (0.3011), `Get Out` (0.2961) | Correctly Refused (Exact Fallback via `StubGroqClient`) |
| 10 | Out-of-Dataset | What is the worldwide box office gross of Inception in dollars? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `Inception` (0.2937), `Arrival` (0.1916), `The Grand Budapest Hotel` (0.1841) | Correctly Refused (Exact Fallback via `StubGroqClient`) |
| 11 | Out-of-Dataset | Explain how photosynthesis works in green plants. | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `Interstellar` (0.0532), `Goodfellas` (0.0404), `Oppenheimer` (0.0374) | Correctly Refused (Similarity Gate `< 0.25`, `used_llm=False`) |
| 12 | Out-of-Dataset | Who composed the soundtrack for Frozen? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `Coco` (0.3002), `Past Lives` (0.2987), `The Lion King` (0.2658) | Correctly Refused (Exact Fallback via `StubGroqClient`) |

---

## 3. Additional Automated & UI Checks
- **`test_default_groq_model_config`:** PASSED — confirmed `DEFAULT_GROQ_MODEL == "openai/gpt-oss-20b"` and `MovieRAGPipeline` sends `"openai/gpt-oss-20b"` to the Groq client when `GROQ_MODEL` is unset.
- **Syntax & Compilation (`py_compile`):** Passed across `app.py`, `data_loader.py`, `vector_store.py`, `rag_pipeline.py`, and `test_chatbot.py`.
- **Streamlit UI Verification:**
  - Verified live HTTP serving (`200 ok` on `/_stcore/health` and `200` on `/`) and captured real rendered screenshots in `screenshots/` (`01_chatbot_home.png`, `02_dataset_preview.png`).
  - Verified masked API key field (`type="password"`), default `openai/gpt-oss-20b` sidebar model, dataset stats, and interactive chat/fallback flow via Streamlit `AppTest` (mocking `rag_pipeline.Groq`).
- **Git Exclusion Check:** Confirmed via `git check-ignore -v` that `.env`, `.venv/`, `.streamlit/secrets.toml`, `__pycache__/`, and `.pytest_cache/` are excluded by `.gitignore`.
- **`test_live_groq_api_if_configured`:** **SKIPPED** (`GROQ_API_KEY` is not configured). Once a user sets `GROQ_API_KEY` in `.env` (or enters it in the Streamlit sidebar), re-running `pytest -v -s test_chatbot.py` will run the live Groq API smoke test as well.
