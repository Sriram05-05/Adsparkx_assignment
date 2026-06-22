# Persona-Adaptive Customer Support Agent

Quickstart

1. Create a Python 3.11+ venv and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.

3. Create the persistent chroma DB (optional) by running the ingestion flow in `src/rag_pipeline.py`.

4. Run the Streamlit UI:

```bash
streamlit run app.py
```

Project layout

- `data/`: knowledge base documents.
- `src/`: core components: classifier, rag pipeline, generator, escalator.
- `app.py`: minimal Streamlit UI.

Notes
- This is a starter implementation. Replace the placeholder documents in `data/` with the real help docs (including at least one PDF) before indexing for production.
