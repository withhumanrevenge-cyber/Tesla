# Tesla 10-K RAG Agent

A small RAG-based project for querying Tesla's 2022 annual report using semantic search and a Groq-powered language model.

## What this project does

- Extracts text from the Tesla 10-K PDF
- Splits the filing into searchable chunks
- Stores the chunks in a local Chroma vector database
- Uses LangChain + Groq to answer financial and business questions from the document
- Exposes a simple Streamlit interface for chat-style querying

## Project structure

- `agent.py` — LLM agent and retrieval tools
- `app.py` — Streamlit frontend
- `create_memory.py` — PDF ingestion and vector database creation
- `requirements.txt` — Python dependencies
- `data/` — place your Tesla PDF here
- `chroma_db/` — generated local vector database

## Setup

1. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Add your Groq API key in a `.env` file

```env
GROQ_API_KEY=your_key_here
```

4. Put your Tesla PDF in the `data` folder

```text
data/
  tesla_10k.pdf
```

5. Build the vector database

```bash
python create_memory.py
```

6. Run the app

```bash
streamlit run app.py
```

## Notes

- The `data` folder and `chroma_db` folder are local runtime artifacts.
- Do not commit your `.env` file or virtual environment.
- This project is designed for local experimentation and document Q&A.

## License

This project is for educational and research use.
