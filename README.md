# RAG Document Assistant

RAG Document Assistant is a Retrieval-Augmented Generation (RAG) Document Q&A service that lets you upload PDFs, build a FAISS index, and ask questions with grounded answers and cited sources through a clean FastAPI interface.

A production-ready starter template for a Retrieval-Augmented Generation (RAG) Document Q&A system built with:

- FastAPI
- LangChain
- FAISS
- PyPDF
- Python 3.11+

## Demo

![Demo](src/Demo.png)

## Project Structure

```text
.
|-- app/
|   |-- api/
|   |   `-- routes/
|   |       |-- documents.py
|   |       |-- health.py
|   |       `-- qa.py
|   |-- core/
|   |   `-- config.py
|   |-- models/
|   |   `-- schemas.py
|   |-- services/
|   |   |-- ingestion.py
|   |   |-- qa_service.py
|   |   `-- vector_store.py
|   |-- utils/
|   |   `-- files.py
|   `-- main.py
|-- data/
|   |-- documents/
|   `-- vectorstore/
|-- scripts/
|   `-- ingest.py
|-- tests/
|   `-- test_health.py
|-- .env.example
|-- .gitignore
|-- pyproject.toml
|-- README.md
`-- requirements.txt
```

## Quick Start

1. Create and activate a Python 3.11+ virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy environment file and configure your key:

   ```bash
   cp .env.example .env
   ```

4. Add PDF files to `data/documents` or upload through the API.
5. Start the API server:

   ```bash
   uvicorn app.main:app --reload
   ```

## API Endpoints

- `GET /health` - Health check
- `POST /documents/upload` - Upload one or more PDF files
- `POST /qa/ingest` - Create/update FAISS index from PDFs
- `POST /qa/ask` - Ask a question over indexed content

### Ask Request Example

```json
{
  "question": "What are the key objectives described in the documents?"
}
```

### Ask Response Example

```json
{
  "answer": "...",
  "sources": [
    {
      "document_name": "my_doc.pdf",
      "page": 2,
      "chunk_id": 7,
      "quote": "Exact supporting excerpt..."
    }
  ]
}
```

## Ingestion Script

You can ingest documents from the command line:

```bash
python scripts/ingest.py
```

## Notes

- Ensure Ollama is installed and running locally (`ollama serve`).
- Pull the models configured in `.env` before ingestion and Q&A.
- FAISS index files are stored under `data/vectorstore`.
- Uploaded PDFs are stored under `data/documents`.
