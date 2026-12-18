# RAGLens

RAGLens is a Retrieval-Augmented Generation (RAG) chatbot built over 25 synthetic corporate policy documents. It includes an independent evaluation harness with 53 benchmark questions to measure retrieval hit-rate and answer faithfulness.

Developed for the RAG Answer Quality Lab assignment.

## Features

- Conversational chatbot with follow-up questions and chat history.
- Local document embeddings and FAISS retrieval.
- Context-based answer generation with source citations.
- Independent evaluation script and results dashboard.
- Caching, batched evaluation and API-call budget management.

## Tech Stack

Python 3.12, FastAPI, LangChain, FAISS, Sentence Transformers, Groq, Streamlit, Pandas and Pytest.

## Installation

```powershell
git clone https://github.com/deekesh1008/RAGLens.git
cd RAGLens
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Groq API key to the `.env` file.

```env
GROQ_API_KEY=your_api_key (enter your key  whoever running the project ) 
GROQ_MODEL=qwen/qwen3.8-27b
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=100
TOP_K=5
```

## Run the Project

### 1. Start the backend

```powershell
python -m uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000/docs and execute `POST /documents/ingest` to build the document index.

### 2. Start the chatbot

Open a second terminal and run:

```powershell
.\venv\Scripts\Activate.ps1
$env:RAGLENS_API_URL="http://127.0.0.1:8000"
python -m streamlit run frontend/app.py
```

Open http://localhost:8501.

## Evaluation

Run the complete evaluation independently:

```powershell
python evaluation/run_eval.py --dataset all
```

Run a smaller diagnostic:

```powershell
python evaluation/run_eval.py --dataset development --limit 3 --no-resume
```

The evaluation uses caching, checkpoint support and a maximum budget of 75 API calls.

### Evaluation Metrics

- **Retrieval Hit-Rate:** Percentage of answerable questions for which at least one expected source document is retrieved.
- **Answer Faithfulness:** Proportion of factual claims supported by the retrieved context.

### Latest Evaluation Results

| Metric | Result |
|---|---:|
| Source documents | 25 |
| Evaluation questions | 53 |
| Retrieval hit-rate | 100% |
| Answer faithfulness | 88.2% |
| Failed evaluations | 7 |
| Tests passed | 19 |

The seven incomplete evaluations resulted from Groq HTTP 429 rate-limit errors and were excluded from aggregate faithfulness calculations.

### Results Files

- `evaluation/results.csv`
- `evaluation/results.json`
- `evaluation/results.md`

## Failure Analysis

The main observed evaluation failure was Groq API rate limiting. Citation validation reduces invalid references but does not guarantee factual correctness.

Detailed findings are available in [reports/failure_analysis.md](reports/failure_analysis.md).

## Testing

```powershell
python -m pytest -q
```

## Limitations

- Answer quality depends on retrieved context and LLM performance.
- API quota limits may interrupt evaluation.
- All policy documents are synthetic and intended for demonstration.

## Author

Deekesh Meena 
