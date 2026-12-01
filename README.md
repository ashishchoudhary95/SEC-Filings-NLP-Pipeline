# SEC Filings NLP Pipeline

End-to-end NLP pipeline for analyzing SEC EDGAR financial filings at scale.
Processes 500K+ documents, runs FinBERT sentiment analysis, and provides a RAG-powered chatbot for natural language queries over annual reports.

**Built as a portfolio project to demonstrate: large-scale data processing, financial NLP, RAG/LLM integration, and production deployment.**

---

## What it does

- **Ingests** 10-K and 10-Q filings from SEC EDGAR for 30+ S&P 500 companies (5 years each)
- **Stores** structured data in PostgreSQL and processes analytics via DuckDB (100K–1M+ rows)
- **Runs PySpark ETL** to clean, deduplicate, and export to Parquet
- **Extracts** key sections (Risk Factors, MD&A, Business) using regex parsing
- **Analyzes sentiment** with FinBERT (financial domain BERT) — positive / negative / neutral per filing
- **Indexes** document chunks in ChromaDB for semantic search
- **RAG chatbot**: ask natural language questions → retrieves relevant chunks → LLM generates answer
- **Streamlit dashboard**: sentiment trends, sector comparisons, filing volume, interactive Q&A

---

## Architecture

```
SEC EDGAR API
     │
     ▼
sec-edgar-downloader → data/raw/
     │
     ▼
PostgreSQL (operational store)
  ├── companies
  ├── filings
  ├── filing_sections      ← extracted text
  └── filing_sentiment     ← FinBERT results
     │
     ├──► PySpark ETL → Parquet → DuckDB (analytics layer)
     │
     └──► ChromaDB (vector store for RAG)
               │
               ▼
         Streamlit Dashboard + RAG Chatbot
```

---

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Data storage | PostgreSQL 15, DuckDB |
| Big data ETL | PySpark 3.5 |
| NLP / ML | FinBERT (HuggingFace Transformers), scikit-learn |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store | ChromaDB |
| LLM | OpenAI gpt-4o-mini (or local Ollama/Mistral) |
| Dashboard | Streamlit, Plotly |
| Containerization | Docker, docker-compose |

---

## Quick start

### Option A — Docker (recommended)

```bash
git clone https://github.com/zuzannabak/sec-filings-nlp
cd sec-filings-nlp

# configure environment
cp .env.example .env
# edit .env: add your OPENAI_API_KEY and SEC_USER_AGENT

# start PostgreSQL + dashboard
docker-compose -f docker/docker-compose.yml up --build
```

Dashboard: http://localhost:8501

### Option B — Local setup

```bash
git clone https://github.com/zuzannabak/sec-filings-nlp
cd sec-filings-nlp

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env with your credentials

# set up PostgreSQL schema
psql -U postgres -d sec_filings -f sql/schema.sql

# run full pipeline
python main.py --step all

# or step by step:
python main.py --step download   # download filings from SEC EDGAR
python main.py --step load       # load into PostgreSQL
python main.py --step spark      # PySpark ETL → Parquet
python main.py --step nlp        # FinBERT sentiment analysis
python main.py --step index      # build ChromaDB vector index
python main.py --step dashboard  # launch Streamlit
```

---

## Environment variables

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key (get at platform.openai.com) |
| `USE_LOCAL_LLM` | Set `true` to use Ollama/Mistral locally (free) |
| `SEC_USER_AGENT` | Required by SEC: `"Your Name your@email.com"` |
| `DATABASE_URL` | PostgreSQL connection string |

---

## Free LLM alternative (no API key needed)

```bash
# install Ollama
curl https://ollama.ai/install.sh | sh
ollama pull mistral

# set in .env
USE_LOCAL_LLM=true
```

---

## Example RAG queries

```
"What are Apple's main risk factors in 2024?"
"How did Microsoft describe its AI strategy in recent filings?"
"Which companies mention supply chain disruptions as a risk?"
"Compare sentiment between AAPL and MSFT risk factors in 2023"
```

---

## Running tests

```bash
pytest tests/ -v
```

---

## Key technical decisions

**DuckDB alongside PostgreSQL** — PostgreSQL handles transactional writes; DuckDB handles analytical queries (aggregations over millions of rows). DuckDB runs 10–100x faster than Postgres for OLAP workloads without a separate cluster.

**FinBERT over general BERT** — Financial text has domain-specific language ("headwinds", "impairment charges"). FinBERT, pre-trained on financial corpora, achieves significantly higher sentiment accuracy on SEC filings than general-purpose models.

**Chunking strategy** — Sections are chunked at sentence boundaries with 100-char overlap. Smaller chunks improve retrieval precision; overlap preserves context at boundaries.

**Local embeddings** — `all-MiniLM-L6-v2` runs locally (no API cost) and performs well on English business text. Inference is fast enough for batch indexing on CPU.

---

## Project structure

```
sec-filings-nlp/
├── src/
│   ├── config.py              # central config (env vars, paths)
│   ├── ingestion/
│   │   ├── edgar_client.py    # SEC EDGAR download
│   │   └── db_loader.py       # PostgreSQL ingestion
│   ├── processing/
│   │   ├── section_extractor.py  # 10-K section parsing
│   │   ├── nlp_pipeline.py       # FinBERT sentiment
│   │   ├── spark_etl.py          # PySpark ETL
│   │   └── duckdb_analytics.py   # DuckDB query layer
│   ├── rag/
│   │   ├── vector_store.py    # ChromaDB indexing + retrieval
│   │   └── pipeline.py        # RAG query pipeline
│   └── dashboard/
│       └── app.py             # Streamlit dashboard
├── sql/
│   ├── schema.sql             # PostgreSQL schema
│   └── analytics_queries.sql  # sample DuckDB queries
├── docker/
│   └── Dockerfile
├── docker-compose.yml
├── notebooks/
│   └── exploration.ipynb
├── tests/
│   └── test_section_extractor.py
├── main.py                    # pipeline runner
├── requirements.txt
└── .env.example
```
