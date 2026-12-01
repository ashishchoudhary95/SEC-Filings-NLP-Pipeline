# src/config.py
"""Central configuration — loads from .env file."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────
# Paths
# ─────────────────────────────────────────
BASE_DIR       = Path(__file__).parent.parent
DATA_DIR       = BASE_DIR / "data"
RAW_DATA_DIR   = DATA_DIR / os.getenv("RAW_DATA_DIR", "raw")
PROCESSED_DIR  = DATA_DIR / os.getenv("PROCESSED_DATA_DIR", "processed")
CHROMA_DB_PATH = str(DATA_DIR / os.getenv("CHROMA_DB_PATH", "chroma_db"))
DUCKDB_PATH    = str(DATA_DIR / os.getenv("DUCKDB_PATH", "sec_analytics.duckdb"))

# ─────────────────────────────────────────
# Database
# ─────────────────────────────────────────
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:password@localhost:5432/sec_filings"
)

# ─────────────────────────────────────────
# SEC EDGAR
# ─────────────────────────────────────────
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "Your Name your@email.com")
SEC_BASE_URL   = "https://data.sec.gov"
SEC_RATE_LIMIT = 0.11  # seconds between requests (max 10/sec per SEC rules)

# ─────────────────────────────────────────
# LLM / OpenAI
# ─────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
USE_LOCAL_LLM  = os.getenv("USE_LOCAL_LLM", "false").lower() == "true"
LLM_MODEL      = "gpt-4o-mini"        # cheap + good
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # local, free

# ─────────────────────────────────────────
# NLP
# ─────────────────────────────────────────
SENTIMENT_MODEL   = "ProsusAI/finbert"  # financial BERT
NLP_BATCH_SIZE    = 32
MAX_SECTION_CHARS = 8000  # trim sections before embedding

# ─────────────────────────────────────────
# S&P 500 tickers to download (sample — expand as needed)
# ─────────────────────────────────────────
SP500_SAMPLE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    "NVDA", "TSLA", "JPM", "JNJ", "V",
    "PG", "UNH", "HD", "MA", "DIS",
    "BAC", "XOM", "NFLX", "ADBE", "CRM",
    "INTC", "CSCO", "PFE", "TMO", "ABBV",
    "WMT", "CVX", "KO", "PEP", "MRK",
]

FORM_TYPES = ["10-K", "10-Q"]
MAX_FILINGS_PER_TICKER = 5  # years of history per company
