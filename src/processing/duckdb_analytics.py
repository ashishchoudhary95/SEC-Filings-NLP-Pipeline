# src/processing/duckdb_analytics.py
"""
DuckDB analytics layer.
Reads from Parquet (Spark output) and PostgreSQL exports.
DuckDB is fast for OLAP queries on 100K–10M rows — much faster than Postgres for aggregations.
"""

import duckdb
import pandas as pd
from loguru import logger
from pathlib import Path

from src.config import DUCKDB_PATH, PROCESSED_DIR, DATABASE_URL


def get_connection() -> duckdb.DuckDBPyConnection:
    """Return a persistent DuckDB connection."""
    return duckdb.connect(DUCKDB_PATH)


def setup_duckdb(conn: duckdb.DuckDBPyConnection = None) -> duckdb.DuckDBPyConnection:
    """
    Load data into DuckDB from Parquet files.
    Creates tables: filings, filing_sentiment, companies.
    """
    conn = conn or get_connection()

    parquet_path = str(PROCESSED_DIR / "filings.parquet")

    if not Path(parquet_path).exists():
        logger.warning(
            f"Parquet not found at {parquet_path}. "
            "Run spark_etl.py first, or export from PostgreSQL."
        )
        return conn

    conn.execute(f"""
        CREATE OR REPLACE TABLE filings AS
        SELECT * FROM read_parquet('{parquet_path}')
    """)

    count = conn.execute("SELECT COUNT(*) FROM filings").fetchone()[0]
    logger.success(f"DuckDB loaded {count:,} filings from Parquet")
    return conn


def load_from_postgres_export(csv_path: str, conn: duckdb.DuckDBPyConnection = None):
    """
    Alternative: load directly from a CSV exported from Postgres.
    Usage: COPY (SELECT * FROM v_filings_enriched) TO 'export.csv' WITH CSV HEADER;
    """
    conn = conn or get_connection()
    conn.execute(f"""
        CREATE OR REPLACE TABLE filings_enriched AS
        SELECT * FROM read_csv_auto('{csv_path}')
    """)
    count = conn.execute("SELECT COUNT(*) FROM filings_enriched").fetchone()[0]
    logger.success(f"DuckDB loaded {count:,} rows from CSV export")
    return conn


# ─────────────────────────────────────────
# Query helpers (used by Streamlit dashboard)
# ─────────────────────────────────────────

def get_sentiment_trend(ticker: str, section: str = "risk_factors") -> pd.DataFrame:
    conn = get_connection()
    return conn.execute("""
        SELECT
            fiscal_year,
            AVG(sentiment_score) AS avg_sentiment,
            COUNT(*)             AS filing_count
        FROM filings_enriched
        WHERE ticker       = ?
          AND section_name = ?
        GROUP BY fiscal_year
        ORDER BY fiscal_year
    """, [ticker, section]).df()


def get_sector_comparison(year: int) -> pd.DataFrame:
    conn = get_connection()
    return conn.execute("""
        SELECT
            sector,
            AVG(sentiment_score)  AS avg_sentiment,
            COUNT(DISTINCT ticker) AS company_count
        FROM filings_enriched
        WHERE fiscal_year  = ?
          AND section_name = 'risk_factors'
          AND sector IS NOT NULL
        GROUP BY sector
        ORDER BY avg_sentiment
    """, [year]).df()


def get_top_negative_companies(year: int, limit: int = 15) -> pd.DataFrame:
    conn = get_connection()
    return conn.execute("""
        SELECT
            ticker,
            company_name,
            sector,
            AVG(sentiment_score) AS avg_sentiment,
            COUNT(*)             AS filing_count
        FROM filings_enriched
        WHERE fiscal_year  = ?
          AND section_name = 'risk_factors'
          AND sentiment    = 'negative'
        GROUP BY ticker, company_name, sector
        ORDER BY avg_sentiment ASC
        LIMIT ?
    """, [year, limit]).df()


def get_filing_volume_over_time() -> pd.DataFrame:
    conn = get_connection()
    return conn.execute("""
        SELECT
            DATE_TRUNC('month', filing_date) AS month,
            form_type,
            COUNT(*)                          AS filing_count,
            SUM(word_count)                   AS total_words
        FROM filings
        GROUP BY month, form_type
        ORDER BY month DESC
    """).df()


def get_available_tickers() -> list[str]:
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT DISTINCT ticker FROM filings_enriched
            WHERE ticker IS NOT NULL
            ORDER BY ticker
        """).fetchall()
        return [r[0] for r in rows]
    except Exception:
        return []


def get_available_years() -> list[int]:
    conn = get_connection()
    try:
        rows = conn.execute("""
            SELECT DISTINCT fiscal_year FROM filings_enriched
            WHERE fiscal_year IS NOT NULL
            ORDER BY fiscal_year DESC
        """).fetchall()
        return [r[0] for r in rows]
    except Exception:
        return list(range(2018, 2025))
