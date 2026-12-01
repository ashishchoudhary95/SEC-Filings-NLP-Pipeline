#!/usr/bin/env python3
# main.py
"""
Main pipeline runner — runs the full pipeline end-to-end.

Usage:
    python main.py --step all          # run everything
    python main.py --step download     # download filings only
    python main.py --step load         # load into PostgreSQL
    python main.py --step spark        # run Spark ETL
    python main.py --step nlp          # run NLP / sentiment
    python main.py --step index        # build RAG vector index
    python main.py --step dashboard    # launch Streamlit
"""

import argparse
import subprocess
from loguru import logger


def run_download(tickers=None, limit=5):
    from src.ingestion.edgar_client import EdgarClient
    client = EdgarClient()
    client.download_filings(tickers=tickers, limit=limit)
    stats = client.get_filing_stats()
    logger.info(f"Download stats: {stats}")


def run_load():
    from src.ingestion.edgar_client import EdgarClient
    from src.ingestion.db_loader import load_companies, load_all_filings
    from src.config import SP500_SAMPLE

    client = EdgarClient()

    # build CIK map (fetch metadata for each ticker)
    logger.info("Fetching company metadata...")
    companies = []
    cik_map   = {}
    for ticker in SP500_SAMPLE:
        meta = client.get_company_metadata(ticker)
        if meta:
            meta.setdefault("sector",   None)
            meta.setdefault("industry", None)
            companies.append(meta)
            cik_map[ticker] = meta["cik"]

    load_companies(companies)
    load_all_filings(cik_map)


def run_spark():
    from src.processing.spark_etl import run_spark_etl
    import subprocess
    from pathlib import Path
    from src.config import DATABASE_URL, PROCESSED_DIR

    # first export from postgres to CSV
    export_path = str(PROCESSED_DIR / "filings_export.csv")
    logger.info(f"Exporting from PostgreSQL to {export_path}...")

    subprocess.run(
        [
            "psql", DATABASE_URL, "-c",
            f"\\COPY (SELECT f.id, f.accession_number, f.form_type, f.filing_date, "
            f"f.fiscal_year, f.word_count, c.ticker, c.company_name, c.sector, c.industry "
            f"FROM filings f JOIN companies c ON c.cik = f.cik) TO '{export_path}' WITH CSV HEADER"
        ],
        check=False,
    )

    run_spark_etl(input_path=export_path)


def run_nlp():
    from src.processing.duckdb_analytics import setup_duckdb
    from src.processing.nlp_pipeline import run_sentiment_for_all_filings

    setup_duckdb()
    for section in ["risk_factors", "mda"]:
        run_sentiment_for_all_filings(section_name=section)


def run_index():
    from src.rag.vector_store import index_sections_from_db
    total = index_sections_from_db()
    logger.success(f"Indexed {total:,} chunks into ChromaDB")


def run_dashboard():
    import os
    os.execlp("streamlit", "streamlit", "run", "src/dashboard/app.py")


def main():
    parser = argparse.ArgumentParser(description="SEC Filings NLP Pipeline")
    parser.add_argument(
        "--step",
        choices=["all", "download", "load", "spark", "nlp", "index", "dashboard"],
        default="all",
        help="Which step to run",
    )
    parser.add_argument("--tickers", nargs="+", help="Tickers to download (default: SP500_SAMPLE)")
    parser.add_argument("--limit",   type=int, default=5, help="Filings per ticker")
    args = parser.parse_args()

    steps = (
        ["download", "load", "spark", "nlp", "index"]
        if args.step == "all"
        else [args.step]
    )

    logger.info(f"Running steps: {steps}")

    for step in steps:
        logger.info(f"\n{'='*50}\nSTEP: {step.upper()}\n{'='*50}")
        if step == "download":
            run_download(tickers=args.tickers, limit=args.limit)
        elif step == "load":
            run_load()
        elif step == "spark":
            run_spark()
        elif step == "nlp":
            run_nlp()
        elif step == "index":
            run_index()
        elif step == "dashboard":
            run_dashboard()

    logger.success("Pipeline complete!")
    if "index" in steps:
        logger.info("Launch dashboard: python main.py --step dashboard")


if __name__ == "__main__":
    main()
