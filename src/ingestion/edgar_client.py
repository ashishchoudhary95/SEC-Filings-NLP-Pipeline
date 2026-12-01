# src/ingestion/edgar_client.py
"""
Downloads SEC filings from EDGAR using sec-edgar-downloader.
Handles rate limiting, retries, and metadata extraction.
"""

import time
import json
import requests
from pathlib import Path
from loguru import logger
from sec_edgar_downloader import Downloader

from src.config import (
    SEC_USER_AGENT, SEC_BASE_URL, SEC_RATE_LIMIT,
    RAW_DATA_DIR, SP500_SAMPLE, FORM_TYPES, MAX_FILINGS_PER_TICKER
)


class EdgarClient:
    """Client for downloading and parsing SEC EDGAR filings."""

    def __init__(self):
        self.headers = {"User-Agent": SEC_USER_AGENT}
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.downloader = Downloader(
            company_name=SEC_USER_AGENT.split()[0],
            email_address=SEC_USER_AGENT.split()[-1],
            save_path=str(RAW_DATA_DIR),
        )
        logger.info(f"EdgarClient initialized — saving to {RAW_DATA_DIR}")

    def download_filings(
        self,
        tickers: list[str] = None,
        form_types: list[str] = None,
        limit: int = None,
    ) -> None:
        """
        Download filings for a list of tickers.

        Args:
            tickers:    list of stock tickers, defaults to SP500_SAMPLE
            form_types: list of form types, defaults to FORM_TYPES
            limit:      max filings per ticker per form type
        """
        tickers    = tickers    or SP500_SAMPLE
        form_types = form_types or FORM_TYPES
        limit      = limit      or MAX_FILINGS_PER_TICKER

        total = len(tickers) * len(form_types)
        logger.info(f"Starting download: {len(tickers)} tickers × {len(form_types)} forms = {total} jobs")

        for ticker in tickers:
            for form_type in form_types:
                try:
                    logger.info(f"Downloading {form_type} for {ticker}...")
                    self.downloader.get(form_type, ticker, limit=limit)
                    time.sleep(SEC_RATE_LIMIT)
                except Exception as e:
                    logger.warning(f"Failed {form_type}/{ticker}: {e}")
                    continue

        logger.success(f"Download complete — files in {RAW_DATA_DIR}")

    def get_company_metadata(self, ticker: str) -> dict | None:
        """
        Fetch company CIK and metadata from EDGAR company search API.

        Returns dict with cik, company_name, sic, etc. or None on failure.
        """
        url = f"{SEC_BASE_URL}/submissions/search.json?q={ticker}&dateRange=custom"
        # Use the company facts endpoint instead — more reliable
        search_url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt=2020-01-01&forms=10-K"

        try:
            resp = self.session.get(
                f"{SEC_BASE_URL}/submissions/search.json",
                params={"q": ticker},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            hits = data.get("hits", {}).get("hits", [])
            if hits:
                src = hits[0].get("_source", {})
                return {
                    "cik":          src.get("entity_id", "").replace("CIK", "").zfill(10),
                    "company_name": src.get("display_names", [ticker])[0],
                    "ticker":       ticker,
                }
        except Exception as e:
            logger.warning(f"Metadata fetch failed for {ticker}: {e}")
        return None

    def list_downloaded_files(self) -> list[Path]:
        """Return all downloaded .txt filing files."""
        return sorted(RAW_DATA_DIR.rglob("*.txt"))

    def get_filing_stats(self) -> dict:
        """Quick summary of what has been downloaded."""
        files = self.list_downloaded_files()
        stats = {
            "total_files": len(files),
            "total_size_mb": sum(f.stat().st_size for f in files) / 1e6,
        }
        logger.info(f"Download stats: {stats}")
        return stats
