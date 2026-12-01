# src/ingestion/db_loader.py
"""
Loads downloaded SEC filings into PostgreSQL.
Parses raw .txt files, extracts metadata, inserts into DB.
"""

import re
from pathlib import Path
from loguru import logger
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from src.config import DATABASE_URL, RAW_DATA_DIR, SP500_SAMPLE
from src.processing.section_extractor import extract_sections


engine  = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(bind=engine)


# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────

def _parse_filing_path(path: Path) -> dict | None:
    """
    sec-edgar-downloader saves files as:
      data/raw/sec-edgar-filings/<TICKER>/<FORM_TYPE>/<ACCESSION>/filing-details.txt
    """
    parts = path.parts
    try:
        ticker    = parts[-4]
        form_type = parts[-3]
        accession = parts[-2]
        return {"ticker": ticker, "form_type": form_type, "accession": accession}
    except IndexError:
        return None


def _extract_filing_date(raw_text: str) -> str | None:
    """Pull filing date from SGML header."""
    match = re.search(r"FILED AS OF DATE:\s*(\d{8})", raw_text)
    if match:
        d = match.group(1)
        return f"{d[:4]}-{d[4:6]}-{d[6:]}"
    return None


def _word_count(text: str) -> int:
    return len(text.split())


# ─────────────────────────────────────────
# Main loader
# ─────────────────────────────────────────

def load_companies(companies: list[dict]) -> None:
    """
    Upsert company records.
    Each dict: {cik, ticker, company_name, sector, industry}
    """
    with Session() as session:
        for c in companies:
            session.execute(
                text("""
                    INSERT INTO companies (cik, ticker, company_name, sector, industry)
                    VALUES (:cik, :ticker, :company_name, :sector, :industry)
                    ON CONFLICT (cik) DO UPDATE SET
                        ticker       = EXCLUDED.ticker,
                        company_name = EXCLUDED.company_name,
                        sector       = EXCLUDED.sector,
                        industry     = EXCLUDED.industry
                """),
                c,
            )
        session.commit()
    logger.info(f"Upserted {len(companies)} companies")


def load_filing(path: Path, cik: str) -> int | None:
    """
    Parse one filing file and insert into DB.
    Returns filing_id or None if skipped.
    """
    meta = _parse_filing_path(path)
    if not meta:
        logger.warning(f"Could not parse path: {path}")
        return None

    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    if len(raw_text) < 1000:
        logger.debug(f"Skipping tiny file: {path}")
        return None

    filing_date = _extract_filing_date(raw_text) or "2000-01-01"
    fiscal_year = int(filing_date[:4]) if filing_date else None

    with Session() as session:
        # skip if already loaded
        exists = session.execute(
            text("SELECT id FROM filings WHERE accession_number = :acc"),
            {"acc": meta["accession"]},
        ).fetchone()
        if exists:
            return exists[0]

        result = session.execute(
            text("""
                INSERT INTO filings
                    (cik, accession_number, form_type, filing_date, fiscal_year, word_count)
                VALUES
                    (:cik, :acc, :form_type, :filing_date, :fiscal_year, :word_count)
                RETURNING id
            """),
            {
                "cik":         cik,
                "acc":         meta["accession"],
                "form_type":   meta["form_type"],
                "filing_date": filing_date,
                "fiscal_year": fiscal_year,
                "word_count":  _word_count(raw_text),
            },
        )
        filing_id = result.fetchone()[0]

        # extract and store sections
        sections = extract_sections(raw_text)
        for section_name, section_text in sections.items():
            if section_text:
                session.execute(
                    text("""
                        INSERT INTO filing_sections
                            (filing_id, section_name, section_text, char_count)
                        VALUES (:fid, :name, :text, :chars)
                    """),
                    {
                        "fid":   filing_id,
                        "name":  section_name,
                        "text":  section_text[:200_000],  # safety cap
                        "chars": len(section_text),
                    },
                )

        session.commit()
        logger.debug(f"Loaded filing {filing_id} — {meta['ticker']} {meta['form_type']} {filing_date}")
        return filing_id


def load_all_filings(cik_map: dict[str, str]) -> int:
    """
    Load all downloaded filings into PostgreSQL.

    Args:
        cik_map: {ticker: cik} mapping

    Returns:
        Number of filings loaded
    """
    files = sorted(RAW_DATA_DIR.rglob("*.txt"))
    logger.info(f"Found {len(files):,} files to load")

    loaded = 0
    for path in files:
        meta = _parse_filing_path(path)
        if not meta:
            continue
        cik = cik_map.get(meta["ticker"].upper())
        if not cik:
            logger.debug(f"No CIK for ticker {meta['ticker']}, skipping")
            continue
        fid = load_filing(path, cik)
        if fid:
            loaded += 1

    logger.success(f"Loaded {loaded:,} filings into PostgreSQL")
    return loaded
