# src/processing/nlp_pipeline.py
"""
NLP processing pipeline:
  1. Sentiment analysis with FinBERT
  2. Results written back to PostgreSQL
"""

from __future__ import annotations

import torch
from loguru import logger
from transformers import pipeline as hf_pipeline
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from src.config import DATABASE_URL, SENTIMENT_MODEL, NLP_BATCH_SIZE


engine  = create_engine(DATABASE_URL, pool_pre_ping=True)
Session = sessionmaker(bind=engine)


# ─────────────────────────────────────────
# Model loader (singleton pattern)
# ─────────────────────────────────────────

_sentiment_pipe = None


def get_sentiment_pipeline():
    global _sentiment_pipe
    if _sentiment_pipe is None:
        device = 0 if torch.cuda.is_available() else -1
        logger.info(f"Loading {SENTIMENT_MODEL} on {'GPU' if device == 0 else 'CPU'}...")
        _sentiment_pipe = hf_pipeline(
            "text-classification",
            model=SENTIMENT_MODEL,
            device=device,
            truncation=True,
            max_length=512,
        )
        logger.success("FinBERT loaded")
    return _sentiment_pipe


# ─────────────────────────────────────────
# Sentiment analysis
# ─────────────────────────────────────────

def analyze_sentiment(texts: list[str]) -> list[dict]:
    """
    Run FinBERT sentiment on a list of texts.

    Returns list of dicts: [{label: 'positive'|'negative'|'neutral', score: float}]
    """
    pipe = get_sentiment_pipeline()
    results = []

    for i in range(0, len(texts), NLP_BATCH_SIZE):
        batch = texts[i : i + NLP_BATCH_SIZE]
        # truncate to 1500 chars — FinBERT tokenizer handles the rest
        batch_trimmed = [t[:1500] for t in batch]
        try:
            outputs = pipe(batch_trimmed)
            results.extend(outputs)
        except Exception as e:
            logger.warning(f"Sentiment batch {i} failed: {e}")
            results.extend([{"label": "neutral", "score": 0.0}] * len(batch))

    return results


# ─────────────────────────────────────────
# DB write-back
# ─────────────────────────────────────────

def run_sentiment_for_all_filings(section_name: str = "risk_factors") -> int:
    """
    Run sentiment analysis on all unprocessed filing sections and save results.

    Args:
        section_name: which section to process

    Returns:
        Number of filings processed
    """
    with Session() as session:
        # fetch sections not yet analysed
        rows = session.execute(
            text("""
                SELECT fs.id AS section_id, fs.filing_id, fs.section_text
                FROM filing_sections fs
                LEFT JOIN filing_sentiment fsen
                    ON fsen.filing_id = fs.filing_id
                    AND fsen.section_name = fs.section_name
                WHERE fs.section_name = :section
                  AND fsen.id IS NULL
                  AND fs.section_text IS NOT NULL
                  AND LENGTH(fs.section_text) > 100
                LIMIT 5000
            """),
            {"section": section_name},
        ).fetchall()

    if not rows:
        logger.info("No unprocessed sections found")
        return 0

    logger.info(f"Running sentiment on {len(rows):,} {section_name} sections...")

    texts      = [r.section_text for r in rows]
    sentiments = analyze_sentiment(texts)

    with Session() as session:
        for row, sent in zip(rows, sentiments):
            session.execute(
                text("""
                    INSERT INTO filing_sentiment
                        (filing_id, section_name, sentiment, sentiment_score, model_name)
                    VALUES (:fid, :section, :sentiment, :score, :model)
                    ON CONFLICT DO NOTHING
                """),
                {
                    "fid":      row.filing_id,
                    "section":  section_name,
                    "sentiment": sent["label"].lower(),
                    "score":    sent["score"],
                    "model":    SENTIMENT_MODEL,
                },
            )
        session.commit()

    logger.success(f"Saved sentiment for {len(rows):,} sections")
    return len(rows)
