# src/processing/section_extractor.py
"""
Extracts named sections from 10-K / 10-Q raw text.

SEC documents follow a standard structure:
  Item 1   — Business
  Item 1A  — Risk Factors        ← most important for NLP
  Item 7   — MD&A
  Item 7A  — Quantitative Market Risk
"""

import re
from loguru import logger


# ─────────────────────────────────────────
# Section boundary patterns
# ─────────────────────────────────────────
SECTION_PATTERNS: dict[str, str] = {
    "business":      r"item\s+1[\.\s]+business",
    "risk_factors":  r"item\s+1a[\.\s:]+risk\s+factors",
    "mda":           r"item\s+7[\.\s:]+management.{0,30}discussion",
    "market_risk":   r"item\s+7a[\.\s:]+quantitative",
}

# Max chars to keep per section (prevents huge text in DB)
MAX_SECTION_CHARS = 80_000


def extract_sections(raw_text: str) -> dict[str, str]:
    """
    Extract named sections from a raw SEC filing.

    Returns:
        dict mapping section_name → section_text (may be empty string if not found)
    """
    text_lower = raw_text.lower()
    results: dict[str, str] = {name: "" for name in SECTION_PATTERNS}

    # find all section start positions
    section_positions: list[tuple[str, int]] = []
    for section_name, pattern in SECTION_PATTERNS.items():
        matches = list(re.finditer(pattern, text_lower))
        if matches:
            # take first occurrence (table of contents sometimes appears first — skip it)
            for match in matches:
                # heuristic: real section has content after it, ToC entry is short
                candidate_start = match.start()
                candidate_preview = raw_text[candidate_start: candidate_start + 200]
                if len(candidate_preview.split()) > 5:
                    section_positions.append((section_name, candidate_start))
                    break

    # sort by position in document
    section_positions.sort(key=lambda x: x[1])

    # extract text between consecutive sections
    for i, (section_name, start) in enumerate(section_positions):
        end = section_positions[i + 1][1] if i + 1 < len(section_positions) else start + MAX_SECTION_CHARS
        text = raw_text[start:end].strip()
        results[section_name] = text[:MAX_SECTION_CHARS]
        logger.debug(f"  {section_name}: {len(text):,} chars")

    found = [k for k, v in results.items() if v]
    if not found:
        logger.warning("No sections found — document may use non-standard formatting")
    else:
        logger.debug(f"Extracted sections: {found}")

    return results


def chunk_section(text: str, chunk_size: int = 1000, overlap: int = 100) -> list[str]:
    """
    Split a long section into overlapping chunks for embedding.

    Args:
        text:       full section text
        chunk_size: characters per chunk
        overlap:    character overlap between chunks

    Returns:
        list of text chunks
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # try to break at sentence boundary
        last_period = chunk.rfind(". ")
        if last_period > chunk_size * 0.5:
            chunk = chunk[: last_period + 1]
        chunks.append(chunk.strip())
        start += len(chunk) - overlap

    return [c for c in chunks if len(c) > 50]  # drop tiny trailing chunks
