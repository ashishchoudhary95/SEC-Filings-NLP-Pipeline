# tests/test_section_extractor.py
"""Unit tests for section extraction."""

import pytest
from src.processing.section_extractor import extract_sections, chunk_section


SAMPLE_10K = """
UNITED STATES SECURITIES AND EXCHANGE COMMISSION
Washington, D.C. 20549

FORM 10-K

ITEM 1. BUSINESS
Apple Inc. designs, manufactures and markets smartphones, personal computers,
tablets, wearables and accessories worldwide.

ITEM 1A. RISK FACTORS
A substantial portion of our revenue and earnings is concentrated in our
iPhone product line. Market saturation could negatively impact sales.
Competition from other smartphone manufacturers remains intense.
Supply chain disruptions may affect our ability to meet demand.

ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS
Net sales increased 8 percent or $30.7 billion during fiscal 2024 compared
to fiscal 2023. iPhone net sales increased 6 percent year-over-year.
"""


def test_extract_sections_finds_risk_factors():
    sections = extract_sections(SAMPLE_10K)
    assert "risk_factors" in sections
    assert len(sections["risk_factors"]) > 0
    assert "smartphone" in sections["risk_factors"].lower() or "supply" in sections["risk_factors"].lower()


def test_extract_sections_finds_business():
    sections = extract_sections(SAMPLE_10K)
    assert "business" in sections
    assert len(sections["business"]) > 0


def test_extract_sections_finds_mda():
    sections = extract_sections(SAMPLE_10K)
    assert "mda" in sections
    assert len(sections["mda"]) > 0


def test_extract_sections_empty_text():
    sections = extract_sections("")
    assert all(v == "" for v in sections.values())


def test_chunk_section_short_text():
    text = "This is a short text."
    chunks = chunk_section(text, chunk_size=1000)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_section_long_text():
    text = "This is a sentence. " * 200  # 4000 chars
    chunks = chunk_section(text, chunk_size=500, overlap=50)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 500 + 50  # allow slight overshoot at sentence boundary


def test_chunk_section_no_tiny_chunks():
    text = "Short. " * 300
    chunks = chunk_section(text, chunk_size=500)
    assert all(len(c) > 50 for c in chunks)
