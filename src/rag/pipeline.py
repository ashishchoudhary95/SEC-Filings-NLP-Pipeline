# src/rag/pipeline.py
"""
RAG pipeline: retrieve → augment → generate.
Supports OpenAI (gpt-4o-mini) and local Ollama (mistral) as LLM backends.
"""

from __future__ import annotations

from loguru import logger
from src.config import OPENAI_API_KEY, USE_LOCAL_LLM, LLM_MODEL
from src.rag.vector_store import retrieve


# ─────────────────────────────────────────
# LLM backends
# ─────────────────────────────────────────

def _call_openai(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600,
        temperature=0.2,
    )
    return response.choices[0].message.content


def _call_ollama(prompt: str, model: str = "mistral") -> str:
    """
    Requires Ollama running locally: https://ollama.ai
    Install: curl https://ollama.ai/install.sh | sh
    Pull model: ollama pull mistral
    """
    import requests
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=120,
    )
    return response.json().get("response", "")


def _generate(prompt: str) -> str:
    if USE_LOCAL_LLM:
        logger.debug("Using local Ollama LLM")
        return _call_ollama(prompt)
    if not OPENAI_API_KEY:
        return (
            "⚠️ No LLM configured. Set OPENAI_API_KEY in .env "
            "or set USE_LOCAL_LLM=true and run Ollama."
        )
    return _call_openai(prompt)


# ─────────────────────────────────────────
# RAG pipeline
# ─────────────────────────────────────────

SYSTEM_CONTEXT = """You are a financial analyst assistant specializing in SEC filings.
Answer questions based on the provided filing excerpts.
Be specific, cite companies and years when relevant, and flag uncertainty clearly.
If the excerpts don't contain enough information, say so."""


def query(
    question: str,
    ticker: str = None,
    section_name: str = "risk_factors",
    fiscal_year: int = None,
    n_context_chunks: int = 5,
) -> dict:
    """
    Full RAG pipeline: retrieve relevant chunks, generate answer.

    Args:
        question:         natural language question
        ticker:           filter by company ticker (optional)
        section_name:     filter by section (default: risk_factors)
        fiscal_year:      filter by year (optional)
        n_context_chunks: number of chunks to retrieve

    Returns:
        {answer: str, sources: list[dict], context_used: str}
    """
    logger.debug(f"RAG query: '{question}' | ticker={ticker} | year={fiscal_year}")

    # ── 1. Retrieve ────────────────────────────────────────────────────────
    chunks = retrieve(
        query=question,
        ticker=ticker,
        section_name=section_name,
        fiscal_year=fiscal_year,
        n_results=n_context_chunks,
    )

    if not chunks:
        return {
            "answer":       "No relevant documents found. Try indexing filings first.",
            "sources":      [],
            "context_used": "",
        }

    # ── 2. Augment ─────────────────────────────────────────────────────────
    context_parts = []
    for chunk in chunks:
        source_label = f"[{chunk['ticker']} | {chunk['form_type'] if 'form_type' in chunk else ''} {chunk['fiscal_year']} | {chunk['section_name']}]"
        context_parts.append(f"{source_label}\n{chunk['text']}")

    context_str = "\n\n---\n\n".join(context_parts)

    prompt = f"""{SYSTEM_CONTEXT}

FILING EXCERPTS:
{context_str}

QUESTION: {question}

ANSWER:"""

    # ── 3. Generate ────────────────────────────────────────────────────────
    answer = _generate(prompt)
    logger.debug(f"Generated answer: {answer[:100]}...")

    return {
        "answer":       answer,
        "sources":      chunks,
        "context_used": context_str,
    }


def summarize_company_risks(ticker: str, fiscal_year: int = None) -> str:
    """Convenience wrapper: summarize risk factors for a company."""
    result = query(
        question=f"What are the main risk factors and business risks for {ticker}?",
        ticker=ticker,
        section_name="risk_factors",
        fiscal_year=fiscal_year,
        n_context_chunks=6,
    )
    return result["answer"]


def compare_sentiment(ticker1: str, ticker2: str, year: int) -> str:
    """Compare risk sentiment between two companies."""
    result = query(
        question=(
            f"Compare the risk outlook and sentiment between {ticker1} and {ticker2} "
            f"based on their {year} annual report risk factors. "
            "Which company faces greater risks and why?"
        ),
        section_name="risk_factors",
        fiscal_year=year,
        n_context_chunks=8,
    )
    return result["answer"]
