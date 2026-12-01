# src/rag/vector_store.py
"""
ChromaDB vector store for SEC filing sections.
Handles indexing and similarity search.
"""

from __future__ import annotations

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from loguru import logger
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from src.config import CHROMA_DB_PATH, EMBEDDING_MODEL, DATABASE_URL, MAX_SECTION_CHARS
from src.processing.section_extractor import chunk_section


# ─────────────────────────────────────────
# Singletons
# ─────────────────────────────────────────

_embedder: SentenceTransformer | None = None
_chroma_client: chromadb.PersistentClient | None = None
_collection = None

COLLECTION_NAME = "sec_filings"


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
        logger.success("Embedding model loaded")
    return _embedder


def get_collection():
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB collection '{COLLECTION_NAME}' — {_collection.count()} docs")
    return _collection


# ─────────────────────────────────────────
# Indexing
# ─────────────────────────────────────────

def index_sections_from_db(
    section_names: list[str] = None,
    batch_size: int = 64,
) -> int:
    """
    Pull sections from PostgreSQL, chunk them, embed, and store in ChromaDB.

    Args:
        section_names: which sections to index (default: all)
        batch_size:    embedding batch size

    Returns:
        Number of chunks indexed
    """
    section_names = section_names or ["risk_factors", "mda", "business"]

    engine  = create_engine(DATABASE_URL, pool_pre_ping=True)
    Session = sessionmaker(bind=engine)
    collection = get_collection()
    embedder   = get_embedder()

    with Session() as session:
        rows = session.execute(
            text("""
                SELECT
                    fs.id,
                    fs.filing_id,
                    fs.section_name,
                    fs.section_text,
                    c.ticker,
                    f.fiscal_year,
                    f.form_type
                FROM filing_sections fs
                JOIN filings f   ON f.id  = fs.filing_id
                JOIN companies c ON c.cik = f.cik
                WHERE fs.section_name = ANY(:sections)
                  AND fs.section_text IS NOT NULL
                  AND LENGTH(fs.section_text) > 200
                ORDER BY f.filing_date DESC
            """),
            {"sections": section_names},
        ).fetchall()

    if not rows:
        logger.warning("No sections found in DB to index")
        return 0

    logger.info(f"Indexing {len(rows):,} sections from {len(set(r.ticker for r in rows))} companies")

    total_chunks = 0
    for i in range(0, len(rows), batch_size):
        batch_rows = rows[i : i + batch_size]

        all_chunks    = []
        all_metadatas = []
        all_ids       = []

        for row in batch_rows:
            chunks = chunk_section(row.section_text or "")
            for j, chunk in enumerate(chunks):
                chunk_id = f"{row.ticker}_{row.fiscal_year}_{row.form_type}_{row.section_name}_{j}"
                # skip if already indexed
                existing = collection.get(ids=[chunk_id])
                if existing["ids"]:
                    continue
                all_chunks.append(chunk)
                all_ids.append(chunk_id)
                all_metadatas.append({
                    "ticker":       row.ticker or "",
                    "fiscal_year":  str(row.fiscal_year or ""),
                    "form_type":    row.form_type or "",
                    "section_name": row.section_name,
                    "filing_id":    str(row.filing_id),
                })

        if not all_chunks:
            continue

        embeddings = embedder.encode(all_chunks, show_progress_bar=False).tolist()
        collection.add(
            embeddings=embeddings,
            documents=all_chunks,
            ids=all_ids,
            metadatas=all_metadatas,
        )
        total_chunks += len(all_chunks)
        logger.debug(f"Indexed batch {i // batch_size + 1}: {len(all_chunks)} chunks")

    logger.success(f"Total chunks indexed: {total_chunks:,}")
    return total_chunks


# ─────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────

def retrieve(
    query: str,
    ticker: str = None,
    section_name: str = None,
    fiscal_year: int = None,
    n_results: int = 5,
) -> list[dict]:
    """
    Semantic search over indexed SEC sections.

    Returns list of dicts: {text, ticker, fiscal_year, section_name, distance}
    """
    collection = get_collection()
    embedder   = get_embedder()

    query_embedding = embedder.encode([query]).tolist()

    # build optional metadata filter
    where: dict | None = None
    filters = {}
    if ticker:
        filters["ticker"] = ticker
    if section_name:
        filters["section_name"] = section_name
    if fiscal_year:
        filters["fiscal_year"] = str(fiscal_year)

    if len(filters) == 1:
        where = filters
    elif len(filters) > 1:
        where = {"$and": [{k: v} for k, v in filters.items()]}

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(n_results, max(collection.count(), 1)),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        output.append({
            "text":         doc,
            "ticker":       meta.get("ticker"),
            "fiscal_year":  meta.get("fiscal_year"),
            "section_name": meta.get("section_name"),
            "distance":     dist,
        })

    return output


def get_index_stats() -> dict:
    collection = get_collection()
    return {"total_chunks": collection.count()}
