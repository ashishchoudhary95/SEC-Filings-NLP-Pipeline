# src/processing/spark_etl.py
"""
PySpark ETL step: reads raw filing exports, cleans, deduplicates,
and writes Parquet for downstream DuckDB analytics.

Run with:
    python -m src.processing.spark_etl
"""

import os
from pathlib import Path
from loguru import logger

from src.config import RAW_DATA_DIR, PROCESSED_DIR


def run_spark_etl(input_path: str = None, output_path: str = None) -> int:
    """
    PySpark job: raw JSON/CSV → cleaned Parquet.

    Args:
        input_path:  path to raw filing metadata CSV (exported from PostgreSQL)
        output_path: path to write Parquet output

    Returns:
        Number of rows processed
    """
    # import inside function so Spark is optional (not needed for RAG/dashboard)
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    input_path  = input_path  or str(PROCESSED_DIR / "filings_export.csv")
    output_path = output_path or str(PROCESSED_DIR / "filings.parquet")

    spark = (
        SparkSession.builder
        .appName("SEC Filings ETL")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")   # reduce for local mode
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    logger.info(f"Reading from {input_path}")

    # ── read ──────────────────────────────────────────────────────────────
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(input_path)
    raw_count = df.count()
    logger.info(f"Raw rows: {raw_count:,}")

    # ── transform ─────────────────────────────────────────────────────────
    df_clean = (
        df
        # cast types
        .withColumn("filing_date",    F.to_date("filing_date"))
        .withColumn("fiscal_year",    F.col("fiscal_year").cast("int"))
        .withColumn("word_count",     F.col("word_count").cast("int"))
        # derived columns
        .withColumn("year",           F.year("filing_date"))
        .withColumn("month",          F.month("filing_date"))
        .withColumn("is_long_doc",    F.col("word_count") > 50_000)
        # clean text fields
        .withColumn("ticker",         F.upper(F.trim("ticker")))
        .withColumn("company_name",   F.trim("company_name"))
        # drop bad rows
        .filter(F.col("accession_number").isNotNull())
        .filter(F.col("filing_date").isNotNull())
        .filter(F.col("word_count") > 100)
        # deduplicate
        .dropDuplicates(["accession_number"])
    )

    clean_count = df_clean.count()
    logger.info(f"Clean rows: {clean_count:,} (dropped {raw_count - clean_count:,})")

    # ── aggregate stats (demonstrates Spark analytics) ────────────────────
    sector_stats = (
        df_clean
        .groupBy("sector", "year")
        .agg(
            F.count("*").alias("filing_count"),
            F.avg("word_count").alias("avg_word_count"),
            F.sum("word_count").alias("total_words"),
        )
        .orderBy(F.desc("year"), F.desc("filing_count"))
    )

    logger.info("Sector/year summary:")
    sector_stats.show(20, truncate=False)

    # ── write Parquet ──────────────────────────────────────────────────────
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_clean.write.mode("overwrite").parquet(output_path)
    logger.success(f"Wrote {clean_count:,} rows to {output_path}")

    spark.stop()
    return clean_count


if __name__ == "__main__":
    run_spark_etl()
