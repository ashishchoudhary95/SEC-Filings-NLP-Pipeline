-- sql/analytics_queries.sql
-- Sample analytical queries — run in DuckDB or PostgreSQL

-- ─────────────────────────────────────────
-- 1. Sentiment trend by company over time
-- ─────────────────────────────────────────
SELECT
    ticker,
    fiscal_year,
    section_name,
    AVG(sentiment_score) AS avg_sentiment,
    COUNT(*)             AS filing_count
FROM v_filings_enriched
WHERE section_name = 'risk_factors'
GROUP BY ticker, fiscal_year, section_name
ORDER BY ticker, fiscal_year;

-- ─────────────────────────────────────────
-- 2. Most negative companies in a given year
-- ─────────────────────────────────────────
SELECT
    ticker,
    company_name,
    sector,
    AVG(sentiment_score) AS avg_sentiment
FROM v_filings_enriched
WHERE fiscal_year = 2023
  AND sentiment = 'negative'
GROUP BY ticker, company_name, sector
ORDER BY avg_sentiment ASC
LIMIT 20;

-- ─────────────────────────────────────────
-- 3. Sector-level sentiment comparison
-- ─────────────────────────────────────────
SELECT
    sector,
    fiscal_year,
    AVG(sentiment_score)                           AS avg_sentiment,
    COUNT(DISTINCT ticker)                         AS company_count,
    SUM(CASE WHEN sentiment = 'positive' THEN 1 ELSE 0 END) AS positive_count,
    SUM(CASE WHEN sentiment = 'negative' THEN 1 ELSE 0 END) AS negative_count
FROM v_filings_enriched
WHERE section_name = 'risk_factors'
GROUP BY sector, fiscal_year
ORDER BY fiscal_year DESC, avg_sentiment;

-- ─────────────────────────────────────────
-- 4. Filing volume over time (big data demo)
-- ─────────────────────────────────────────
SELECT
    DATE_TRUNC('month', filing_date) AS month,
    form_type,
    COUNT(*)                          AS filing_count,
    AVG(word_count)                   AS avg_word_count,
    SUM(word_count)                   AS total_words
FROM filings
GROUP BY month, form_type
ORDER BY month DESC;

-- ─────────────────────────────────────────
-- 5. Document length distribution by sector
-- ─────────────────────────────────────────
SELECT
    sector,
    MIN(word_count)    AS min_words,
    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY word_count) AS p25,
    PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY word_count) AS median_words,
    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY word_count) AS p75,
    MAX(word_count)    AS max_words
FROM filings f
JOIN companies c ON c.cik = f.cik
GROUP BY sector
ORDER BY median_words DESC;
