-- sql/schema.sql
-- Run this once to set up the database schema
-- Usage: psql -U postgres -d sec_filings -f sql/schema.sql

-- ─────────────────────────────────────────
-- Companies
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS companies (
    cik         VARCHAR(10)  PRIMARY KEY,
    ticker      VARCHAR(10),
    company_name VARCHAR(255) NOT NULL,
    sector      VARCHAR(100),
    industry    VARCHAR(100),
    sic_code    VARCHAR(10),
    created_at  TIMESTAMP    DEFAULT NOW()
);

-- ─────────────────────────────────────────
-- Filings
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS filings (
    id                SERIAL       PRIMARY KEY,
    cik               VARCHAR(10)  REFERENCES companies(cik),
    accession_number  VARCHAR(25)  UNIQUE NOT NULL,
    form_type         VARCHAR(10)  NOT NULL,   -- '10-K', '10-Q'
    filing_date       DATE         NOT NULL,
    fiscal_year       INT,
    fiscal_period     VARCHAR(10),             -- 'FY', 'Q1', 'Q2', 'Q3'
    word_count        INT,
    created_at        TIMESTAMP    DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_filings_date   ON filings(filing_date);
CREATE INDEX IF NOT EXISTS idx_filings_cik    ON filings(cik);
CREATE INDEX IF NOT EXISTS idx_filings_form   ON filings(form_type);
CREATE INDEX IF NOT EXISTS idx_filings_year   ON filings(fiscal_year);

-- ─────────────────────────────────────────
-- Filing sections (extracted text)
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS filing_sections (
    id            SERIAL       PRIMARY KEY,
    filing_id     INT          REFERENCES filings(id) ON DELETE CASCADE,
    section_name  VARCHAR(50)  NOT NULL,   -- 'risk_factors', 'mda', 'business'
    section_text  TEXT,
    char_count    INT,
    created_at    TIMESTAMP    DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sections_filing  ON filing_sections(filing_id);
CREATE INDEX IF NOT EXISTS idx_sections_name    ON filing_sections(section_name);

-- ─────────────────────────────────────────
-- NLP results — sentiment
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS filing_sentiment (
    id             SERIAL       PRIMARY KEY,
    filing_id      INT          REFERENCES filings(id) ON DELETE CASCADE,
    section_name   VARCHAR(50),
    sentiment      VARCHAR(20),   -- 'positive', 'negative', 'neutral'
    sentiment_score FLOAT,         -- confidence score 0-1
    model_name     VARCHAR(100),
    created_at     TIMESTAMP    DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sentiment_filing ON filing_sentiment(filing_id);

-- ─────────────────────────────────────────
-- NLP results — topics
-- ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS filing_topics (
    id            SERIAL       PRIMARY KEY,
    filing_id     INT          REFERENCES filings(id) ON DELETE CASCADE,
    section_name  VARCHAR(50),
    topic_label   VARCHAR(100),
    topic_score   FLOAT,
    created_at    TIMESTAMP    DEFAULT NOW()
);

-- ─────────────────────────────────────────
-- Convenience view: filings with company info + sentiment
-- ─────────────────────────────────────────
CREATE OR REPLACE VIEW v_filings_enriched AS
SELECT
    f.id              AS filing_id,
    c.ticker,
    c.company_name,
    c.sector,
    c.industry,
    f.form_type,
    f.filing_date,
    f.fiscal_year,
    f.word_count,
    fs.section_name,
    fs.sentiment,
    fs.sentiment_score
FROM filings f
JOIN companies c ON c.cik = f.cik
LEFT JOIN filing_sentiment fs ON fs.filing_id = f.id;
