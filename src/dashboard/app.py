# src/dashboard/app.py
"""
Streamlit dashboard for SEC Filings NLP Pipeline.
Run: streamlit run src/dashboard/app.py
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from src.processing.duckdb_analytics import (
    get_sentiment_trend,
    get_sector_comparison,
    get_top_negative_companies,
    get_filing_volume_over_time,
    get_available_tickers,
    get_available_years,
)
from src.rag.pipeline import query, summarize_company_risks, compare_sentiment
from src.rag.vector_store import get_index_stats

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="SEC Filings NLP Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 SEC Filings NLP Dashboard")
st.caption("Sentiment analysis and RAG-powered Q&A over 500K+ SEC EDGAR filings")

# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
st.sidebar.header("🔎 Filters")

available_tickers = get_available_tickers() or ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
available_years   = get_available_years()   or list(range(2019, 2025))

selected_ticker = st.sidebar.selectbox("Company", available_tickers, index=0)
selected_year   = st.sidebar.selectbox("Year",    available_years,   index=0)
selected_section = st.sidebar.selectbox(
    "Section",
    ["risk_factors", "mda", "business"],
    format_func=lambda x: {
        "risk_factors": "Item 1A — Risk Factors",
        "mda":          "Item 7 — MD&A",
        "business":     "Item 1 — Business",
    }[x],
)

st.sidebar.markdown("---")
stats = get_index_stats()
st.sidebar.metric("Chunks indexed (RAG)", f"{stats['total_chunks']:,}")

# ─────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Sentiment Trends",
    "🏭 Sector Analysis",
    "📋 Filing Volume",
    "🤖 Ask AI (RAG)",
])

# ── Tab 1: Sentiment trend ─────────────────────────────────────────────────
with tab1:
    st.subheader(f"Sentiment Trend — {selected_ticker}")

    try:
        df_trend = get_sentiment_trend(selected_ticker, section=selected_section)
        if df_trend.empty:
            st.info("No sentiment data yet. Run the NLP pipeline first.")
        else:
            fig = px.line(
                df_trend,
                x="fiscal_year",
                y="avg_sentiment",
                markers=True,
                title=f"{selected_ticker} — {selected_section.replace('_', ' ').title()} Sentiment",
                labels={"avg_sentiment": "Avg Sentiment Score", "fiscal_year": "Year"},
            )
            fig.add_hline(y=0.5, line_dash="dot", line_color="gray",
                          annotation_text="Neutral baseline")
            st.plotly_chart(fig, use_container_width=True)

            col1, col2, col3 = st.columns(3)
            col1.metric("Latest Score",  f"{df_trend['avg_sentiment'].iloc[-1]:.3f}")
            col2.metric("Filings",       int(df_trend['filing_count'].sum()))
            col3.metric("Years Covered", len(df_trend))
    except Exception as e:
        st.error(f"Error loading sentiment data: {e}")
        st.info("Make sure DuckDB is set up and NLP pipeline has been run.")

# ── Tab 2: Sector analysis ────────────────────────────────────────────────
with tab2:
    st.subheader(f"Sector Sentiment Comparison — {selected_year}")

    try:
        df_sector = get_sector_comparison(selected_year)
        if df_sector.empty:
            st.info("No sector data yet.")
        else:
            fig = px.bar(
                df_sector.sort_values("avg_sentiment"),
                x="avg_sentiment",
                y="sector",
                orientation="h",
                color="avg_sentiment",
                color_continuous_scale="RdYlGn",
                title=f"Average Risk Factor Sentiment by Sector ({selected_year})",
                labels={"avg_sentiment": "Avg Sentiment", "sector": "Sector"},
                text="company_count",
            )
            fig.update_traces(texttemplate="%{text} companies", textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader(f"Most Negative Companies — {selected_year}")
        df_neg = get_top_negative_companies(selected_year)
        if not df_neg.empty:
            st.dataframe(
                df_neg.style.background_gradient(subset=["avg_sentiment"], cmap="RdYlGn"),
                use_container_width=True,
            )
    except Exception as e:
        st.error(f"Error: {e}")

# ── Tab 3: Filing volume ──────────────────────────────────────────────────
with tab3:
    st.subheader("Filing Volume Over Time")

    try:
        df_vol = get_filing_volume_over_time()
        if df_vol.empty:
            st.info("No filing data yet.")
        else:
            df_vol["month"] = pd.to_datetime(df_vol["month"])

            fig = px.area(
                df_vol,
                x="month",
                y="filing_count",
                color="form_type",
                title="Monthly Filing Volume by Form Type",
                labels={"filing_count": "Filings", "month": "Date"},
            )
            st.plotly_chart(fig, use_container_width=True)

            total_words = df_vol["total_words"].sum()
            st.metric("Total words processed", f"{total_words:,.0f}")
    except Exception as e:
        st.error(f"Error: {e}")

# ── Tab 4: RAG chatbot ────────────────────────────────────────────────────
with tab4:
    st.subheader("🤖 Ask AI about SEC filings")
    st.caption("Powered by RAG — retrieves relevant filing excerpts, then generates answer with LLM")

    col_q, col_opts = st.columns([3, 1])

    with col_opts:
        filter_ticker = st.checkbox("Filter by company", value=True)
        filter_year   = st.checkbox("Filter by year", value=False)
        show_sources  = st.checkbox("Show sources", value=True)

    with col_q:
        question = st.text_area(
            "Your question:",
            value=f"What are the main risk factors for {selected_ticker}?",
            height=80,
        )

    example_questions = [
        f"What cybersecurity risks does {selected_ticker} mention?",
        f"How does {selected_ticker} describe its competitive position?",
        "Which companies mention AI as a risk factor?",
        "What macroeconomic risks are most commonly cited?",
    ]
    st.caption("Examples: " + " | ".join(f"*{q}*" for q in example_questions[:2]))

    if st.button("🔍 Ask", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching filings and generating answer..."):
                result = query(
                    question=question,
                    ticker=selected_ticker if filter_ticker else None,
                    fiscal_year=selected_year if filter_year else None,
                    section_name=selected_section,
                )

            st.markdown("### Answer")
            st.markdown(result["answer"])

            if show_sources and result["sources"]:
                with st.expander(f"📄 Sources ({len(result['sources'])} chunks)"):
                    for i, src in enumerate(result["sources"], 1):
                        st.markdown(
                            f"**{i}. {src.get('ticker')} | "
                            f"{src.get('form_type', '')} {src.get('fiscal_year')} | "
                            f"{src.get('section_name')}** "
                            f"(distance: {src.get('distance', 0):.3f})"
                        )
                        st.text(src["text"][:400] + "..." if len(src["text"]) > 400 else src["text"])
                        st.divider()

    st.markdown("---")
    st.subheader("Company Risk Summary")
    if st.button(f"Summarize risks for {selected_ticker}"):
        with st.spinner("Generating summary..."):
            summary = summarize_company_risks(selected_ticker, fiscal_year=selected_year)
        st.markdown(summary)
