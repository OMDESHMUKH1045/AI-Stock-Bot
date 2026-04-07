from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from src.data.fetcher import StockDataFetcher
from src.models.portfolio import Portfolio
from src.models.recommender import analyse_stock, build_summary_row, rank_stocks
from src.models.screener import StockScreener


st.set_page_config(page_title="AI Stock Bot", page_icon="📈", layout="wide")


@st.cache_resource
def get_fetcher(tickers_key: str) -> StockDataFetcher:
    tickers = [t.strip().upper() for t in tickers_key.split(",") if t.strip()]
    return StockDataFetcher(tickers)


def _tickers_from_text(text: str) -> list[str]:
    return [t.strip().upper() for t in text.split(",") if t.strip()]


def _render_summary_table(results: list[dict]) -> None:
    if not results:
        st.info("No results to display.")
        return
    rows = [build_summary_row(r) for r in results]
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_single_stock_detail(result: dict) -> None:
    st.subheader(f"{result['ticker']} · {result['scenario'].replace('_', ' ').title()}")
    signal = result.get("signal", "HOLD")
    color = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(signal, "🟡")
    st.markdown(f"### Recommendation: {color} **{signal}**")

    c1, c2, c3 = st.columns(3)
    c1.metric("Composite Score", result.get("composite_score", 0))
    c2.metric("Technical", result.get("technical", {}).get("score", "-"))
    c3.metric("Fundamental", result.get("fundamental", {}).get("score", "-"))

    c4, c5 = st.columns(2)
    c4.metric("Sentiment", result.get("sentiment", {}).get("score", "-"))
    c5.metric("Latest Price", result.get("technical", {}).get("latest_price", "-"))

    with st.expander("Technical Details", expanded=True):
        tech = result.get("technical", {})
        st.write(
            {
                "RSI": tech.get("rsi"),
                "RSI Signal": tech.get("rsi_signal"),
                "MACD Signal": tech.get("macd_signal"),
                "Trend Signal": tech.get("trend_signal"),
                "Bollinger Signal": tech.get("bb_signal"),
            }
        )

    with st.expander("Fundamental Details", expanded=True):
        st.write(result.get("fundamentals_data", {}))
        st.write(result.get("fundamental", {}))

    with st.expander("Sentiment Headlines"):
        sent = result.get("sentiment", {})
        st.write(
            {
                "Polarity": sent.get("polarity"),
                "Subjectivity": sent.get("subjectivity"),
                "Headline Count": sent.get("headline_count"),
            }
        )
        for h in sent.get("headlines", []):
            st.markdown(f"- {h}")


st.title("📈 AI Stock Bot")
st.caption("Interactive stock analysis and recommendation dashboard")

with st.sidebar:
    st.header("Global Inputs")
    tickers_text = st.text_input(
        "Tickers (comma-separated)",
        value=config.DEFAULT_TICKERS,
        help="Example: AAPL,MSFT,NVDA,TSLA",
    )
    scenario = st.selectbox("Scenario", list(config.SCENARIO_WEIGHTS.keys()), index=0)
    top_n = st.slider("Top Results", min_value=1, max_value=20, value=5)

tickers = _tickers_from_text(tickers_text)
fetcher = get_fetcher(",".join(tickers))

tab1, tab2, tab3, tab4 = st.tabs(
    ["Market Analysis", "Single Stock Report", "Stock Screener", "Portfolio"]
)

with tab1:
    st.subheader("Market Ranking")
    if st.button("Run Market Analysis", type="primary"):
        with st.spinner("Analysing stocks..."):
            results = rank_stocks(tickers, fetcher, scenario=scenario, top_n=top_n)
        _render_summary_table(results)

with tab2:
    st.subheader("Single Stock Deep Dive")
    ticker_one = st.text_input("Ticker", value=tickers[0] if tickers else "AAPL")
    if st.button("Generate Stock Report", type="primary"):
        with st.spinner("Building report..."):
            result = analyse_stock(ticker_one.upper(), fetcher, scenario=scenario)
        _render_single_stock_detail(result)

with tab3:
    st.subheader("Rule-Based Stock Screener")
    c1, c2, c3 = st.columns(3)
    max_pe = c1.number_input("Max P/E", min_value=0.0, value=25.0, step=1.0)
    min_growth = c2.number_input("Min Revenue Growth", value=0.05, step=0.01, format="%.2f")
    min_roe = c3.number_input("Min ROE", value=0.10, step=0.01, format="%.2f")
    c4, c5 = st.columns(2)
    sma_bullish = c4.checkbox("Require SMA Bullish Crossover", value=False)
    macd_bullish = c5.checkbox("Require MACD Bullish", value=False)

    if st.button("Run Screener", type="primary"):
        with st.spinner("Screening stocks..."):
            screener = StockScreener(fetcher)
            screened = screener.screen(
                tickers=tickers,
                max_pe=max_pe,
                min_revenue_growth=min_growth,
                min_roe=min_roe,
                require_sma_bullish=sma_bullish,
                require_macd_bullish=macd_bullish,
            )
        if screened:
            out = pd.DataFrame(
                [
                    {
                        "Ticker": x["ticker"],
                        "P/E": x["fundamentals"].get("pe_ratio"),
                        "Revenue Growth": x["fundamentals"].get("revenue_growth"),
                        "ROE": x["fundamentals"].get("return_on_equity"),
                        "Sector": x["fundamentals"].get("sector"),
                    }
                    for x in screened
                ]
            )
            st.dataframe(out, use_container_width=True, hide_index=True)
        else:
            st.warning("No stocks matched these filters.")

with tab4:
    st.subheader("Portfolio Tracker")
    holdings_input = st.text_input(
        "Holdings (comma-separated TICKER:QTY)",
        value="AAPL:10,MSFT:5",
        help="Example: AAPL:10,MSFT:5,TSLA:3",
    )
    if st.button("Calculate Portfolio", type="primary"):
        holdings = {}
        bad = []
        for part in holdings_input.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                bad.append(part)
                continue
            t, q = part.split(":", 1)
            try:
                holdings[t.strip().upper()] = float(q.strip())
            except ValueError:
                bad.append(part)
        if bad:
            st.error(f"Invalid holdings format: {', '.join(bad)}")
        elif not holdings:
            st.warning("Please add at least one valid holding.")
        else:
            port = Portfolio(holdings)
            snap = pd.DataFrame(port.snapshot(fetcher))
            st.dataframe(snap, use_container_width=True, hide_index=True)
