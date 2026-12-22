from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from src.data.fetcher import StockDataFetcher
from src.models.portfolio import Portfolio, parse_holdings
from src.data.demo import DemoFetcher, SYMBOLS
from src.models.recommender import analyse_stock, build_summary_row, rank_stocks
from src.models.screener import StockScreener


st.set_page_config(page_title="AI Stock Bot", page_icon="📈", layout="wide")


def get_fetcher(tickers_key: str) -> StockDataFetcher:
    tickers = [t.strip().upper() for t in tickers_key.split(",") if t.strip()]
    return (DemoFetcher if demo else StockDataFetcher)(tickers)


def _tickers_from_text(text: str) -> list[str]:
    return list(dict.fromkeys(t.strip().upper() for t in text.split(",") if t.strip()))


def _render_summary_table(results: list[dict]) -> None:
    if not results:
        st.info("No results to display.")
        return
    rows = [build_summary_row(r) for r in results]
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)


def _render_single_stock_detail(result: dict) -> None:
    st.subheader(f"{result['ticker']} · {result['scenario'].replace('_', ' ').title()}")
    st.caption(f"Daily close · {result['as_of']} · {result['currency']}")
    if result["missing"]:
        st.warning("No composite score. " + ". ".join(result["reasons"]) + ".")
    signal = result.get("signal", "HOLD")
    color = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(signal, "🟡")
    st.markdown(f"### Rule signal: {color} **{signal}**")

    c1, c2, c3 = st.columns(3)
    c1.metric("Composite Score", result["composite_score"] if result["composite_score"] is not None else "—")
    c2.metric("Technical", result.get("technical", {}).get("score", "-"))
    c3.metric("Fundamental", result.get("fundamental", {}).get("score", "-"))

    c4, c5 = st.columns(2)
    c4.metric("Sentiment", result.get("sentiment", {}).get("score", "-"))
    c5.metric("Latest Price", result.get("technical", {}).get("latest_price", "-"))

    fund = result["fundamental"]
    st.caption(f"Coverage · {fund['coverage']}/8 metrics across {fund['groups']}/4 groups · "
               f"{result['sentiment']['headline_count']} unique headlines")
    if result["contributions"]:
        st.caption("Weighted points · " + " + ".join(
            f"{label.title()} {points:.3f}" for label, points in result["contributions"].items()
        ))
    if fund["unavailable"]:
        st.caption("Unavailable metrics · " + ", ".join(fund["unavailable"]))
    with st.expander("Technical Details", expanded=True):
        tech = result.get("technical", {})
        st.write(
            {
                "Directional efficiency": tech["efficiency"],
                "Components (-1 to +1)": tech["components"],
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
            st.text(h)


st.title("AI Stock Bot")
st.caption("Daily market research · Rule-based scores, not forecasts · No trades are placed")

with st.sidebar:
    st.header("Research settings")
    demo = st.toggle("Offline demo", value=True, key="demo")
    if demo:
        st.info("Fictional daily prices, financials and headlines. Use DEMO1, DEMO2 or DEMO3.")
    else:
        st.caption("Uses external data providers. Quotes may be delayed or incomplete.")
    tickers_text = st.text_input(
        "Tickers (comma-separated)",
        value=",".join(SYMBOLS) if demo else config.DEFAULT_TICKERS, key=f"watch_{demo}",
        help="Example: AAPL,MSFT,NVDA,TSLA",
    )
    scenario = st.selectbox("Scenario", list(config.SCENARIO_WEIGHTS.keys()), index=0)
    st.caption("Scenarios change scoring weights only. All modes use daily bars.")
    for component, weight in config.SCENARIO_WEIGHTS[scenario].items():
        st.caption(f"{component.title()} · {weight:.0%}")
    top_n = st.slider("Top Results", min_value=1, max_value=20, value=5)

tickers = _tickers_from_text(tickers_text)
fetcher = get_fetcher(",".join(tickers))

if demo:
    st.warning("Offline demo · All companies, prices and news below are synthetic.")
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Stock Search", "Market Analysis", "Stock Screener", "Portfolio", "Backtest"]
)

with tab1:
    st.subheader("Search Any Stock")
    st.caption("Type any ticker symbol to run a complete analysis, then choose what to do next.")

    search_ticker = st.text_input(
        "Search ticker",
        value=tickers[0] if tickers else ("DEMO1" if demo else "AAPL"), key=f"symbol_{demo}",
        help="Example: AAPL, MSFT, NVDA, TSLA",
    ).strip().upper()
    context = (demo, scenario, search_ticker)
    if st.session_state.get("context") != context:
        st.session_state.pop("searched_result", None)
        st.session_state["context"] = context

    if st.button("Search & Analyse", type="primary", key="search_analyse"):
        if not search_ticker:
            st.warning("Please enter a ticker symbol.")
        else:
            with st.spinner(f"Analysing {search_ticker}..."):
                single_fetcher = get_fetcher(search_ticker)
                st.session_state.pop("searched_result", None)
                try:
                    report = analyse_stock(search_ticker, single_fetcher, scenario=scenario)
                    history = single_fetcher.get_history(search_ticker)
                    st.session_state["searched_result"] = (report, history["Close"])
                except ValueError as exc:
                    st.error(str(exc))

    result = st.session_state.get("searched_result")
    if result:
        result, closes = result
        st.line_chart(closes.rename("Daily close"), height=210)
        _render_single_stock_detail(result)

        st.markdown("#### Choose next step")
        action = st.radio(
            "Further options",
            [
                "Compare with watchlist",
                "Run screener checks",
                "Quick portfolio what-if",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )

        if action == "Compare with watchlist":
            if st.button("Run comparison", key="search_compare"):
                compare_tickers = [result["ticker"]] + [t for t in tickers if t != result["ticker"]]
                with st.spinner("Comparing against watchlist..."):
                    compared = rank_stocks(
                        compare_tickers,
                        get_fetcher(",".join(compare_tickers)),
                        scenario=scenario,
                        top_n=min(top_n, len(compare_tickers)),
                    )
                _render_summary_table(compared)

        elif action == "Run screener checks":
            c1, c2 = st.columns(2)
            check_max_pe = c1.number_input("Max P/E for check", min_value=0.0, value=40.0, step=1.0)
            check_min_roe = c2.number_input("Min ROE for check", value=0.05, step=0.01, format="%.2f")
            if st.button("Evaluate screener fit", key="search_screen"):
                screener = StockScreener(get_fetcher(result["ticker"]))
                screened = screener.screen(
                    tickers=[result["ticker"]],
                    max_pe=check_max_pe,
                    min_roe=check_min_roe,
                )
                if screened:
                    st.success(f"{result['ticker']} passed the selected screener checks.")
                else:
                    st.warning(f"{result['ticker']} did not pass the selected screener checks.")

        elif action == "Quick portfolio what-if":
            qty = st.number_input("Quantity to simulate", min_value=0.01, value=10.0, step=1.0)
            if st.button("Calculate position impact", key="search_portfolio"):
                holdings = {result["ticker"]: float(qty)}
                portfolio = Portfolio(holdings)
                snap = pd.DataFrame(portfolio.snapshot(get_fetcher(result["ticker"])))
                st.dataframe(snap, width="stretch", hide_index=True)
    else:
        st.info("Search for a ticker to see full analysis and further options.")

with tab2:
    st.subheader("Market Ranking")
    if st.button("Run Market Analysis", type="primary", key="run_market_analysis"):
        with st.spinner("Analysing stocks..."):
            results = rank_stocks(tickers, fetcher, scenario=scenario, top_n=top_n)
        _render_summary_table(results)
        st.caption("Only symbols with valid daily prices, enough fundamentals and at least three unique headlines qualify.")

with tab3:
    st.subheader("Rule-Based Stock Screener")
    c1, c2, c3 = st.columns(3)
    max_pe = c1.number_input("Max P/E", min_value=0.0, value=25.0, step=1.0)
    min_growth = c2.number_input("Min Revenue Growth", value=0.05, step=0.01, format="%.2f")
    min_roe = c3.number_input("Min ROE", value=0.10, step=0.01, format="%.2f")
    c4, c5 = st.columns(2)
    sma_bullish = c4.checkbox("Require short SMA above long SMA", value=False)
    macd_bullish = c5.checkbox("Require MACD Bullish", value=False)

    if st.button("Run Screener", type="primary", key="run_main_screener"):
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
            st.dataframe(out, width="stretch", hide_index=True)
        else:
            st.warning("No stocks matched these filters.")

with tab4:
    st.subheader("Portfolio Tracker")
    holdings_input = st.text_input(
        "Holdings (comma-separated TICKER:QTY)",
        value="DEMO1:10,DEMO2:5" if demo else "AAPL:10,MSFT:5", key=f"holdings_{demo}",
        help="Example: AAPL:10,MSFT:5,TSLA:3",
    )
    if st.button("Calculate Portfolio", type="primary", key="calculate_portfolio"):
        try:
            port = Portfolio(parse_holdings(holdings_input.split(",")))
            snap = pd.DataFrame(port.snapshot(fetcher))
            if snap["Weight %"].isna().any():
                st.warning("Weights unavailable. Check for missing prices or mixed/unknown currencies.")
            st.dataframe(snap, width="stretch", hide_index=True)
        except ValueError as exc:
            st.error(str(exc))

with tab5:
    from src.backtest.engine import MODES, run
    from src.backtest.history import read_csv

    st.subheader("Historical replay")
    st.caption("Long or cash · Next session close · Buy and hold the same symbol for comparison")
    if demo:
        symbol = st.selectbox("Fictional series", SYMBOLS)
        upload = None
        mode = "technical"
        st.caption("Price-only demo. Turn off Offline demo to replay a historical CSV.")
    else:
        upload = st.file_uploader("Daily CSV · Date, Close", type=["csv"])
        mode = st.selectbox("Historical score", MODES)
        st.caption("Composite modes require dated AvailableOn, Info and Headlines columns. "
                   "No live data is used. Upload only non-sensitive data.")
    a, b, c = st.columns(3)
    capital = a.number_input("Starting equity", value=10000., min_value=1.)
    fee = b.number_input("Fee per side (bp)", value=5., min_value=0., max_value=500.)
    slip = c.number_input("Slippage per side (bp)", value=5., min_value=0., max_value=500.)
    if st.button("Run backtest", key="run_backtest", disabled=not demo and upload is None):
        try:
            with st.spinner("Replaying daily decisions…"):
                frame = DemoFetcher([symbol]).get_history(symbol) if demo else read_csv(upload)
                result = run(frame, mode, capital, fee, slip)
            d = result.curve
            st.caption(f"{symbol if demo else upload.name} · {mode} · "
                       f"{d.index[0].date()} to {d.index[-1].date()} · {len(d)} sessions")
            for col, name in zip(st.columns(3), ["Net return %", "Buy and hold %", "Max drawdown %"]):
                col.metric(name, f"{result.metrics[name]:.2f}%")
            st.line_chart(d[["Equity", "BuyHold"]])
            st.area_chart(d[["DrawdownPct"]], color="#c45730")
            st.dataframe(pd.Series(result.metrics, name="Result").to_frame(), width="stretch")
            st.write("Closed positions")
            st.dataframe(result.trades, hide_index=True, width="stretch")
            for title, data, index in [("daily", d, True), ("trades", result.trades, False)]:
                st.download_button(f"Download {title} CSV", data.to_csv(index=index),
                                   file_name=f"{title}.csv", mime="text/csv", on_click="ignore")
        except ValueError as exc:
            st.error(str(exc))
