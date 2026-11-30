import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import (
    fetch_market_data,
    optimize_portfolio,
    run_monte_carlo_var,
    run_strategy_backtest,
)

st.set_page_config(page_title="QuantLens | Algorithmic Backtester & Risk Engine", layout="wide")
st.title("QuantLens — Algorithmic Trading Backtester & Portfolio Risk Analyzer")
st.caption("Vectorized Strategy Backtesting • NIFTY 50 Benchmarking • Monte Carlo VaR • SciPy Efficient Frontier")

with st.sidebar:
    st.header("Backtest Configuration")
    preset = st.selectbox(
        "Select Stock / Index",
        [
            "RELIANCE.NS (Reliance Industries)",
            "TCS.NS (Tata Consultancy Services)",
            "HDFCBANK.NS (HDFC Bank)",
            "INFY.NS (Infosys)",
            "^NSEI (NIFTY 50 Index)",
            "AAPL (Apple Inc.)",
            "Custom Ticker...",
        ],
    )
    if preset == "Custom Ticker...":
        ticker = st.text_input("Enter Yahoo Finance Ticker", value="TATAMOTORS.NS").strip().upper()
    else:
        ticker = preset.split(" ")[0]

    period = st.selectbox("Historical Window", ["1y", "2y", "5y"], index=1)
    capital = st.number_input("Initial Capital (INR / USD)", min_value=10000, value=100000, step=10000)
    strategy = st.selectbox("Trading Strategy", ["SMA Crossover", "RSI Mean Reversion", "Bollinger Bands"])

    short_win, long_win, rsi_period, bb_window = 20, 50, 14, 20
    if strategy == "SMA Crossover":
        short_win = st.slider("Fast SMA Window (Days)", 5, 50, 20)
        long_win = st.slider("Slow SMA Window (Days)", 20, 200, 50)
    elif strategy == "RSI Mean Reversion":
        rsi_period = st.slider("RSI Lookback Period", 7, 28, 14)
    else:
        bb_window = st.slider("Bollinger Window (Days)", 10, 50, 20)

tab1, tab2, tab3 = st.tabs(["1. Strategy Backtest vs NIFTY 50", "2. Monte Carlo VaR Simulation", "3. Portfolio Optimizer (SciPy)"])

with tab1:
    df = fetch_market_data(ticker, period=period)
    bench = fetch_market_data("^NSEI", period=period)

    if df.empty:
        st.error(f"No data returned for ticker '{ticker}'. Check the symbol and try again.")
    else:
        bt_df, metrics = run_strategy_backtest(
            df,
            strategy=strategy,
            short_win=short_win,
            long_win=long_win,
            rsi_period=rsi_period,
            bb_window=bb_window,
            initial_capital=float(capital),
        )

        # Align NIFTY 50 benchmark to same start date
        bench_aligned = bench.reindex(bt_df.index).ffill().bfill()
        bench_equity = float(capital) * (bench_aligned["Close"] / bench_aligned["Close"].iloc[0])

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Final Equity", f"{metrics['Final Equity']:,.0f}", f"{metrics['Total Return (%)']}%")
        c2.metric("CAGR", f"{metrics['CAGR (%)']}%")
        c3.metric("Sharpe Ratio", f"{metrics['Sharpe Ratio']}")
        c4.metric("Max Drawdown", f"{metrics['Max Drawdown (%)']}%")
        c5.metric("Win Rate", f"{metrics['Win Rate (%)']}%")

        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=bt_df.index, y=bt_df["Strategy_Equity"], name=f"{strategy} Equity", line=dict(color="#10b981", width=2.5)))
        fig_eq.add_trace(go.Scatter(x=bt_df.index, y=bt_df["BuyHold_Equity"], name=f"{ticker} Buy & Hold", line=dict(color="#6366f1", width=1.8, dash="dot")))
        fig_eq.add_trace(go.Scatter(x=bt_df.index, y=bench_equity, name="NIFTY 50 Benchmark", line=dict(color="#f59e0b", width=1.8)))
        fig_eq.update_layout(title=f"Cumulative Equity Curve — {ticker} ({strategy}) vs NIFTY 50", template="plotly_dark", height=420)
        st.plotly_chart(fig_eq, use_container_width=True)

        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=bt_df.index, y=bt_df["Drawdown_Pct"], fill="tozeroy", name="Drawdown (%)", line=dict(color="#ef4444")))
        fig_dd.update_layout(title="Underwater Drawdown Profile (%)", template="plotly_dark", height=260)
        st.plotly_chart(fig_dd, use_container_width=True)

with tab2:
    st.subheader("1,000-Path Geometric Monte Carlo Risk Simulation (1-Year Forward)")
    if not df.empty:
        paths, var_95 = run_monte_carlo_var(bt_df["Strategy_Return"], initial_capital=float(capital), days=252, simulations=1000)
        m1, m2 = st.columns(2)
        m1.metric("95% Value-at-Risk (1-Year VaR)", f"{var_95:,.2f}", help="Maximum expected loss at 95% confidence over 252 trading days")
        m2.metric("Median Simulated Ending Value", f"{pd.Series(paths[-1]).median():,.2f}")

        fig_mc = go.Figure()
        for i in range(60):  # Plot 60 sample trajectories for visual clarity
            fig_mc.add_trace(go.Scatter(y=paths[:, i], mode="lines", line=dict(width=1, color="rgba(56, 189, 248, 0.22)"), showlegend=False))
        fig_mc.add_trace(go.Scatter(y=paths.mean(axis=1), mode="lines", name="Mean Trajectory", line=dict(color="#22c55e", width=3)))
        fig_mc.update_layout(title="Monte Carlo Forward Equity Fan (1,000 Simulations)", xaxis_title="Trading Days Ahead", yaxis_title="Portfolio Value", template="plotly_dark", height=420)
        st.plotly_chart(fig_mc, use_container_width=True)

with tab3:
    st.subheader("Maximum Sharpe Ratio Portfolio Allocation (SciPy SLSQP)")
    portfolio_tickers = st.multiselect(
        "Select Assets to Optimize",
        ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "LT.NS", "AAPL", "MSFT"],
        default=["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"],
    )
    if len(portfolio_tickers) >= 2:
        if st.button("Optimize Portfolio Weights", type="primary"):
            alloc_df, summary = optimize_portfolio(portfolio_tickers, period=period)
            s1, s2, s3 = st.columns(3)
            s1.metric("Expected Annual Return", f"{summary['Expected Annual Return (%)']}%")
            s2.metric("Annualized Volatility", f"{summary['Annualized Volatility (%)']}%")
            s3.metric("Optimized Sharpe Ratio", f"{summary['Portfolio Sharpe Ratio']}")
            st.dataframe(alloc_df, use_container_width=True)
    else:
        st.info("Select at least 2 tickers above to compute optimal weights.")
