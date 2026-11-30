import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

st.set_page_config(page_title="QuantLens Terminal", page_icon="📈", layout="wide")
st.title("📈 QuantLens Terminal")
st.caption("Live Market Data • Watchlist • 3 Strategies • Backtesting + Fees • Risk & 10,000-Path Monte Carlo • SciPy Optimizer • NIFTY 50 Comparison")


def fallback_data(ticker: str, period: str = "3y") -> pd.DataFrame:
    days_map = dict(y1=252, y2=504, y3=756, y5=1260)
    n = days_map.get("y" + period, 756)
    seed = abs(hash(ticker)) % (2**32)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    base = 22000.0 if ticker == "^NSEI" else 1500.0 + (seed % 2000)
    close = base * np.exp(np.cumsum(rng.normal(0.00055, 0.014, size=n)))
    return pd.DataFrame(dict(Open=close * 0.998, High=close * 1.01, Low=close * 0.99, Close=close, Volume=1500000), index=dates)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_data(ticker: str, period: str = "3y") -> tuple[pd.DataFrame, str]:
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False, timeout=10)
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df[~df.index.duplicated(keep="first")].sort_index().dropna(subset=["Close"])
            if len(df) >= 30:
                return df, "Live Yahoo Finance"
    except Exception:
        pass
    return fallback_data(ticker, period), "Simulated Feed (Yahoo Rate-Limited Fallback)"


def run_backtest(df: pd.DataFrame, strategy: str, short_w: int, long_w: int, rsi_p: int, bb_w: int, cap: float, rf: float, fee_bps: float):
    d = df.copy()
    d["Asset_Ret"] = d["Close"].pct_change().fillna(0.0)
    if strategy == "SMA Crossover":
        d["Signal"] = np.where(d["Close"].rolling(short_w).mean() > d["Close"].rolling(long_w).mean(), 1.0, 0.0)
        d.loc[d["Close"].rolling(long_w).mean().isna(), "Signal"] = 0.0
    elif strategy == "RSI Mean Reversion":
        delta = d["Close"].diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / rsi_p, min_periods=rsi_p, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / rsi_p, min_periods=rsi_p, adjust=False).mean()
        rsi = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))
        d["Signal"] = pd.Series(np.where(rsi < 30.0, 1.0, np.where(rsi > 70.0, 0.0, np.nan)), index=d.index).ffill().fillna(0.0)
    else:
        ma, sd = d["Close"].rolling(bb_w).mean(), d["Close"].rolling(bb_w).std()
        d["Signal"] = pd.Series(np.where(d["Close"] < ma - 2 * sd, 1.0, np.where(d["Close"] > ma + 2 * sd, 0.0, np.nan)), index=d.index).ffill().fillna(0.0)

    d["Pos"] = d["Signal"].shift(1).fillna(0.0)
    d["Fee"] = d["Pos"].diff().abs().fillna(0.0) * (fee_bps / 10000.0)
    d["Strat_Ret"] = (d["Pos"] * d["Asset_Ret"]) - d["Fee"]
    d["Strat_Eq"] = cap * (1.0 + d["Strat_Ret"]).cumprod()
    d["BH_Eq"] = cap * (1.0 + d["Asset_Ret"]).cumprod()
    d["DD_Pct"] = ((d["Strat_Eq"] - d["Strat_Eq"].cummax()) / d["Strat_Eq"].cummax()) * 100.0

    years = max((d.index[-1] - d.index[0]).days, 1) / 365.25
    final_eq = float(d["Strat_Eq"].iloc[-1])
    cagr = (((final_eq / cap) ** (1.0 / years)) - 1.0) * 100.0 if final_eq > 0 else -100.0
    rf_d = (1.0 + rf) ** (1.0 / 252.0) - 1.0
    ex = d["Strat_Ret"] - rf_d
    std = float(d["Strat_Ret"].std(ddof=1))
    sharpe = (float(ex.mean()) / std) * np.sqrt(252.0) if std > 1e-8 else 0.0

    diff = d["Pos"].diff().fillna(0.0)
    ents, exts = d.index[diff == 1.0].tolist(), d.index[diff == -1.0].tolist()
    if len(ents) > len(exts):
        exts.append(d.index[-1])
    trades_log = []
    for e, x in zip(ents, exts):
        ep, xp = float(d.loc[e, "Close"]), float(d.loc[x, "Close"])
        pnl = (float(d.loc[x, "Strat_Eq"]) / float(d.loc[e, "Strat_Eq"]) - 1.0) * 100.0
        trades_log.append(dict(Entry_Date=e.strftime("%Y-%m-%d"), Exit_Date=x.strftime("%Y-%m-%d"), Entry_Price=round(ep, 2), Exit_Price=round(xp, 2), PnL_Pct=round(pnl, 2)))
    trades_df = pd.DataFrame(trades_log)
    win_rate = (sum(1 for t in trades_log if t["PnL_Pct"] > 0) / len(trades_log) * 100.0) if trades_log else 0.0
    fees_paid = float((d["Fee"] * d["Strat_Eq"].shift(1).fillna(cap)).sum())
    return d, trades_df, dict(eq=final_eq, ret=((final_eq / cap) - 1) * 100, cagr=cagr, sharpe=sharpe, dd=float(d["DD_Pct"].min()), trades=len(trades_log), win=win_rate, fees=fees_paid)


with st.sidebar:
    st.header("⚙️ Market & Strategy Config")
    preset = st.selectbox("Select Stock", ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "^NSEI", "AAPL", "Custom..."])
    ticker = st.text_input("Ticker", "SBIN.NS").strip().upper() if preset == "Custom..." else preset
    period = st.selectbox("Horizon", ["1y", "2y", "3y", "5y"], index=2)
    cap = float(st.number_input("Initial Capital (INR / USD)", min_value=10000, value=100000, step=10000))
    rf = st.slider("Risk-Free Rate (%)", 0.0, 10.0, 6.5, 0.5) / 100.0
    fee_bps = float(st.slider("Brokerage & Slippage (bps)", 0, 50, 10, 5))
    strategy = st.selectbox("Strategy", ["SMA Crossover", "RSI Mean Reversion", "Bollinger Bands"])
    short_w, long_w, rsi_p, bb_w = 20, 50, 14, 20
    if strategy == "SMA Crossover":
        short_w, long_w = st.slider("Fast SMA", 5, 50, 20), st.slider("Slow SMA", 20, 200, 50)
    elif strategy == "RSI Mean Reversion":
        rsi_p = st.slider("RSI Period", 7, 28, 14)
    else:
        bb_w = st.slider("Bollinger Window", 10, 50, 20)

df, src = fetch_data(ticker, period)
bench, _ = fetch_data("^NSEI", period)
st.info(f"Feed: **{src}** • Active Stock: **{ticker}** ({len(df)} trading days)")

t1, t2, t3, t4 = st.tabs(["1️⃣ Backtest & Buy/Sell Signals", "2️⃣ Strategy Comparison & Watchlist", "3️⃣ 10,000-Path Monte Carlo", "4️⃣ Portfolio Optimizer"])

with t1:
    bt, trades_df, m = run_backtest(df, strategy, short_w, long_w, rsi_p, bb_w, cap, rf, fee_bps)
    b_ret = bench[["Close"]].reindex(bt.index).ffill().bfill()["Close"].pct_change().fillna(0.0)
    b_eq = cap * (1.0 + b_ret).cumprod()
    years = max((bt.index[-1] - bt.index[0]).days, 1) / 365.25
    b_cagr = (((float(b_eq.iloc[-1]) / cap) ** (1 / years)) - 1) * 100

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Final Equity", f"{m['eq']:,.0f}", f"{m['ret']:.2f}%")
    c2.metric("Strategy CAGR", f"{m['cagr']:.2f}%", f"NIFTY: {b_cagr:.2f}%")
    c3.metric("Sharpe Ratio", f"{m['sharpe']:.2f}")
    c4.metric("Max Drawdown", f"{m['dd']:.2f}%")
    c5.metric("Win Rate", f"{m['win']:.1f}%", f"{m['trades']} trades")
    c6.metric("Brokerage Paid", f"{m['fees']:,.0f}")

    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=bt.index, y=bt["Strat_Eq"], name=f"{strategy} (Net of Fees)", line=dict(color="#10b981", width=2.5)))
    fig_eq.add_trace(go.Scatter(x=bt.index, y=bt["BH_Eq"], name=f"{ticker} Buy & Hold", line=dict(color="#6366f1", dash="dot")))
    fig_eq.add_trace(go.Scatter(x=bt.index, y=b_eq, name="NIFTY 50 (^NSEI)", line=dict(color="#f59e0b", width=2)))
    fig_eq.update_layout(title=f"Equity Curve: {ticker} vs NIFTY 50", template="plotly_dark", height=370)
    st.plotly_chart(fig_eq, use_container_width=True)

    diff = bt["Pos"].diff().fillna(0.0)
    buys, sells = bt[diff == 1.0], bt[diff == -1.0]
    fig_sig = go.Figure()
    fig_sig.add_trace(go.Scatter(x=bt.index, y=bt["Close"], name="Close Price", line=dict(color="#94a3b8")))
    fig_sig.add_trace(go.Scatter(x=buys.index, y=buys["Close"], mode="markers", name="BUY Signal", marker=dict(symbol="triangle-up", size=11, color="#22c55e")))
    fig_sig.add_trace(go.Scatter(x=sells.index, y=sells["Close"], mode="markers", name="SELL Signal", marker=dict(symbol="triangle-down", size=11, color="#ef4444")))
    fig_sig.update_layout(title="Buy & Sell Execution Signals", template="plotly_dark", height=300)
    st.plotly_chart(fig_sig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Historical Profit / Loss Trade Report")
        st.dataframe(trades_df if not trades_df.empty else pd.DataFrame(dict(Info=["No closed trades in period"])), use_container_width=True, hide_index=True)
    with col_b:
        st.subheader("Download Reports")
        st.download_button("⬇️ Download Backtest Ledger (CSV)", bt.to_csv().encode("utf-8"), f"{ticker}_backtest.csv", "text/csv")
        if not trades_df.empty:
            st.download_button("⬇️ Download Trade P&L Report (CSV)", trades_df.to_csv(index=False).encode("utf-8"), f"{ticker}_trades_pnl.csv", "text/csv")
        report_txt = f"QUANTLENS PERFORMANCE REPORT\nTicker: {ticker} | Strategy: {strategy} | Horizon: {period}\nInitial Capital: {cap:,.2f} | Final Equity: {m['eq']:,.2f}\nCAGR: {m['cagr']:.2f}% | NIFTY 50 CAGR: {b_cagr:.2f}%\nSharpe Ratio: {m['sharpe']:.2f} | Max Drawdown: {m['dd']:.2f}%\nWin Rate: {m['win']:.1f}% ({m['trades']} trades) | Fees Paid: {m['fees']:,.2f}\n"
        st.download_button("⬇️ Download Summary Report (TXT)", report_txt.encode("utf-8"), f"{ticker}_summary_report.txt", "text/plain")

with t2:
    st.subheader("All-Strategy Comparison on " + ticker)
    comp_rows = []
    for s_name in ["SMA Crossover", "RSI Mean Reversion", "Bollinger Bands"]:
        _, _, sm = run_backtest(df, s_name, short_w, long_w, rsi_p, bb_w, cap, rf, fee_bps)
        comp_rows.append(dict(Strategy=s_name, Final_Equity=round(sm["eq"], 2), CAGR_Pct=round(sm["cagr"], 2), Sharpe=round(sm["sharpe"], 2), Max_DD_Pct=round(sm["dd"], 2), Win_Rate_Pct=round(sm["win"], 1), Trades=sm["trades"]))
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    st.subheader("Live Stock Watchlist")
