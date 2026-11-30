import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

st.set_page_config(page_title="QuantLens Terminal", page_icon="📈", layout="wide")
st.title("📈 QuantLens Terminal")
st.caption("Algorithmic Strategy Backtester • NIFTY 50 Benchmarking • 10,000-Path Monte Carlo VaR • SciPy Efficient Frontier")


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
    return fallback_data(ticker, period), "Simulated Market Feed (Yahoo Rate-Limited Fallback)"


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
    dn = ex[ex < 0]
    sortino = (float(ex.mean()) / float(dn.std(ddof=1))) * np.sqrt(252.0) if len(dn) > 1 and float(dn.std(ddof=1)) > 1e-8 else 0.0

    diff = d["Pos"].diff().fillna(0.0)
    ents, exts = d.index[diff == 1.0].tolist(), d.index[diff == -1.0].tolist()
    if len(ents) > len(exts):
        exts.append(d.index[-1])
    t_rets = [(float(d.loc[x, "Strat_Eq"]) / float(d.loc[e, "Strat_Eq"])) - 1.0 for e, x in zip(ents, exts)]
    win_rate = (sum(1 for r in t_rets if r > 0) / len(t_rets) * 100.0) if t_rets else 0.0
    fees_paid = float((d["Fee"] * d["Strat_Eq"].shift(1).fillna(cap)).sum())
    return d, dict(eq=final_eq, ret=((final_eq / cap) - 1) * 100, cagr=cagr, sharpe=sharpe, sortino=sortino, dd=float(d["DD_Pct"].min()), trades=len(t_rets), win=win_rate, fees=fees_paid)


def benchmark_nifty(bt: pd.DataFrame, bench: pd.DataFrame, cap: float, rf: float):
    b_ret = bench[["Close"]].reindex(bt.index).ffill().bfill()["Close"].pct_change().fillna(0.0)
    b_eq = cap * (1.0 + b_ret).cumprod()
    years = max((bt.index[-1] - bt.index[0]).days, 1) / 365.25
    s_f, b_f = float(bt["Strat_Eq"].iloc[-1]), float(b_eq.iloc[-1])
    s_cagr, b_cagr = (((s_f / cap) ** (1 / years)) - 1) * 100, (((b_f / cap) ** (1 / years)) - 1) * 100
    rf_d = (1 + rf) ** (1 / 252) - 1
    s_sh = ((float(bt["Strat_Ret"].mean()) - rf_d) / max(float(bt["Strat_Ret"].std(ddof=1)), 1e-8)) * np.sqrt(252)
    b_sh = ((float(b_ret.mean()) - rf_d) / max(float(b_ret.std(ddof=1)), 1e-8)) * np.sqrt(252)
    b_dd = float(((b_eq - b_eq.cummax()) / b_eq.cummax() * 100).min())
    beta = float(np.cov(bt["Strat_Ret"], b_ret)[0, 1] / max(float(np.var(b_ret, ddof=1)), 1e-10))
    alpha = s_cagr - (rf * 100 + beta * (b_cagr - rf * 100))
    tbl = pd.DataFrame(
        [["Final Value", f"{s_f:,.2f}", f"{b_f:,.2f}"], ["CAGR (%)", f"{s_cagr:.2f}%", f"{b_cagr:.2f}%"], ["Sharpe", f"{s_sh:.2f}", f"{b_sh:.2f}"], ["Max DD (%)", f"{float(bt['DD_Pct'].min()):.2f}%", f"{b_dd:.2f}%"]],
        columns=["Metric", "Strategy", "NIFTY 50 (^NSEI)"],
    )
    return b_eq, tbl, round(alpha, 2), round(beta, 2)


with st.sidebar:
    st.header("⚙️ Market & Strategy Config")
    preset = st.selectbox("Select Equity", ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS", "^NSEI", "AAPL", "Custom..."])
    ticker = st.text_input("Ticker", "SBIN.NS").strip().upper() if preset == "Custom..." else preset
    period = st.selectbox("Horizon", ["1y", "2y", "3y", "5y"], index=2)
    cap = float(st.number_input("Initial Capital", min_value=10000, value=100000, step=10000))
    rf = st.slider("Risk-Free Rate (%)", 0.0, 10.0, 6.5, 0.5) / 100.0
    fee_bps = float(st.slider("Slippage / Fees (bps)", 0, 50, 10, 5))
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
st.info(f"Data Feed: **{src}** • Asset: **{ticker}** ({len(df)} trading days)")

t1, t2, t3 = st.tabs(["1️⃣ Backtest & NIFTY 50", "2️⃣ 10,000-Path Monte Carlo VaR", "3️⃣ Efficient Frontier Optimizer"])

with t1:
    bt, m = run_backtest(df, strategy, short_w, long_w, rsi_p, bb_w, cap, rf, fee_bps)
    b_eq, tbl, alpha, beta = benchmark_nifty(bt, bench, cap, rf)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Final Equity", f"{m['eq']:,.0f}", f"{m['ret']:.2f}%")
    c2.metric("CAGR", f"{m['cagr']:.2f}%")
    c3.metric("Sharpe", f"{m['sharpe']:.2f}", f"Sortino: {m['sortino']:.2f}")
    c4.metric("Max Drawdown", f"{m['dd']:.2f}%")
    c5.metric("Win Rate", f"{m['win']:.1f}%", f"{m['trades']} trades")
    c6.metric("Alpha vs NIFTY", f"{alpha}%", f"Beta: {beta}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bt.index, y=bt["Strat_Eq"], name=f"{strategy} (Net)", line=dict(color="#10b981", width=2.5)))
    fig.add_trace(go.Scatter(x=bt.index, y=bt["BH_Eq"], name=f"{ticker} Buy & Hold", line=dict(color="#6366f1", dash="dot")))
    fig.add_trace(go.Scatter(x=bt.index, y=b_eq, name="NIFTY 50", line=dict(color="#f59e0b", width=2)))
    fig.update_layout(title=f"Cumulative Equity Curve — {ticker} vs NIFTY 50", template="plotly_dark", height=390)
    st.plotly_chart(fig, use_container_width=True)

    cl, cr = st.columns([1.3, 1.0])
    with cl:
        fig_dd = go.Figure(go.Scatter(x=bt.index, y=bt["DD_Pct"], fill="tozeroy", name="Drawdown %", line=dict(color="#ef4444")))
        fig_dd.update_layout(title="Underwater Drawdown (%)", template="plotly_dark", height=260)
        st.plotly_chart(fig_dd, use_container_width=True)
    with cr:
        st.subheader("NIFTY 50 Comparison")
        st.dataframe(tbl, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download CSV Ledger", bt.to_csv().encode("utf-8"), f"{ticker}_backtest.csv", "text/csv")

with t2:
    rng = np.random.default_rng(42)
    mu, sig = float(bt["Strat_Ret"].mean()), float(bt["Strat_Ret"].std(ddof=1))
    paths = cap * np.exp(np.cumsum((mu - 0.5 * sig**2) + sig * rng.standard_normal((252, 10000)), axis=0))
    end_v = paths[-1, :]
    p5, p50, p95 = float(np.percentile(end_v, 5)), float(np.percentile(end_v, 50)), float(np.percentile(end_v, 95))
    var95 = max(cap - p5, 0.0)
    cvar95 = max(float((cap - end_v[end_v <= p5]).mean()) if np.any(end_v <= p5) else var95, 0.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("95% VaR (1-Yr)", f"{var95:,.0f}")
    k2.metric("95% CVaR (ES)", f"{cvar95:,.0f}")
    k3.metric("Median Ending Value", f"{p50:,.0f}")
    k4.metric("Profit Probability", f"{(end_v > cap).mean() * 100:.1f}%")

    days_x = np.arange(1, 253)
    fig_mc = go.Figure()
    for i in range(60):
        fig_mc.add_trace(go.Scatter(x=days_x, y=paths[:, i], mode="lines", line=dict(width=1, color="rgba(56,189,248,0.15)"), showlegend=False))
