import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize

st.set_page_config(page_title="QuantLens Terminal", page_icon="📈", layout="wide")
st.title("📈 QuantLens Terminal")
st.caption("Algorithmic Strategy Backtester • NIFTY 50 Benchmarking • 10,000-Path Monte Carlo VaR • Efficient Frontier")


def fallback_data(ticker: str, period: str = "3y") -> pd.DataFrame:
    days_map = dict(y1=252, y2=504, y3=756, y5=1260)
    n = days_map.get("y" + period[0], 756)
    seed = abs(hash(ticker)) % (2**32)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    base = 22000.0 if ticker == "^NSEI" else 1500.0 + (seed % 2000)
    close = base * np.exp(np.cumsum(rng.normal(0.00055, 0.014, size=n)))
    return pd.DataFrame(dict(Open=close * 0.998, High=close * 1.01, Low=close * 0.99, Close=close, Volume=1500000), index=dates)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_market_data(ticker: str, period: str = "3y") -> tuple[pd.DataFrame, str]:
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
    return fallback_data(ticker, period), "Simulated Market Feed (Offline/Rate-Limited Fallback)"


def run_strategy_backtest(
    df: pd.DataFrame,
    strategy: str = "SMA Crossover",
    short_win: int = 20,
    long_win: int = 50,
    rsi_period: int = 14,
    bb_window: int = 20,
    initial_capital: float = 100000.0,
    risk_free_rate: float = 0.065,
    fee_bps: float = 10.0,
) -> tuple[pd.DataFrame, dict]:
    data = df.copy()
    data["Asset_Return"] = data["Close"].pct_change().fillna(0.0)

    if strategy == "SMA Crossover":
        data["SMA_Short"] = data["Close"].rolling(short_win).mean()
        data["SMA_Long"] = data["Close"].rolling(long_win).mean()
        data["Signal"] = np.where(data["SMA_Short"] > data["SMA_Long"], 1.0, 0.0)
        data.loc[data["SMA_Long"].isna(), "Signal"] = 0.0
    elif strategy == "RSI Mean Reversion":
        delta = data["Close"].diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / rsi_period, min_periods=rsi_period, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / rsi_period, min_periods=rsi_period, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        data["RSI"] = 100.0 - (100.0 / (1.0 + rs))
        sig = np.where(data["RSI"] < 30.0, 1.0, np.where(data["RSI"] > 70.0, 0.0, np.nan))
        data["Signal"] = pd.Series(sig, index=data.index).ffill().fillna(0.0)
    else:
        ma = data["Close"].rolling(bb_window).mean()
        sd = data["Close"].rolling(bb_window).std()
        data["BB_Upper"] = ma + 2.0 * sd
        data["BB_Lower"] = ma - 2.0 * sd
        sig = np.where(data["Close"] < data["BB_Lower"], 1.0, np.where(data["Close"] > data["BB_Upper"], 0.0, np.nan))
        data["Signal"] = pd.Series(sig, index=data.index).ffill().fillna(0.0)

    data["Position"] = data["Signal"].shift(1).fillna(0.0)
    data["Trade_Change"] = data["Position"].diff().abs().fillna(0.0)
    cost_rate = fee_bps / 10000.0
    data["Transaction_Cost"] = data["Trade_Change"] * cost_rate
    data["Strategy_Return"] = (data["Position"] * data["Asset_Return"]) - data["Transaction_Cost"]

    data["Strategy_Equity"] = initial_capital * (1.0 + data["Strategy_Return"]).cumprod()
    data["BuyHold_Equity"] = initial_capital * (1.0 + data["Asset_Return"]).cumprod()

    rolling_peak = data["Strategy_Equity"].cummax()
    data["Drawdown_Pct"] = ((data["Strategy_Equity"] - rolling_peak) / rolling_peak) * 100.0

    cal_days = max((data.index[-1] - data.index[0]).days, 1)
    years = cal_days / 365.25
    final_eq = float(data["Strategy_Equity"].iloc[-1])
    total_ret_pct = ((final_eq / initial_capital) - 1.0) * 100.0
    cagr_pct = (((final_eq / initial_capital) ** (1.0 / years)) - 1.0) * 100.0 if final_eq > 0 else -100.0

    rf_daily = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    excess_ret = data["Strategy_Return"] - rf_daily
    daily_std = float(data["Strategy_Return"].std(ddof=1))
    sharpe = (float(excess_ret.mean()) / daily_std) * np.sqrt(252.0) if daily_std > 1e-8 else 0.0

    downside = excess_ret[excess_ret < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sortino = (float(excess_ret.mean()) / downside_std) * np.sqrt(252.0) if downside_std > 1e-8 else 0.0

    pos_diff = data["Position"].diff().fillna(0.0)
    entries = data.index[pos_diff == 1.0].tolist()
    exits = data.index[pos_diff == -1.0].tolist()
    if len(entries) > len(exits):
        exits.append(data.index[-1])

    trade_returns = [
        (float(data.loc[ext, "Strategy_Equity"]) / float(data.loc[ent, "Strategy_Equity"])) - 1.0
        for ent, ext in zip(entries, exits)
    ]
    total_trades = len(trade_returns)
    win_rate_pct = (sum(1 for r in trade_returns if r > 0) / total_trades * 100.0) if total_trades > 0 else 0.0
    total_fees_paid = float((data["Transaction_Cost"] * data["Strategy_Equity"].shift(1).fillna(initial_capital)).sum())

    metrics = dict(
        final_eq=round(final_eq, 2),
        total_ret=round(total_ret_pct, 2),
        cagr=round(cagr_pct, 2),
        sharpe=round(sharpe, 2),
        sortino=round(sortino, 2),
        max_dd=round(float(data["Drawdown_Pct"].min()), 2),
        trades=total_trades,
        win_rate=round(win_rate_pct, 2),
        fees=round(total_fees_paid, 2),
    )
    return data, metrics


def compare_with_nifty50(bt_df: pd.DataFrame, bench_df: pd.DataFrame, initial_capital: float, risk_free_rate: float = 0.065):
    aligned = bench_df[["Close"]].reindex(bt_df.index).ffill().bfill()
    bench_ret = aligned["Close"].pct_change().fillna(0.0)
    bench_equity = initial_capital * (1.0 + bench_ret).cumprod()

    cal_days = max((bt_df.index[-1] - bt_df.index[0]).days, 1)
    years = cal_days / 365.25
    strat_final = float(bt_df["Strategy_Equity"].iloc[-1])
    bench_final = float(bench_equity.iloc[-1])

    strat_cagr = (((strat_final / initial_capital) ** (1.0 / years)) - 1.0) * 100.0
    bench_cagr = (((bench_final / initial_capital) ** (1.0 / years)) - 1.0) * 100.0

    rf_daily = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    strat_std = float(bt_df["Strategy_Return"].std(ddof=1))
    bench_std = float(bench_ret.std(ddof=1))

    strat_sharpe = ((float(bt_df["Strategy_Return"].mean()) - rf_daily) / strat_std * np.sqrt(252.0)) if strat_std > 1e-8 else 0.0
    bench_sharpe = ((float(bench_ret.mean()) - rf_daily) / bench_std * np.sqrt(252.0)) if bench_std > 1e-8 else 0.0

    bench_dd = float(((bench_equity - bench_equity.cummax()) / bench_equity.cummax() * 100.0).min())
    strat_dd = float(bt_df["Drawdown_Pct"].min())

    cov_matrix = np.cov(bt_df["Strategy_Return"], bench_ret)
    var_b = float(np.var(bench_ret, ddof=1))
    beta = float(cov_matrix[0, 1] / var_b) if var_b > 1e-10 else 0.0
    alpha_pct = strat_cagr - (risk_free_rate * 100.0 + beta * (bench_cagr - risk_free_rate * 100.0))

    comp_df = pd.DataFrame(
        [
            ["Final Portfolio Value", f"{strat_final:,.2f}", f"{bench_final:,.2f}"],
            ["Total Return (%)", f"{((strat_final / initial_capital) - 1) * 100:.2f}%", f"{((bench_final / initial_capital) - 1) * 100:.2f}%"],
            ["CAGR (%)", f"{strat_cagr:.2f}%", f"{bench_cagr:.2f}%"],
            ["Sharpe Ratio", f"{strat_sharpe:.2f}", f"{bench_sharpe:.2f}"],
            ["Max Drawdown (%)", f"{strat_dd:.2f}%", f"{bench_dd:.2f}%"],
        ],
        columns=["Metric", "Your Strategy", "NIFTY 50 (^NSEI)"],
    )
    return bench_equity, comp_df, dict(alpha=round(alpha_pct, 2), beta=round(beta, 2))


def run_monte_carlo_gbm(daily_returns: pd.Series, initial_capital: float = 100000.0, days: int = 252, simulations: int = 10000):
    rng = np.random.default_rng(42)
    clean_ret = daily_returns.dropna()
    mu = float(clean_ret.mean())
    sigma = float(clean_ret.std(ddof=1))

    drift = mu - 0.5 * (sigma**2)
    shocks = rng.standard_normal((days, simulations))
    paths = initial_capital * np.exp(np.cumsum(drift + sigma * shocks, axis=0))

    ending_values = paths[-1, :]
    p1 = float(np.percentile(ending_values, 1))
    p5 = float(np.percentile(ending_values, 5))
    p50 = float(np.percentile(ending_values, 50))
    p95 = float(np.percentile(ending_values, 95))

    var_95 = max(initial_capital - p5, 0.0)
    var_99 = max(initial_capital - p1, 0.0)
    tail_95 = initial_capital - ending_values[ending_values <= p5]
    cvar_95 = max(float(tail_95.mean()) if len(tail_95) > 0 else var_95, 0.0)
    prob_profit = round(float((ending_values > initial_capital).mean() * 100.0), 2)

    stats = dict(
        var_95=round(var_95, 2),
        cvar_95=round(cvar_95, 2),
        var_99=round(var_99, 2),
        median=round(p50, 2),
        bull_95=round(p95, 2),
        prob_profit=prob_profit,
    )
    return paths, stats


@st.cache_data(ttl=3600, show_spinner=False)
def optimize_portfolio(tickers: tuple[str, ...], period: str = "3y", risk_free_rate: float = 0.065):
    if len(tickers) < 2:
        raise ValueError("Select at least 2 tickers.")
    price_dict = dict()
    for t in tickers:
        df_t, _ = fetch_market_data(t, period=period)
        if not df_t.empty:
            price_dict[t] = df_t["Close"]
    prices = pd.DataFrame(price_dict).dropna()
    valid_tickers = list(prices.columns)
    if len(valid_tickers) < 2:
