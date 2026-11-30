import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_market_data(ticker: str, period: str = "3y") -> pd.DataFrame:
    """Fetches clean OHLCV historical data from Yahoo Finance with MultiIndex normalization."""
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[~df.index.duplicated(keep="first")].sort_index().dropna(subset=["Close"])
        return df
    except Exception:
        return pd.DataFrame()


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
    """
    Vectorized backtesting engine with:
    - Zero look-ahead bias (1-day signal shift)
    - Transaction cost / brokerage & STT slippage deduction (bps)
    - Exact calendar-year CAGR & excess-return Sharpe / Sortino Ratios
    - Round-trip closed trade Win Rate
    """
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

    # 1-day shift eliminates look-ahead bias
    data["Position"] = data["Signal"].shift(1).fillna(0.0)
    data["Trade_Change"] = data["Position"].diff().abs().fillna(0.0)

    # Transaction costs deducted on every entry and exit
    cost_rate = fee_bps / 10000.0
    data["Transaction_Cost"] = data["Trade_Change"] * cost_rate
    data["Strategy_Return"] = (data["Position"] * data["Asset_Return"]) - data["Transaction_Cost"]

    # Cumulative Equity Curves
    data["Strategy_Equity"] = initial_capital * (1.0 + data["Strategy_Return"]).cumprod()
    data["BuyHold_Equity"] = initial_capital * (1.0 + data["Asset_Return"]).cumprod()

    # Underwater Drawdown
    rolling_peak = data["Strategy_Equity"].cummax()
    data["Drawdown_Pct"] = ((data["Strategy_Equity"] - rolling_peak) / rolling_peak) * 100.0

    # Exact Calendar-Year CAGR
    cal_days = max((data.index[-1] - data.index[0]).days, 1)
    years = cal_days / 365.25
    final_eq = float(data["Strategy_Equity"].iloc[-1])
    total_ret_pct = ((final_eq / initial_capital) - 1.0) * 100.0
    cagr_pct = (((final_eq / initial_capital) ** (1.0 / years)) - 1.0) * 100.0 if final_eq > 0 else -100.0

    # Excess-Return Annualized Sharpe Ratio
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    excess_ret = data["Strategy_Return"] - rf_daily
    daily_std = float(data["Strategy_Return"].std(ddof=1))
    sharpe = (float(excess_ret.mean()) / daily_std) * np.sqrt(252.0) if daily_std > 1e-8 else 0.0

    # Sortino Ratio
    downside = excess_ret[excess_ret < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sortino = (float(excess_ret.mean()) / downside_std) * np.sqrt(252.0) if downside_std > 1e-8 else 0.0

    max_dd_pct = float(data["Drawdown_Pct"].min())

    # Round-Trip Closed Trade Metrics
    pos_diff = data["Position"].diff().fillna(0.0)
    entries = data.index[pos_diff == 1.0].tolist()
    exits = data.index[pos_diff == -1.0].tolist()
    if len(entries) > len(exits):
        exits.append(data.index[-1])

    trade_returns = []
    for ent, ext in zip(entries, exits):
        eq_ent = float(data.loc[ent, "Strategy_Equity"])
        eq_ext = float(data.loc[ext, "Strategy_Equity"])
        trade_returns.append((eq_ext / eq_ent) - 1.0)

    total_trades = len(trade_returns)
    win_rate_pct = (sum(1 for r in trade_returns if r > 0) / total_trades * 100.0) if total_trades > 0 else 0.0
    total_fees_paid = float((data["Transaction_Cost"] * data["Strategy_Equity"].shift(1).fillna(initial_capital)).sum())

    metrics = {
        "Final Equity": round(final_eq, 2),
        "Total Return (%)": round(total_ret_pct, 2),
        "CAGR (%)": round(cagr_pct, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Sortino Ratio": round(sortino, 2),
        "Max Drawdown (%)": round(max_dd_pct, 2),
        "Total Trades": total_trades,
        "Win Rate (%)": round(win_rate_pct, 2),
        "Total Fees Paid": round(total_fees_paid, 2),
    }
    return data, metrics


def compare_with_nifty50(
    bt_df: pd.DataFrame, bench_df: pd.DataFrame, initial_capital: float, risk_free_rate: float = 0.065
) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Aligns strategy dates with NIFTY 50 (^NSEI) and computes Jensen's Alpha, CAPM Beta, and comparative metrics."""
    if bench_df is None or bench_df.empty:
        bench_equity = pd.Series(initial_capital, index=bt_df.index)
        comp_df = pd.DataFrame({"Metric": ["Benchmark Unavailable"], "Your Strategy": ["-"], "NIFTY 50 (^NSEI)": ["-"]})
        return bench_equity, comp_df, {"Alpha (%)": 0.0, "Beta": 0.0}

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

    comp_df = pd.DataFrame({
        "Metric": ["Final Portfolio Value", "Total Return (%)", "CAGR (%)", "Sharpe Ratio", "Max Drawdown (%)"],
        "Your Strategy": [
            f"{strat_final:,.2f}",
            f"{((strat_final / initial_capital) - 1) * 100:.2f}%",
            f"{strat_cagr:.2f}%",
            f"{strat_sharpe:.2f}",
            f"{strat_dd:.2f}%",
        ],
        "NIFTY 50 (^NSEI)": [
            f"{bench_final:,.2f}",
            f"{((bench_final / initial_capital) - 1) * 100:.2f}%",
            f"{bench_cagr:.2f}%",
            f"{bench_sharpe:.2f}",
            f"{bench_dd:.2f}%",
        ],
    })
    alpha_beta = {"Alpha (%)": round(alpha_pct, 2), "Beta": round(beta, 2)}
    return bench_equity, comp_df, alpha_beta


def run_monte_carlo_gbm(
    daily_returns: pd.Series,
    initial_capital: float = 100000.0,
    days: int = 252,
    simulations: int = 10000,
) -> tuple[np.ndarray, dict]:
    """
    Runs 10,000 Geometric Brownian Motion (GBM) forward simulations.
    Reports 95% & 99% Value-at-Risk (VaR) and Conditional VaR (Expected Shortfall).
    """
    rng = np.random.default_rng(42)
    clean_ret = daily_returns.dropna()
    mu = float(clean_ret.mean())
    sigma = float(clean_ret.std(ddof=1))

    drift = mu - 0.5 * (sigma ** 2)
    shocks = rng.standard_normal((days, simulations))
    log_returns = drift + sigma * shocks
    paths = initial_capital * np.exp(np.cumsum(log_returns, axis=0))

    ending_values = paths[-1, :]
    p1 = float(np.percentile(ending_values, 1))
    p5 = float(np.percentile(ending_values, 5))
    p50 = float(np.percentile(ending_values, 50))
    p95 = float(np.percentile(ending_values, 95))

    var_95 = max(initial_capital - p5, 0.0)
    var_99 = max(initial_capital - p1, 0.0)

    tail_95 = initial_capital - ending_values[ending_values <= p5]
    cvar_95 = max(float(tail_95.mean()) if len(tail_95) > 0 else var_95, 0.0)

    tail_99 = initial_capital - ending_values[ending_values <= p1]
    cvar_99 = max(float(tail_99.mean()) if len(tail_99) > 0 else var_99, 0.0)

    prob_profit = float((ending_values > initial_capital).mean() * 100.0)

