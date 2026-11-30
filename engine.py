import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize


def fetch_market_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df


def run_strategy_backtest(
    df: pd.DataFrame,
    strategy: str = "SMA Crossover",
    short_win: int = 20,
    long_win: int = 50,
    rsi_period: int = 14,
    bb_window: int = 20,
    initial_capital: float = 100000.0,
) -> tuple[pd.DataFrame, dict]:
    data = df.copy()
    data["Asset_Return"] = data["Close"].pct_change().fillna(0.0)

    if strategy == "SMA Crossover":
        data["SMA_Short"] = data["Close"].rolling(short_win).mean()
        data["SMA_Long"] = data["Close"].rolling(long_win).mean()
        data["Signal"] = np.where(data["SMA_Short"] > data["SMA_Long"], 1.0, 0.0)
    elif strategy == "RSI Mean Reversion":
        delta = data["Close"].diff()
        gain = delta.clip(lower=0).rolling(rsi_period).mean()
        loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        data["RSI"] = 100 - (100 / (1 + rs))
        sig = np.where(data["RSI"] < 30, 1.0, np.where(data["RSI"] > 70, 0.0, np.nan))
        data["Signal"] = pd.Series(sig, index=data.index).ffill().fillna(0.0)
    else:  # Bollinger Bands Breakout/Reversion
        ma = data["Close"].rolling(bb_window).mean()
        sd = data["Close"].rolling(bb_window).std()
        data["BB_Upper"] = ma + 2 * sd
        data["BB_Lower"] = ma - 2 * sd
        sig = np.where(data["Close"] < data["BB_Lower"], 1.0, np.where(data["Close"] > data["BB_Upper"], 0.0, np.nan))
        data["Signal"] = pd.Series(sig, index=data.index).ffill().fillna(0.0)

    # Shift signal by 1 day to eliminate look-ahead bias
    data["Position"] = data["Signal"].shift(1).fillna(0.0)
    data["Strategy_Return"] = data["Position"] * data["Asset_Return"]

    # Equity curves
    data["Strategy_Equity"] = initial_capital * (1 + data["Strategy_Return"]).cumprod()
    data["BuyHold_Equity"] = initial_capital * (1 + data["Asset_Return"]).cumprod()

    # Drawdown series
    rolling_peak = data["Strategy_Equity"].cummax()
    data["Drawdown_Pct"] = ((data["Strategy_Equity"] - rolling_peak) / rolling_peak) * 100

    # Institutional Risk Metrics (252 trading days/year)
    n_days = max(len(data), 1)
    years = n_days / 252.0
    final_eq = float(data["Strategy_Equity"].iloc[-1])
    cagr = ((final_eq / initial_capital) ** (1 / max(years, 1e-6)) - 1) * 100

    daily_std = float(data["Strategy_Return"].std())
    sharpe = (float(data["Strategy_Return"].mean()) / daily_std * np.sqrt(252)) if daily_std > 1e-8 else 0.0
    max_dd = float(data["Drawdown_Pct"].min())

    active_days = data[data["Position"] > 0]
    win_rate = float((active_days["Strategy_Return"] > 0).mean() * 100) if len(active_days) > 0 else 0.0

    metrics = {
        "Final Equity": round(final_eq, 2),
        "Total Return (%)": round(((final_eq / initial_capital) - 1) * 100, 2),
        "CAGR (%)": round(cagr, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown (%)": round(max_dd, 2),
        "Win Rate (%)": round(win_rate, 2),
    }
    return data, metrics


def run_monte_carlo_var(
    daily_returns: pd.Series,
    initial_capital: float = 100000.0,
    days: int = 252,
    simulations: int = 1000,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(42)
    mu = float(daily_returns.mean())
    sigma = float(daily_returns.std())
    sim_returns = rng.normal(mu, sigma, size=(days, simulations))
    paths = initial_capital * np.cumprod(1 + sim_returns, axis=0)
    ending_values = paths[-1, :]
    var_95 = initial_capital - float(np.percentile(ending_values, 5))
    return paths, round(max(var_95, 0.0), 2)


def optimize_portfolio(tickers: list[str], period: str = "2y") -> tuple[pd.DataFrame, dict]:
    prices = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
    prices = prices.dropna()
    returns = prices.pct_change().dropna()

    mean_ret = returns.mean() * 252
    cov_mat = returns.cov() * 252
    n = len(prices.columns)

    def neg_sharpe(weights):
        p_ret = np.dot(weights, mean_ret)
        p_vol = np.sqrt(np.dot(weights.T, np.dot(cov_mat, weights)))
        return -(p_ret / max(p_vol, 1e-8))

    bounds = tuple((0.0, 1.0) for _ in range(n))
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    init_w = np.array([1.0 / n] * n)
    res = minimize(neg_sharpe, init_w, method="SLSQP", bounds=bounds, constraints=constraints)

    opt_w = res.x
    opt_ret = float(np.dot(opt_w, mean_ret)) * 100
    opt_vol = float(np.sqrt(np.dot(opt_w.T, np.dot(cov_mat, opt_w)))) * 100
    opt_sharpe = opt_ret / max(opt_vol, 1e-8)

    alloc_df = pd.DataFrame({
        "Ticker": prices.columns,
        "Optimal Weight (%)": np.round(opt_w * 100, 2),
        "Annualized Return (%)": np.round(mean_ret.values * 100, 2),
    })
    summary = {
        "Expected Annual Return (%)": round(opt_ret, 2),
        "Annualized Volatility (%)": round(opt_vol, 2),
        "Portfolio Sharpe Ratio": round(opt_sharpe, 2),
    }
    return alloc_df, summary
