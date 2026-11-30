# quantlens
# 📈 QuantLens — Algorithmic Trading Backtester & Portfolio Risk Analyzer

**Live App:** https://quantlens-0707.streamlit.app/

QuantLens is an interactive quantitative finance dashboard built in Python for backtesting algorithmic trading strategies on Indian (NSE/BSE) and global equities, modeling downside tail risk with 10,000-path Monte Carlo simulations, and optimizing multi-asset allocations using Modern Portfolio Theory.

---

## ✨ Core Features

1. **Live Market Data & Stock Watchlist**
   - Fetches real-time and historical OHLCV market data via `yfinance` with automatic fallback resilience.
   - Tracks multiple stocks simultaneously with latest close prices, daily percentage changes, and 1-year returns.

2. **Vectorized Algorithmic Trading Strategies**
   - **SMA Crossover:** Fast vs. slow Simple Moving Average trend-following signals.
   - **RSI Mean Reversion:** Wilder's Relative Strength Index oversold/overbought execution.
   - **Bollinger Bands:** Volatility breakout and mean-reversion bands (±2σ).
   - Enforces next-day signal execution (zero look-ahead bias) and deducts customizable brokerage and slippage fees (bps).

3. **Institutional Risk Metrics & NIFTY 50 Benchmarking**
   - Evaluates Compound Annual Growth Rate (CAGR), Annualized Sharpe Ratio, Maximum Drawdown, Win Rate, and total transaction fees paid.
   - Benchmarks strategy performance side-by-side against the **NIFTY 50 (`^NSEI`)** index.

4. **10,000-Path Monte Carlo VaR Simulation**
   - Simulates 10,000 forward 1-year (252 trading days) equity trajectories using Geometric Brownian Motion (GBM).
   - Computes **95% Value at Risk (VaR)**, **95% Conditional VaR (Expected Shortfall)**, median terminal portfolio value, and probability of profit.

5. **Markowitz Portfolio Optimizer (SciPy SLSQP)**
   - Solves constrained quadratic optimization via `scipy.optimize.minimize` to find **Maximum Sharpe Ratio** and **Minimum Volatility** asset weights.
   - Plots the **Markowitz Efficient Frontier** across 4,000 simulated portfolios.

6. **Interactive Charts & Exportable Reports**
   - Built with dark-themed Plotly charts featuring buy/sell execution markers, equity curves, and underwater drawdown profiles.
   - Supports one-click downloads for full backtest ledgers (CSV), trade-by-trade P&L logs (CSV), and performance summaries (TXT).

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Data & Quantitative Math:** Pandas, NumPy, SciPy, yfinance
- **Visualization & Web App:** Plotly, Streamlit

---

## 📂 Project Structure

```text
quantlens/
├── streamlit_app.py     # Main Streamlit dashboard, backtesting engine, Monte Carlo & optimizer
├── requirements.txt     # Python dependencies (streamlit, yfinance, pandas, numpy, scipy, plotly)
└── README.md            # Project documentation
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com
cd quantlens

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run streamlit_app.py
```

---

## 📄 Resume Highlights

- Built **QuantLens**, a vectorized algorithmic backtesting and portfolio risk platform in Python (**Pandas, NumPy, SciPy**) simulating **10,000+ Monte Carlo VaR paths** and benchmarking technical strategies against **NIFTY 50**.
- Implemented realistic execution modeling with next-day signal shifting, brokerage/slippage deduction (bps), and constrained **SLSQP Efficient Frontier** optimization deployed on **Streamlit Cloud**.
