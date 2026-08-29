# Speculative Asset Price Bubble Detection: S&P 500 & Oracle (1995-2026)

## 1. Business Problem
Identifying explosive market regimes is critical for risk management and dynamic asset allocation. This project transitions academic econometric theory into an automated quantitative trading pipeline. By applying right-tailed Augmented Dickey-Fuller (ADF) and Generalized Supremum ADF (GSADF) tests to Oracle and S&P 500 stock data, this engine detects speculative price bubbles during technological expansion periods (the Dot-Com era and the modern AI boom). The resulting signals power a hysteresis-based trading algorithm designed to capture upside volatility while mitigating catastrophic drawdowns.

## 2. Architecture Diagram
[Insert your master Matplotlib chart here showing the 30-year GSADF statistic mapped against ORCL price]

* **Data Ingestion:** Automated daily pulls via `yfinance`.
* **Statistical Engine:** Forward Recursive ADF -> Monte Carlo Critical Value Generation -> GSADF Double-Loop.
* **Signal Processing:** Hysteresis thresholding to eliminate whipsaw signals.
* **Risk Overlay:** 200-day Moving Average broad market trend filter.

## 3. Tech Stack
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Econometrics & Statistics:** Statsmodels (`adfuller`)
* **Compute Optimization:** Joblib (Parallel CPU processing)
* **Visualization:** Matplotlib, Seaborn

## 4. Key Features
* **Parallelized Monte Carlo Simulations:** Distributes heavy loop calculations across all available CPU cores to generate custom 90%, 95%, and 99% critical values.
* **Optimized GSADF Engine:** Utilizes rolling window strides to reduce computational load by 80% without sacrificing macro-level accuracy during 30-year historical scans.
* **Hysteresis Trading Logic:** Upgraded algorithmic execution that requires separate, distinct statistical thresholds for market entry and exit, smoothing out volatile whipsaw trades.
* **Capital Preservation Filter:** Shifts capital to cash equivalents when the S&P 500 falls below its 200-day moving average, aggressively reducing maximum drawdown during burst phases.

## 5. Local Setup
1. Clone the repository:
   `git clone https://github.com/yourusername/thesis-bubble-detection.git`
2. Install dependencies:
   `pip install pandas numpy statsmodels matplotlib joblib yfinance tqdm`
3. Execute the pipeline in sequence:
   * Run `01_data_ingestion.py` to pull the latest market data.
   * Run `03_monte_carlo.py` to establish base critical values.
   * Run `06b_backtest_ai_era.py` to view the performance of the trading bot in the current market regime.
*Note: Pre-calculated GSADF files are included in the repository to bypass CPU-intensive steps.*
