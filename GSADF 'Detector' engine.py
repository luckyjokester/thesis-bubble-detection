import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
import warnings

# Suppress statsmodels warnings for cleaner output during recursive loops
warnings.filterwarnings("ignore")

def load_and_filter_data(filepath, ticker, start_date, end_date):
    """Loads CSV and filters for specific ticker and date range."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
    
    # Isolate the target asset and timeframe
    series = df.loc[start_date:end_date, ticker].dropna()
    print(f"Data filtered. Total observations for {ticker}: {len(series)}")
    return series

def forward_recursive_adf(series, min_window=100):
    """
    Computes the Forward Recursive ADF test statistic.
    This expands the window by 1 observation at a time, anchoring the start date.
    """
    print(f"Initializing Recursive ADF Engine (Min Window: {min_window} days)...")
    adf_stats = []
    dates = []
    
    # Loop from the minimum window size up to the total length of the series
    for t in range(min_window, len(series)):
        # Define the expanding window slice [0 to t]
        window_data = series.iloc[:t]
        
        # Run standard ADF (regression with a constant, 'c')
        # We extract the test statistic (index 0 of the adfuller output)
        try:
            adf_stat = adfuller(window_data, regression='c', autolag='AIC')[0]
        except:
            adf_stat = np.nan # Handle rare cases of convergence failure
            
        adf_stats.append(adf_stat)
        dates.append(series.index[t-1])
        
    print("Engine execution complete. Let's look for explosive behavior!")
    return pd.Series(adf_stats, index=dates)

# --- Execution Block ---
if __name__ == "__main__":
    # 1. Setup
    FILE_PATH = 'thesis_data_1995_2026-01-11.csv'
    TICKER = 'ORCL'
    START_DATE = '1998-01-01'
    END_DATE = '2002-12-31'
    MIN_WINDOW = 125 # Roughly 6 months of trading days
    
    # 2. Process
    orcl_data = load_and_filter_data(FILE_PATH, TICKER, START_DATE, END_DATE)
    adf_sequence = forward_recursive_adf(orcl_data, min_window=MIN_WINDOW)
    
    # 3. Benchmark-Quality Visualization (Aligned with Roussel & Roche standard)
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax1 = plt.subplots(figsize=(14, 7))

    # Plot 1: ORCL Price
    color = 'tab:blue'
    ax1.set_xlabel('Date', fontweight='bold')
    ax1.set_ylabel('ORCL Close Price (USD)', color=color, fontweight='bold')
    ax1.plot(orcl_data.index[MIN_WINDOW:], orcl_data.iloc[MIN_WINDOW:], color=color, label='ORCL Price')
    ax1.tick_params(axis='y', labelcolor=color)

    # Plot 2: ADF Test Statistic
    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('Recursive ADF Statistic', color=color, fontweight='bold')  
    ax2.plot(adf_sequence.index, adf_sequence, color=color, alpha=0.7, label='ADF Stat')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Add a baseline indicating standard critical thresholds (approximate for right-tail)
    ax2.axhline(y=1.5, color='black', linestyle='--', linewidth=1.5, label='Approx. Right-Tail Critical Value')

    # Formatting
    plt.title(f'Phase 1 Bubble Detection: {TICKER} (Dot-Com Era)', fontsize=14, fontweight='bold')
    fig.tight_layout()  
    plt.show()