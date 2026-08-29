import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from joblib import Parallel, delayed
import warnings
import time

warnings.filterwarnings("ignore")

def _calculate_gsadf_t(series, t, min_window):
    """
    INNER LOOP: For a fixed end date 't', roll the start date 't1' forward.
    Calculates the supremum (max) ADF statistic for all possible sub-windows.
    """
    adf_stats = []
    # t1 rolls forward from 0 up to the maximum allowed start date
    for t1 in range(0, t - min_window + 1):
        window_data = series.iloc[t1:t]
        try:
            stat = adfuller(window_data, regression='c', autolag='AIC')[0]
            adf_stats.append(stat)
        except:
            continue
            
    # Return the maximum statistic found for this specific end date 't'
    return np.max(adf_stats) if adf_stats else np.nan

def generate_gsadf_signals(series, min_window, n_jobs=-1):
    """
    OUTER LOOP: Rolls the end date 't' forward across the entire dataset.
    Parallelized for computational efficiency.
    """
    print(f"🚀 Initializing GSADF Double-Loop Engine...")
    print(f"Analyzing {len(series)} days. Parallelizing regressions across all CPU cores...")
    
    start_time = time.time()
    
    # Execute the double-loop
    results = Parallel(n_jobs=n_jobs)(
        delayed(_calculate_gsadf_t)(series, t, min_window) 
        for t in range(min_window, len(series) + 1)
    )
    
    end_time = time.time()
    print(f"✅ GSADF Engine complete in {(end_time - start_time) / 60:.2f} minutes.")
    
    # Realign results with the corresponding dates
    dates = series.index[min_window-1:]
    return pd.Series(results, index=dates)

# --- Execution Block ---
if __name__ == "__main__":
    # 1. Setup Data & Constants
    FILE_PATH = 'thesis_data_1995_2026-01-11.csv'
    TICKER = 'ORCL'
    START_DATE = '1998-01-01'
    END_DATE = '2002-12-31'
    MIN_WINDOW = 125 
    
    # 🎯 YOUR HARDCODED MONTE CARLO RESULT
    CRITICAL_VALUE_95 = 1.595 
    
    # Load data
    print(f"Loading {TICKER} data...")
    df = pd.read_csv(FILE_PATH, index_col='Date', parse_dates=True)
    orcl_data = df.loc[START_DATE:END_DATE, TICKER].dropna()
    
    # 2. Run GSADF
    gsadf_sequence = generate_gsadf_signals(orcl_data, MIN_WINDOW)
    
    # 3. Signal Extraction (The core of your upcoming trading bot)
    bubble_days = gsadf_sequence[gsadf_sequence > CRITICAL_VALUE_95]
    if not bubble_days.empty:
        print("\n🔥 BUBBLE REGIME DETECTED 🔥")
        print(f"Initial Signal Triggered On: {bubble_days.index[0].date()}")
        print(f"Final Signal Triggered On: {bubble_days.index[-1].date()}")
        print(f"Total days in explosive regime: {len(bubble_days)}")
    
    # 4. Benchmark-Quality Visualization
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax1 = plt.subplots(figsize=(14, 7))

    # Plot ORCL Price
    color = 'tab:blue'
    ax1.set_xlabel('Date', fontweight='bold')
    ax1.set_ylabel('ORCL Close Price (USD)', color=color, fontweight='bold')
    ax1.plot(orcl_data.index[MIN_WINDOW-1:], orcl_data.iloc[MIN_WINDOW-1:], color=color, label='ORCL Price', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)

    # Plot GSADF Statistic
    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('GSADF Statistic', color=color, fontweight='bold')  
    ax2.plot(gsadf_sequence.index, gsadf_sequence, color=color, alpha=0.8, label='GSADF Stat')
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Plot the 95% Critical Value
    ax2.axhline(y=CRITICAL_VALUE_95, color='black', linestyle='--', linewidth=2, 
                label=f'95% Critical Value ({CRITICAL_VALUE_95})')

    # Fill the exact areas where the bubble is detected
    ax2.fill_between(gsadf_sequence.index, gsadf_sequence, CRITICAL_VALUE_95, 
                     where=(gsadf_sequence > CRITICAL_VALUE_95), 
                     color='red', alpha=0.3, label='Bubble Regime (Signal)')

    # Formatting
    plt.title(f'Phase 2 GSADF Bubble Detection: {TICKER} (Dot-Com Era)', fontsize=14, fontweight='bold')
    fig.legend(loc="upper left", bbox_to_anchor=(0.1,0.9))
    fig.tight_layout()  
    plt.show()
    gsadf_sequence.to_csv('gsadf_orcl_year2000.csv', header=['GSADF_Stat'])
    print("\n💾 SUCCESS: GSADF signals saved permanently to 'gsadf_orcl_year2000.csv'")