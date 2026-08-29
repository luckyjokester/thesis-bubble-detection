import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from joblib import Parallel, delayed
from tqdm import tqdm # <--- NEW: Progress Bar Library
import warnings
import time

warnings.filterwarnings("ignore")

def _calculate_rolling_gsadf_t(series, t, min_window, max_window, stride=5):
    """
    INNER LOOP: Added 'stride' parameter to skip overlapping days and reduce 
    computational load by 80% without losing macro-level accuracy.
    """
    lookback_start = max(0, t - max_window)
    window_data = series.iloc[lookback_start:t]
    
    adf_stats = []
    local_length = len(window_data)
    
    # 🚀 OPTIMIZATION: Jump by 'stride' (e.g., 5 days) instead of 1 day
    for t1 in range(0, local_length - min_window + 1, stride):
        sub_window = window_data.iloc[t1:]
        try:
            stat = adfuller(sub_window, regression='c', autolag='AIC')[0]
            adf_stats.append(stat)
        except:
            continue
            
    return np.max(adf_stats) if adf_stats else np.nan

def generate_rolling_gsadf_signals(series, min_window, max_window, stride=5, n_jobs=-1):
    print(f"🚀 Initializing OPTIMIZED 30-Year Rolling Engine...")
    print(f"Total Days: {len(series)} | Max Look-back: {max_window} | Stride: {stride} days")
    
    start_time = time.time()
    
    # 🚀 OPTIMIZATION: Wrapped the loop in tqdm for a visual progress bar
    results = Parallel(n_jobs=n_jobs)(
        delayed(_calculate_rolling_gsadf_t)(series, t, min_window, max_window, stride) 
        for t in tqdm(range(min_window, len(series) + 1), desc="Processing Days")
    )
    
    end_time = time.time()
    print(f"\n✅ Engine complete in {(end_time - start_time) / 60:.2f} minutes.")
    
    dates = series.index[min_window-1:]
    return pd.Series(results, index=dates)

# --- Execution Block ---
if __name__ == "__main__":
    FILE_PATH = 'thesis_data_1995_2026-01-11.csv'
    TICKER = 'ORCL'
    
    print(f"Loading {TICKER} data from 1995 to Present...")
    df = pd.read_csv(FILE_PATH, index_col='Date', parse_dates=True)
    orcl_data = df[TICKER].dropna()
    
    MIN_WINDOW = 125   
    MAX_WINDOW = 1250  
    STRIDE = 1 
    CV_95 = 1.595 
    
    # Run Engine with Progress Bar
    gsadf_sequence_30yr = generate_rolling_gsadf_signals(orcl_data, MIN_WINDOW, MAX_WINDOW, STRIDE)
    
    # Save to CSV
    gsadf_sequence_30yr.to_csv('gsadf_orcl_30years.csv', header=['GSADF_Stat'])
    print("💾 SUCCESS: 30-Year signals saved to 'gsadf_orcl_30years.csv'")
    
    # Master Visualization
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax1 = plt.subplots(figsize=(16, 8))

    color = 'tab:blue'
    ax1.set_xlabel('Date', fontweight='bold')
    ax1.set_ylabel('ORCL Close Price (USD) - Log Scale', color=color, fontweight='bold')
    ax1.set_yscale('log') 
    ax1.plot(orcl_data.index[MIN_WINDOW-1:], orcl_data.iloc[MIN_WINDOW-1:], color=color, label='ORCL Price')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('Rolling GSADF Statistic', color=color, fontweight='bold')  
    ax2.plot(gsadf_sequence_30yr.index, gsadf_sequence_30yr, color=color, alpha=0.6, linewidth=1, label='GSADF Stat')
    ax2.tick_params(axis='y', labelcolor=color)
    
    ax2.axhline(y=CV_95, color='black', linestyle='--', linewidth=2, label=f'95% Critical Value ({CV_95})')

    ax2.fill_between(gsadf_sequence_30yr.index, gsadf_sequence_30yr, CV_95, 
                     where=(gsadf_sequence_30yr > CV_95), 
                     color='red', alpha=0.4, label='Explosive Regime (Bubble)')

    plt.title(f'Master Thesis Analysis: 30-Year Explosive Regime Detection in {TICKER}', fontsize=16, fontweight='bold')
    fig.legend(loc="upper left", bbox_to_anchor=(0.1,0.9))
    fig.tight_layout()  
    plt.show()