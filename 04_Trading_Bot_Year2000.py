import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

def run_upgraded_backtest(orcl_prices, gspc_prices, gsadf_signals, cv_entry, cv_exit):
    print("🤖 Initializing Upgraded Trading Bot (Hysteresis & Trend Filter)...")
    
    df = pd.DataFrame({
        'ORCL': orcl_prices,
        'GSPC': gspc_prices,
        'GSADF': gsadf_signals
    }).dropna()
    
    df['ORCL_Return'] = df['ORCL'].pct_change()
    df['GSPC_Return'] = df['GSPC'].pct_change()
    
    # --- UPGRADE 1: Hysteresis (Smoothing the Whipsaw) ---
    # Entry when > 1.595, Exit when < 1.306
    conditions = [
        df['GSADF'] > cv_entry,
        df['GSADF'] < cv_exit
    ]
    choices = [1, 0]
    
    # np.select applies the conditions. If neither is met, it returns NaN.
    df['Signal'] = np.select(conditions, choices, default=np.nan)
    
    # Forward-fill (ffill) the NaN values. 
    # This means "keep doing whatever you were doing yesterday until explicitly told to change."
    df['Signal'] = df['Signal'].ffill().fillna(0) 
    
    # Shift to prevent look-ahead bias
    df['Position'] = df['Signal'].shift(1)
    
    # --- UPGRADE 2: Broad Market Trend Filter (Safe Haven) ---
    # Calculate 200-day Moving Average for the S&P 500
    df['GSPC_200MA'] = df['GSPC'].rolling(window=200).mean()
    
    # Create the final strategy return logic
    # If Position == 1: Hold ORCL
    # If Position == 0 AND GSPC > 200MA: Hold GSPC
    # If Position == 0 AND GSPC < 200MA: Hold Cash (0% return) to avoid market crashes
    
    df['Strategy_Return'] = np.where(
        df['Position'] == 1, df['ORCL_Return'],
        np.where(df['GSPC'] > df['GSPC_200MA'], df['GSPC_Return'], 0.0) # 0.0 represents holding Cash
    )
    
    # Calculate Cumulative Returns
    df['Cum_ORCL'] = (1 + df['ORCL_Return']).cumprod()
    df['Cum_GSPC'] = (1 + df['GSPC_Return']).cumprod()
    df['Cum_Strategy'] = (1 + df['Strategy_Return']).cumprod()
    
    return df.dropna()

def calculate_metrics(df):
    total_return = (df['Cum_Strategy'].iloc[-1] - 1) * 100
    buy_hold_orcl = (df['Cum_ORCL'].iloc[-1] - 1) * 100
    buy_hold_gspc = (df['Cum_GSPC'].iloc[-1] - 1) * 100
    
    print("\n" + "="*35)
    print("🚀 UPGRADED BACKTEST RESULTS")
    print("="*35)
    print(f"Strategy Total Return:  {total_return:>8.2f}%")
    print(f"Buy & Hold ORCL:        {buy_hold_orcl:>8.2f}%")
    print(f"Buy & Hold S&P 500:     {buy_hold_gspc:>8.2f}%")
    print("="*35)
    return total_return

# --- Execution Block ---
if __name__ == "__main__":
    FILE_PATH = 'thesis_data_1995_2026-01-11.csv'
    GSADF_FILE = 'gsadf_orcl_year2000.csv' 
    START_DATE = '1998-01-01'
    END_DATE = '2002-12-31'
    
    # Using your Monte Carlo results
    CV_ENTRY = 1.595 # 95% CV
    CV_EXIT = 1.306  # 90% CV
    
    full_data = pd.read_csv(FILE_PATH, index_col='Date', parse_dates=True)
    orcl_data = full_data.loc[START_DATE:END_DATE, 'ORCL']
    gspc_data = full_data.loc[START_DATE:END_DATE, '^GSPC']
    
    gsadf_df = pd.read_csv(GSADF_FILE, index_col='Date', parse_dates=True)
    gsadf_sequence = gsadf_df['GSADF_Stat'] 
    
    # Run the upgraded Bot
    results_df = run_upgraded_backtest(orcl_data, gspc_data, gsadf_sequence, CV_ENTRY, CV_EXIT)
    metrics = calculate_metrics(results_df)
    
    # Visualization
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(14, 7))
    
    ax.plot(results_df.index, results_df['Cum_Strategy'], label='Bot Strategy (Upgraded)', color='tab:green', linewidth=2.5)
    ax.plot(results_df.index, results_df['Cum_ORCL'], label='Buy & Hold ORCL', color='tab:blue', alpha=0.6)
    ax.plot(results_df.index, results_df['Cum_GSPC'], label='Buy & Hold S&P 500', color='tab:orange', alpha=0.6)
    
    ax.fill_between(results_df.index, 0, results_df['Cum_Strategy'].max(), 
                    where=(results_df['Position'] == 1), 
                    color='tab:red', alpha=0.1, label='Holding ORCL')
    
    ax.set_title('Phase 3 Backtest: Hysteresis Algorithm & Trend Filter', fontsize=14, fontweight='bold')
    ax.set_ylabel('Cumulative Return (Growth of $1)', fontweight='bold')
    ax.set_xlabel('Date', fontweight='bold')
    ax.legend(loc='upper left')
    fig.tight_layout()
    plt.show()