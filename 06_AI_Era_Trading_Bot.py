import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

def run_upgraded_backtest(orcl_prices, gspc_prices, gsadf_signals, cv_entry, cv_exit):
    """Executes the Hysteresis & Trend Filter Strategy."""
    df = pd.DataFrame({
        'ORCL': orcl_prices,
        'GSPC': gspc_prices,
        'GSADF': gsadf_signals
    }).dropna()
    
    df['ORCL_Return'] = df['ORCL'].pct_change()
    df['GSPC_Return'] = df['GSPC'].pct_change()
    
    # Hysteresis Logic
    conditions = [df['GSADF'] > cv_entry, df['GSADF'] < cv_exit]
    choices = [1, 0]
    df['Signal'] = np.select(conditions, choices, default=np.nan)
    df['Signal'] = df['Signal'].ffill().fillna(0) 
    
    # Shift to prevent look-ahead bias
    df['Position'] = df['Signal'].shift(1)
    
    # Trend Filter (200-day MA on S&P 500)
    df['GSPC_200MA'] = df['GSPC'].rolling(window=200).mean()
    
    # Return Logic
    df['Strategy_Return'] = np.where(
        df['Position'] == 1, df['ORCL_Return'],
        np.where(df['GSPC'] > df['GSPC_200MA'], df['GSPC_Return'], 0.0)
    )
    
    # Cumulative Returns
    df['Cum_ORCL'] = (1 + df['ORCL_Return']).cumprod()
    df['Cum_GSPC'] = (1 + df['GSPC_Return']).cumprod()
    df['Cum_Strategy'] = (1 + df['Strategy_Return']).cumprod()
    
    return df.dropna()

def calculate_metrics(df):
    total_return = (df['Cum_Strategy'].iloc[-1] - 1) * 100
    buy_hold_orcl = (df['Cum_ORCL'].iloc[-1] - 1) * 100
    buy_hold_gspc = (df['Cum_GSPC'].iloc[-1] - 1) * 100
    
    print("\n" + "="*40)
    print("🤖 AI ERA BACKTEST (2020 - PRESENT)")
    print("="*40)
    print(f"Strategy Total Return:  {total_return:>8.2f}%")
    print(f"Buy & Hold ORCL:        {buy_hold_orcl:>8.2f}%")
    print(f"Buy & Hold S&P 500:     {buy_hold_gspc:>8.2f}%")
    print("="*40)
    return total_return

# --- Execution Block ---
if __name__ == "__main__":
    # 1. Setup Data Paths
    FILE_PATH = 'thesis_data_1995_2026-01-11.csv'
    GSADF_FILE = 'gsadf_orcl_30years.csv' 
    
    # 🎯 FOCUSING ON THE MODERN ERA (Post-Covid & AI Boom)
    START_DATE = '2020-01-01'
    # We let it run to the end of your dataset
    
    # Validated Critical Values
    CV_ENTRY = 1.595 
    CV_EXIT = 1.306  
    
    # Load raw price data
    print("Loading datasets...")
    full_data = pd.read_csv(FILE_PATH, index_col='Date', parse_dates=True)
    orcl_data = full_data.loc[START_DATE:, 'ORCL']
    gspc_data = full_data.loc[START_DATE:, '^GSPC']
    
    # Load pre-calculated signals instantly
    gsadf_df = pd.read_csv(GSADF_FILE, index_col='Date', parse_dates=True)
    # Ensure index is sorted just in case
    gsadf_df = gsadf_df.sort_index()
    # Slice the signals for the modern era
    gsadf_sequence = gsadf_df.loc[START_DATE:, 'GSADF_Stat']
    
    # Run Bot
    results_df = run_upgraded_backtest(orcl_data, gspc_data, gsadf_sequence, CV_ENTRY, CV_EXIT)
    metrics = calculate_metrics(results_df)
    
    # Visualization
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(14, 7))
    
    ax.plot(results_df.index, results_df['Cum_Strategy'], label='Bot Strategy (Hysteresis)', color='tab:green', linewidth=2.5)
    ax.plot(results_df.index, results_df['Cum_ORCL'], label='Buy & Hold ORCL', color='tab:blue', alpha=0.6)
    ax.plot(results_df.index, results_df['Cum_GSPC'], label='Buy & Hold S&P 500', color='tab:orange', alpha=0.6)
    
    ax.fill_between(results_df.index, 0, results_df['Cum_Strategy'].max(), 
                    where=(results_df['Position'] == 1), 
                    color='tab:red', alpha=0.15, label='Capital in ORCL (AI Bubble)')
    
    ax.set_title('Phase 4 Backtest: Quantitative Trading During the AI Boom (2020-Present)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Cumulative Return (Growth of $1)', fontweight='bold')
    ax.set_xlabel('Date', fontweight='bold')
    ax.legend(loc='upper left')
    fig.tight_layout()
    plt.show()
    def calculate_drawdown(return_series):
        """Calculates the Maximum Drawdown of a cumulative return series."""
        roll_max = return_series.cummax()
        drawdown = return_series / roll_max - 1.0
        return drawdown.min() * 100

    dd_strategy = calculate_drawdown(results_df['Cum_Strategy'])
    dd_orcl = calculate_drawdown(results_df['Cum_ORCL'])
    dd_gspc = calculate_drawdown(results_df['Cum_GSPC'])

    print("\n" + "="*45)
    print("🛡️ RISK ANALYSIS (MAXIMUM DRAWDOWN)")
    print("="*45)
    print(f"Strategy Max Drawdown:    {dd_strategy:>8.2f}%")
    print(f"Buy & Hold ORCL Drawdown: {dd_orcl:>8.2f}%")
    print(f"Buy & Hold S&P 500:       {dd_gspc:>8.2f}%")
    print("="*45)