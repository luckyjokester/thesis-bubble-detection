import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
import os  # <--- New library to handle folder paths
from datetime import datetime

# 1. Setup Paths & Dates
# Get the folder where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Define the filename
today = datetime.now().strftime('%Y-%m-%d')
filename = f'thesis_data_1995_{today}.csv'

# Create the full path (Folder + Filename)
full_file_path = os.path.join(script_dir, filename)

tickers = ['^GSPC', 'ORCL']
start_date = '1995-01-01'

print(f"🚀 Fetching data from {start_date} to {today}...")

# 2. Download Data
try:
    data = yf.download(tickers, start=start_date, end=today, auto_adjust=True)['Close']
    
    # Drop missing values
    data = data.dropna()
    
    # 3. Save to the SPECIFIC folder
    data.to_csv(full_file_path)
    
    print("-" * 30)
    print(f"✅ SUCCESS! Data saved to:")
    print(f"📂 {full_file_path}")
    print(f"📊 Total Rows: {len(data)}")
    print("-" * 30)

    # 4. Visual Check
    plt.figure(figsize=(15, 8))
    
    ax1 = plt.gca()
    ax1.plot(data.index, data['^GSPC'], color='#1f77b4', linewidth=1, label='S&P 500')
    ax1.set_ylabel('S&P 500', color='#1f77b4')
    ax1.tick_params(axis='y', labelcolor='#1f77b4')

    ax2 = ax1.twinx()
    ax2.plot(data.index, data['ORCL'], color='#ff7f0e', linewidth=1, label='Oracle')
    ax2.set_ylabel('Oracle ($)', color='#ff7f0e')
    ax2.tick_params(axis='y', labelcolor='#ff7f0e')

    plt.title(f'Data Check: S&P 500 vs Oracle (Saved in {filename})')
    plt.grid(True, alpha=0.3)
    plt.show()

except Exception as e:
    print(f"❌ Error: {e}")