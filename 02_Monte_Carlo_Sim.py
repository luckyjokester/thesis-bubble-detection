import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from joblib import Parallel, delayed
import warnings
import time

warnings.filterwarnings("ignore")

def _single_simulation(n_obs, min_window):
    """
    Isolated function to run a single random walk simulation.
    This isolation is required for parallel processing to work.
    """
    # 1. Generate a pure Random Walk
    errors = np.random.normal(0, 1, n_obs)
    random_walk = np.cumsum(errors) 
    
    # 2. Run Forward Recursive ADF
    adf_stats = []
    for t in range(min_window, n_obs):
        window_data = random_walk[:t]
        try:
            # Note: For pure random walks, standard literature sometimes forces lag=0 
            # to speed up computation. We will keep autolag='AIC' to perfectly match 
            # our main detection engine's methodology.
            stat = adfuller(window_data, regression='c', autolag='AIC')[0]
            adf_stats.append(stat)
        except:
            continue
            
    # 3. Return the maximum (supremum) statistic for this single run
    if adf_stats:
        return np.max(adf_stats)
    return np.nan

def generate_monte_carlo_cv_parallel(n_obs, min_window, iterations=100, n_jobs=-1):
    """
    Executes the Monte Carlo simulation utilizing all available CPU cores.
    n_jobs=-1 tells Python to use 100% of your computer's processors.
    """
    print(f"🚀 Starting PARALLEL Monte Carlo Simulation...")
    print(f"Target: {iterations} iterations. Cores engaged: ALL (n_jobs={n_jobs})")
    start_time = time.time()
    
    # This single line handles the magic of parallel processing
    supremum_adf_stats = Parallel(n_jobs=n_jobs)(
        delayed(_single_simulation)(n_obs, min_window) for _ in range(iterations)
    )
    
    # Remove any failed runs (NaNs) just in case
    supremum_adf_stats = [stat for stat in supremum_adf_stats if not np.isnan(stat)]
    
    # Calculate critical values
    cv_90 = np.percentile(supremum_adf_stats, 90)
    cv_95 = np.percentile(supremum_adf_stats, 95)
    cv_99 = np.percentile(supremum_adf_stats, 99)
    
    end_time = time.time()
    elapsed_minutes = (end_time - start_time) / 60
    
    print("\n" + "="*30)
    print("🎯 MONTE CARLO RESULTS")
    print("="*30)
    print(f"Time taken: {elapsed_minutes:.2f} minutes")
    print(f"90% Critical Value: {cv_90:.3f}")
    print(f"95% Critical Value: {cv_95:.3f}")
    print(f"99% Critical Value: {cv_99:.3f}")
    print("="*30)
    
    return cv_90, cv_95, cv_99

# --- Execution Block ---
if __name__ == "__main__":
    # Parameters from our ORCL Year 2000 test
    N_OBSERVATIONS = 1256 
    MIN_WINDOW = 125 
    
    # Let's test with 100 first to check speed on your specific CPU
    ITERATIONS = 2000 
    
    # Run the parallel simulation
    cv_90, cv_95, cv_99 = generate_monte_carlo_cv_parallel(
        N_OBSERVATIONS, 
        MIN_WINDOW, 
        iterations=ITERATIONS, 
        n_jobs=-1 # -1 means use all available CPU cores
    )
    
with open("monte_carlo_results.txt", "w") as file:
        file.write(f"2000 Iterations Time: {cv_90}, 95%: {cv_95}, 99%: {cv_99}")