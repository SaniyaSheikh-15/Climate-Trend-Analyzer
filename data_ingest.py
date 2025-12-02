import pandas as pd
import numpy as np

def generate_synthetic(start='1990-01', end='2024-12', seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq='M')
    trend = 0.02 * (np.arange(len(dates)) / 12)
    seasonal = 2.5 * np.sin(2 * np.pi * dates.month/12)
    noise = rng.normal(0,0.3,len(dates))
    temp = 14 + trend + seasonal + noise
    return pd.DataFrame({'date':dates,'temp_c':temp})
