import pandas as pd
import numpy as np

def preprocess_temperature(df):
    df = df.sort_values('date').set_index('date').resample('M').mean().interpolate()
    df['ma12'] = df['temp_c'].rolling(12, min_periods=1).mean()
    df['diff'] = df['temp_c'].diff()
    df = df.reset_index()
    return df
