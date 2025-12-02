import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib
from pathlib import Path

def detect_anomalies(df, save_path):
    X = df[['temp_c','ma12']].fillna(method='ffill').values
    iso = IsolationForest(contamination=0.02, random_state=0)
    df['anomaly'] = iso.fit_predict(X)
    df['is_anom'] = df['anomaly'] == -1
    joblib.dump(iso, save_path)
    return df
