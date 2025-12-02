"""
train_forecast.py
End-to-end pipeline for Climate Trend Analyzer (Advanced).
Saves models and metrics for UI display.
"""
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import joblib
import json
import numpy as np

# Local imports (ensure these modules are in src/)
from data_ingest import generate_synthetic
from preprocess import preprocess_temperature
from anomaly_detection import detect_anomalies
from models import train_sarimax, train_prophet

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
MODEL_DIR = OUT / "model"
PLOTS_DIR = OUT / "plots"
for d in (RAW, PROC, OUT, MODEL_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def compute_rmse(true_ts, pred_ts):
    true = np.asarray(true_ts)
    pred = np.asarray(pred_ts)
    # align shapes
    m = min(len(true), len(pred))
    if m == 0:
        return None
    return float(np.sqrt(((true[-m:] - pred[-m:]) ** 2).mean()))


def main():
    # 1) generate or load synthetic raw data
    df = generate_synthetic()
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW / "synthetic_temp.csv", index=False)

    # 2) preprocess & feature engineering
    df = preprocess_temperature(df)
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROC / "clean_temp.csv", index=False)

    # 3) anomaly detection (IsolationForest)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = detect_anomalies(df, MODEL_DIR / "anomaly_model.pkl")

    # Save processed copy with anomaly flags for UI
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "processed_with_anomaly.csv", index=False)

    # 4) Train SARIMAX and Prophet
    print("Training SARIMAX...")
    try:
        sarimax_res = train_sarimax(df, MODEL_DIR / "sarimax.pkl")
    except Exception as e:
        print("SARIMAX training failed:", e)
        sarimax_res = None

    print("Training Prophet...")
    try:
        prophet_model = train_prophet(df, MODEL_DIR / "prophet.pkl")
    except Exception as e:
        print("Prophet training failed:", e)
        prophet_model = None

    # 5) Evaluate simple RMSE on last 24 months when possible
    metrics = {}
    ts = df.set_index("date")["temp_c"]
    if sarimax_res is not None:
        try:
            # generate 24-step forecast using sarimax_res
            steps = 24
            pred = sarimax_res.get_forecast(steps=steps).predicted_mean
            # compare against last `steps` of ts
            rmse_sarimax = compute_rmse(ts.iloc[-steps:], pred)
            metrics["sarimax_rmse_24m"] = rmse_sarimax
        except Exception as e:
            print("Error computing SARIMAX RMSE:", e)

    if prophet_model is not None:
        try:
            # prepare prophet-style df and forecast
            dfp = df.rename(columns={"date": "ds", "temp_c": "y"})[["ds", "y"]]
            # make future 24 months and predict
            future = prophet_model.make_future_dataframe(periods=24, freq="M")
            forecast = prophet_model.predict(future)
            # take last 24 forecast points and compare with true ts if overlapping
            fc = forecast.set_index("ds")["yhat"]
            # align: find intersection of fc index with ts index
            common = ts.index.intersection(fc.index)
            if len(common) >= 1:
                # compute rmse on overlapping tail (prefer last 24 months)
                overlap_true = ts.loc[common]
                overlap_pred = fc.loc[common]
                metrics["prophet_rmse_overlap"] = compute_rmse(overlap_true, overlap_pred)
            # also save a simple 24-month yhat RMSE vs last observed (if possible)
            if len(ts) >= 24:
                metrics["prophet_rmse_24m"] = compute_rmse(ts.iloc[-24:], fc.iloc[:24])
        except Exception as e:
            print("Error computing Prophet RMSE:", e)

    # 6) Save metrics for UI
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 7) small anomaly plot saved
    plt.figure(figsize=(12, 5))
    plt.plot(df["date"], df["temp_c"], label="temp_c")
    if "is_anom" in df.columns:
        anoms = df[df["is_anom"]]
        plt.scatter(anoms["date"], anoms["temp_c"], color="red", label="anomaly")
    plt.legend()
    plt.title("Temperature with Anomalies")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "anomaly_plot.png")
    plt.close()

    print("Training complete. Outputs generated in:", OUT)


if __name__ == "__main__":
    main()