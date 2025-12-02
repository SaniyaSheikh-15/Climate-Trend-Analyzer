from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

def train_sarimax(df, out_model):
    ts = df.set_index("date")["temp_c"]
    train = ts[:-24]
    model = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12))
    res = model.fit(disp=False)
    joblib.dump(res, out_model)
    return res

def train_prophet(df, out_model):
    dfp = df.rename(columns={"date":"ds","temp_c":"y"})
    model = Prophet()
    model.fit(dfp)
    joblib.dump(model, out_model)
    return model
