## 🌍 Climate Trend Analyzer

A Data Science project that simulates real-world climate analytics, combining long-term trend detection, anomaly identification, and multi-model forecasting (SARIMAX + Prophet).
This mirrors how climate-tech companies, ESG teams, government agencies, and research labs analyze global warming and seasonal variability.

## 📌 Objective

| Function                        | Output                                        |
| ------------------------------- | --------------------------------------------- |
| Detects long-term warming trend | Multi-decade temperature time-series analysis |
| Identifies climate anomalies    | Machine-learning based anomaly tagging        |
| Forecasts future temperature    | SARIMAX & Prophet multi-month forecast        |
| Models seasonal patterns        | Yearly sinusoidal seasonality + smoothing     |
| Provides uncertainty bands      | Prophet prediction intervals (CI ribbon)      |

## 🌍 Industry Relevance

Climate trend analytics is used by:
Climate Research Labs
Environmental Agencies (IMD, NOAA, NASA, IPCC)
Agriculture & Crop Prediction Systems
Energy Sector (load planning)
Smart City & Sustainability Analytics
ESG Compliance Teams

The workflow represents how enterprise climate analytics pipelines operate:
Raw data → Preprocessing → Time-series ML → Seasonal decomposition → Risk flags → Forecasting → Reporting/UI

Used for:
Climate risk assessments
Heatwave/cold-spike monitoring
Long-term sustainability modeling
Real-time anomaly alerts
Policy decision insights


## 🚀 Features

✅ 1. Data Engineering Pipeline
Automatic dataset generation (1990–2024)
Monthly temperature simulation with:
Long-term warming trend
Seasonal sinusoidal patterns\
Realistic noise
Pipeline creates:
raw/ → Raw climate data
processed/ → Cleaned & feature-engineered data

✅ 2. Preprocessing & Feature Engineering
Moving averages (MA-3, MA-6, MA-12, MA-24)
Rolling smooth trends
Normalization-ready structure
Missing data handling

✅ 3. Anomaly Detection
Powered by Isolation Forest to detect:
Extreme temperature spikes
Sudden drops
Pattern deviations
Generated output includes:
is_anom → Flag for anomalies
Saved model → outputs/model/anomaly_iforest.pkl

✅ 4. Forecasting Engine
Supports two forecasting models:
🔹 SARIMAX
Captures seasonality
Suitable for climate periodic patterns
🔹 Prophet Forecasting (Facebook/Meta)
Handles trends, seasonality, holiday effects
Produces multi-year forecasts
Saved model → outputs/model/prophet.pkl

✅ 5. Interactive Streamlit Dashboard
Run with:
streamlit run app_streamlit.py


## 🚀 Run the Project Locally

➤ Step 1: Create Virtual Environment
python -m venv .venv

➤ Step 2: Activate
Windows
.venv\Scripts\activate

➤ Step 3: Install Requirements
pip install -r requirements.txt

➤ Step 4: Run the Pipeline
python src/train_forecast.py

This generates:

✔ Raw dataset → data/raw/synthetic_temp.csv
✔ Processed data → outputs/processed_with_anomaly.csv
✔ Trained models → outputs/model/*.pkl
✔ Metrics → outputs/model/metrics.json
✔ Plots → outputs/plots/anomaly_plot.png

➤ Step 5: Launch the UI
streamlit run app_streamlit.py

## ⭐ Contributions Welcome

Fork → Improve models → Open PR.
Ideas like hybrid LSTM climate forecasting, spectral seasonality decomposition, or multi-variable climate modeling (CO₂, humidity, rainfall) are highly appreciated.