import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
import json

ROOT = Path(".")
OUT = ROOT / "outputs"
MODEL_DIR = OUT / "model"

st.set_page_config(page_title="Climate Analyzer Pro", layout="wide")
st.title("🌍 Climate Analyzer (Advanced)")

csv_path = OUT / "processed_with_anomaly.csv"
if not csv_path.exists():
    st.error("Run `python src/train_forecast.py` first to generate data and models.")
else:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    # Quick header metrics (if metrics.json exists)
    metrics_path = MODEL_DIR / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
    else:
        metrics = {}

    # Tabs
    tab1, tab2, tab3 = st.tabs(["Trend", "Anomalies", "Forecast"])

    with tab1:
        st.subheader("Temperature Trend")
        years = st.slider("Show last N years", 1, 40, 10)
        last_n = years * 12
        plot_df = df.tail(last_n).set_index("date")["temp_c"]
        st.line_chart(plot_df)

        # show metrics if available
        if metrics:
            cols = st.columns(len(metrics))
            for i, (k, v) in enumerate(metrics.items()):
                try:
                    cols[i].metric(k, f"{v:.3f}" if v is not None else "N/A")
                except Exception:
                    cols[i].metric(k, str(v))

    with tab2:
        st.subheader("Detected Anomalies")
        st.write("Red points are anomalies detected by IsolationForest.")
        fig = px.line(df, x="date", y="temp_c", title="Temp with anomalies")
        if "is_anom" in df.columns:
            anom = df[df["is_anom"]]
            fig.add_scatter(x=anom["date"], y=anom["temp_c"], mode="markers", marker=dict(color="red", size=8), name="anomaly")
        st.plotly_chart(fig, use_container_width=True)

        # Anomaly table + download
        if "is_anom" in df.columns:
            st.write("### Anomaly points")
            anom_table = df[df["is_anom"]][["date", "temp_c"]].reset_index(drop=True)
            st.dataframe(anom_table)
            csv = anom_table.to_csv(index=False).encode("utf-8")
            st.download_button("Download anomalies CSV", csv, "anomalies.csv", "text/csv")
        else:
            st.info("No anomaly flag column found in processed data.")

    with tab3:
        st.subheader("Forecast (Prophet)")

        # allow user to choose model if both exist
        model_options = []
        if (MODEL_DIR / "prophet.pkl").exists():
            model_options.append("Prophet")
        if (MODEL_DIR / "sarimax.pkl").exists():
            model_options.append("SARIMAX")
        if not model_options:
            st.error("No trained models found. Run training script first.")
        else:
            model_choice = st.selectbox("Model", model_options, index=0)

            if model_choice == "Prophet":
                model = joblib.load(MODEL_DIR / "prophet.pkl")
                # forecast months
                months = st.number_input("Forecast months", min_value=1, max_value=60, value=24)
                future = model.make_future_dataframe(periods=months, freq="M")
                forecast = model.predict(future)
                # build plot with CI ribbon
                hist = df.set_index("date")["temp_c"]
                fc = forecast.set_index("ds")[["yhat", "yhat_lower", "yhat_upper"]]
                # plotly figure
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="history", mode="lines"))
                fig.add_trace(go.Scatter(x=fc.index, y=fc["yhat"], name="forecast", mode="lines"))
                # confidence interval fill
                fig.add_trace(
                    go.Scatter(
                        x=fc.index.tolist() + fc.index[::-1].tolist(),
                        y=fc["yhat_upper"].tolist() + fc["yhat_lower"][::-1].tolist(),
                        fill="toself",
                        fillcolor="rgba(0,100,80,0.2)",
                        line=dict(color="rgba(255,255,255,0)"),
                        hoverinfo="skip",
                        showlegend=True,
                        name="Confidence Interval",
                    )
                )
                fig.update_layout(title="Prophet Forecast with 95% CI", xaxis_title="date", yaxis_title="temp_c")
                st.plotly_chart(fig, use_container_width=True)

            else:  # SARIMAX
                res = joblib.load(MODEL_DIR / "sarimax.pkl")
                months = st.number_input("Forecast months", min_value=1, max_value=60, value=24)
                pred = res.get_forecast(steps=months)
                pred_mean = pred.predicted_mean
                idx = pd.date_range(start=df["date"].max() + pd.offsets.MonthBegin(1), periods=months, freq="M")
                forecast_df = pd.DataFrame({"date": idx, "forecast": pred_mean.values}).set_index("date")
                combined = pd.concat([df.set_index("date")[["temp_c"]], forecast_df], axis=0)
                st.line_chart(combined["temp_c"].combine_first(combined["forecast"]))

    st.caption("Tip: Use the training script to re-generate models and metrics. Metrics saved to outputs/model/metrics.json")
