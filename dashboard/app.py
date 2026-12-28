import json
import pandas as pd
import plotly.express as px
import streamlit as st

st.title("UK Electricity Demand Forecasting")
st.write(
    "Forecasting UK electricity demand using NESO and Elexon demand data, "
    "forecast weather, bank holidays, carbon intensity and XGBoost."
)

df = pd.read_csv(
    "data/processed/features_safe_generation.csv",
    parse_dates=["timestamp"],
)

col1, col2, col3 = st.columns(3)
col1.metric("Latest Demand", f"{df['ND'].iloc[-1]:,.0f} MW")
col2.metric("Average Demand", f"{df['ND'].mean():,.0f} MW")
col3.metric("Peak Demand", f"{df['ND'].max():,.0f} MW")
st.caption(f"Latest actual demand timestamp: {df['timestamp'].max()}")

daily = df.groupby(df["timestamp"].dt.date)["ND"].mean().reset_index()
fig = px.line(
    daily, x="timestamp", y="ND",
    title="Average Daily UK Electricity Demand",
)
st.plotly_chart(fig, use_container_width=True)

with open("data/processed/metrics.json") as file:
    metrics = json.load(file)
st.subheader("Model Performance")
st.write(f"Baseline MAPE: {metrics['baseline_mape']:.2f}%")
st.write(f"XGBoost MAPE: {metrics['xgboost_mape']:.2f}%")
st.caption(
    f"Time-based test period: {metrics['test_start']} to "
    f"{metrics['test_end']}"
)

forecast = pd.read_csv(
    "data/processed/next_24h_forecast.csv",
    parse_dates=["timestamp"],
)
st.subheader("Next 24 Hours Forecast")
st.plotly_chart(px.line(forecast, x="timestamp", y="predicted_demand_mw", title="Predicted Demand (MW)"), use_container_width=True)
st.dataframe(forecast)

carbon = forecast.dropna(subset=["carbon_intensity"])
if not carbon.empty:
    cleanest = carbon.loc[carbon["carbon_intensity"].idxmin()]
    st.subheader("Cleanest Electricity Time in Forecast")
    st.metric("Best Time", str(cleanest["timestamp"]))
    st.metric(
        "Carbon Intensity",
        f"{cleanest['carbon_intensity']:.0f} gCO2/kWh",
    )
    st.plotly_chart(px.line(carbon, x="timestamp", y="carbon_intensity", title="Carbon Intensity (gCO2/kWh)"), use_container_width=True)

