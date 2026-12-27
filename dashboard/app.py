import streamlit as st
import pandas as pd
import plotly.express as px

st.title("UK Electricity Demand Forecasting")
st.write("Forecasting UK electricity demand using NESO data, weather data and XGBoost.")

df = pd.read_csv("data/processed/features_final.csv", parse_dates=["timestamp"])

col1, col2, col3 = st.columns(3)
col1.metric("Latest Demand", f"{df['ND'].iloc[-1]:,.0f} MW")
col2.metric("Average Demand", f"{df['ND'].mean():,.0f} MW")
col3.metric("Peak Demand", f"{df['ND'].max():,.0f} MW")

daily = df.groupby(df["timestamp"].dt.date)["ND"].mean().reset_index()
fig = px.line(daily, x="timestamp", y="ND", title="Average Daily UK Electricity Demand")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Model Performance")
st.write("Baseline MAPE: 22.51%")
st.write("Clean XGBoost MAPE: 5.77%")

carbon = pd.read_csv("data/processed/carbon_intensity.csv", parse_dates=["timestamp"])
cleanest = carbon.loc[carbon["carbon_intensity"].idxmin()]

st.subheader("Cleanest Electricity Time")
st.metric("Best Time", str(cleanest["timestamp"]))
st.metric("Carbon Intensity", f"{cleanest['carbon_intensity']:.0f} gCO2/kWh")
st.line_chart(carbon.set_index("timestamp")["carbon_intensity"])

forecast = pd.read_csv("data/processed/next_24h_forecast.csv", parse_dates=["timestamp"])
st.subheader("Next 24 Hours Forecast")
st.line_chart(forecast.set_index("timestamp")["predicted_demand_mw"])
st.dataframe(forecast)