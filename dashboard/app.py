import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="UK Electricity Demand", layout="wide")
st.title("UK Electricity Demand Forecasting")
st.write("XGBoost model tho UK electricity demand prediction")

df = pd.read_csv("data/processed/features_final.csv", parse_dates=["timestamp"])

col1, col2, col3 = st.columns(3)
col1.metric("Latest Demand", f"{df['ND'].iloc[-1]:,.0f} MW")
col2.metric("Average Demand", f"{df['ND'].mean():,.0f} MW")
col3.metric("Peak Demand", f"{df['ND'].max():,.0f} MW")

daily = df.set_index("timestamp")["ND"].resample("D").mean().reset_index()
fig = px.line(daily, x="timestamp", y="ND", title="Average Daily UK Demand")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Model Performance")
st.write("Baseline MAPE: 22.51%")
st.write("XGBoost MAPE: 6.59%")