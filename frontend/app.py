import os
import requests
import pandas as pd
import streamlit as st
import plotly.express as px
import numpy as np

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

@st.cache_data(ttl=300)
def fetch_json(endpoint: str):
    try:
        r = requests.get(f"{API_BASE_URL}{endpoint}")
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        return None
    return None

def post_json(endpoint, payload):
    try:
        r = requests.post(f"{API_BASE_URL}{endpoint}", json=payload)
        if r.status_code == 200:
            return r.json()
        else:
            st.error(f"Request failed: {r.status_code} {r.text}")
    except requests.RequestException as e:
        st.error(f"Connection error: {e}")
    return None

def load_dataset_head():
    data = fetch_json("/data/head")
    if data:
        return pd.DataFrame(data)
    return pd.DataFrame()

def load_dataset_summary():
    return fetch_json("/data/summary") or {}

def load_metrics():
    return fetch_json("/models/performance") or {}

def load_importance():
    return fetch_json("/features/importance") or {}

def data_overview_page():
    st.markdown('<div class="main-header">🏠 Property Valuation Dashboard</div>', unsafe_allow_html=True)
    head_df = load_dataset_head()
    if head_df.empty:
        st.warning("Dataset not available. Train models first.")
        return
    st.subheader("Dataset Preview")
    st.dataframe(head_df, use_container_width=True)
    st.subheader("Numeric Distributions")
    num_cols = [c for c in head_df.columns if head_df[c].dtype != object and c != 'price']
    if num_cols:
        cols = st.columns(min(4, len(num_cols)))
        for i, col in enumerate(num_cols):
            with cols[i % len(cols)]:
                fig = px.histogram(head_df, x=col, nbins=15, title=f"{col} distribution")
                st.plotly_chart(fig, use_container_width=True)
    st.subheader("Correlation Heatmap")
    corr_df = head_df.select_dtypes(include=[np.number])
    if not corr_df.empty:
        corr = corr_df.corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", title="Feature Correlations")
        st.plotly_chart(fig, use_container_width=True)

def model_performance_page():
    st.markdown('<div class="main-header">📈 Model Performance</div>', unsafe_allow_html=True)
    metrics = load_metrics()
    importance = load_importance()
    if not metrics:
        st.warning("Metrics unavailable. Run training.")
        return
    # Metrics table
    perf_rows = []
    for name, vals in metrics.items():
        row = {"model": name}
        row.update({k: v for k, v in vals.items() if k != 'weights'})
        perf_rows.append(row)
    perf_df = pd.DataFrame(perf_rows)
    st.subheader("Performance Metrics")
    st.dataframe(perf_df, use_container_width=True)
    # Feature importance
    if importance:
        st.subheader("Feature Importance (Aggregated)")
        model_choice = st.selectbox("Select model", list(importance.keys()))
        imp_map = importance.get(model_choice, {})
        imp_df = pd.DataFrame({"feature": list(imp_map.keys()), "importance": list(imp_map.values())})
        fig = px.bar(imp_df.sort_values('importance', ascending=False).head(15), x='importance', y='feature', orientation='h')
        st.plotly_chart(fig, use_container_width=True)
