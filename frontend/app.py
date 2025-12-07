import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
from typing import Dict, Any
import os

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="🏠 Property Valuation Dashboard", page_icon="🏠", layout="wide")

st.markdown("""
<style>
.main-header {font-size:2.5rem;font-weight:700;text-align:center;margin-bottom:1rem;}
.subheader {color:#2E86AB;font-weight:600;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=300)
def fetch_json(endpoint: str):
    try:
        r = requests.get(f"{API_BASE_URL}{endpoint}")
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        return None
    return None

def post_json(endpoint: str, payload: Dict[str, Any]):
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
    if 'ensemble' in metrics:
        st.subheader("Ensemble Weights")
        weights = metrics['ensemble'].get('weights', {})
        w_df = pd.DataFrame({"model": list(weights.keys()), "weight": list(weights.values())})
        figw = px.bar(w_df, x='model', y='weight', title='Ensemble Weight Distribution')
        st.plotly_chart(figw, use_container_width=True)

def predict_page():
    st.markdown('<div class="main-header">🧮 Instant Valuation</div>', unsafe_allow_html=True)
    st.info("Adjust parameters to estimate property price (range ±5%).")
    
    model_choice = st.selectbox(
        "Select Model", 
        ["ensemble", "random_forest", "xgboost", "lightgbm"],
        help="Choose which model to use for prediction"
    )
    
    with st.form("predict_form"):
        col1, col2 = st.columns(2)
        with col1:
            area = st.number_input("Area (sqft)", min_value=500, max_value=20000, value=7500, step=50)
            bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
        with col2:
            stories = st.number_input("Stories", min_value=1, max_value=5, value=2, step=1)
            parking = st.number_input("Parking Spots", min_value=0, max_value=5, value=2, step=1)
        mainroad = st.selectbox("Main Road", ["yes", "no"])
        guestroom = st.selectbox("Guest Room", ["yes", "no"])
        basement = st.selectbox("Basement", ["yes", "no"])
        hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"])
        airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])
        prefarea = st.selectbox("Preferred Area", ["yes", "no"])
        furnishingstatus = st.selectbox("Furnishing Status", ["furnished", "semi-furnished", "unfurnished"])
        submitted = st.form_submit_button("Predict Price", type="primary")
    
    if submitted:
        payload = {
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "mainroad": mainroad,
            "guestroom": guestroom,
            "basement": basement,
            "hotwaterheating": hotwaterheating,
            "airconditioning": airconditioning,
            "parking": parking,
            "prefarea": prefarea,
            "furnishingstatus": furnishingstatus,
            "model_choice": model_choice
        }
        result = post_json("/predict", payload)
        if result:
            price = result['predicted_price']
            rng = result['price_range']
            st.success(f"Estimated Price (using {model_choice}): ₹ {price:,.0f}")
            st.write(f"Range (95%-105%): ₹ {rng['min']:,.0f} - ₹ {rng['max']:,.0f}")
            model_preds = result.get('model_predictions', {})
            if model_preds:
                mp_df = pd.DataFrame({"model": list(model_preds.keys()), "price": list(model_preds.values())})
                fig = px.bar(mp_df, x='model', y='price', title='Model Predictions')
                st.plotly_chart(fig, use_container_width=True)
            if result.get('ensemble_weights'):
                w = result['ensemble_weights']
                w_df = pd.DataFrame({"model": list(w.keys()), "weight": list(w.values())})
                figw = px.bar(w_df, x='model', y='weight', title='Ensemble Weights')
                st.plotly_chart(figw, use_container_width=True)

def about_page():
    st.markdown('<div class="main-header">ℹ️ About</div>', unsafe_allow_html=True)
    st.write("""
    This Proof-of-Concept demonstrates automated residential property valuation using an ensemble of tree-based models (Random Forest, XGBoost, LightGBM). 
    Target accuracy: predictions within 5–7% of market value.
    Components:
    • Data ingestion and feature engineering
    • Multiple model training and evaluation
    • Weighted ensemble for robust estimates
    • REST API (FastAPI) for prediction & analytics
    • Interactive Streamlit dashboard for exploration & valuation
    """)

def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Data Overview", "Model Performance", "Price Estimator", "About"], index=0)
    if page == "Data Overview":
        data_overview_page()
    elif page == "Model Performance":
        model_performance_page()
    elif page == "Price Estimator":
        predict_page()
    else:
        about_page()

if __name__ == "__main__":
    main()