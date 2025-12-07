import os
import requests
import pandas as pd
import streamlit as st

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