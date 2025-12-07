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

def load_dataset_head():
    data = fetch_json("/data/head")
    if data:
        return pd.DataFrame(data)
    return pd.DataFrame()