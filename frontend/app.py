import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
from typing import Dict, Any
import os

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="🏡 Оцінка Нерухомості", page_icon="🏡", layout="wide")

st.markdown("""
<style>
.main-header {
    font-size: 2.8rem;
    font-weight: 800;
    text-align: center;
    margin-bottom: 1.5rem;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.subheader {
    color: #6366f1;
    font-weight: 700;
    font-size: 1.4rem;
    margin-top: 2rem;
}
.metric-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    padding: 1.5rem;
    border-radius: 12px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
}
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
    st.markdown('<div class="main-header">📊 Огляд Даних Нерухомості</div>', unsafe_allow_html=True)
    head_df = load_dataset_head()
    if head_df.empty:
        st.warning("⚠️ Дані недоступні. Спочатку виконайте тренування моделей.")
        return
    st.markdown('<p class="subheader">🔍 Попередній перегляд датасету</p>', unsafe_allow_html=True)
    st.dataframe(head_df, use_container_width=True)
    st.markdown('<p class="subheader">📈 Розподіл числових характеристик</p>', unsafe_allow_html=True)
    num_cols = [c for c in head_df.columns if head_df[c].dtype != object and c != 'price']
    if num_cols:
        cols = st.columns(min(4, len(num_cols)))
        for i, col in enumerate(num_cols):
            with cols[i % len(cols)]:
                fig = px.histogram(head_df, x=col, nbins=15, title=f"{col} distribution")
                st.plotly_chart(fig, use_container_width=True)
    st.markdown('<p class="subheader">🔥 Кореляційна теплова карта</p>', unsafe_allow_html=True)
    corr_df = head_df.select_dtypes(include=[np.number])
    if not corr_df.empty:
        corr = corr_df.corr()
        fig = px.imshow(corr, text_auto=True, aspect="auto", title="Кореляції між характеристиками",
                       color_continuous_scale="RdBu_r")
        st.plotly_chart(fig, use_container_width=True)

def model_performance_page():
    st.markdown('<div class="main-header">🎯 Продуктивність Моделей</div>', unsafe_allow_html=True)
    metrics = load_metrics()
    importance = load_importance()
    if not metrics:
        st.warning("⚠️ Метрики недоступні. Виконайте тренування моделей.")
        return
    # Metrics table
    perf_rows = []
    for name, vals in metrics.items():
        row = {"Модель": name}
        row.update({k: v for k, v in vals.items() if k != 'weights'})
        perf_rows.append(row)
    perf_df = pd.DataFrame(perf_rows)
    st.markdown('<p class="subheader">📊 Метрики якості моделей</p>', unsafe_allow_html=True)
    st.dataframe(perf_df, use_container_width=True)
    # Feature importance
    if importance:
        st.markdown('<p class="subheader">⭐ Важливість характеристик</p>', unsafe_allow_html=True)
        model_choice = st.selectbox("Оберіть модель", list(importance.keys()))
        imp_map = importance.get(model_choice, {})
        imp_df = pd.DataFrame({"Характеристика": list(imp_map.keys()), "Важливість": list(imp_map.values())})
        fig = px.bar(imp_df.sort_values('Важливість', ascending=False).head(15), 
                    x='Важливість', y='Характеристика', orientation='h',
                    color='Важливість', color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
    if 'ensemble' in metrics:
        st.markdown('<p class="subheader">🎲 Ваги ансамблю моделей</p>', unsafe_allow_html=True)
        weights = metrics['ensemble'].get('weights', {})
        w_df = pd.DataFrame({"Модель": list(weights.keys()), "Вага": list(weights.values())})
        figw = px.bar(w_df, x='Модель', y='Вага', title='Розподіл ваг в ансамблі',
                     color='Вага', color_continuous_scale='Sunset')
        st.plotly_chart(figw, use_container_width=True)

def predict_page():
    st.markdown('<div class="main-header">💰 Калькулятор Вартості Нерухомості</div>', unsafe_allow_html=True)
    st.info("🎯 Налаштуйте параметри для отримання оцінки вартості (точність ±5%)")
    
    model_choice = st.selectbox(
        "🤖 Оберіть модель прогнозування", 
        ["ensemble", "random_forest", "xgboost", "lightgbm"],
        help="Виберіть яку модель використовувати для прогнозу"
    )
    
    with st.form("predict_form"):
        col1, col2 = st.columns(2)
        with col1:
            area = st.number_input("📏 Площа (кв. фути)", min_value=500, max_value=20000, value=7500, step=50)
            bedrooms = st.number_input("🛏️ Спальні", min_value=1, max_value=10, value=3, step=1)
            bathrooms = st.number_input("🚿 Ванні кімнати", min_value=1, max_value=10, value=2, step=1)
        with col2:
            stories = st.number_input("🏢 Поверхи", min_value=1, max_value=5, value=2, step=1)
            parking = st.number_input("🚗 Паркомісця", min_value=0, max_value=5, value=2, step=1)
        mainroad = st.selectbox("🛣️ Головна дорога", ["yes", "no"])
        guestroom = st.selectbox("👥 Гостьова кімната", ["yes", "no"])
        basement = st.selectbox("🏚️ Підвал", ["yes", "no"])
        hotwaterheating = st.selectbox("♨️ Гаряче водопостачання", ["yes", "no"])
        airconditioning = st.selectbox("❄️ Кондиціонер", ["yes", "no"])
        prefarea = st.selectbox("⭐ Престижний район", ["yes", "no"])
        furnishingstatus = st.selectbox("🛋️ Стан меблювання", ["furnished", "semi-furnished", "unfurnished"])
        submitted = st.form_submit_button("💎 Розрахувати вартість", type="primary")
    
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
            st.success(f"✅ Оціночна вартість (модель {model_choice}): ₹ {price:,.0f}")
            st.info(f"📊 Діапазон прогнозу (95%-105%): ₹ {rng['min']:,.0f} - ₹ {rng['max']:,.0f}")
            model_preds = result.get('model_predictions', {})
            if model_preds:
                mp_df = pd.DataFrame({"Модель": list(model_preds.keys()), "Вартість": list(model_preds.values())})
                fig = px.bar(mp_df, x='Модель', y='Вартість', title='Прогнози різних моделей',
                           color='Вартість', color_continuous_scale='Turbo')
                st.plotly_chart(fig, use_container_width=True)
            if result.get('ensemble_weights'):
                w = result['ensemble_weights']
                w_df = pd.DataFrame({"Модель": list(w.keys()), "Вага": list(w.values())})
                figw = px.bar(w_df, x='Модель', y='Вага', title='Ваги моделей в ансамблі',
                             color='Вага', color_continuous_scale='Plasma')
                st.plotly_chart(figw, use_container_width=True)

def about_page():
    st.markdown('<div class="main-header">💡 Про Систему</div>', unsafe_allow_html=True)
    st.markdown("""
    ### 🏡 Автоматизована Система Оцінки Нерухомості
    
    Ця система демонструє можливості машинного навчання для оцінки вартості житлової нерухомості 
    з використанням ансамблю деревоподібних моделей.
    
    **🎯 Цільова точність:** прогнози в межах 5–7% від ринкової вартості
    
    **🔧 Ключові компоненти:**
    - 📊 Обробка даних та інжиніринг ознак
    - 🤖 Тренування та оцінка кількох моделей (Random Forest, XGBoost, LightGBM)
    - ⚖️ Зважений ансамбль для надійних оцінок
    - 🌐 REST API (FastAPI) для прогнозування та аналітики
    - 🖥️ Інтерактивна панель Streamlit для дослідження даних
    
    **💻 Технології:** Python, scikit-learn, XGBoost, LightGBM, FastAPI, Streamlit, Plotly
    """)

def main():
    st.sidebar.title("🧭 Навігація")
    page = st.sidebar.radio("Перейти до розділу", 
                           ["📊 Огляд Даних", "🎯 Продуктивність", "💰 Калькулятор", "💡 Про Систему"], 
                           index=0)
    if page == "📊 Огляд Даних":
        data_overview_page()
    elif page == "🎯 Продуктивність":
        model_performance_page()
    elif page == "💰 Калькулятор":
        predict_page()
    else:
        about_page()

if __name__ == "__main__":
    main()