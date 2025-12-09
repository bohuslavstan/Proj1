# 🏠 Property Valuation POC

## 📋 Overview
Automated residential property price estimation for a multi‑trillion global real estate market. The goal is to deliver instant valuations within a 5–7% accuracy band to support investment decisions.

This Proof‑of‑Concept reworks the previous expense tracker into a data science + API stack that:
* Trains multiple ensemble tree models (Random Forest, XGBoost, LightGBM)
* Computes evaluation metrics (MAE, RMSE, R², MAPE)
* Builds a weighted ensemble (inverse RMSE weighting)
* Exposes REST endpoints for prediction, model performance, feature importance and dataset summary
* Provides an interactive Streamlit dashboard for exploration & instant valuation

## 📁 Датасет

**Джерело**: [Kaggle Housing Price Prediction Dataset](https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction)  
**Файл**: `backend/Housing.csv`

### Характеристики нерухомості:
- 🏗️ **Структурні**: спальні, ванні кімнати, поверхи, площа
- 📍 **Локаційні**: головна дорога, престижний район
- 🎁 **Зручності**: кондиціонер, підвал, гостьова кімната, паркування
- 🎨 **Стан**: рівень мебльованості

## 🔬 Pipeline Машинного Навчання

```mermaid
graph LR
    A[Завантаження даних] --> B[Feature Engineering]
    B --> C[Розбиття train/test]
    C --> D[Препроцесинг]
    D --> E[Тренування 3 моделей]
    E --> F[Оцінка метрик]
    F --> G[Створення ансамблю]
    G --> H[Збереження моделей]
```

### Етапи обробки:
1. 📥 **Завантаження** та створення похідних ознак (`price_per_sqft`, `bath_per_bed`, `rooms_total`)
2. ✂️ **Розбиття**: 80% тренування / 20% тестування (random_state=42)
3. 🔧 **Препроцесинг**: StandardScaler (числові) + OneHotEncoder (категоріальні)
4. 🎓 **Тренування моделей**:
   - Random Forest: 300 дерев, глибина 15
   - XGBoost: 800 естиматорів, lr=0.05
   - LightGBM: 800 естиматорів, lr=0.05
5. 📈 **Оцінка**: розрахунок MAE, RMSE, R², MAPE
6. 🎯 **Ансамбль**: зважування за inverse RMSE
7. 💾 **Збереження** артефактів у `backend/models/`

## 🌐 REST API Endpoints

**Base URL**: `http://localhost:8000`  
**Документація**: `http://localhost:8000/docs` (Swagger UI)

| Метод | Endpoint | Опис |
|-------|----------|------|
| 🟢 GET | `/health` | Статус системи та завантажені моделі |
| 📊 GET | `/data/summary` | Статистика датасету та розподіл категорій |
| 📄 GET | `/data/head?n=20` | Перші N записів датасету |
| 📈 GET | `/models/performance` | Метрики всіх моделей + ансамблю |
| ⭐ GET | `/features/importance` | Важливість ознак для кожної моделі |
### 📝 Приклад запиту на прогнозування

**Schema:**
```json
{
  "area": 7500,
  "bedrooms": 3,
  "bathrooms": 2,
  "stories": 2,
  "mainroad": "yes",
  "guestroom": "no",
  "basement": "yes",
  "hotwaterheating": "no",
  "airconditioning": "yes",
  "parking": 2,
  "prefarea": "yes",
  "furnishingstatus": "semi-furnished",
  "model_choice": "ensemble"
}
```

**cURL команда:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "area": 7500,
## 🖥️ Веб-Інтерфейс (Streamlit)

**URL**: `http://localhost:8501`

### 📑 Розділи дашборду:

| Розділ | Опис | Функції |
|--------|------|---------|
## 🐳 Запуск через Docker

### 📋 Передумови

1. **Встановіть Docker Desktop**:
   - Windows/Mac: [Download Docker Desktop](https://www.docker.com/products/docker-desktop/)
   - Linux: `sudo apt-get install docker-ce docker-ce-cli containerd.io`

2. **Запустіть Docker Desktop** (для Windows/Mac):
## 📂 Структура Проєкту

```
Proj1Boh/
├── 📁 backend/              # FastAPI бекенд
│   ├── 📊 Housing.csv       # Датасет
│   ├── 🎓 train.py          # Скрипт тренування
│   ├── 🌐 main.py           # FastAPI сервер
│   ├── 📥 download_dataset.py  # Завантаження даних
│   ├── 📄 requirements.txt  # Python залежності
│   ├── 🐳 Dockerfile        # Docker образ бекенду
│   └── 📁 models/           # Збережені моделі (генерується)
│       ├── rf_pipeline.pkl
│       ├── xgb_pipeline.pkl
│       ├── lgbm_pipeline.pkl
│       ├── ensemble_meta.json
## 📊 Метрики та Точність

### 🎯 Ключові показники:

| Метрика | Опис | Цільове значення |
|---------|------|------------------|
| **MAPE** | Mean Absolute Percentage Error | **5-7%** |
| **MAE** | Mean Absolute Error | Мінімізувати |
| **RMSE** | Root Mean Squared Error | Мінімізувати |
| **R²** | Coefficient of Determination | Максимізувати |

**Переваги ансамблю**: стабілізація дисперсії між окремими моделями для надійніших прогнозів.

## 🔒 Валідація та Обмеження

Сервер застосовує розумні обмеження для запобігання некоректним прогнозам:

- 📐 **Площа**: 500-20,000 кв.футів
- 🛏️ **Спальні**: 1-10
- 🛁 **Ванні**: 1-10
- 🏢 **Поверхи**: 1-5
- 🚗 **Паркування**: 0-5
│   └── 🐳 Dockerfile        # Docker образ фронтенду
├── 🐳 docker-compose.yml    # Оркестрація контейнерів
└── 📖 README.md             # Документація
```
**Що відбувається під час збірки:**
- ⚙️ Встановлюються всі залежності
- 🎓 Автоматично тренуються моделі (`train.py`)
- 🚀 Запускаються бекенд (порт 8000) та фронтенд (порт 8501)

### 🔧 Якщо тренування не вдалося

```bash
# Перетренуйте моделі вручну всередині контейнера
docker compose exec backend python train.py
```

### 🛑 Зупинка та очищення

```bash
# Зупинити контейнери
docker compose down

# Повністю очистити (з видаленням volumes)
docker compose down -v
``` "furnishingstatus": "semi-furnished",
    "model_choice": "ensemble"
  }'
```  -H "Content-Type: application/json" \
     -d '{"area":7500,"bedrooms":3,"bathrooms":2,"stories":2,"mainroad":"yes","guestroom":"no","basement":"yes","hotwaterheating":"no","airconditioning":"yes","parking":2,"prefarea":"yes","furnishingstatus":"semi-furnished"}'
```

## 🖥️ Frontend (Streamlit)
URL: `http://localhost:8501`
Pages:
* Data Overview – preview, distributions, correlation heatmap.
* Model Performance – metrics, feature importance, ensemble weights.
* Price Estimator – interactive sliders/form → instant valuation.
* About – concept & architecture summary.

## 🐳 Running with Docker
```bash
docker compose up --build
```
Backend build triggers model training (`train.py`). If training fails, rerun manually:
```bash
docker compose exec backend python train.py
```

## 🏗️ Project Structure
```
Proj2/
├── backend/
│   ├── Housing.csv
│   ├── train.py
│   ├── main.py
│   ├── requirements.txt
│   └── models/ (generated)
├── frontend/
│   ├── app.py
│   └── requirements.txt
├── docker-compose.yml
├── README.md
```

## 📈 Metrics & Accuracy
Key metric for valuation: MAPE (Mean Absolute Percentage Error). Target band: 5–7%. Ensemble aims to stabilize variance across individual models.

## 🔒 Validation & Input Bounds
Server enforces reasonable ranges (e.g., area 500–20000 sqft, bedrooms 1–10) to reduce nonsensical predictions.

## 🔧 Local Development (Without Docker)
```bash
cd backend
pip install -r requirements.txt
python train.py
uvicorn main:app --reload --host 0.0.0.0 --port 8000

cd ../frontend
pip install -r requirements.txt
streamlit run app.py --server.port 8501
```


## 🙌 Acknowledgements
Dataset: Kaggle Housing Price Prediction. Libraries: scikit-learn, XGBoost, LightGBM, FastAPI, Streamlit, Plotly.