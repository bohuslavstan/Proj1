# 🏠 Property Valuation POC

## 📋 Overview
Automated residential property price estimation for a multi‑trillion global real estate market. The goal is to deliver instant valuations within a 5–7% accuracy band to support investment decisions.

This Proof‑of‑Concept reworks the previous expense tracker into a data science + API stack that:
* Trains multiple ensemble tree models (Random Forest, XGBoost, LightGBM)
* Computes evaluation metrics (MAE, RMSE, R², MAPE)
* Builds a weighted ensemble (inverse RMSE weighting)
* Exposes REST endpoints for prediction, model performance, feature importance and dataset summary
* Provides an interactive Streamlit dashboard for exploration & instant valuation

## 📁 Dataset

**Source**: [Kaggle Housing Price Prediction Dataset](https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction)  
**File**: `backend/Housing.csv`

### Property Features:
- 🏭 **Structural**: bedrooms, bathrooms, stories, area
- 📍 **Locational**: main road access, preferred area
- 🎁 **Amenities**: air conditioning, basement, guest room, parking
- 🎨 **Condition**: furnishing status

## 🔬 Machine Learning Pipeline

### Processing Steps:
1. 📥 **Data Loading** and derived feature engineering (`price_per_sqft`, `bath_per_bed`, `rooms_total`)
2. ✂️ **Train/Test Split**: 80% training / 20% testing (random_state=42)
3. 🔧 **Preprocessing**: StandardScaler (numeric) + OneHotEncoder (categorical)
4. 🎓 **Model Training**:
   - Random Forest: 300 trees, max depth 15
   - XGBoost: 800 estimators, lr=0.05
   - LightGBM: 800 estimators, lr=0.05
5. 📈 **Evaluation**: compute MAE, RMSE, R², MAPE
6. 🎯 **Ensemble**: inverse RMSE weighting
7. 💾 **Save** artifacts to `backend/models/`

## 🌐 REST API Endpoints

**Base URL**: `http://localhost:8000`  
**Documentation**: `http://localhost:8000/docs` (Swagger UI)

| Method | Endpoint | Description |
|--------|----------|-------------|
| 🟢 GET | `/health` | System status and loaded models |
| 📊 GET | `/data/summary` | Dataset statistics and category distribution |
| 📄 GET | `/data/head?n=20` | First N dataset records |
| 📈 GET | `/models/performance` | All model metrics + ensemble |
| ⭐ GET | `/features/importance` | Feature importance per model |
| 💰 POST | `/predict` | Price prediction (per-model breakdown) |

### 📝 Prediction Request Example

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

**cURL command:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

## 🖥️ Web Interface (Streamlit)

**URL**: `http://localhost:8501`

### 📑 Dashboard Sections:

| Section | Description | Features |
|---------|-------------|----------|
| 📊 **Data Overview** | Dataset exploration | Table view, distributions, correlation heatmap |
| 🎯 **Performance** | Model analysis | Metrics, feature importance, ensemble weights |
| 💰 **Calculator** | Interactive estimation | Parameter form → instant prediction |
| 💡 **About** | Information | Concept and architecture overview |

## 🐳 Running with Docker

### 📋 Prerequisites

1. **Install Docker Desktop**:
   - Windows/Mac: [Download Docker Desktop](https://www.docker.com/products/docker-desktop/)
   - Linux: `sudo apt-get install docker-ce docker-ce-cli containerd.io`

2. **Start Docker Desktop** (for Windows/Mac):
   - Open Docker Desktop application
   - Wait until status shows "Engine running"
   - Verify Docker is running: `docker --version`

### 🚀 Launch Project

```bash
# Clone repository (if needed)
git clone https://github.com/bohuslavstan/Proj1.git
cd Proj1

# Start containers
docker compose up --build
```

**What happens during build:**
- ⚙️ Installs all dependencies
- 🎓 Automatically trains models (`train.py`)
- 🚀 Launches backend (port 8000) and frontend (port 8501)

### 🔧 If Training Fails

```bash
# Retrain models manually inside container
docker compose exec backend python train.py
```

### 🛑 Stop and Cleanup

```bash
# Stop containers
docker compose down

# Full cleanup (remove volumes)
docker compose down -v
```

## 📂 Project Structure

```
Proj1Boh/
├── 📁 backend/              # FastAPI backend
│   ├── 📊 Housing.csv       # Dataset
│   ├── 🎓 train.py          # Training script
│   ├── 🌐 main.py           # FastAPI server
│   ├── 📥 download_dataset.py  # Data downloader
│   ├── 📄 requirements.txt  # Python dependencies
│   ├── 🐳 Dockerfile        # Backend Docker image
│   └── 📁 models/           # Saved models (generated)
│       ├── rf_pipeline.pkl
│       ├── xgb_pipeline.pkl
│       ├── lgbm_pipeline.pkl
│       ├── ensemble_meta.json
│       ├── metrics.json
│       └── feature_importance.json
├── 📁 frontend/             # Streamlit interface
│   ├── 🎨 app.py            # Streamlit app
│   ├── 📄 requirements.txt  # Python dependencies
│   └── 🐳 Dockerfile        # Frontend Docker image
├── 🐳 docker-compose.yml    # Container orchestration
└── 📖 README.md             # Documentation
```

## 📊 Metrics and Accuracy

### 🎯 Key Metrics:

| Metric | Description | Target Value |
|--------|-------------|-------------|
| **MAPE** | Mean Absolute Percentage Error | **5-7%** |
| **MAE** | Mean Absolute Error | Minimize |
| **RMSE** | Root Mean Squared Error | Minimize |
| **R²** | Coefficient of Determination | Maximize |

**Ensemble Advantage**: Stabilizes variance across individual models for more robust predictions.

## 🔒 Validation and Input Bounds

Server enforces reasonable ranges to prevent nonsensical predictions:

- 📐 **Area**: 500-20,000 sqft
- 🛏️ **Bedrooms**: 1-10
- 🛁 **Bathrooms**: 1-10
- 🏢 **Stories**: 1-5
- 🚗 **Parking**: 0-5

## 💻 Local Development (without Docker)

### Backend (FastAPI)

```bash
# Navigate to backend folder
cd backend

# Install dependencies
pip install -r requirements.txt

# Download dataset (if needed)
python download_dataset.py

# Train models
python train.py

# Start FastAPI server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

✅ **Backend available**: `http://localhost:8000`  
📚 **API Docs**: `http://localhost:8000/docs`

### Frontend (Streamlit)

```bash
# Navigate to frontend folder
cd frontend

# Install dependencies
pip install -r requirements.txt

# Set backend URL (optional)
# Windows PowerShell:
$env:API_BASE_URL="http://localhost:8000"

# Linux/Mac:
export API_BASE_URL="http://localhost:8000"

# Start Streamlit
streamlit run app.py --server.port 8501
```

✅ **Frontend available**: `http://localhost:8501`

## 🛠️ Technologies

### Backend
- 🐍 **Python 3.11**
- ⚡ **FastAPI** - modern web framework
- 🤖 **scikit-learn** - Random Forest
- 🚀 **XGBoost** - gradient boosting
- 💡 **LightGBM** - fast gradient boosting
- 📊 **pandas** / **numpy** - data processing

### Frontend
- 🎨 **Streamlit** - interactive web interface
- 📈 **Plotly** - interactive charts
- 🎯 **pandas** - data analysis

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