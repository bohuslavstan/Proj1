import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_FILES = {
    "random_forest": "rf_pipeline.pkl",
    "xgboost": "xgb_pipeline.pkl",
    "lightgbm": "lgbm_pipeline.pkl",
}
METRICS_FILE = "metrics.json"
IMPORTANCE_FILE = "feature_importance.json"
DATA_PATH = os.path.join(os.path.dirname(__file__), "Housing.csv")

loaded_models = {}
metrics = {}
feature_importance = {}
