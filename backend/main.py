import os
import pandas as pd
import json
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Dict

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
preprocessor_features = None

def safe_load_artifacts():
    global loaded_models, metrics, feature_importance, preprocessor_features
    if not os.path.isdir(ARTIFACT_DIR):
        return
    # Load pipelines
    for name, fname in MODEL_FILES.items():
        fpath = os.path.join(ARTIFACT_DIR, fname)
        if os.path.isfile(fpath) and fname.endswith('.pkl'):
            try:
                loaded_models[name] = joblib.load(fpath)
            except Exception:
                pass
    # Load metrics
    mpath = os.path.join(ARTIFACT_DIR, METRICS_FILE)
    if os.path.isfile(mpath):
        try:
            with open(mpath, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
        except Exception:
            metrics = {}
    # Load feature importance
    fipath = os.path.join(ARTIFACT_DIR, IMPORTANCE_FILE)
    if os.path.isfile(fipath):
        try:
            with open(fipath, 'r', encoding='utf-8') as f:
                feature_importance = json.load(f)
        except Exception:
            feature_importance = {}
    # Determine numeric/categorical features for validation
    if os.path.isfile(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            preprocessor_features = [c for c in df.columns if c != 'price']
        except Exception:
            preprocessor_features = None

safe_load_artifacts()

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(loaded_models.keys())}

@app.get("/models/performance")
def get_performance():
    if not metrics:
        raise HTTPException(status_code=404, detail="Metrics not available. Train models first.")
    return metrics

@app.get("/features/importance")
def get_importance():
    if not feature_importance:
        raise HTTPException(status_code=404, detail="Feature importance not available. Train models first.")
    return feature_importance

@app.get("/data/summary")
def data_summary():
    if not os.path.isfile(DATA_PATH):
        raise HTTPException(status_code=404, detail="Dataset not found")
    df = pd.read_csv(DATA_PATH)
    summary = {
        "rows": len(df),
        "columns": list(df.columns),
        "numeric_stats": df.describe().to_dict(),
        "categorical_counts": {col: df[col].value_counts().to_dict() for col in df.columns if df[col].dtype == object}
    }
    return summary

@app.get("/data/head")
def data_head(n: int = None):
    if not os.path.isfile(DATA_PATH):
        raise HTTPException(status_code=404, detail="Dataset not found")
    df = pd.read_csv(DATA_PATH)
    return json.loads(df.head(n).to_json(orient='records'))

def prepare_dataframe(payload):
    """Prepare input dataframe with feature engineering"""
    df = pd.DataFrame([payload])
    
    # Apply same feature engineering as in training - MUST BE IN SAME ORDER
    # First create engineered features
    df['price_per_sqft'] = df['price'] / df['area'].replace(0, np.nan)
    df['bath_per_bed'] = df['bathrooms'] / df['bedrooms'].replace(0, np.nan)
    df['rooms_total'] = df['bedrooms'] + df['bathrooms']
    
    # Fill any inf/na from divisions
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)
    
    # IMPORTANT: Ensure column order matches training
    # Expected order: all input features + engineered features
    expected_cols = [
        'area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 
        'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 
        'parking', 'prefarea', 'furnishingstatus',
        'price_per_sqft', 'bath_per_bed', 'rooms_total'
    ]
    
    # Reorder columns to match training
    df = df[expected_cols]
    
    return df

class PredictRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    area: float = Field(..., ge=500, le=20000, description="Property area in square feet", examples=[7500])
    bedrooms: int = Field(..., ge=0, le=10, description="Number of bedrooms (0-10)", examples=[3])
    bathrooms: int = Field(..., ge=0, le=10, description="Number of bathrooms (0-10)", examples=[2])
    stories: int = Field(..., ge=0, le=5, description="Number of stories/floors (0-5)", examples=[2])
    mainroad: str = Field(..., pattern='^(yes|no)$', description="On main road (yes/no)", examples=["yes"])
    guestroom: str = Field(..., pattern='^(yes|no)$', description="Has guest room (yes/no)", examples=["no"])
    basement: str = Field(..., pattern='^(yes|no)$', description="Has basement (yes/no)", examples=["yes"])
    hotwaterheating: str = Field(..., pattern='^(yes|no)$', description="Has hot water heating (yes/no)", examples=["no"])
    airconditioning: str = Field(..., pattern='^(yes|no)$', description="Has air conditioning (yes/no)", examples=["yes"])
    parking: int = Field(..., ge=0, le=5, description="Number of parking spots", examples=[2])
    prefarea: str = Field(..., pattern='^(yes|no)$', description="In preferred area (yes/no)", examples=["yes"])
    furnishingstatus: str = Field(..., pattern='^(furnished|semi-furnished|unfurnished)$', description="Furnishing status", examples=["semi-furnished"])
    model_choice: Optional[str] = Field(default="random_forest", description="Model to use: random_forest, xgboost, lightgbm")

class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    predicted_price: float = Field(..., description="Final prediction")
    price_range: Dict[str, float] = Field(..., description="Price range (±5%)")
    model_predictions: Dict[str, float] = Field(..., description="Individual model predictions")


@app.get("/")
def root():
    """Root endpoint with API information and available endpoints"""
    return {
        "message": "Property Valuation API", 
        "documentation": "/docs",
        "endpoints": ["/predict", "/models/performance", "/features/importance", "/data/summary"]
    }