from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Dict, Any
import os
import json
import joblib
import pandas as pd
import numpy as np

APP_TITLE = "Property Valuation API"
VERSION = "1.0.0"
DESCRIPTION = """
🏠 **Property Valuation API** - Automated residential property price estimation.

## Features

* **Instant Predictions**: Get property valuations within seconds
* **Multiple Models**: Random Forest, XGBoost, LightGBM + Ensemble
* **Performance Metrics**: MAE, RMSE, R², MAPE for each model
* **Feature Importance**: Understand which features drive prices
* **Data Exploration**: Browse dataset statistics and samples

## Accuracy

Target: **5-7% MAPE** (Mean Absolute Percentage Error)

Models are trained on the Kaggle Housing Price Prediction dataset.
"""

app = FastAPI(
    title=APP_TITLE, 
    version=VERSION,
    description=DESCRIPTION,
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
    "ensemble": "ensemble_meta.json"
}
METRICS_FILE = "metrics.json"
IMPORTANCE_FILE = "feature_importance.json"
DATA_PATH = os.path.join(os.path.dirname(__file__), "Housing.csv")

loaded_models: Dict[str, Any] = {}
metrics: Dict[str, Any] = {}
feature_importance: Dict[str, Any] = {}
preprocessor_features: Optional[list] = None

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
        elif name == 'ensemble' and os.path.isfile(fpath):
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    loaded_models[name] = json.load(f)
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
    model_choice: Optional[str] = Field(default="ensemble", description="Model to use: random_forest, xgboost, lightgbm, or ensemble")

class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    
    predicted_price: float = Field(..., description="Final ensemble prediction")
    price_range: Dict[str, float] = Field(..., description="Price range (±5%)")
    model_predictions: Dict[str, float] = Field(..., description="Individual model predictions")
    ensemble_weights: Optional[Dict[str, float]] = Field(None, description="Model weights in ensemble")

@app.get("/health", tags=["System"])
def health():
    """Check API health status and loaded models"""
    return {"status": "ok", "models_loaded": list(loaded_models.keys())}

@app.get("/models/performance", tags=["Analytics"])
def get_performance():
    """Get performance metrics for all trained models"""
    if not metrics:
        raise HTTPException(status_code=404, detail="Metrics not available. Train models first.")
    return metrics

@app.get("/features/importance", tags=["Analytics"])
def get_importance():
    """Get feature importance for each model"""
    if not feature_importance:
        raise HTTPException(status_code=404, detail="Feature importance not available. Train models first.")
    return feature_importance

@app.get("/data/summary", tags=["Data"])
def data_summary():
    """Get dataset summary statistics"""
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

@app.get("/data/head", tags=["Data"])
def data_head(n: int = None):
    """Get first N rows of the dataset"""
    if not os.path.isfile(DATA_PATH):
        raise HTTPException(status_code=404, detail="Dataset not found")
    df = pd.read_csv(DATA_PATH)
    return json.loads(df.head(n).to_json(orient='records'))

def _prepare_dataframe(payload: Dict[str, Any]) -> pd.DataFrame:
    """Prepare input dataframe with feature engineering"""
    df = pd.DataFrame([payload])
    
    # Apply same feature engineering as in training - MUST BE IN SAME ORDER
    # First create engineered features
    df['price_per_sqft'] = 0  # Placeholder since we don't have price yet
    # df['price_per_sqft'] = df['price'] / df['area'].replace(0, np.nan)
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

@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(req: PredictRequest):
    """
    Predict property price based on features.
    
    Returns predictions from all models plus a weighted ensemble prediction.
    The price range represents ±5% variance.
    
    **Example Request:**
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
      "furnishingstatus": "semi-furnished"
    }
    ```
    """
    if not loaded_models:
        raise HTTPException(status_code=503, detail="Models not loaded. Train first.")
    
    input_dict = req.dict()
    model_choice = input_dict.pop('model_choice', 'ensemble')
    
    # Validate model choice
    if model_choice not in ['random_forest', 'xgboost', 'lightgbm', 'ensemble']:
        raise HTTPException(status_code=400, detail=f"Invalid model choice: {model_choice}")
    
    df_input = _prepare_dataframe(input_dict)
    model_preds = {}
    for name, model in loaded_models.items():
        if name == 'ensemble':
            continue
        try:
            pred = model.predict(df_input)[0]
            print(f"Model {name} prediction: {pred}, type: {type(pred)}, isnan: {np.isnan(pred)}, isinf: {np.isinf(pred)}")
            # Check for invalid values
            if np.isnan(pred) or np.isinf(pred):
                print(f"Model {name} produced invalid prediction: {pred}")
                model_preds[name] = None
            else:
                model_preds[name] = float(pred)
        except Exception as e:
            print(f"Model {name} prediction failed: {e}")
            model_preds[name] = None
    
    print(f"All model predictions: {model_preds}")
    
    # Filter out None values for ensemble calculation
    valid_preds = {k: v for k, v in model_preds.items() if v is not None}
    
    if not valid_preds:
        raise HTTPException(status_code=500, detail="All models failed to produce valid predictions")
    
    # Calculate ensemble or use selected model
    if model_choice == 'ensemble':
        ensemble_meta = loaded_models.get('ensemble')
        if ensemble_meta and valid_preds:
            weights = ensemble_meta.get('weights', {})
            valid_weights = {k: weights.get(k, 0) for k in valid_preds.keys()}
            total_w = sum(valid_weights.values()) or 1.0
            ensemble_price = sum(valid_preds[k] * valid_weights[k] for k in valid_preds.keys()) / total_w
        else:
            ensemble_price = float(np.mean(list(valid_preds.values())))
            weights = None
    else:
        # Use specific model
        if model_choice not in valid_preds:
            raise HTTPException(status_code=500, detail=f"Model {model_choice} failed to produce valid prediction")
        ensemble_price = valid_preds[model_choice]
        weights = {model_choice: 1.0}
    
    if np.isnan(ensemble_price) or np.isinf(ensemble_price):
        raise HTTPException(status_code=500, detail="Prediction resulted in invalid value")
    
    price_range = {"min": ensemble_price * 0.95, "max": ensemble_price * 1.05}
    clean_preds = {k: (round(v, 2) if v is not None else 0.0) for k, v in model_preds.items()}
    
    return PredictResponse(
        predicted_price=round(ensemble_price, 2),
        price_range={"min": round(price_range['min'], 2), "max": round(price_range['max'], 2)},
        model_predictions=clean_preds,
        ensemble_weights=weights
    )

@app.get("/", tags=["System"])
def root():
    """Root endpoint with API information and available endpoints"""
    return {
        "message": "Property Valuation API", 
        "version": VERSION,
        "documentation": "/docs",
        "endpoints": ["/predict", "/models/performance", "/features/importance", "/data/summary"]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)