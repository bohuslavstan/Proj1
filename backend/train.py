import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import json
import joblib


BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, 'Housing.csv')
ARTIFACT_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

TEST_SIZE = 0.2
RANDOM_STATE = 42

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    # Basic derived features
    df['price_per_sqft'] = df['price'] / df['area'].replace(0, np.nan)
    df['bath_per_bed'] = df['bathrooms'] / df['bedrooms'].replace(0, np.nan)
    df['rooms_total'] = df['bedrooms'] + df['bathrooms']
    # Fill any inf/na from divisions
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(0)
    return df

def get_preprocessor(df: pd.DataFrame):
    target = 'price'
    base_features = [c for c in df.columns if c != target]
    # Separate numerics / categoricals
    numeric_features = [c for c in base_features if df[c].dtype != object]
    categorical_features = [c for c in base_features if df[c].dtype == object]
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])
    return preprocessor, numeric_features, categorical_features

def train_models(df: pd.DataFrame):
    target = 'price'
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    preprocessor, num_feats, cat_feats = get_preprocessor(df)

    models = {}

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf_pipeline = Pipeline([
        ('prep', preprocessor),
        ('regressor', rf)
    ])
    rf_pipeline.fit(X_train, y_train)
    models['random_forest'] = rf_pipeline

    xgb_model = xgb.XGBRegressor(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        reg_lambda=1.0
    )
    xgb_pipeline = Pipeline([
        ('prep', preprocessor),
        ('regressor', xgb_model)
    ])
    xgb_pipeline.fit(X_train, y_train)
    models['xgboost'] = xgb_pipeline

    lgbm_model = lgb.LGBMRegressor(
        n_estimators=800,
        max_depth=-1,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE
    )
    lgbm_pipeline = Pipeline([
        ('prep', preprocessor),
        ('regressor', lgbm_model)
    ])
    lgbm_pipeline.fit(X_train, y_train)
    models['lightgbm'] = lgbm_pipeline

    # Evaluate each model
    metrics = {}
    preds_test_all = {}

    for name, pipe in models.items():
        preds = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = mean_squared_error(y_test, preds, squared=False)
        r2 = r2_score(y_test, preds)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
        metrics[name] = {
            'MAE': round(mae, 2),
            'RMSE': round(rmse, 2),
            'R2': round(r2, 4),
            'MAPE_%': round(mape, 2)
        }
        preds_test_all[name] = preds

    # Ensemble weights (inverse RMSE)
    rmse_values = {k: v['RMSE'] for k, v in metrics.items()}
    inv = {k: 1.0 / v for k, v in rmse_values.items()}
    total_inv = sum(inv.values())
    weights = {k: round(v / total_inv, 4) for k, v in inv.items()}

    # Build ensemble prediction for test set
    ensemble_preds = np.zeros_like(list(preds_test_all.values())[0])
    for name, preds in preds_test_all.items():
        ensemble_preds += preds * weights[name]
    ensemble_mae = mean_absolute_error(y_test, ensemble_preds)
    ensemble_rmse = mean_squared_error(y_test, ensemble_preds, squared=False)
    ensemble_r2 = r2_score(y_test, ensemble_preds)
    ensemble_mape = np.mean(np.abs((y_test - ensemble_preds) / y_test)) * 100
    metrics['ensemble'] = {
        'MAE': round(ensemble_mae, 2),
        'RMSE': round(ensemble_rmse, 2),
        'R2': round(ensemble_r2, 4),
        'MAPE_%': round(ensemble_mape, 2),
        'weights': weights
    }

    # Feature importance aggregation
    importance = {}
    for name, pipe in models.items():
        reg = pipe.named_steps['regressor']
        try:
            raw_importances = reg.feature_importances_
        except AttributeError:
            continue
        # Get transformed feature names
        prep = pipe.named_steps['prep']
        num_feats = prep.transformers_[0][2]
        cat_feats = prep.transformers_[1][2]
        encoder: OneHotEncoder = prep.named_transformers_['cat']
        cat_expanded = []
        for feat, cats in zip(cat_feats, encoder.categories_):
            for c in cats:
                cat_expanded.append(f"{feat}={c}")
        all_feature_names = list(num_feats) + cat_expanded
        # Map importances
        mapped = dict(zip(all_feature_names, raw_importances))
        # Aggregate categorical back to original feature
        aggregated = {}
        for f, imp in mapped.items():
            if '=' in f:
                root = f.split('=')[0]
                aggregated[root] = aggregated.get(root, 0) + imp
            else:
                aggregated[f] = aggregated.get(f, 0) + imp
        # Normalize aggregated
        total_imp = sum(aggregated.values()) or 1.0
        aggregated_norm = {k: round(v/total_imp, 4) for k, v in aggregated.items()}
        importance[name] = dict(sorted(aggregated_norm.items(), key=lambda x: x[1], reverse=True))

    # Persist artifacts
    joblib.dump(models['random_forest'], os.path.join(ARTIFACT_DIR, 'rf_pipeline.pkl'))
    joblib.dump(models['xgboost'], os.path.join(ARTIFACT_DIR, 'xgb_pipeline.pkl'))
    joblib.dump(models['lightgbm'], os.path.join(ARTIFACT_DIR, 'lgbm_pipeline.pkl'))
    with open(os.path.join(ARTIFACT_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(ARTIFACT_DIR, 'feature_importance.json'), 'w', encoding='utf-8') as f:
        json.dump(importance, f, indent=2)
    with open(os.path.join(ARTIFACT_DIR, 'ensemble_meta.json'), 'w', encoding='utf-8') as f:
        json.dump({'weights': weights}, f, indent=2)

    return metrics, importance

if __name__ == '__main__':
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(f'Dataset not found at {DATA_PATH}')
    df = load_data(DATA_PATH)
    df = feature_engineering(df)
    metrics, importance = train_models(df)
    print('Training complete.')
    print(json.dumps(metrics, indent=2))