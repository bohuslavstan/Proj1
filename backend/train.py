import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, 'Housing.csv')
ARTIFACT_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

def load_data(path):
    df = pd.read_csv(path)
    return df

def feature_engineering(df):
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