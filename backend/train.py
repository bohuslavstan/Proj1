import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, 'Housing.csv')
ARTIFACT_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

def load_data(path):
    df = pd.read_csv(path)
    return df