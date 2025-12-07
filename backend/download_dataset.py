
import kagglehub
import shutil
from pathlib import Path

def download_dataset():
    print("Downloading Housing Price Prediction dataset from Kaggle...")
    
    # Download latest version
    path = kagglehub.dataset_download("harishkumardatalab/housing-price-prediction")
    
    print(f"Dataset downloaded to: {path}")
    
    # Find Housing.csv in downloaded path
    dataset_path = Path(path)
    housing_csv = None
    
    # Search for Housing.csv (case-insensitive)
    for file in dataset_path.rglob("*"):
        if file.name.lower() == "housing.csv":
            housing_csv = file
            break
    
    if housing_csv:
        # Copy to backend directory
        backend_dir = Path(__file__).parent
        target_path = backend_dir / "Housing.csv"
        shutil.copy(housing_csv, target_path)
        print(f"Housing.csv copied to: {target_path}")
        return True
    else:
        print("Warning: Housing.csv not found in downloaded dataset!")
        return False

if __name__ == "__main__":
    download_dataset()
