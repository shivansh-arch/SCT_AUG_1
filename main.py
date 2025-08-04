# main.py (Final Version)

import sys
import os

# This block adds the project root to the Python path, allowing us to import from 'src'
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from src.data_loader import load_data, get_features_and_target
from src.model import train_linear_regression_model
from src.predictor import predict_price

# --- Configuration (Updated with correct column names) ---
DATA_FILE_PATH = "data/house_data.csv"
# FIX: Using the actual column names from your file
FEATURES = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
TARGET_COLUMN = 'SalePrice' # FIX: Using the correct target column name

def run_pipeline():
    """
    Executes the full pipeline: load data, train model, and make a prediction.
    """
    # 1. Load Data
    house_df = load_data(DATA_FILE_PATH)
    
    # Handle potential missing values by filling them with the median
    for col in FEATURES:
        if house_df[col].isnull().any():
            median_val = house_df[col].median()
            house_df[col].fillna(median_val, inplace=True)

    X, y = get_features_and_target(house_df, FEATURES, TARGET_COLUMN)
    
    # 2. Train Model
    model = train_linear_regression_model(X, y)
    
    # 3. Make a Prediction on a New House
    # FIX: Using the new feature names for the prediction
    new_house_to_price = {
        'GrLivArea': 2050,
        'BedroomAbvGr': 4,
        'FullBath': 3
    }
    
    predicted_price = predict_price(model, new_house_to_price)
    
    print("\n--- Making a New Prediction ---")
    print(f"Details of the new house: {new_house_to_price}")
    print(f"Predicted Price: ${predicted_price:,.2f}")


if __name__ == "__main__":
    run_pipeline()
