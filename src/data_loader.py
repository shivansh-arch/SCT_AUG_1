# src/data_loader.py

import pandas as pd

def load_data(file_path):
    """
    Loads data from a CSV file into a pandas DataFrame.

    Args:
        file_path (str): The path to the CSV file.

    Returns:
        pd.DataFrame: The loaded data.
    """
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    return df

def get_features_and_target(df, features, target_column):
    """
    Separates the DataFrame into features (X) and target (y).

    Args:
        df (pd.DataFrame): The input DataFrame.
        features (list): A list of column names to be used as features.
        target_column (str): The name of the target column.

    Returns:
        tuple: A tuple containing the features DataFrame (X) and target Series (y).
    """
    X = df[features]
    y = df[target_column]
    return X, y
