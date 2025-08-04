# src/model.py

import pandas as pd
from sklearn.linear_model import LinearRegression

def train_linear_regression_model(X, y):
    """
    Initializes and trains a linear regression model.

    Args:
        X (pd.DataFrame): The features for training.
        y (pd.Series): The target variable for training.

    Returns:
        LinearRegression: The trained model object.
    """
    print("Training the linear regression model...")
    model = LinearRegression()
    model.fit(X, y)
    
    # Display the learned coefficients for interpretation
    print("\n--- Model Training Complete ---")
    print(f"Model Intercept (Base Price): ${model.intercept_:,.2f}")
    
    # Create a readable format for coefficients
    coef_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
    print("Model Coefficients:")
    print(coef_df)
    
    return model
