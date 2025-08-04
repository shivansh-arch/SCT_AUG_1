# src/predictor.py

import pandas as pd

def predict_price(model, new_data_dict):
    """
    Predicts the price for a new house using the trained model.

    Args:
        model (LinearRegression): The trained scikit-learn model.
        new_data_dict (dict): A dictionary containing the features of the new house.
                              Example: {'GrLivArea': 2050, 'BedroomAbvGr': 4, 'FullBath': 3}

    Returns:
        float: The predicted price of the house.
    """
    # Convert the dictionary to a DataFrame with a single row
    new_df = pd.DataFrame([new_data_dict])
    
    # This is the crucial fix.
    # We ensure the DataFrame columns match the model's expected feature names,
    # which prevents KeyErrors.
    new_df = new_df[model.feature_names_in_]

    # Use the model to predict the price
    prediction = model.predict(new_df)
    
    return prediction[0]
