# predict_price.py
import joblib
import numpy as np
import pandas as pd
ml_model = joblib.load("best_xgb_model.joblib")
# ---------------- Encoding Helpers ---------------- #
def transmission_encode(transmission_type: str):
    mapping = {"Manual": 1, "Automatic": 2, "Semi-Auto": 3, "Other": 4}
    return mapping.get(transmission_type, 4)  # default Other

def fueltype_encode(fuel_type: str):
    mapping = {"Petrol": 1, "Diesel": 2, "Hybrid": 3, "Other": 4, "Electric": 5}
    return mapping.get(fuel_type, 4)  # default Other

def model_encode(car_model: str, model_encoder: dict):
    """
    model_encoder is expected to be a dict mapping model name -> encoded value (int/float).
    """
    if car_model in model_encoder:
        val = model_encoder[car_model]
        # If mapping returns array-like, make sure to return scalar
        if isinstance(val, (list, tuple, np.ndarray)):
            return np.array(val).ravel()[0]
        return val
    else:
        # fallback behavior: raise informative error
        raise ValueError(f"Model '{car_model}' not found in model encoding mapping.")

def _ensure_dense_2d(arr):
    """
    Convert possible sparse/dense arrays to a 2D numpy array with shape (1, n).
    """
    # if it's a sparse matrix or has toarray
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim == 2:
        # already (1, n) or (m, n) - if more than 1 row, keep as is
        pass
    else:
        # flatten extra dims
        arr = arr.reshape(1, -1)
    return arr

# ---------------- Prediction Function ---------------- #
def amount(company,
                  model_name,
                  year,
                  mileage,
                  engine_size,
                  mpg,
                  tax,
                  transmission,
                  fuel_type,
                  one_hot_company,
                  model_encoder,
                  scaler,
                  model_final):
    """
    Predict price given inputs and artifacts.

    Args:
        company (str)
        model_name (str)
        year, mileage, engine_size, mpg, tax (numbers)
        transmission (str)
        fuel_type (str)
        one_hot_company: fitted sklearn OneHotEncoder
        model_encoder: dict mapping model_name -> encoded numeric
        scaler: fitted scaler with transform method (expects columns ['year','mileage','engineSize','mpg','tax'])
        model_final: trained model (with .predict)

    Returns:
        float: predicted price
    """

    # --- encode company (OneHotEncoder) ---
    company_encoded = one_hot_company.transform([[company]])
    company_encoded = _ensure_dense_2d(company_encoded)   # (1, n_companies)

    # --- other categorical encodings (ensure shape (1,1)) ---
    model_encoded_val = np.array([[model_encode(model_name, model_encoder)]]).reshape(1, -1)
    transmission_encoded = np.array([[transmission_encode(transmission)]]).reshape(1, -1)
    fuel_encoded = np.array([[fueltype_encode(fuel_type)]]).reshape(1, -1)

    # --- scale numeric features ---
    cols = ['year', 'mileage', 'engineSize', 'mpg', 'tax']
    numeric_df = pd.DataFrame([[year, mileage, engine_size, mpg, tax]], columns=cols)
    scaled_numeric = scaler.transform(numeric_df)  # shape (1, 5)
    scaled_numeric = _ensure_dense_2d(scaled_numeric)

    # --- final concat (all 2D with shape (1, n_i)) ---
    final_features = np.hstack([
        company_encoded,
        model_encoded_val,
        transmission_encoded,
        fuel_encoded,
        scaled_numeric
    ])   # (1, total_features)

    # --- predict and return scalar ---
    preds = ml_model.predict(final_features)  # array-like
    #return scalar float for convenience
    return float(np.asarray([preds]).ravel()[0])

