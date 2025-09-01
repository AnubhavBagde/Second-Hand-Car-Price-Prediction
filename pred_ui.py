# pred_ui.py
import streamlit as st
import joblib
from predict_price import amount

st.set_page_config(page_title="Second Hand Car Price Prediction", layout="wide")
st.title("🚗 Second Hand Car Price Prediction")

# Cache loading of artifacts so they are loaded once per session
@st.cache_resource
def load_artifacts():
    artifacts = {}
    artifacts["company_model"] = joblib.load("company&model.joblib")      # dict: company -> [models]
    artifacts["one_hot_company"] = joblib.load("one_hot_encode.joblib")  # OneHotEncoder
    artifacts["model_encoder"] = joblib.load("model_encoded.joblib")     # dict mapping model -> encoded value
    artifacts["scaler"] = joblib.load("scaler_encode.joblib")            # fitted scaler
    artifacts["model_final"] = joblib.load("best_xgb_model.joblib")         # trained model
    return artifacts

art = load_artifacts()
company_model = art["company_model"]
one_hot_company = art["one_hot_company"]
model_encoder = art["model_encoder"]
scaler = art["scaler"]
ml_model = art["model_final"]

# ---------- UI layout (no variable shadowing) ----------
row1_col1, row1_col2, row1_col3 = st.columns(3)
with row1_col1:
    company = st.selectbox("Company of your car", list(company_model.keys()))
with row1_col2:
    car_model = st.selectbox("Model of your car", company_model[company])
with row1_col3:
    year = st.number_input("Year of purchase", min_value=1970, max_value=2070, step=1, value=2018)

# -------- Row 2 --------
row2_col1, row2_col2, row2_col3 = st.columns(3)
with row2_col1:
    transmission = st.selectbox("Transmission type", ['Automatic', 'Semi-Auto', 'Manual', 'Other'])
with row2_col2:
    mileage = st.number_input("Mileage of car", min_value=0, max_value=500000, step=1, value=50000)
with row2_col3:
    fuel_type = st.selectbox("Fuel Type", ['Diesel', 'Petrol', 'Hybrid', 'Electric', 'Other'])

# -------- Row 3 --------
row3_col1, row3_col2, row3_col3 = st.columns(3)
with row3_col1:
    engine_size = st.number_input("Engine size (Litres)", min_value=0.1, max_value=10.0, step=0.1, value=1.6)
with row3_col2:
    tax = st.number_input("Tax (£)", min_value=0.0, max_value=10000.0, step=1.0, value=150.0)
with row3_col3:
    mpg = st.number_input("Miles per gallon (mpg)", min_value=0.1, max_value=1000.0, step=0.1, value=35.0)

# ---------- Predict button ----------
if st.button("Predict Price 💰"):
    try:
        with st.spinner("Predicting..."):
            price = amount(
                company=company,
                model_name=car_model,
                year=year,
                mileage=mileage,
                engine_size=engine_size,
                mpg=mpg,
                tax=tax,
                transmission=transmission,
                fuel_type=fuel_type,
                one_hot_company=one_hot_company,
                model_encoder=model_encoder,
                scaler=scaler,
                model_final=ml_model
            )
        st.success(f"Estimated Car Price: £{round(price,2)}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        raise
