import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load model and encoders
model = joblib.load("car_pred_model1.joblib")
encoded = joblib.load("the_encoder1.joblib")

st.title("🚗 Second Hand Car Price Prediction")

company_model_map = {
        'Mercedes-Benz': [' C Class', ' SLK', ' S Class', ' SL CLASS', ' G Class', ' GLE Class',
                          ' GLA Class', ' A Class', ' B Class', ' GLC Class', ' C Class',
                          ' E Class', ' GL Class', ' CLS Class', ' CLC Class', ' CLA Class',
                          ' V Class', ' M Class', ' CL Class', ' GLS Class', ' GLB Class',
                          ' X-CLASS', '180', ' CLK', ' R Class', '230', '220', '200'],
        'Audi': [' A1', ' A6', ' A4', ' A3', ' Q3', ' Q5', ' A5', ' S4', ' Q2',
                 ' A7', ' TT', ' Q7', ' RS6', ' RS3', ' A8', ' Q8', ' RS4', ' RS5',
                 ' R8', ' SQ5', ' S8', ' SQ7', ' S3', ' S5', ' A2', ' RS7'],
        'BMW': [' 5 Series', ' 6 Series', ' 1 Series', ' 7 Series', ' 2 Series',
                ' 4 Series', ' X3', ' 3 Series', ' X5', ' X4', ' i3', ' X1', ' M4',
                ' X2', ' X6', ' 8 Series', ' Z4', ' X7', ' M5', ' i8', ' M2',
                ' M3', ' M6', ' Z3'],
        'Ford': [' Fiesta', ' Focus', ' Puma', ' Kuga', ' EcoSport', ' C-MAX',
                 ' Mondeo', ' Ka+', ' Tourneo Custom', ' S-MAX', ' B-MAX', ' Edge',
                 ' Tourneo Connect', ' Grand C-MAX', ' KA', ' Galaxy', ' Mustang',
                 ' Grand Tourneo Connect', ' Fusion', ' Ranger', ' Streetka',
                 ' Escort', ' Transit Tourneo'],
        'Hyundi': [' I20', ' Tucson', ' I10', ' IX35', ' I30', ' I40', ' Ioniq',
                   ' Kona', ' Veloster', ' I800', ' IX20', ' Santa Fe', ' Accent',
                   ' Terracan', ' Getz', ' Amica'],
        'Skoda': [' Octavia', ' Citigo', ' Yeti Outdoor', ' Superb', ' Kodiaq',
                  ' Rapid', ' Karoq', ' Fabia', ' Yeti', ' Scala', ' Roomster',
                  ' Kamiq'],
        'Toyota': [' GT86', ' Corolla', ' RAV4', ' Yaris', ' Auris', ' Aygo', ' C-HR',
                   ' Prius', ' Avensis', ' Verso', ' Hilux', ' PROACE VERSO',
                   ' Land Cruiser', ' Supra', ' Camry', ' Verso-S', ' IQ',
                   ' Urban Cruiser'],
        'Vauxhall': [' Corsa', ' Astra', ' Viva', ' Mokka', ' Mokka X', ' Crossland X',
                     ' Zafira', ' Meriva', ' Zafira Tourer', ' Adam', ' Grandland X',
                     ' Antara', ' Insignia', ' Ampera', ' GTC', ' Combo Life',
                     ' Vivaro', ' Cascada', ' Kadjar', ' Agila', ' Tigra', ' Vectra'],
        'Volkswagen': [' T-Roc', ' Golf', ' Passat', ' T-Cross', ' Polo', ' Tiguan',
                       ' Sharan', ' Up', ' Scirocco', ' Beetle', ' Caddy Maxi Life',
                       ' Caravelle', ' Touareg', ' Arteon', ' Touran', ' Golf SV',
                       ' Amarok', ' Tiguan Allspace', ' Shuttle', ' Jetta', ' CC',
                       ' California', ' Caddy Life', ' Caddy', ' Caddy Maxi', ' Eos',
                       ' Fox']
    }

with st.form("car_input_form"):
    st.subheader("Enter Car Details")

    # Company & Model Selection
    company_list = sorted(company_model_map.keys())
    selected_company = st.selectbox("Select Company", company_list)
    model_list = sorted([m.strip() for m in company_model_map[selected_company]])
    selected_model = st.selectbox("Select Model", model_list)

    # Categorical Inputs
    fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "Electric", "Other"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic", "Semi-Auto", "Other"])

    # Numeric Inputs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        tax = st.number_input("Tax (£)", min_value=0)
        year = st.number_input("Year", min_value=2011, max_value=2020)
    with col2:
        engine_size = st.number_input("Engine Size (L)", min_value=0.0, step=0.1)
    with col3:
        mpg = st.number_input("Miles per Gallon", min_value=0.0, step=0.1)
    with col4:
        mileage = st.number_input("Mileage", min_value=1000, max_value=1000000)

    submitted = st.form_submit_button("Predict Price")

if submitted:
    # Create DataFrame for one-hot encoding
    input_cat_df = pd.DataFrame([[selected_model.strip(), selected_company.strip(), fuel_type, transmission]],
                                columns=["model", "Company", "fuelType", "transmission"])
    # Encode categorical variables using the loaded encoder
    encoded_cat = encoded.transform(input_cat_df)

    # Create numeric input array
    numeric_data = np.array([[year, mileage, engine_size, mpg, tax]])

    # Combine categorical and numeric features
    final_input = np.hstack([encoded_cat, numeric_data])

    # Predict and display result
    predicted_price = model.predict(final_input)[0]
    st.success(f"Estimated Price: £{predicted_price:,.2f}")
