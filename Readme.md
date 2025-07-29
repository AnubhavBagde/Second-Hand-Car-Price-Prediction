## 🚗 Second Hand Car Price Prediction
This project is a machine learning web app built using Streamlit that predicts the price of a second-hand car based on key features such as company, model, engine size, mileage, and fuel type.

<img alt="App Screenshot" src="img.png"/>
📌 Features
Predicts the estimated resale price of a used car.

Dynamic Company-Model selection (Model options change based on selected Company).

Trained using Linear Regression on encoded categorical and numerical features.

Interactive Streamlit web app UI with intuitive form inputs.

Model and Encoder saved using Joblib for deployment.

🧩 Inputs Required
The user must input the following car details:

Company (e.g., Audi, BMW)

Model (dynamically loaded per selected Company)

Year of manufacture

Mileage (in miles)

Engine Size (in liters)

Miles Per Gallon (MPG)

Tax (£)

Fuel Type (e.g., Petrol, Diesel)

Transmission Type (e.g., Manual, Automatic)

🧠 Model Training Summary
Encoding: OneHotEncoder used for categorical features (Company, Model, FuelType, Transmission)

Model: Linear Regression from sklearn

Saved files:

car_pred_model.joblib – Trained ML model

the_encoder.joblib – Trained OneHotEncoder