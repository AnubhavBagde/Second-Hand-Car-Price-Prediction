## 🚗 Second Hand Car Price Prediction
This project is a machine learning web app built using Streamlit that predicts the price of a second-hand car based 
on key features such as company, 
model, engine size, mileage,transmission type,year,tax,miles per gallon and fuel type.

<img alt="App Screenshot" src="car_prediction.png"/>
### 📌 Features
Predicts the estimated resale price of a used car.

Dynamic Company-Model selection (Model options change based on selected Company).

Trained using Linear Regression on encoded categorical and numerical features.

Interactive Streamlit web app UI with intuitive form inputs.

Model and Encoder saved using Joblib for deployment.

### 🧩 Inputs Required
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
### Outlier Detection and Removal:
Outilers have been removed by Inter quartile range technique
### 🧠 Model Training Summary
Encoding: 
More than one type of encoding techniques have been use
for Company name column-> One Hot Encoding
for model name column ->Target Encoding (field filled with sum of the price for that company)
for transmission,fuel type -> Label Encoding
### Scaling Technique:
Min Max Scaling technique has been use to scale input feature
### Model:

Linear Regression is only 86% accurate
after trying lasso ,ridge regression which have not passed the 90% criterion of the accuracy.
XGBOOST has give 96% accuracy

### Saved files:

best_xgb_model.joblib – Trained ML model
one_hot_encode.joblib – Trained OneHotEncoder
scaler_encode.joblib - For scaling the input features
comapany&model.joblib - dictionary having {company:value}
model_encoded.joblib - encoded model type 
