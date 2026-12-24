"""
app.py
------
Streamlit web app for the Car Price Prediction project (real CarDekho data).
Run locally with:

    streamlit run app.py
"""

import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

CURRENT_YEAR = 2026

@st.cache_resource
def load_model():
    return joblib.load("models/car_price_model.pkl")

model = load_model()

st.title("🚗 Car Price Prediction")
st.write("Predict the resale value of a used car, trained on real used-car "
         "listing data (CarDekho dataset).")

col1, col2 = st.columns(2)

with col1:
    car_name = st.text_input("Car Name (e.g. swift, city, fortuner)", "swift")
    year = st.slider("Manufacturing Year", 2003, 2025, 2018)
    present_price = st.number_input("Present (Showroom) Price — Lakhs", 0.1, 100.0, 6.5, step=0.1)
    kms_driven = st.number_input("Kilometers Driven", 500, 500000, 30000, step=1000)

with col2:
    fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
    seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
    owner = st.selectbox("Number of Previous Owners", [0, 1, 3])

if st.button("Predict Price", type="primary"):
    car_age = CURRENT_YEAR - year
    brand = car_name.strip().split()[0].lower() if car_name.strip() else "unknown"

    input_df = pd.DataFrame([{
        "present_price": present_price,
        "kms_driven": kms_driven,
        "fuel_type": fuel_type,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "car_age": car_age,
        "brand": brand,
    }])

    price = model.predict(input_df)[0]
    st.success(f"### Estimated Selling Price: ₹ {price:.2f} Lakhs")
    st.caption("Prediction from the best-performing model, trained on real CarDekho listings.")

st.divider()
st.caption("Built as part of a Data Science Internship project — Car Price Prediction.")
