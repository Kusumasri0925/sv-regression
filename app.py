import streamlit as st
import joblib
import numpy as np

model = joblib.load("svr_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("House Price Predictor using SVR")

area = st.number_input("Area")
bedrooms = st.number_input("Bedrooms")
bathrooms = st.number_input("Bathrooms")
stories = st.number_input("Stories")
parking = st.number_input("Parking")

if st.button("Predict Price"):

    data = np.array([[area, bedrooms, bathrooms, stories, parking]])

    scaled_data = scaler.transform(data)

    prediction = model.predict(scaled_data)

    st.success(f"Predicted House Price: {prediction[0]:,.2f}")