import streamlit as st
import requests

st.set_page_config(page_title="Taxi Fare Prediction", layout="centered")

st.title("🚕 Taxi Fare Prediction")
st.write("Enter trip details to predict the taxi fare")

# User inputs
distance = st.number_input("Trip Distance (km)", min_value=0.1, value=5.0)
passengers = st.slider("Passenger Count", 1, 8, 1)
hour = st.slider("Hour of Day", 0, 23, 12)
weekday = st.slider("Day of Week (0 = Monday, 6 = Sunday)", 0, 6, 3)

# Predict button
if st.button("Predict Fare"):
    payload = {
        "distance_km": distance,
        "passenger_count": passengers,
