import streamlit as st
import joblib
import pandas as pd

st.title("🌧️ Rainfall Prediction App")

# Modeli yükle
model = joblib.load("rainfall.pkl")

st.subheader("Meteorolojik Değerleri Giriniz")

day = st.number_input("Day", min_value=1, max_value=31, value=1)
pressure = st.number_input("Pressure", value=1012.0)
maxtemp = st.number_input("Max Temp", value=30.0)
temparature = st.number_input("Temperature", value=25.0)
mintemp = st.number_input("Min Temp", value=20.0)
dewpoint = st.number_input("Dew Point", value=18.0)
humidity = st.number_input("Humidity", value=60.0)
cloud = st.number_input("Cloud", value=50.0)
sunshine = st.number_input("Sunshine", value=8.0)
winddirection = st.number_input("Wind Direction", value=180.0)
windspeed = st.number_input("Wind Speed", value=10.0)

if st.button("Tahmin Yap"):

    input_data = pd.DataFrame([{
        "day": day,
        "pressure": pressure,
        "maxtemp": maxtemp,
        "temparature": temparature,
        "mintemp": mintemp,
        "dewpoint": dewpoint,
        "humidity": humidity,
        "cloud": cloud,
        "sunshine": sunshine,
        "winddirection": winddirection,
        "windspeed": windspeed
    }])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("🌧️ Yağmur Bekleniyor")
    else:
        st.info("☀️ Yağmur Beklenmiyor")