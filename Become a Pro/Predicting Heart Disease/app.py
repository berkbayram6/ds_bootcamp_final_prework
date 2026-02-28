import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import joblib

scaler = joblib.load("scaler.pkl")
model = load_model("heart_disease.DL.h5")

st.title("❤️ Heart Disease Prediction (Deep Learning)")

st.write("Hastaya ait bilgileri girin:")

Id= 0
Age = st.number_input("Age", 20, 100, 50)
Sex = st.selectbox("Sex", [0,1])
Chest_pain = st.selectbox("Chest pain type", [1,2,3,4])
BP = st.number_input("Blood Pressure", 80, 250, 120)
Cholesterol = st.number_input("Cholesterol", 100, 600, 200)
FBS = st.selectbox("Fasting Blood Sugar >120", [0,1])
EKG = st.selectbox("EKG results", [0,1,2])
Max_HR = st.number_input("Max Heart Rate", 60, 220, 150)
Exercise_angina = st.selectbox("Exercise angina", [0,1])
ST_depression = st.number_input("ST depression", 0.0, 6.0, 1.0)
Slope = st.selectbox("Slope of ST", [1,2,3])
Vessels = st.selectbox("Number of vessels fluro", [0,1,2,3])
Thallium = st.selectbox("Thallium", [3,6,7])

if st.button("Predict"):
    columns = [
    "id","Age","Sex","Chest pain type","BP","Cholesterol",
    "FBS over 120","EKG results","Max HR","Exercise angina",
    "ST depression","Slope of ST","Number of vessels fluro","Thallium"
    ]

    data = pd.DataFrame([[Id,Age, Sex, Chest_pain, BP, Cholesterol,
                      FBS, EKG, Max_HR, Exercise_angina,
                      ST_depression, Slope, Vessels, Thallium]],columns=columns)
    
    
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0][0]

    if prediction > 0.5:
        st.error("⚠️ Heart Disease: PRESENT")
    else:
        st.success("✅ Heart Disease: ABSENT")

    st.write("Probability:", float(prediction))