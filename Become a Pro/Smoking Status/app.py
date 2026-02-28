import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Smoking Prediction", page_icon="🚬")

st.title("🚬 Smoking Status Prediction")
st.write("Kişisel Değerlerinizi Giriniz")


model = joblib.load("smoking.pkl")


df = pd.read_csv("train.csv")
feature_cols = [c for c in df.columns if c not in ["smoking", "id"]]

st.subheader("Değerleri Gir")

user_input = {}


for col in feature_cols:

    if col == "dental caries":
        user_input[col] = 1 if st.checkbox("Dental Caries?") else 0

    else:
        user_input[col] = st.number_input(
            col,
            value=float(df[col].median())
        )


if st.button("Tahmin Et"):
    input_df = pd.DataFrame([user_input])
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    st.success(f"Tahmin: {prediction}")
    st.write(f"Smoker olasılığı: {proba:.3f}")