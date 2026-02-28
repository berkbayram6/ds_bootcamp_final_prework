import streamlit as st
import pandas as pd
import joblib


st.set_page_config(page_title="Crab Age Prediction", page_icon="🦀")
st.title("🦀 Crab Age Tahmini")

st.write("Tüm fiziksel ölçüleri giriniz:")

model = joblib.load("CrabAge.pkl")

sex = st.selectbox("Sex", ["M", "F", "I"])

length = st.number_input("Length", min_value=0.0, format="%.3f")
diameter = st.number_input("Diameter", min_value=0.0, format="%.3f")
height = st.number_input("Height", min_value=0.0, format="%.3f")
weight = st.number_input("Weight", min_value=0.0, format="%.3f")

shucked_weight = st.number_input("Shucked Weight", min_value=0.0, format="%.3f")
viscera_weight = st.number_input("Viscera Weight", min_value=0.0, format="%.3f")
shell_weight = st.number_input("Shell Weight", min_value=0.0, format="%.3f")


if st.button("Tahmin Et"):

    d = {"I": 0, "F": 1, "M": 2}

    input_df = pd.DataFrame([{
        "Sex": d[sex],
        "Length": length,
        "Diameter": diameter,
        "Height": height,
        "Weight": weight,
        "Shucked Weight": shucked_weight,
        "Viscera Weight": viscera_weight,
        "Shell Weight": shell_weight
    }])

    if hasattr(model, "feature_names_in_"):
        input_df = input_df.reindex(columns=model.feature_names_in_)

    prediction = model.predict(input_df)

    st.success(f"🦀 Tahmin Edilen Yaş: {float(prediction[0]):.2f}")