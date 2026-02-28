import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Academic Status Prediction", page_icon="🎓")

st.title("🎓 Academic Status Prediction")
st.write("Öğrenci bilgilerini girin, model tahmin etsin.")


model = joblib.load("AcademicS.pkl")


df = pd.read_csv("train.csv")


feature_cols = [col for col in df.columns if col not in ["id", "Target"]]

user_input = {}

st.write("### Feature Değerlerini Giriniz:")

for col in feature_cols:
    if pd.api.types.is_numeric_dtype(df[col]):
        user_input[col] = st.number_input(
            f"{col}",
            value=float(df[col].median())
        )
    else:
        options = df[col].dropna().unique().tolist()
        user_input[col] = st.selectbox(f"{col}", options)


if st.button("Tahmin Et"):

    input_df = pd.DataFrame([user_input])

    prediction = model.predict(input_df)[0]

    label_map = {
        0: "Dropout",
        1: "Enrolled",
        2: "Graduate"
    }

    st.success(f"Tahmin: **{label_map[prediction]}**")