import streamlit as st
import pandas as pd
import joblib

st.title("🏦 Bank Marketing Prediction")

pipe = joblib.load("BankPipe.pkl")
df = pd.read_csv("train.csv")   # kolonları ve kategorileri almak için

target_col = "y"
df = df.drop(columns=["id"], errors="ignore")
feature_cols = [c for c in df.columns if c != target_col]

d = {"no": 0, "yes": 1}

user_input = {}

st.write("Feature değerlerini gir:")

for col in feature_cols:

    # Sayısal kolon
    if pd.api.types.is_numeric_dtype(df[col]):
        user_input[col] = st.number_input(col, value=float(df[col].median()))

    # Kategorik kolon
    else:
        options = df[col].dropna().astype(str).unique().tolist()
        choice = st.selectbox(col, options)

        # Eğer default/housing/loan ise map uygula
        if col in ["default", "housing", "loan"]:
            user_input[col] = d[choice]
        else:
            user_input[col] = choice


if st.button("Tahmin"):
    X = pd.DataFrame([user_input])
    pred = pipe.predict(X)[0]

    st.success(f"Tahmin: {pred}")