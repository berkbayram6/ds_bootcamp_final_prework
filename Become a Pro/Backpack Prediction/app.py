import streamlit as st
import pandas as pd
import joblib


st.set_page_config(page_title="Price Prediction App", page_icon="💰")
st.title("💰 Product Price Prediction")
st.write("Tüm özellikleri girerek fiyat tahmini yapabilirsiniz.")


model = joblib.load("PricePred.pkl")


df = pd.read_csv("train.csv")

X = df.drop(["id", "Price"], axis=1)

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()


st.subheader("🔎 Feature Girişi")

user_input = {}

for col in X.columns:

    if col in num_cols:
        user_input[col] = st.number_input(
            label=col,
            value=float(X[col].median())
        )

    else:
        options = X[col].dropna().astype(str).unique().tolist()
        user_input[col] = st.selectbox(
            label=col,
            options=options
        )


if st.button("Tahmin Et"):

    input_df = pd.DataFrame([user_input])
    
    prediction = model.predict(input_df)[0]
    
    st.success(f"💰 Tahmini Fiyat: {prediction:,.2f}")