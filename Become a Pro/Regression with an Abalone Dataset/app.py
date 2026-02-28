import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Abalone Prediction", page_icon="🐚")
st.title("🐚 Abalone Rings Prediction")



model = joblib.load("Abalone.pkl")


d = {"I": 0, "F": 1, "M": 2}


expected_features = None
if hasattr(model, "feature_names_in_"):
    expected_features = list(model.feature_names_in_)
else:
    
    try:
        expected_features = model.get_booster().feature_names
    except Exception:
        expected_features = None




sex = st.selectbox("Sex", ["M", "F", "I"])

length = st.number_input("Length", min_value=0.0, format="%.4f")
diameter = st.number_input("Diameter", min_value=0.0, format="%.4f")
height = st.number_input("Height", min_value=0.0, format="%.4f")

whole_weight = st.number_input("Whole weight", min_value=0.0, format="%.4f")
whole_weight_1 = st.number_input("Whole weight.1", min_value=0.0, format="%.4f")
whole_weight_2 = st.number_input("Whole weight.2", min_value=0.0, format="%.4f")
shell_weight = st.number_input("Shell weight", min_value=0.0, format="%.4f")

if st.button("Tahmin Et"):
    
    row = {
        "Sex": d[sex],
        "Length": length,
        "Diameter": diameter,
        "Height": height,
        "Whole weight": whole_weight,
        "Whole weight.1": whole_weight_1,
        "Whole weight.2": whole_weight_2,
        "Shell weight": shell_weight,
    }

    X = pd.DataFrame([row])

    
    if expected_features is not None:
        X = X[expected_features]

    pred = model.predict(X)[0]
    st.success(f"🎯 Tahmin: {pred:.4f}")