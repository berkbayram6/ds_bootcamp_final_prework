import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error


st.set_page_config(page_title="Accident Risk Prediction")
st.title("🚗 Accident Risk Prediction App")
st.write("Enter road and environmental conditions")


df = pd.read_csv("train.csv")

X = df.drop(["id", "accident_risk"], axis=1)
y = df["accident_risk"]


num_features = [
    "num_lanes",
    "curvature",
    "speed_limit",
    "num_reported_accidents"
]

cat_features = [
    "road_type",
    "lighting",
    "weather",
    "time_of_day"
]

bool_features = [
    "road_signs_present",
    "public_road",
    "holiday",
    "school_season"
]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ("bool", "passthrough", bool_features)
])


pipeline = Pipeline([
    ("prep", preprocessor),
    ("model", XGBRegressor())
])

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
r2 = r2_score(y_test, preds)
rmse = mean_squared_error(y_test, preds)


st.subheader(" Road Characteristics")

num_lanes = st.number_input("Number of Lanes", 1, 10, 2)
curvature = st.number_input("Road Curvature", 0.0, 1.0, 0.5)
speed_limit = st.number_input("Speed Limit", 10, 150, 50)
num_acc = st.number_input("Reported Accidents", 0, 10, 1)

st.subheader("🌦 Environment")

road_type = st.selectbox("Road Type", df["road_type"].unique())
lighting = st.selectbox("Lighting", df["lighting"].unique())
weather = st.selectbox("Weather", df["weather"].unique())
time_of_day = st.selectbox("Time of Day", df["time_of_day"].unique())

st.subheader("✔ Conditions")

road_signs = st.checkbox("Road Signs Present", True)
public_road = st.checkbox("Public Road", True)
holiday = st.checkbox("Holiday", False)
school_season = st.checkbox("School Season", True)


if st.button("Predict Accident Risk"):

    input_df = pd.DataFrame([{
        "num_lanes": num_lanes,
        "curvature": curvature,
        "speed_limit": speed_limit,
        "num_reported_accidents": num_acc,
        "road_type": road_type,
        "lighting": lighting,
        "weather": weather,
        "time_of_day": time_of_day,
        "road_signs_present": road_signs,
        "public_road": public_road,
        "holiday": holiday,
        "school_season": school_season
    }])

    prediction = pipeline.predict(input_df)[0]

    st.success(f"🚨 Predicted Accident Risk: {prediction:.3f}")

    if prediction < 0.3:
        st.info("Low Risk")
    elif prediction < 0.6:
        st.warning("Moderate Risk")
    else:
        st.error("High Risk")


st.divider()
st.subheader("📊 Model Performance")
st.write(f"R² Score: {r2:.3f}")
st.write(f"RMSE: {rmse:.3f}")