import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import streamlit as st

df = pd.read_csv("train.csv")

X = df.drop(["exam_score", "id"], axis=1)
y = df["exam_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)


num_features = [
    "age",
    "study_hours",
    "class_attendance",
    "sleep_hours"
]

cat_features = [
    "gender",
    "course",
    "internet_access",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
    ]
)


pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", XGBRegressor())
    ]
)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)

r2 = r2_score(y_test, preds)
rmse = mean_squared_error(y_test, preds) ** 0.5


st.title("🎓 Student Exam Score Prediction App")
st.write("Enter student details to predict exam score")

age = st.number_input("Age", min_value=15, max_value=40, step=1)
gender = st.selectbox("Gender", df["gender"].unique())
course = st.selectbox("Course", df["course"].unique())
study_hours = st.number_input("Study Hours", min_value=0.0, max_value=15.0, step=0.1)
attendance = st.number_input("Class Attendance (%)", min_value=0.0, max_value=100.0)
internet = st.selectbox("Internet Access", df["internet_access"].unique())
sleep_hours = st.number_input("Sleep Hours", min_value=0.0, max_value=12.0, step=0.1)
sleep_quality = st.selectbox("Sleep Quality", df["sleep_quality"].unique())
study_method = st.selectbox("Study Method", df["study_method"].unique())
facility = st.selectbox("Facility Rating", df["facility_rating"].unique())
difficulty = st.selectbox("Exam Difficulty", df["exam_difficulty"].unique())

if st.button("Predict Exam Score"):
    input_df = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "course": course,
        "study_hours": study_hours,
        "class_attendance": attendance,
        "internet_access": internet,
        "sleep_hours": sleep_hours,
        "sleep_quality": sleep_quality,
        "study_method": study_method,
        "facility_rating": facility,
        "exam_difficulty": difficulty
    }])

    prediction = pipeline.predict(input_df)[0]

    st.success(f"📌 Predicted Exam Score: **{prediction:.2f}**")
    st.info(f"R² Score: {r2:.2f}")
    st.info(f"RMSE: {rmse:.2f}")
    new = pd.DataFrame([{
        'age':age, 'gender': gender, 'course': course, 'study_hours': study_hours, 'class_attendance': attendance,
        'internet_access': internet, 'sleep_hours': sleep_hours, 'sleep_quality': sleep_quality, 'study_method': study_method,
        'facility_rating': facility, 'exam_difficulty': difficulty
        }])
    