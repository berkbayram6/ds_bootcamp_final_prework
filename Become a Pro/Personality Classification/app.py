import streamlit as st
import numpy as np
import joblib


model = joblib.load("PCgb.pkl")
label_map = joblib.load("label.pkl")

st.title("🧠 Personality Prediction App")

st.write("Aşağıdaki bilgileri giriniz:")


Time_spent_Alone = st.number_input("Time Spent Alone", min_value=0.0)
Social_event_attendance = st.number_input("Social Event Attendance", min_value=0.0)
Going_outside = st.number_input("Going Outside", min_value=0.0)
Friends_circle_size = st.number_input("Friends Circle Size", min_value=0.0)
Post_frequency = st.number_input("Post Frequency", min_value=0.0)


stage_choice = st.selectbox("Do you have stage fear?", ["Yes", "No"])
drained_choice = st.selectbox("Do you feel drained after socializing?", ["Yes", "No"])


Stage_fear = 1 if stage_choice == "Yes" else 0
Drained_after_socializing = 1 if drained_choice == "Yes" else 0

if st.button("Tahmin Et"):

    input_data = np.array([[Time_spent_Alone,
                            Stage_fear,
                            Social_event_attendance,
                            Going_outside,
                            Drained_after_socializing,
                            Friends_circle_size,
                            Post_frequency]])

    prediction = model.predict(input_data)[0]
    result = label_map[prediction]

    st.success(f"Tahmin: {result}")