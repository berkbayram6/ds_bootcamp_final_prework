import streamlit as st
import pandas as pd
import joblib

model = joblib.load("BeatsPerMinute_Pred.pkl")

st.title("🎵 BPM Tahmin")

id_ = 0
RhythmScore = st.number_input("RhythmScore", value=0.0)
AudioLoudness = st.number_input("AudioLoudness", value=0.0)
VocalContent = st.number_input("VocalContent", value=0.0)
AcousticQuality = st.number_input("AcousticQuality", value=0.0)
InstrumentalScore = st.number_input("InstrumentalScore", value=0.0)
LivePerformanceLikelihood = st.number_input("LivePerformanceLikelihood", value=0.0)
MoodScore = st.number_input("MoodScore", value=0.0)
TrackDurationMs = st.number_input("TrackDurationMs", value=0.0)
Energy = st.number_input("Energy", value=0.0)

x = pd.DataFrame([{
    "id": id_,
    "RhythmScore": RhythmScore,
    "AudioLoudness": AudioLoudness,
    "VocalContent": VocalContent,
    "AcousticQuality": AcousticQuality,
    "InstrumentalScore": InstrumentalScore,
    "LivePerformanceLikelihood": LivePerformanceLikelihood,
    "MoodScore": MoodScore,
    "TrackDurationMs": TrackDurationMs,
    "Energy": Energy
}])

if st.button("Predict"):
    pred = model.predict(x)[0]
    st.success(f"Tahmin BPM: {pred:.2f}")