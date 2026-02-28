import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

try:
    import neattext.functions as nfx
except:
    nfx = None

st.title("🗞️ Haber Kategorisi Tahmini")

model = load_model("newsc.h5",compile=False)
vect = joblib.load("vect.pkl")
label = joblib.load("label.pkl")  

def clean_text(t):
    t = (t or "").strip()
    if nfx:
        t = nfx.normalize(t)
        t = nfx.clean_text(t)
        t = nfx.remove_special_characters(t)
    return t

headline = st.text_input("Headline yaz:")

if st.button("Tahmin Et"):
    text = clean_text(headline)
    x = vect.transform([text]).toarray()

    pred = model.predict(x, verbose=0)
    pred_id = int(np.argmax(pred, axis=1)[0])

    st.write("pred_id:", pred_id)
    st.success(f"Tahmin: {label[pred_id]}")