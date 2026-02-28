import streamlit as st
import joblib
import neattext.functions as nfx
from textblob import TextBlob


def ekkok(text):
    words = TextBlob(text).words
    return [word.lemmatize() for word in words]


model = joblib.load("model.pkl")

st.title("Text Classification App")

text = st.text_area("Bir cümle gir")

if st.button("Tahmin"):
    if text.strip() != "":
        text = nfx.normalize(text)
        text = nfx.clean_text(text)
        text = nfx.remove_special_characters(text)

        prediction = model.predict([text])[0]

        st.success(f"Tahmin: {prediction}")
    else:
        st.warning("Cümle girmen gerekiyor.")