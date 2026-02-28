import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np


model = load_model("Mask.TL.h5")

st.title("🎭 Maske Tespit Uygulaması")
file = st.file_uploader("Bir resim seçin", type=["jpg", "png", "jpeg"])

if file is not None:
    
    img = Image.open(file)
    st.image(img, caption="Yüklenen Resim", width=300)

    
    img_resized = img.convert("RGB").resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_final = np.expand_dims(img_array, axis=0)

    
    prob = float(model.predict(img_final, verbose=0)[0][0])

    
    if prob >= 0.5:
        label = "Without Mask"
        confidence = prob * 100
    else:
        label = "With Mask"
        confidence = (1 - prob) * 100

    
    if label == "With Mask":
        st.success(f"Tahmin: {label} (Güven: %{confidence:.2f})")
    else:
        st.error(f"Tahmin: {label} (Güven: %{confidence:.2f})")

    