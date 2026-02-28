import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Cat vs Dog", page_icon="🐶🐱")
st.title("🐶🐱 Cat vs Dog Tahmini")

MODEL_PATH = "catordog.TL.h5"
IMG_SIZE = 224  # MobileNetV2 için doğru boyut


def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    pil_img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.array(pil_img).astype("float32")
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = np.expand_dims(x, axis=0)
    return x

uploaded = st.file_uploader("Görsel yükle (jpg/png)", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Yüklenen görsel", use_container_width=True)

    x = preprocess_image(img)
    p = float(model.predict(x, verbose=0)[0][0])  # sigmoid -> p_dog

    # Sabit 0.5 threshold
    if p >= 0.5:
        pred_label = "Dog"
        confidence = p
    else:
        pred_label = "Cat"
        confidence = 1 - p

    st.subheader("Tahmin")
    st.write(f"**Sonuç:** {pred_label}")
    st.write(f"**Güven:** {confidence:.3f}")
    st.caption(f"Raw sigmoid çıktısı (p_dog): {p:.4f}")
else:
    st.caption("Başlamak için bir görsel yükle.")