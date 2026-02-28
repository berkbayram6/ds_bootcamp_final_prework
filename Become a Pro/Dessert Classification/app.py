import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

# -----------------------
# Page
# -----------------------
st.set_page_config(page_title="🍰 Dessert Classifier", page_icon="🍰")
st.title("🍰 Dessert Classifier")

IMG_SIZE = (170, 170)  # eğitimde kullandığın boyut

def load_model():
    return tf.keras.models.load_model("dessertclf.TL.h5")

model = load_model()

def prepare_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(IMG_SIZE)
    x = np.array(img).astype(np.float32)
    x = np.expand_dims(x, axis=0)  
    x = preprocess_input(x)        
    return x

uploaded = st.file_uploader("Tatlı fotoğrafı yükle", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Yüklenen görsel", use_container_width=True)

    if st.button("Tahmin Et"):
        x = prepare_image(img)
        probs = model.predict(x, verbose=0)[0]
        pred_label = int(np.argmax(probs))
        conf = float(np.max(probs))

        st.success(f"✅ Tahmin Label: **{pred_label}**  |  Güven: **{conf:.2%}**")