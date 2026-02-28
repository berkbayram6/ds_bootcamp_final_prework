import streamlit as st  
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import json

# 1️⃣ modeli yükle
model = load_model('FaceRecognition.h5')

# 2️⃣ sınıf isimleri
with open("class_names.json", "r") as f:
    class_names = json.load(f)


# 3️⃣ 🔥 BURAYA YAZIYORUZ
def process_image(img):
    h, w, c = model.input_shape[1], model.input_shape[2], model.input_shape[3]

    if h is None or w is None:
        raise ValueError("Model input boyutu None.")

    if c == 1:
        img = img.convert("L")
    else:
        img = img.convert("RGB")

    img = img.resize((w, h))
    arr = np.array(img) / 255.0

    if c == 1:
        arr = np.expand_dims(arr, axis=-1)

    arr = np.expand_dims(arr, axis=0)
    return arr


# 4️⃣ streamlit UI
st.title("🧠 Face Recognition App")
file = st.file_uploader("Bir resim yükle", type=['jpg','jpeg','png'])

# 5️⃣ prediction
if file is not None:
    img = Image.open(file)
    st.image(img, caption="Yüklenen Resim")

    if st.button("Tahmin Yap"):
        image = process_image(img)   # 🔥 burada kullanıyoruz
        prediction = model.predict(image)

        predicted_class = np.argmax(prediction, axis=1)[0]
        confidence = np.max(prediction)

        st.success(class_names[predicted_class])
        st.info(f"Güven: %{confidence*100:.2f}")