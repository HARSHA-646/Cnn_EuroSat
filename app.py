import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# --------------------------------
# PAGE CONFIG
# --------------------------------
st.set_page_config(
    page_title="EuroSAT AI",
    page_icon="🌍",
    layout="centered"
)

# --------------------------------
# CUSTOM ANIMATED DARK UI
# --------------------------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
}

.main-title {
    text-align: center;
    font-size: 52px;
    font-weight: bold;
    background: linear-gradient(90deg, #00f5d4, #00bbf9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: fadeIn 1.5s ease-in-out;
}

.subtitle {
    text-align: center;
    color: #bbbbbb;
    margin-bottom: 30px;
    font-size: 18px;
}

.result-box {
    margin-top: 40px;
    padding: 60px;
    border-radius: 25px;
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: white;
    background: linear-gradient(135deg, #00bbf9, #00f5d4);
    box-shadow: 0 0 50px rgba(0,255,200,0.8);
    animation: glow 1.5s infinite alternate;
}

@keyframes glow {
    from { box-shadow: 0 0 25px rgba(0,255,200,0.6); }
    to { box-shadow: 0 0 70px rgba(0,255,200,1); }
}

@keyframes fadeIn {
    from { opacity: 0; transform: translateY(-20px); }
    to { opacity: 1; transform: translateY(0); }
}

.stButton>button {
    background: linear-gradient(90deg, #00f5d4, #00bbf9);
    color: black;
    font-size: 20px;
    border-radius: 12px;
    padding: 12px 30px;
    border: none;
}

.stButton>button:hover {
    transform: scale(1.08);
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# TITLE
# --------------------------------
st.markdown('<div class="main-title">🌍 EuroSAT Land Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Deep Learning Satellite Image Recognition</div>', unsafe_allow_html=True)

# --------------------------------
# CLASS LABELS
# --------------------------------
class_names = [
    "AnnualCrop", "Forest", "HerbaceousVegetation",
    "Highway", "Industrial", "Pasture",
    "PermanentCrop", "Residential", "River", "SeaLake"
]

# --------------------------------
# LOAD FULL MODEL (NO ARCHITECTURE REBUILD)
# --------------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("best_model.h5", compile=False)
    return model

model = load_model()

# --------------------------------
# PREPROCESS
# --------------------------------
def preprocess_image(image):
    image = image.resize((64, 64))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# --------------------------------
# IMAGE UPLOAD
# --------------------------------
uploaded_file = st.file_uploader("Upload Satellite Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_container_width=True)

    if st.button("🚀 Classify Image"):

        with st.spinner("Analyzing with AI..."):
            processed = preprocess_image(image)
            prediction = model.predict(processed)
            predicted_index = np.argmax(prediction)

        predicted_class = class_names[predicted_index]

        st.markdown(
            f'<div class="result-box">{predicted_class}</div>',
            unsafe_allow_html=True
        )

# --------------------------------
# FOOTER
# --------------------------------
st.markdown("<br><br><center style='color:gray;'>Developed by Pekala Harsha Vardhan</center>", unsafe_allow_html=True)