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
}

.subtitle {
    text-align: center;
    color: #bbbbbb;
    margin-bottom: 30px;
    font-size: 18px;
}

.result-box {
    margin-top: 40px;
    padding: 50px;
    border-radius: 20px;
    text-align: center;
    font-size: 46px;
    font-weight: bold;
    color: white;
    background: linear-gradient(135deg, #00bbf9, #00f5d4);
    box-shadow: 0 0 40px rgba(0,255,200,0.8);
}

.stButton>button {
    background: linear-gradient(90deg, #00f5d4, #00bbf9);
    color: black;
    font-size: 18px;
    border-radius: 10px;
    padding: 10px 25px;
    border: none;
}

.stButton>button:hover {
    transform: scale(1.05);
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
# LOAD MODEL (FULL MODEL ONLY)
# --------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_model.h5", compile=False)

model = load_model()

# --------------------------------
# PREPROCESS FUNCTION
# --------------------------------
def preprocess_image(image):
    image = image.resize((64, 64))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# --------------------------------
# SESSION STATE (IMPORTANT FOR STABILITY)
# --------------------------------
if "prediction" not in st.session_state:
    st.session_state.prediction = None

# --------------------------------
# IMAGE UPLOAD
# --------------------------------
uploaded_file = st.file_uploader(
    "Upload Satellite Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_column_width=True)

    if st.button(" Classify Image"):

        with st.spinner("Analyzing with AI..."):
            processed = preprocess_image(image)
            prediction = model.predict(processed)
            predicted_index = np.argmax(prediction)
            predicted_class = class_names[predicted_index]

        # Store result so it doesn't disappear
        st.session_state.prediction = predicted_class

# --------------------------------
# SHOW RESULT (OUTSIDE BUTTON BLOCK)
# --------------------------------
if st.session_state.prediction is not None:
    st.markdown(
        f'<div class="result-box">{st.session_state.prediction}</div>',
        unsafe_allow_html=True
    )

# --------------------------------
# FOOTER
# --------------------------------
st.markdown(
    "<br><br><center style='color:gray;'>Developed by Pekala Harsha Vardhan</center>",
    unsafe_allow_html=True
)