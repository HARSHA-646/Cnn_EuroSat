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
# CUSTOM CSS (ANIMATED DARK UI)
# --------------------------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
}

.title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    background: linear-gradient(90deg, #00f5d4, #00bbf9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    text-align: center;
    color: #bbbbbb;
    margin-bottom: 40px;
    font-size: 18px;
}

.result-box {
    margin-top: 40px;
    padding: 50px;
    border-radius: 20px;
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: white;
    background: linear-gradient(135deg, #00bbf9, #00f5d4);
    box-shadow: 0 0 40px rgba(0,255,200,0.8);
    animation: glow 1.5s infinite alternate;
}

@keyframes glow {
    from { box-shadow: 0 0 20px rgba(0,255,200,0.6); }
    to { box-shadow: 0 0 60px rgba(0,255,200,1); }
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
st.markdown('<div class="title">🌍 EuroSAT Land Classifier</div>', unsafe_allow_html=True)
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
# EXACT TRAINED ARCHITECTURE
# --------------------------------
def build_model():
    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(64, 64, 3)),

        # Block 1
        tf.keras.layers.Conv2D(32, (3,3), padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Conv2D(32, (3,3), padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.MaxPooling2D((2,2)),

        # Block 2
        tf.keras.layers.Conv2D(64, (3,3), padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Conv2D(64, (3,3), padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.MaxPooling2D((2,2)),

        # Block 3
        tf.keras.layers.Conv2D(128, (3,3), padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Conv2D(128, (3,3), padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.MaxPooling2D((2,2)),

        # Block 4
        tf.keras.layers.Conv2D(256, (3,3), padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.Conv2D(256, (3,3), padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.0001)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation('relu'),
        tf.keras.layers.MaxPooling2D((2,2)),

        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    return model

# --------------------------------
# LOAD WEIGHTS
# --------------------------------
@st.cache_resource
def load_model():
    model = build_model()
    model.load_weights("best_model.weights.h5")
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
st.markdown("<br><br><center style='color:gray;'>Pekala Harsha Vardhan</center>", unsafe_allow_html=True)