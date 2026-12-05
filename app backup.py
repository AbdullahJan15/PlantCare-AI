import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# Application heading
st.title("🌿 Plant Disease Detection")
st.write("Upload a leaf image to detect its disease using our trained CNN model.")

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_cnn.keras")

try:
    model = load_model()
    st.success("CNN Model loaded successfully!")
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# Disease classes
class_names = ["Healthy", "Early Blight", "Late Blight"]

# Upload image
uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf Image",
             use_container_width=True)

    # Prepare image for prediction
    img = image.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    if st.button("Detect Disease"):
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100

        st.subheader("Prediction Result")
        st.write(f"**Disease:** {class_names[predicted_class]}")
        st.write(f"**Confidence:** {confidence:.2f}%")