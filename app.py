import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: #f5f9f5;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #176b43;
}

.subtitle {
    font-size: 17px;
    color: #607568;
}

.result-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #dce9df;
}

div.stButton > button {
    background: #176b43;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "plant_disease_cnn.keras"
    return tf.keras.models.load_model(model_path)

# Keep the same class order as your trained model
class_names = [
    "Healthy",
    "Early Blight",
    "Late Blight"
]

disease_info = {
    "Healthy": {
        "description": "No disease pattern detected by the model.",
        "advice": [
            "Continue regular plant monitoring.",
            "Maintain appropriate watering.",
            "Keep the growing area clean."
        ]
    },
    "Early Blight": {
        "description": "A fungal disease that can cause leaf spots and yellowing.",
        "advice": [
            "Remove affected leaves where appropriate.",
            "Avoid wetting leaves during watering.",
            "Improve airflow around plants."
        ]
    },
    "Late Blight": {
        "description": "A serious plant disease that can cause rapidly developing leaf damage.",
        "advice": [
            "Monitor the plant and nearby plants.",
            "Remove affected plant material safely.",
            "Avoid prolonged leaf wetness."
        ]
    }
}

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🌿 PlantCare AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered plant leaf disease detection</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Upload a leaf image and let our trained CNN model "
    "analyze it for one of three classes."
)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("🌱 PlantCare AI")
    st.write("Your plant health analysis dashboard.")
    st.divider()
    st.subheader("Model information")
    st.write("Architecture: Convolutional Neural Network")
    st.write("Classes: 3")
    st.write("Test accuracy: 92.17%")
    st.divider()
    st.caption(
        "This is an educational AI tool. "
        "Predictions are not a substitute for expert assessment."
    )

# ---------------- LOAD MODEL ----------------
try:
    model = load_model()
    st.success("AI model loaded successfully.")
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

# ---------------- UPLOAD SECTION ----------------
st.subheader("📸 Analyze a leaf")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if "history" not in st.session_state:
    st.session_state.history = []

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns([1, 1])

    with left:
        st.image(
            image,
            caption="Uploaded leaf image",
            use_container_width=True
        )

    with right:
        st.markdown("### Ready for analysis?")
        st.write("Your image is ready to be processed by the CNN model.")

        if st.button("🔍 Detect Disease", use_container_width=True):

            # Preserve the preprocessing used by the working app
            img = image.resize((128, 128))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array, verbose=0)[0]

            if len(predictions) != len(class_names):
                st.error("Model output does not match the three class labels.")
                st.stop()

            predicted_index = int(np.argmax(predictions))
            predicted_class = class_names[predicted_index]
            confidence = float(predictions[predicted_index]) * 100

            st.session_state.history.append({
                "Disease": predicted_class,
                "Confidence": f"{confidence:.2f}%"
            })

            st.session_state.last_prediction = {
                "class": predicted_class,
                "confidence": confidence,
                "scores": predictions
            }

# ---------------- RESULTS ----------------
if "last_prediction" in st.session_state:

    result = st.session_state.last_prediction

    st.divider()
    st.subheader("📊 Prediction results")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Detected class")
        st.success(result["class"])

    with col2:
        st.markdown("#### Model confidence")
        st.metric(
            "Confidence",
            f'{result["confidence"]:.2f}%'
        )

    st.subheader("Class probability scores")

    for name, score in zip(class_names, result["scores"]):
        st.write(f"**{name} — {score * 100:.2f}%**")
        st.progress(float(score))

    st.divider()

    st.subheader("🌿 About this result")

    info = disease_info[result["class"]]

    st.write(info["description"])

    st.markdown("#### General management suggestions")

    for item in info["advice"]:
        st.write(f"• {item}")

    st.caption(
        "The confidence score reflects the model's prediction, "
        "not a guaranteed measure of diagnostic accuracy."
    )

# ---------------- HISTORY ----------------
st.divider()
st.subheader("📁 Prediction history")

if st.session_state.history:
    st.dataframe(
        st.session_state.history,
        use_container_width=True,
        hide_index=True
    )
else:
    st.write("Your prediction history will appear here.")

st.divider()

st.caption("PlantCare AI | CNN-based Plant Disease Detection")