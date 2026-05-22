"""
Chest X-Ray Classifier — Streamlit App (ONNX Runtime version)
Classifies chest X-rays into Normal, Pneumonia, or COVID-19
using a CNN trained on the COVID-19 Radiography Database.

Lightweight version using ONNX Runtime — ~16 MB vs TensorFlow's 350 MB.
"""

import streamlit as st
import numpy as np
import onnxruntime as ort
from PIL import Image
from pathlib import Path

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Chest X-Ray Classifier",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# CUSTOM CSS
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4ecf7 100%);
    }
    .title-text {
        font-size: 3rem;
        font-weight: 700;
        color: #1e3a5f;
        text-align: center;
        margin-bottom: 0;
        padding-bottom: 0;
    }
    .subtitle-text {
        font-size: 1.1rem;
        color: #5a6c85;
        text-align: center;
        margin-top: 0.3rem;
        margin-bottom: 2rem;
    }
    .prediction-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        text-align: center;
    }
    .disclaimer-box {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
        font-size: 0.9rem;
        color: #856404;
    }
    .info-box {
        background: #d1ecf1;
        border-left: 4px solid #0c5460;
        padding: 1rem;
        border-radius: 8px;
        font-size: 0.9rem;
        color: #0c5460;
    }
    .stButton>button {
        background-color: #4a90e2;
        color: white;
        font-weight: 600;
        padding: 0.6rem 2rem;
        border-radius: 10px;
        border: none;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #357abd;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------
MODEL_PATH = "xray_cnn_model.onnx"
CLASS_NAMES = ["Normal", "Pneumonia", "COVID-19"]
IMG_SIZE = 224

CLASS_INFO = {
    "Normal":    {"color": "#28a745", "emoji": "✅", "desc": "No abnormalities detected. Lungs appear healthy."},
    "Pneumonia": {"color": "#fd7e14", "emoji": "⚠️", "desc": "Signs consistent with viral/bacterial pneumonia."},
    "COVID-19":  {"color": "#dc3545", "emoji": "🚨", "desc": "Patterns consistent with COVID-19 infection."},
}

# ----------------------------------------------------------------------
# LOAD MODEL (cached)
# ----------------------------------------------------------------------
@st.cache_resource
def load_session():
    if not Path(MODEL_PATH).exists():
        return None
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return session

# ----------------------------------------------------------------------
# IMAGE PREPROCESSING — using PIL only, no OpenCV needed
# ----------------------------------------------------------------------
def preprocess_image(pil_image):
    """Convert PIL image to model input format."""
    img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_arr = np.array(img, dtype=np.float32) / 255.0
    img_arr = np.expand_dims(img_arr, axis=0)
    return img_arr

def softmax(x):
    """Apply softmax to logits if needed."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

# ----------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### About this project")
    st.markdown(
        """
        AI-powered chest X-ray classifier built using a Convolutional Neural Network (CNN).

        **Classifies into 3 categories:**
        - 🟢 Normal
        - 🟠 Pneumonia
        - 🔴 COVID-19

        ---
        **Tech Stack**
        - ONNX Runtime (lightweight inference)
        - Streamlit (UI)
        - Pillow (image processing)
        - Python 3.10+

        ---
        **Model Performance**
        - Test accuracy: **88.33%**
        - Trained on 900 X-ray images
        - 10 epochs, Adam optimizer
        - Architecture: 2 Conv + 2 MaxPool + Dense
        """
    )
    st.markdown("---")
    st.markdown("👨‍💻 **Developer:** Jawwad Hussain")
    st.markdown("🎓 **Course:** Computer Vision, Air University")

# ----------------------------------------------------------------------
# MAIN LAYOUT
# ----------------------------------------------------------------------
st.markdown('<h1 class="title-text">🫁 Chest X-Ray Classifier</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle-text">Upload a chest X-ray image and let the AI predict whether it shows signs of '
    'Normal lungs, Pneumonia, or COVID-19</p>',
    unsafe_allow_html=True,
)

# Load model
session = load_session()
if session is None:
    st.error(
        f"❌ Model file `{MODEL_PATH}` not found.\n\n"
        "Make sure the trained ONNX model file is in the same directory as `app.py`."
    )
    st.stop()

input_name = session.get_inputs()[0].name

# Two-column layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📤 Upload X-Ray Image")
    uploaded_file = st.file_uploader(
        "Select a chest X-ray image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded X-Ray", use_container_width=True)

with col2:
    st.markdown("### 🤖 Prediction Result")

    if uploaded_file is not None:
        if st.button("🔍 Analyze X-Ray"):
            with st.spinner("Analyzing image... please wait"):
                # Preprocess and predict using ONNX Runtime
                img_arr = preprocess_image(image)
                outputs = session.run(None, {input_name: img_arr})
                preds = outputs[0][0]

                # If outputs are logits, apply softmax. If already probabilities, this is harmless.
                if preds.sum() < 0.99 or preds.sum() > 1.01:
                    preds = softmax(preds)

                pred_idx = int(np.argmax(preds))
                pred_class = CLASS_NAMES[pred_idx]
                confidence = float(preds[pred_idx])
                info = CLASS_INFO[pred_class]

                # Prediction card
                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <div style="font-size: 4rem;">{info['emoji']}</div>
                        <div style="color: {info['color']}; font-size: 2.5rem; font-weight: 700; margin: 0.5rem 0;">
                            {pred_class}
                        </div>
                        <div style="color: #666; font-size: 1.2rem; margin-bottom: 1rem;">
                            Confidence: <strong>{confidence:.2%}</strong>
                        </div>
                        <div style="color: #555; font-size: 0.95rem; padding: 0.8rem;
                                    background: #f8f9fa; border-radius: 8px;">
                            {info['desc']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Probability breakdown
                st.markdown("#### 📊 Probability Breakdown")
                for i, cls in enumerate(CLASS_NAMES):
                    prob = float(preds[i])
                    color = CLASS_INFO[cls]["color"]
                    st.markdown(
                        f"""
                        <div style="margin-bottom: 0.6rem;">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 0.2rem;">
                                <span style="font-weight: 600;">{cls}</span>
                                <span style="color: {color}; font-weight: 600;">{prob:.2%}</span>
                            </div>
                            <div style="background: #e9ecef; border-radius: 10px; height: 12px;">
                                <div style="background: {color}; width: {prob*100}%; height: 100%; border-radius: 10px;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # Disclaimer
                st.markdown(
                    """
                    <div class="disclaimer-box">
                        ⚠️ <strong>Medical Disclaimer:</strong> This is a research/academic tool only.
                        Predictions are not a substitute for professional medical diagnosis.
                        Always consult a qualified radiologist or physician.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.markdown(
            """
            <div class="info-box">
                💡 Upload a chest X-ray image on the left to get started.
                The AI will analyze the image and predict the likelihood of three conditions.
            </div>
            """,
            unsafe_allow_html=True,
        )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #888; font-size: 0.85rem; padding: 1rem;">
        Built with ❤️ using ONNX Runtime & Streamlit •
        <a href="https://github.com" style="color: #4a90e2;">View on GitHub</a>
    </div>
    """,
    unsafe_allow_html=True,
)
