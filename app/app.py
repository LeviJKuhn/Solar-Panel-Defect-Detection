"""Streamlit demo app.

Run from the project root:  streamlit run app/app.py

HOW STREAMLIT WORKS (the one thing to know):
Streamlit runs this whole file top to bottom every time the user does anything
(uploads a file, moves a slider). Each `st.something(...)` call draws one piece
of the page, in order. So the layout of the page = the order of the code below.
"""
import sys
from pathlib import Path

# Make the project root importable regardless of where this app is run from
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.config import load_config
from src.data import get_transform
from src.explain import compute_gradcam, overlay_heatmap
from src.model import build_model

# ---------------------------------------------------------------------------
# PAGE SETUP — must be the first Streamlit call in the file.
# layout="wide" uses the full browser width, which side-by-side images need.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Solar Panel Fault Classifier",
    page_icon="☀️",
    layout="wide",
)

cfg = load_config()
class_names = cfg["data"]["class_names"]
image_size = cfg["data"]["image_size"]
model_path = Path(cfg["output"]["model_path"])

# Short descriptions shown under the prediction. Edit freely.
CLASS_INFO = {
    "Bird-drop": "Bird droppings are blocking part of the panel surface.",
    "Clean": "No visible soiling or damage.",
    "Dusty": "A layer of dust is reducing light reaching the cells.",
    "Electrical-damage": "Signs of electrical faults such as burn marks or hot spots.",
    "Physical-Damage": "Cracks, breaks, or other structural damage.",
    "Snow-Covered": "Snow is covering some or all of the panel.",
}


# ---------------------------------------------------------------------------
# MODEL — @st.cache_resource loads the model once instead of on every rerun.
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = build_model(cfg["model"]["num_classes"], pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


transform = get_transform(image_size, cfg["data"]["normalize_mean"], cfg["data"]["normalize_std"])


def predict(model, image):
    """Return (input_tensor, probabilities) for a PIL image."""
    input_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(input_tensor), dim=1)[0]
    return input_tensor, probs.numpy()


# ---------------------------------------------------------------------------
# SIDEBAR — everything inside `with st.sidebar:` appears in the left panel.
# Good place for settings and background info.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    heatmap_strength = st.slider(
        "Heatmap strength",
        min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="0 = photo only, 1 = heatmap only",
    )
    explain_choice = st.selectbox(
        "Explain which class?",
        ["Predicted class"] + class_names,
        help="Grad-CAM shows the regions that pushed the model toward this class.",
    )

    st.divider()
    st.header("About")
    st.markdown(
        "A fine-tuned **ResNet-18** classifies solar panel images into six "
        "condition categories. **Grad-CAM** highlights the parts of the image "
        "the model relied on — red areas mattered most."
    )
    st.caption("AI4ALL Ignite project · Levi K, Mukta M, Tony N, Chiamaka O")


# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.title("☀️ Solar Panel Fault Classifier")
st.write("Upload a photo of a solar panel to classify its condition and see what the model focused on.")

if not model_path.exists():
    st.error(
        f"No trained model found at `{model_path}`.\n\n"
        "Train one first with `python scripts/train.py`, then refresh this page."
    )
    st.stop()  # stop drawing the rest of the page

model = load_model()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("👆 Upload an image to get started.")
    st.stop()

# ---------------------------------------------------------------------------
# RUN THE MODEL
# ---------------------------------------------------------------------------
image = Image.open(uploaded_file).convert("RGB")
input_tensor, probs = predict(model, image)
pred_idx = int(probs.argmax())
pred_name = class_names[pred_idx]

# Which class Grad-CAM should explain (from the sidebar dropdown)
cam_idx = pred_idx if explain_choice == "Predicted class" else class_names.index(explain_choice)

# Grad-CAM. model.layer4[-1] is ResNet-18's last conv block — the usual target.
grayscale_cam = compute_gradcam(model, input_tensor, model.layer4[-1], class_idx=cam_idx)

# Overlay onto the resized original photo (not the normalized tensor, so colors look right)
rgb = np.asarray(image.resize((image_size, image_size)), dtype=np.float32) / 255.0
overlay = overlay_heatmap(rgb, grayscale_cam, image_weight=1.0 - heatmap_strength)

# ---------------------------------------------------------------------------
# RESULT SUMMARY — st.columns splits a row into side-by-side boxes.
# ---------------------------------------------------------------------------
m1, m2, m3 = st.columns(3)
m1.metric("Prediction", pred_name)
m2.metric("Confidence", f"{probs[pred_idx] * 100:.1f}%")
runner_up = int(np.argsort(probs)[-2])
m3.metric("Runner-up", f"{class_names[runner_up]} · {probs[runner_up] * 100:.1f}%")
st.caption(CLASS_INFO.get(pred_name, ""))

st.divider()

# ---------------------------------------------------------------------------
# SIDE-BY-SIDE: original | Grad-CAM | confidence chart
# The list sets relative widths: the chart column is a bit wider than each image.
# Try [1, 1] to drop the chart into its own row, or [2, 2, 3] for other proportions.
# ---------------------------------------------------------------------------
left, middle, right = st.columns([1, 1, 1.3], gap="large")

with left:
    st.subheader("Original")
    st.image(image.resize((image_size, image_size)), width="stretch")

with middle:
    st.subheader("Grad-CAM")
    st.image(overlay, width="stretch")
    st.caption(f"Regions that drove the **{class_names[cam_idx]}** score (red = most important).")

with right:
    st.subheader("Confidence by class")
    scores = pd.DataFrame({"Class": class_names, "Confidence (%)": probs * 100})
    st.bar_chart(scores, x="Class", y="Confidence (%)", horizontal=True, sort="-Confidence (%)")
