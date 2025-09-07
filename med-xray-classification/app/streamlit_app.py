import os
import numpy as np
import streamlit as st
import torch
from PIL import Image
import cv2

from src.models import build_model
from src.data import IMAGE_SIZE, CLASS_NAMES
from src.gradcam import GradCAM

st.set_page_config(page_title="Chest X-ray Classifier", layout="centered")
st.title("🩺 Chest X-ray Classifier (Pneumonia vs Normal)")
st.caption("Educational demo only — not for clinical use.")

st.sidebar.header("Settings")
model_name = st.sidebar.selectbox("Backbone", ["resnet50", "efficientnet_b0", "vgg16"], index=0)
ckpt_path = st.sidebar.text_input("Checkpoint (.pt)", "checkpoints/best_resnet50.pt")

uploaded = st.file_uploader("Upload an X-ray (jpg/png)", type=["jpg", "jpeg", "png"])


def preprocess(img: Image.Image):
    img = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return torch.tensor(arr, dtype=torch.float32).unsqueeze(0)


@st.cache_resource
def load_net(model_name, ckpt_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(model_name, 2, pretrained=True).to(device)
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        sd = state["model_state"] if isinstance(state, dict) and "model_state" in state else state
        net.load_state_dict(sd, strict=False)
    net.eval()
    return net, device


if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    net, device = load_net(model_name, ckpt_path)
    x = preprocess(image).to(device)

    with torch.no_grad():
        x = x.float()  
        logits = net(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy().ravel()

    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    st.subheader(f"Prediction: **{pred_class}** (confidence {confidence:.2%})")

  
    st.markdown("**Grad-CAM Heatmap**")
    if model_name == "resnet50":
        target_layer = net.layer4[-1]  
    elif model_name == "efficientnet_b0":
        target_layer = net.features[-1]
    else:
        target_layer = net.features[-1]

    cam = GradCAM(net, target_layer)(x, class_idx=pred_idx).cpu().numpy()[0, 0]
    img_np = np.array(image.convert("RGB"))
    heatmap = (cam * 255).astype(np.uint8)
    heatmap = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = (0.4 * heatmap_color + 0.6 * img_np).astype(np.uint8)
    st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)

st.info(
    "Train with:  python -m src.train --data_dir data --model resnet50 --epochs 10 --auto_split 0.15 0.15"
)
