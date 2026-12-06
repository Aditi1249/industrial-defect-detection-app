import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from pathlib import Path
import streamlit as st
import io
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image


DEVICE = torch.device('cpu')
torch.set_num_threads(2)
@st.cache_resource
def load_model():
    MODEL = smp.UnetPlusPlus(encoder_name='efficientnet-b3', encoder_weights=None, in_channels=3, classes=4, activation=None)
    model_dir = Path(__file__).resolve().parent

checkpoints = sorted(
    model_dir.glob("best_unetplusplus_effb3*.pth")
)

if not checkpoints:
    raise FileNotFoundError(
        f"No U-Net++ checkpoint found. "
        f"Available files: {[p.name for p in model_dir.iterdir()]}"
    )

checkpoint_path = checkpoints[0]
    return MODEL.to(DEVICE).eval()
THRESHOLDS = [0.90, 0.90, 0.75, 0.75]
AREAS = [100, 200, 200, 200]
COLORS = [(255,65,65),(40,210,90),(60,140,255),(255,210,30)]
NAMES = ['Defect A','Defect B','Defect C','Defect D']

def predict(image):
    if image is None:
        raise ValueError('Please upload an image first.')
    image = image.convert('RGB')
    if image.size != (800,128):
        raise ValueError('Please upload an industrial surface image of size 800 × 128 pixels, matching the training data.')
    MODEL = load_model()
    rgb = np.asarray(image)
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float().div(255).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        p = (MODEL(x).float().sigmoid() + MODEL(x.flip([3])).float().sigmoid().flip([3])) / 2
    p = p[0].cpu().numpy().astype(np.float16).astype(np.float32)
    overlay = rgb.astype(np.float32).copy()
    masks, rows = [], []
    for i, name in enumerate(NAMES):
        binary = (p[i] >= THRESHOLDS[i]).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        keep = stats[:,cv2.CC_STAT_AREA] >= AREAS[i]
        keep[0] = False
        mask = keep[labels]
        masks.append(mask.astype(np.uint8)*255)
        overlay[mask] = 0.55*overlay[mask] + 0.45*np.array(COLORS[i])
        rows.append([name, 'Detected' if mask.any() else 'Not detected', int(mask.sum()), round(100*mask.mean(),3)])
    status = 'Potential defects detected' if any(m.any() for m in masks) else 'No defects detected by the model'
    # Four binary masks in a single vertically stacked PNG, A to D.
    buf = io.BytesIO()
    Image.fromarray(np.concatenate(masks,axis=0)).save(buf, format="PNG")
    return overlay.astype(np.uint8), status, rows, buf.getvalue()


st.set_page_config(page_title="Industrial Surface Defect Detection", layout="wide")
st.title("Industrial Surface Defect Detection")
st.caption("U-Net++ / EfficientNet-B3 • CPU inference")
st.write("Upload an 800 × 128 surface image. A = red, B = green, C = blue, D = yellow.")
st.caption("Demonstration only; not certified quality inspection.")
upload = st.file_uploader("Surface image", type=["png", "jpg", "jpeg"])
if upload is not None:
    try:
        image = Image.open(upload).convert("RGB")
        st.image(image, caption="Input image")
        if image.size != (800,128):
            st.warning(f"Input size {image.size}; resizing to 800 × 128 may distort defects.")
            image = image.resize((800,128), Image.Resampling.BILINEAR)
        if st.button("Detect Defects", type="primary"):
            with st.spinner("Running CPU inference..."):
                overlay, status, rows, mask = predict(image)
            st.image(overlay, caption="Predicted defect overlay")
            st.info(status)
            st.table([dict(zip(["Class","Status","Pixels","Area (%)"], row)) for row in rows])
            st.download_button("Download masks (A–D stacked vertically)", mask, "defect_masks.png", "image/png")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
