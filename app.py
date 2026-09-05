import os
import json
import cv2
import torch
import torch.nn as nn
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import requests

from PIL import Image, ImageEnhance
from io import BytesIO
from torchvision import models, transforms, datasets
from torchvision.transforms import functional as TF
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# ====================
# CONFIG
# ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "global_model2.pth"
DATASET_PATH = "PlantVillage"
CLASS_NAMES_PATH = "class_names.json"
CM_IMAGE_PATH = "confusion_matrix.png"

IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 60.0


# ====================
# STREAMLIT UI CONFIG
# ====================
st.set_page_config(
    page_title="Leaf Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Leaf Disease Detection")
st.write("Upload a leaf image or paste an image path / direct image URL to detect possible crop disease.")
st.markdown("---")


# ====================
# BASIC CHECK
# ====================
if not os.path.exists(MODEL_PATH):
    st.error("❌ global_model.pth not found.")
    st.stop()


# ====================
# LOAD CLASS NAMES SAFELY
# ====================
@st.cache_resource
def load_class_names():
    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r") as f:
            return json.load(f)

    if os.path.exists(DATASET_PATH):
        st.warning("⚠️ class_names.json not found. Generating from folder structure...")
        raw_dataset = datasets.ImageFolder(DATASET_PATH)
        classes = raw_dataset.classes

        with open(CLASS_NAMES_PATH, "w") as f:
            json.dump(classes, f)

        return classes

    st.error("❌ class_names.json and PlantVillage folder both missing.")
    st.stop()


classes = load_class_names()
num_classes = len(classes)


# ====================
# IMAGE TRANSFORM
# ====================
base_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ====================
# LOAD MODEL
# ====================
@st.cache_resource
def load_model():
    model = models.resnet50(weights=None)

    # This matches your saved model:
    # fc.0.weight, fc.0.bias, fc.3.weight, fc.3.bias
    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


model = load_model()


# ====================
# HSV MASK
# ====================
def get_leaf_mask(pil_img):
    pil_img = pil_img.convert("RGB")
    img = np.array(pil_img)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    # Green leaf regions
    mask_green = cv2.inRange(
        hsv,
        np.array([25, 40, 40]),
        np.array([90, 255, 255])
    )

    # Yellow/brown diseased regions
    mask_yellow_brown = cv2.inRange(
        hsv,
        np.array([10, 35, 35]),
        np.array([30, 255, 255])
    )

    mask = cv2.bitwise_or(mask_green, mask_yellow_brown)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


# ====================
# BETTER NON-LEAF DETECTION
# ====================
def is_valid_leaf_advanced(mask, threshold_percentage=5.0):
    total_pixels = mask.shape[0] * mask.shape[1]
    leaf_pixels = cv2.countNonZero(mask)
    leaf_percentage = (leaf_pixels / total_pixels) * 100

    if leaf_percentage < threshold_percentage:
        return False, leaf_percentage, "Too little leaf-like area detected."

    if leaf_percentage > 75:
        return False, leaf_percentage, "Too much leaf-like color detected. Image may be background/object, not a single leaf."

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return False, leaf_percentage, "No clear leaf shape found."

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    x, y, w, h = cv2.boundingRect(largest)
    rect_area = w * h

    if rect_area == 0:
        return False, leaf_percentage, "Invalid detected shape."

    fill_ratio = area / rect_area
    aspect_ratio = max(w, h) / max(1, min(w, h))

    if fill_ratio < 0.20:
        return False, leaf_percentage, "Detected area is too scattered to be a leaf."

    if fill_ratio > 0.95:
        return False, leaf_percentage, "Detected area is too solid/block-like to be a leaf."

    if aspect_ratio > 8:
        return False, leaf_percentage, "Detected shape is too thin/wide to be a normal leaf."

    return True, leaf_percentage, "Valid leaf image."


# ====================
# HSV SEGMENTATION PREVIEW
# ====================
def segment_leaf_hsv(pil_img):
    pil_img = pil_img.convert("RGB")
    img = np.array(pil_img)
    mask = get_leaf_mask(pil_img)

    white_background = np.ones_like(img) * 255

    segmented = np.where(
        mask[:, :, None] == 255,
        img,
        white_background
    )

    return Image.fromarray(segmented.astype(np.uint8)), mask


# ====================
# HSV CROP + WHITE PADDING
# ====================
def crop_and_pad_leaf(pil_img):
    pil_img = pil_img.convert("RGB")
    img = np.array(pil_img)
    mask = get_leaf_mask(pil_img)

    coords = cv2.findNonZero(mask)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)

        margin = 15
        x1 = max(x - margin, 0)
        y1 = max(y - margin, 0)
        x2 = min(x + w + margin, img.shape[1])
        y2 = min(y + h + margin, img.shape[0])

        crop = img[y1:y2, x1:x2]
    else:
        crop = img

    h_crop, w_crop = crop.shape[:2]
    size = max(h_crop, w_crop)

    top = (size - h_crop) // 2
    bottom = size - h_crop - top
    left = (size - w_crop) // 2
    right = size - w_crop - left

    crop_padded = cv2.copyMakeBorder(
        crop,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=[255, 255, 255]
    )

    return Image.fromarray(crop_padded.astype(np.uint8)), mask


# ====================
# TTA PREDICTION
# ====================
def get_tta_probs(pil_img):
    pil_img = pil_img.convert("RGB")

    images = [
        pil_img,
        TF.hflip(pil_img),
        TF.rotate(pil_img, 10),
        TF.rotate(pil_img, -10),
        ImageEnhance.Brightness(pil_img).enhance(1.10),
        ImageEnhance.Contrast(pil_img).enhance(1.10)
    ]

    tensors = [base_transform(img).unsqueeze(0) for img in images]
    batch = torch.cat(tensors, dim=0).to(DEVICE)

    with torch.no_grad():
        outputs = model(batch)
        probs = torch.softmax(outputs, dim=1)
        avg_probs = torch.mean(probs, dim=0)

    return avg_probs


# ====================
# NORMAL PREDICTION
# ====================
def get_normal_probs(pil_img):
    pil_img = pil_img.convert("RGB")
    tensor = base_transform(pil_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]

    return probs


# ====================
# FINAL PREDICTION
# ====================
def predict_leaf(pil_img, use_hsv_crop=False, use_tta=False, use_segment_average=False):
    pil_img = pil_img.convert("RGB")

    if use_hsv_crop:
        processed_img, mask = crop_and_pad_leaf(pil_img)
    else:
        processed_img = pil_img
        mask = get_leaf_mask(pil_img)

    segmented_img, _ = segment_leaf_hsv(pil_img)

    if use_tta:
        original_probs = get_tta_probs(processed_img)
    else:
        original_probs = get_normal_probs(processed_img)

    if use_segment_average:
        if use_tta:
            segmented_probs = get_tta_probs(segmented_img)
        else:
            segmented_probs = get_normal_probs(segmented_img)

        final_probs = (0.75 * original_probs) + (0.25 * segmented_probs)
    else:
        final_probs = original_probs

    topk = torch.topk(final_probs, 4)

    results = []
    for idx, prob in zip(topk.indices, topk.values):
        results.append((classes[idx.item()], prob.item() * 100))

    return results, processed_img, segmented_img, mask


# ====================
# DISEASE SOLUTIONS
# ====================
disease_solutions = {
    "Pepper__bell___Bacterial_spot": "💡 Remove infected leaves and apply copper-based fungicide.",
    "Pepper__bell___healthy": "✅ Healthy plant.",
    "Potato___Early_blight": "💡 Crop rotation and fungicide spray recommended.",
    "Potato___Late_blight": "💡 Remove infected foliage and apply fungicide immediately.",
    "Potato___healthy": "✅ Healthy plant.",
    "Tomato_Bacterial_spot": "💡 Use copper fungicides and avoid wet leaves.",
    "Tomato_Early_blight": "💡 Improve airflow and apply fungicides.",
    "Tomato_Late_blight": "💡 Remove infected foliage. Avoid wet leaves. Use fungicide if needed.",
    "Tomato_Leaf_Mold": "💡 Improve ventilation and reduce humidity.",
    "Tomato_Septoria_leaf_spot": "💡 Remove infected leaves and apply fungicide.",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "💡 Use miticides or strong water spray.",
    "Tomato__Target_Spot": "💡 Avoid wet foliage and apply fungicide.",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "💡 Remove infected plants and control whiteflies.",
    "Tomato__Tomato_mosaic_virus": "💡 Remove infected plants and disinfect tools.",
    "Tomato_healthy": "✅ Healthy plant."
}


def get_solution(class_name):
    return disease_solutions.get(
        class_name,
        "⚠️ No stored solution available. Please verify with an agriculture expert."
    )


# ====================
# CONFUSION MATRIX
# ====================
@st.cache_data
def compute_confusion_matrix_visual():
    if os.path.exists(CM_IMAGE_PATH):
        fig = plt.figure(figsize=(12, 12))
        img = plt.imread(CM_IMAGE_PATH)
        plt.imshow(img)
        plt.axis("off")
        return fig

    if not os.path.exists(DATASET_PATH):
        st.error("❌ PlantVillage folder needed to compute confusion matrix.")
        st.stop()

    dataset = datasets.ImageFolder(DATASET_PATH, transform=base_transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            outputs = model(x)
            preds = torch.argmax(outputs, dim=1)

            y_true.extend(y.numpy())
            y_pred.extend(preds.cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(12, 12))
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=90, colorbar=True)
    plt.title("Confusion Matrix", fontsize=16)
    plt.tight_layout()
    plt.savefig(CM_IMAGE_PATH)

    return fig


# ====================
# SIDEBAR SETTINGS
# DEFAULT OFF
# ====================
st.sidebar.header("⚙️ Optional Settings")

use_wrong_image_check = st.sidebar.checkbox("Reject non-leaf images", value=False)
use_hsv_crop = st.sidebar.checkbox("Use HSV crop + padding", value=False)
use_tta = st.sidebar.checkbox("Use TTA prediction", value=False)
use_segment_average = st.sidebar.checkbox("Average with HSV segmented image", value=False)

leaf_threshold = st.sidebar.slider(
    "Leaf detection threshold (%)",
    min_value=1.0,
    max_value=20.0,
    value=5.0,
    step=1.0
)

rotation_angle = st.sidebar.slider(
    "Rotate image manually",
    min_value=-30,
    max_value=30,
    value=0,
    step=1
)


# ====================
# IMAGE INPUT
# ====================
uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

image_path_input = st.text_input(
    "Or paste image path / direct image URL here",
    placeholder="Example: C:/Users/ayush/Desktop/leaf.jpg or https://example.com/leaf.jpg"
)

image = None

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

elif image_path_input:
    try:
        if image_path_input.startswith("http"):
            response = requests.get(image_path_input, timeout=10)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content)).convert("RGB")
        else:
            image = Image.open(image_path_input).convert("RGB")

    except Exception as e:
        st.error(f"❌ Failed to load image: {e}")


# ====================
# PREDICTION DISPLAY
# ====================
if image is not None:
    if rotation_angle != 0:
        image = image.rotate(rotation_angle, expand=True)

    segmented_preview, mask_preview = segment_leaf_hsv(image)

    valid_leaf, leaf_percentage, reason = is_valid_leaf_advanced(
        mask_preview,
        threshold_percentage=leaf_threshold
    )

    if use_wrong_image_check and not valid_leaf:
        st.error(
            f"❌ This does not look like a valid leaf image.\n\n"
            f"Reason: {reason}\n\n"
            f"Leaf-like area detected: {leaf_percentage:.2f}%"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with col2:
            st.image(segmented_preview, caption="HSV Detection Preview", use_container_width=True)

        st.stop()

    predictions, processed_img, segmented_img, mask = predict_leaf(
        image,
        use_hsv_crop=use_hsv_crop,
        use_tta=use_tta,
        use_segment_average=use_segment_average
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(image, caption="Original Image", use_container_width=True)

    with col2:
        st.image(processed_img, caption="Processed Image", use_container_width=True)

    with col3:
        st.image(
            segmented_img,
            caption=f"HSV Segmentation Preview ({leaf_percentage:.2f}% leaf-like area)",
            use_container_width=True
        )

    main_class, main_conf = predictions[0]

    st.markdown("### 🔍 Prediction Result")
    st.progress(main_conf / 100)

    if main_conf >= CONFIDENCE_THRESHOLD:
        st.success(f"✅ **Confident Prediction:** {main_class} — {main_conf:.2f}%")
    else:
        st.warning(f"⚠️ **Model Uncertain:** Top guess is {main_class} — {main_conf:.2f}%")

    st.markdown("### 💡 Top 4 Predictions")

    for i, (cls, conf) in enumerate(predictions, start=1):
        st.info(
            f"**Top {i}: {cls} — {conf:.2f}%**\n\n"
            f"{get_solution(cls)}"
        )

    st.caption(
        "Note: This app is for educational/project use. "
        "Confirm serious crop disease with an agriculture expert."
    )


# ====================
# CONFUSION MATRIX BUTTON
# ====================
st.markdown("---")

if st.button("📊 Show Confusion Matrix", key="conf_matrix_btn"):
    st.markdown("### Model Confusion Matrix")
    fig = compute_confusion_matrix_visual()
    st.pyplot(fig)