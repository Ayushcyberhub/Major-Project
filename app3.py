import os
import json
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image
from torchvision import models, transforms

MODEL_PATH = "global_model2.pth"
CLASS_NAMES_PATH = "class_names.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="Simple Federated Prediction Demo", page_icon="🌿")

st.title("🌿 Simple Federated Model Prediction Demo")
st.write("Paste a local image path and click Predict.")

@st.cache_resource
def load_classes():
    with open(CLASS_NAMES_PATH, "r") as f:
        return json.load(f)

classes = load_classes()

@st.cache_resource
def load_model():
    model = models.resnet50(weights=None)

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, len(classes))
    )

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

image_path = st.text_input(
    "Paste image path",
    value="C:/Users/ayush/OneDrive/Desktop/Disease detection code/Leaf/leaf.jpg"
)

st.info("After pasting/changing the path, click Predict.")

if st.button("🔍 Predict"):
    image_path = image_path.strip().strip('"')

    if not image_path:
        st.error("Please enter image path.")

    elif not os.path.exists(image_path):
        st.error("Image not found. Check the path and file extension.")

    else:
        image = Image.open(image_path).convert("RGB")
        st.image(image, caption="Input Image", width=350)

        tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(tensor)
            probs = torch.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probs, dim=1)

        predicted_class = classes[predicted_idx.item()]
        confidence_value = confidence.item() * 100

        st.success(f"Prediction: {predicted_class}")
        st.write(f"Confidence: {confidence_value:.2f}%")
        st.info("This prediction is made using the saved global federated model.")