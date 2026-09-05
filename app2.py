import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Federated Plant Disease Detection Demo",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Federated Plant Disease Detection - Project Demo")

st.write(
    """
    This demo page explains what the model can detect and how federated learning is used
    in the crop disease detection system.
    """
)

st.markdown("---")

# =========================
# SUPPORTED CLASSES
# =========================
st.header("✅ Diseases / Classes the Model Can Detect")

class_groups = {
    "Bell Pepper": [
        "Pepper__bell___Bacterial_spot",
        "Pepper__bell___healthy"
    ],
    "Potato": [
        "Potato___Early_blight",
        "Potato___Late_blight",
        "Potato___healthy"
    ],
    "Tomato": [
        "Tomato_Bacterial_spot",
        "Tomato_Early_blight",
        "Tomato_Late_blight",
        "Tomato_Leaf_Mold",
        "Tomato_Septoria_leaf_spot",
        "Tomato_Spider_mites_Two_spotted_spider_mite",
        "Tomato__Target_Spot",
        "Tomato__Tomato_YellowLeaf__Curl_Virus",
        "Tomato__Tomato_mosaic_virus",
        "Tomato_healthy"
    ]
}

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🫑 Bell Pepper")
    for item in class_groups["Bell Pepper"]:
        st.write("•", item)

with col2:
    st.subheader("🥔 Potato")
    for item in class_groups["Potato"]:
        st.write("•", item)

with col3:
    st.subheader("🍅 Tomato")
    for item in class_groups["Tomato"]:
        st.write("•", item)

st.info(
    "For best testing, search Google images using these exact disease names, "
    "for example: Tomato Late Blight leaf, Potato Early Blight leaf, Pepper Bell Bacterial Spot."
)

st.markdown("---")

# =========================
# CLASS COUNT GRAPH
# =========================
st.header("📊 Detectable Classes by Crop")

crop_names = list(class_groups.keys())
class_counts = [len(v) for v in class_groups.values()]

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(crop_names, class_counts)
ax.set_xlabel("Crop Type")
ax.set_ylabel("Number of Detectable Classes")
ax.set_title("Disease Classes Supported by Model")

for i, count in enumerate(class_counts):
    ax.text(i, count + 0.1, str(count), ha="center")

st.pyplot(fig)

st.markdown("---")

# =========================
# FEDERATED LEARNING VISUAL
# =========================
st.header("🌐 Federated Learning Workflow")

st.write(
    """
    In normal training, all data is collected in one place.
    In federated learning, data is divided across multiple clients.
    Each client trains locally, then only model weights are sent to the server.
    """
)

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.success("👤 Client 1")
    st.write("Local leaf images")

with c2:
    st.success("👤 Client 2")
    st.write("Local leaf images")

with c3:
    st.success("👤 Client 3")
    st.write("Local leaf images")

with c4:
    st.success("👤 Client 4")
    st.write("Local leaf images")

with c5:
    st.success("👤 Client 5")
    st.write("Local leaf images")

st.markdown("### ⬇️ Local models are trained separately")

st.markdown(
    """
    ```text
    Client 1 Model  ┐
    Client 2 Model  ├──> Federated Averaging Server
    Client 3 Model  ┤
    Client 4 Model  ┤
    Client 5 Model  ┘
    ```
    """
)

st.success("🖥️ Server combines all local models using FedAvg and creates one global model.")

st.markdown("### ⬇️ Final Global Model")

st.info(
    """
    The final global model is used inside the prediction app to classify uploaded leaf images.
    """
)

st.markdown("---")

# =========================
# METRICS EXPLANATION
# =========================
st.header("📈 Training Output Files")

st.write("After training, the project creates these useful files:")

st.write("• `global_model2.pth` → improved trained model")
st.write("• `class_names.json` → fixed class label mapping")
st.write("• `training_metrics.csv` → round-wise accuracy data")
st.write("• `accuracy_before_after.png` → before vs after training graph")
st.write("• `round_accuracy_graph.png` → validation accuracy per round")
st.write("• `confusion_matrix.png` → class-wise performance")

st.markdown("---")

# =========================
# LIMITATION EXPLANATION
# =========================
st.header("⚠️ Important Limitation")

st.warning(
    """
    The model is trained on leaf disease classes only.
    If a user uploads a non-leaf image, the model may still force a prediction.
    That is why the main app includes optional non-leaf rejection using HSV and shape checks.
    """
)

st.success(" Use `app.py` for actual prediction.")