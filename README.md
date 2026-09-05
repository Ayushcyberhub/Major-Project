# 🌿 Plant Disease Detection using Federated Learning

A deep learning-based plant disease detection system built using **PyTorch**, **ResNet50**, and **Federated Learning (FedAvg)**. The project classifies diseases in **Tomato, Potato, and Bell Pepper** leaves using a subset of the PlantVillage dataset and provides an interactive web interface built with **Streamlit**.

---

# 📖 Project Overview

Plant diseases significantly reduce agricultural productivity and crop quality. Early detection enables timely treatment and helps minimize losses.

This project implements a **Federated Learning** approach where multiple virtual clients train locally and share only model parameters with a central server using the **Federated Averaging (FedAvg)** algorithm. The resulting global model is then deployed in a Streamlit web application for disease prediction.

---

# ✨ Features

- 🌿 Plant disease classification using ResNet50
- 🌐 Federated Learning with FedAvg
- 🖥️ Interactive Streamlit web application
- 📷 Image upload and local image prediction
- 🎯 Top-4 disease predictions with confidence scores
- 🍃 HSV-based leaf segmentation
- 🚫 Optional non-leaf image rejection
- 🔄 Test Time Augmentation (TTA)
- 📊 Confusion Matrix visualization
- 📈 Training accuracy graphs
- 💡 Disease management recommendations
- ⚡ GPU (CUDA) support

---

# 🌱 Supported Crops

The model supports three crops:

- 🍅 Tomato
- 🥔 Potato
- 🫑 Bell Pepper

---

# 🦠 Supported Disease Classes

### Bell Pepper
- Bacterial Spot
- Healthy

### Potato
- Early Blight
- Late Blight
- Healthy

### Tomato
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites
- Target Spot
- Tomato Yellow Leaf Curl Virus
- Tomato Mosaic Virus
- Healthy

**Total Classes: 15**

---

# 📂 Dataset

The model was trained using a subset of the **PlantVillage Dataset**.

Dataset Details:

- Approximately **50,000 leaf images**
- Three crop species
- Fifteen disease/healthy classes

**Note:** The dataset is **not included** in this repository because of its large size.

---

# 🧠 Model Architecture

- ResNet50 (Transfer Learning)
- Custom Fully Connected Classification Head
- PyTorch
- Softmax Classification
- Image Size: 224 × 224

---

# 🌐 Federated Learning Workflow

This project simulates a federated learning environment using **5 virtual clients**.

The workflow is:

1. Split the dataset among multiple clients.
2. Train each client independently.
3. Send only model weights to the server.
4. Aggregate weights using Federated Averaging (FedAvg).
5. Produce an improved global model.
6. Repeat for multiple communication rounds.

This approach demonstrates privacy-preserving collaborative model training without sharing raw data.

---

# 🖼️ Image Processing Pipeline

Before prediction, the uploaded image undergoes several preprocessing steps:

- Leaf detection
- HSV color-space segmentation
- Background removal
- Leaf validation
- Image resizing
- Rotation support
- Test Time Augmentation (TTA)

These preprocessing techniques improve prediction quality and robustness.

---

# 📁 Project Files

### app.py
Main Streamlit application.

Features:
- Disease prediction
- HSV preprocessing
- Leaf segmentation
- Top-4 predictions
- Disease recommendations
- Image upload support

---

### app2.py

Interactive demonstration of the project.

Includes:

- Supported disease classes
- Federated Learning visualization
- Class distribution graph
- Training output explanation

---

### app3.py

Simple offline prediction application.

Allows users to:

- Load the trained global model
- Predict disease from a local image
- Display prediction confidence

---

### train_federated_improved.py

Complete federated learning training pipeline.

Includes:

- Federated Averaging (FedAvg)
- Five virtual clients
- Transfer Learning with ResNet50
- Early Stopping
- Validation
- Automatic model saving
- Performance evaluation

---

# 📊 Training Outputs

The training pipeline generates:

- Trained Global Model
- Classification Report
- Confusion Matrix
- Accuracy Graphs
- CSV Training Logs
- JSON Metrics

---

# 💻 Technologies Used

- Python
- PyTorch
- Torchvision
- Streamlit
- OpenCV
- NumPy
- Pillow
- Matplotlib
- Scikit-learn

---

# 🚀 Installation

Clone the repository

```bash
git clone https://github.com/Ayushcyberhub/plant-disease-detection.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the main application

```bash
streamlit run app.py
```

---

# 📈 Future Improvements

- Real federated deployment across multiple devices
- Mobile application integration
- Support for additional crops and diseases
- Cloud deployment
- Explainable AI (Grad-CAM)
- Real-time camera prediction

---

# 👨‍💻 Author

**Ayush Gauniyal**

Computer Science Engineer

GitHub:
https://github.com/Ayushcyberhub

---

# ⭐ Acknowledgements

- PlantVillage Dataset
- PyTorch
- Streamlit
- OpenCV
- Torchvision

---

If you found this project useful, consider giving the repository a ⭐ on GitHub.
