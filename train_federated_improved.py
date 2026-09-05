import os
import json
import csv
import random
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix, classification_report

import matplotlib.pyplot as plt


# =========================================================
# CONFIG
# =========================================================
DATASET_PATH = "PlantVillage"

NUM_CLIENTS = 5
ROUNDS = 15
LOCAL_EPOCHS = 3
BATCH_SIZE = 32

LEARNING_RATE = 1e-4
PATIENCE = 4
MIN_IMPROVEMENT = 0.05

SEED = 42

BEST_MODEL_PATH = "global_path2.pth"
CLASS_NAMES_PATH = "class_names.json"

METRICS_JSON_PATH = "training_metrics.json"
METRICS_CSV_PATH = "training_metrics.csv"
ACCURACY_GRAPH_PATH = "accuracy_before_after.png"
ROUND_GRAPH_PATH = "round_accuracy_graph.png"
CONFUSION_MATRIX_PATH = "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH = "classification_report.txt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# SEEDING
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


set_seed(SEED)


# =========================================================
# TRANSFORMS
# IMPORTANT:
# Train has augmentation.
# Validation/Test do NOT have random augmentation.
# =========================================================
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# =========================================================
# DATASETS
# =========================================================
train_dataset_full = datasets.ImageFolder(DATASET_PATH, transform=train_transform)
eval_dataset_full = datasets.ImageFolder(DATASET_PATH, transform=eval_transform)

classes = train_dataset_full.classes
num_classes = len(classes)

with open(CLASS_NAMES_PATH, "w") as f:
    json.dump(classes, f, indent=4)

print(f"✅ Found {num_classes} classes")
print(f"✅ Saved class names to {CLASS_NAMES_PATH}")


# =========================================================
# SPLIT DATA
# 80% train, 10% val, 10% test
# =========================================================
indices = np.arange(len(train_dataset_full))
np.random.shuffle(indices)

train_end = int(0.8 * len(indices))
val_end = int(0.9 * len(indices))

train_indices = indices[:train_end]
val_indices = indices[train_end:val_end]
test_indices = indices[val_end:]

print(f"Train images: {len(train_indices)}")
print(f"Validation images: {len(val_indices)}")
print(f"Test images: {len(test_indices)}")


# =========================================================
# CLIENT SPLIT
# =========================================================
client_indices = np.array_split(train_indices, NUM_CLIENTS)

client_loaders = []

for i in range(NUM_CLIENTS):
    loader = DataLoader(
        Subset(train_dataset_full, client_indices[i]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )
    client_loaders.append(loader)

val_loader = DataLoader(
    Subset(eval_dataset_full, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    Subset(eval_dataset_full, test_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# =========================================================
# MODEL
# =========================================================
def get_model(num_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    return model.to(DEVICE)


# =========================================================
# EVALUATION FUNCTION
# =========================================================
def evaluate_model(model, loader):
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            outputs = model(x)
            loss = criterion(outputs, y)

            preds = torch.argmax(outputs, dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)
            total_loss += loss.item()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    accuracy = 100 * correct / total
    avg_loss = total_loss / len(loader)

    return accuracy, avg_loss, all_labels, all_preds


# =========================================================
# SAVE CSV
# =========================================================
def save_metrics_csv(metrics):
    with open(METRICS_CSV_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "round",
            "val_accuracy",
            "val_loss",
            "best_val_accuracy"
        ])

        for row in metrics["rounds"]:
            writer.writerow([
                row["round"],
                row["val_accuracy"],
                row["val_loss"],
                row["best_val_accuracy"]
            ])


# =========================================================
# SAVE GRAPHS
# =========================================================
def save_before_after_graph(before_acc, after_acc):
    labels = ["Before Training", "After Training"]
    values = [before_acc, after_acc]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, values)
    plt.ylabel("Accuracy (%)")
    plt.title("Model Accuracy Before vs After Training")
    plt.ylim(0, 100)

    for i, v in enumerate(values):
        plt.text(i, v + 1, f"{v:.2f}%", ha="center")

    plt.tight_layout()
    plt.savefig(ACCURACY_GRAPH_PATH)
    plt.close()


def save_round_graph(metrics):
    rounds = [x["round"] for x in metrics["rounds"]]
    val_acc = [x["val_accuracy"] for x in metrics["rounds"]]

    plt.figure(figsize=(8, 5))
    plt.plot(rounds, val_acc, marker="o")
    plt.xlabel("Federated Round")
    plt.ylabel("Validation Accuracy (%)")
    plt.title("Validation Accuracy per Round")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(ROUND_GRAPH_PATH)
    plt.close()


def save_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(14, 14))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90, fontsize=7)
    plt.yticks(tick_marks, classes, fontsize=7)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=200)
    plt.close()


# =========================================================
# TRAINING START
# =========================================================
print("\n🚀 Starting improved federated training...")
print(f"Using device: {DEVICE}")

start_time = time.time()

global_model = get_model(num_classes)

# Baseline before federated training
before_val_acc, before_val_loss, _, _ = evaluate_model(global_model, val_loader)
before_test_acc, before_test_loss, _, _ = evaluate_model(global_model, test_loader)

print(f"\n📌 Before Training Validation Accuracy: {before_val_acc:.2f}%")
print(f"📌 Before Training Test Accuracy: {before_test_acc:.2f}%")

metrics = {
    "before_training": {
        "validation_accuracy": before_val_acc,
        "validation_loss": before_val_loss,
        "test_accuracy": before_test_acc,
        "test_loss": before_test_loss
    },
    "after_training": {},
    "best_round": None,
    "rounds": []
}

best_val_acc = 0.0
best_val_loss = None
best_round = 0
rounds_no_improve = 0


# =========================================================
# FEDERATED LEARNING LOOP
# =========================================================
for round_num in range(1, ROUNDS + 1):
    print(f"\n==============================")
    print(f"🌍 Federated Round {round_num}/{ROUNDS}")
    print(f"==============================")

    local_weights = []
    local_sample_counts = []

    for client_id, client_loader in enumerate(client_loaders, start=1):
        print(f"\n👤 Training client {client_id}/{NUM_CLIENTS}")

        local_model = deepcopy(global_model)
        local_model.train()

        optimizer = optim.Adam(local_model.parameters(), lr=LEARNING_RATE)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(LOCAL_EPOCHS):
            running_loss = 0.0

            loop = tqdm(
                client_loader,
                desc=f"Client {client_id} Epoch {epoch + 1}/{LOCAL_EPOCHS}",
                leave=False
            )

            for x, y in loop:
                x = x.to(DEVICE)
                y = y.to(DEVICE)

                optimizer.zero_grad()
                outputs = local_model(x)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                loop.set_postfix(loss=loss.item())

            avg_client_loss = running_loss / len(client_loader)
            print(f"Client {client_id} Epoch {epoch + 1} Loss: {avg_client_loss:.4f}")

        local_weights.append(deepcopy(local_model.state_dict()))
        local_sample_counts.append(len(client_loader.dataset))

        del local_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # =====================================================
    # FEDAVG
    # =====================================================
    print("\n🔁 Aggregating client models using FedAvg...")

    total_samples = sum(local_sample_counts)
    global_state = deepcopy(global_model.state_dict())

    for key in global_state.keys():
        weighted_sum = None

        for client_weight, sample_count in zip(local_weights, local_sample_counts):
            weight_factor = sample_count / total_samples
            tensor = client_weight[key].float() * weight_factor

            if weighted_sum is None:
                weighted_sum = tensor
            else:
                weighted_sum += tensor

        global_state[key] = weighted_sum.to(global_state[key].dtype)

    global_model.load_state_dict(global_state)

    # =====================================================
    # VALIDATION
    # =====================================================
    val_acc, val_loss, _, _ = evaluate_model(global_model, val_loader)

    print(f"\n📊 Validation Accuracy: {val_acc:.2f}%")
    print(f"📉 Validation Loss: {val_loss:.4f}")

    improved = val_acc > best_val_acc + MIN_IMPROVEMENT

    if improved:
        best_val_acc = val_acc
        best_val_loss = val_loss
        best_round = round_num
        rounds_no_improve = 0

        torch.save(global_model.state_dict(), BEST_MODEL_PATH)
        print(f"⭐ New best model saved as {BEST_MODEL_PATH}")

    else:
        rounds_no_improve += 1
        print(f"⚠️ No improvement count: {rounds_no_improve}/{PATIENCE}")

    metrics["rounds"].append({
        "round": round_num,
        "val_accuracy": val_acc,
        "val_loss": val_loss,
        "best_val_accuracy": best_val_acc
    })

    save_metrics_csv(metrics)

    with open(METRICS_JSON_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    if rounds_no_improve >= PATIENCE:
        print("\n🛑 Early stopping triggered.")
        break


# =========================================================
# FINAL TESTING USING BEST MODEL
# =========================================================
print("\n✅ Loading best saved model for final testing...")

best_model = get_model(num_classes)
best_model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
best_model.to(DEVICE)
best_model.eval()

after_val_acc, after_val_loss, _, _ = evaluate_model(best_model, val_loader)
after_test_acc, after_test_loss, y_true, y_pred = evaluate_model(best_model, test_loader)

end_time = time.time()
training_time_minutes = (end_time - start_time) / 60

metrics["after_training"] = {
    "validation_accuracy": after_val_acc,
    "validation_loss": after_val_loss,
    "test_accuracy": after_test_acc,
    "test_loss": after_test_loss,
    "training_time_minutes": training_time_minutes
}

metrics["best_round"] = best_round
metrics["best_validation_accuracy"] = best_val_acc

with open(METRICS_JSON_PATH, "w") as f:
    json.dump(metrics, f, indent=4)

save_metrics_csv(metrics)

save_before_after_graph(before_test_acc, after_test_acc)
save_round_graph(metrics)
save_confusion_matrix(y_true, y_pred)

report = classification_report(
    y_true,
    y_pred,
    target_names=classes
)

with open(CLASSIFICATION_REPORT_PATH, "w") as f:
    f.write(report)


# =========================================================
# FINAL OUTPUT
# =========================================================
print("\n====================================")
print("🎉 TRAINING COMPLETE")
print("====================================")

print(f"Best Round: {best_round}")
print(f"Before Training Test Accuracy: {before_test_acc:.2f}%")
print(f"After Training Test Accuracy: {after_test_acc:.2f}%")
print(f"Improvement: {after_test_acc - before_test_acc:.2f}%")
print(f"Training Time: {training_time_minutes:.2f} minutes")

print("\nSaved files:")
print(f"✅ Best model: {BEST_MODEL_PATH}")
print(f"✅ Class names: {CLASS_NAMES_PATH}")
print(f"✅ Metrics JSON: {METRICS_JSON_PATH}")
print(f"✅ Metrics CSV: {METRICS_CSV_PATH}")
print(f"✅ Before/After graph: {ACCURACY_GRAPH_PATH}")
print(f"✅ Round accuracy graph: {ROUND_GRAPH_PATH}")
print(f"✅ Confusion matrix: {CONFUSION_MATRIX_PATH}")
print(f"✅ Classification report: {CLASSIFICATION_REPORT_PATH}")