"""Generate all 9 Jupyter notebooks for the IBM AI Capstone Project with Deep Learning."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def save_nb(cells: list, path: Path) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {path}")


def build_nb1(out_dir: Path) -> None:
    cells = [
        md("# Lab 1: Comparison of Memory-Based and Generator-Based Data Loading\n\n"
           "This notebook explores memory-based vs. generator-based loading on the `images_dataSAT` "
           "satellite imagery dataset (`class_0_non_agri` and `class_1_agri`)."),
        code("""import os
import sys
import time
import glob
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from src.dataset_generator import ensure_dataset
dataset_path = ensure_dataset("./images_dataSAT", samples_per_class=200, seed=42)
dir_non_agri = "./images_dataSAT/class_0_non_agri/"
dir_agri = "./images_dataSAT/class_1_agri/"
print("Dataset path:", os.path.abspath(dataset_path))"""),
        md("## Task 1: Determine the shape (dimensions) of a single image stored in `image_data`"),
        code("""non_agri_files = sorted(glob.glob(os.path.join(dir_non_agri, "*.png")))
sample_image_path = non_agri_files[0]
image_data = np.array(Image.open(sample_image_path))
print("Sample image path:", sample_image_path)
print("image_data shape (height, width, channels):", image_data.shape)
print("image_data dtype:", image_data.dtype)"""),
        md("## Task 2: Display the first four images in `./images_dataSAT/class_0_non_agri/`"),
        code("""first_four_non_agri = non_agri_files[:4]
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for ax, img_path in zip(axes, first_four_non_agri):
    img = Image.open(img_path)
    ax.imshow(img)
    ax.set_title(os.path.basename(img_path), fontsize=9)
    ax.axis("off")
plt.suptitle("First 4 Images in class_0_non_agri")
plt.tight_layout()
plt.show()"""),
        md("## Task 3: Create a sorted list `agri_images_paths` of all image paths in `dir_agri`"),
        code("""agri_images_paths = sorted(
    [os.path.join(dir_agri, fname) for fname in os.listdir(dir_agri) if fname.lower().endswith((".png", ".jpg", ".jpeg"))]
)
print("First 5 sorted agricultural image paths:")
for p in agri_images_paths[:5]:
    print(" ", p)"""),
        md("## Task 4: Determine the number of agricultural land images in `./images_dataSAT/class_1_agri/`"),
        code("""num_agri_images = len(agri_images_paths)
print(f"Number of agricultural land images in '{dir_agri}': {num_agri_images}")"""),
        md("## Memory-Based vs. Generator-Based Data Loading Comparison"),
        code("""all_paths = non_agri_files + agri_images_paths

# Memory-based loading
t0 = time.perf_counter()
images_in_memory = np.array([np.array(Image.open(p), dtype=np.float32) / 255.0 for p in all_paths])
mem_time = time.perf_counter() - t0
mem_mb = images_in_memory.nbytes / (1024 ** 2)

# Generator-based loading
def batch_generator(paths, batch_size=32):
    for i in range(0, len(paths), batch_size):
        batch = np.array([np.array(Image.open(p), dtype=np.float32) / 255.0 for p in paths[i:i + batch_size]])
        yield batch

t1 = time.perf_counter()
gen = batch_generator(all_paths, batch_size=32)
first_batch = next(gen)
gen_time = time.perf_counter() - t1
gen_mb = first_batch.nbytes / (1024 ** 2)

print(f"Memory-based: loaded {len(images_in_memory)} images in {mem_time:.4f}s | RAM = {mem_mb:.2f} MB")
print(f"Generator-based (1 batch of 32): loaded in {gen_time:.4f}s | Batch RAM = {gen_mb:.2f} MB")"""),
    ]
    save_nb(cells, out_dir / "01_comparison_memory_vs_generator_data_loading.ipynb")


def build_nb2(out_dir: Path) -> None:
    cells = [
        md("# Lab 2: Data Loading and Augmentation Using Keras\n\n"
           "This notebook implements custom generator-based loading and Keras image augmentation pipelines."),
        code("""import os
import random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

dataset_dir = "./images_dataSAT"
dir_non_agri = os.path.join(dataset_dir, "class_0_non_agri")
dir_agri = os.path.join(dataset_dir, "class_1_agri")"""),
        md("## Task 1: Create `all_image_paths` from `class_0_non_agri` and `class_1_agri`"),
        code("""non_agri_paths = sorted([os.path.join(dir_non_agri, f) for f in os.listdir(dir_non_agri) if f.endswith(".png")])
agri_paths = sorted([os.path.join(dir_agri, f) for f in os.listdir(dir_agri) if f.endswith(".png")])

all_image_paths = non_agri_paths + agri_paths
labels = [0] * len(non_agri_paths) + [1] * len(agri_paths)
print(f"Total images: {len(all_image_paths)} (non-agri={len(non_agri_paths)}, agri={len(agri_paths)})")"""),
        md("## Task 2: Create temporary list `temp` binding paths & labels and print 5 random samples"),
        code("""temp = list(zip(all_image_paths, labels))
random.shuffle(temp)
print("5 random (image_path, label) samples:")
for sample in random.sample(temp, 5):
    print(" ", sample)"""),
        md("## Task 3: Generate a data batch (`batch_size = 8`) using `custom_data_generator`"),
        code("""def custom_data_generator(image_paths, labels_list, batch_size=8, img_size=(64, 64), augment=True):
    datagen = ImageDataGenerator(
        rotation_range=30,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.1,
    ) if augment else None

    idx = 0
    n = len(image_paths)
    while True:
        batch_paths = image_paths[idx : idx + batch_size]
        batch_labels = labels_list[idx : idx + batch_size]
        if len(batch_paths) < batch_size:
            idx = 0
            continue
        imgs = []
        for p in batch_paths:
            arr = np.array(Image.open(p).resize(img_size), dtype=np.float32) / 255.0
            if datagen is not None:
                arr = datagen.random_transform(arr)
            imgs.append(arr)
        idx += batch_size
        yield np.array(imgs, dtype=np.float32), np.array(batch_labels, dtype=np.float32)

split_idx = int(0.8 * len(temp))
train_pairs = temp[:split_idx]
val_pairs = temp[split_idx:]
train_paths, train_labels = zip(*train_pairs)
val_paths, val_labels = zip(*val_pairs)

train_gen = custom_data_generator(list(train_paths), list(train_labels), batch_size=8, augment=True)
batch_x, batch_y = next(train_gen)
print("Generated training batch shape:", batch_x.shape, "labels shape:", batch_y.shape)

fig, axes = plt.subplots(1, 8, figsize=(16, 2.5))
for i, ax in enumerate(axes):
    ax.imshow(np.clip(batch_x[i], 0, 1))
    ax.set_title(f"Label: {int(batch_y[i])}")
    ax.axis("off")
plt.suptitle("Custom Keras Data Generator Batch (batch_size=8)")
plt.tight_layout()
plt.show()"""),
        md("## Task 4: Create validation data using a batch size of 8"),
        code("""val_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_generator = val_datagen.flow_from_directory(
    dataset_dir,
    target_size=(64, 64),
    batch_size=8,
    class_mode="binary",
    subset="validation",
    shuffle=False,
)
val_x, val_y = next(val_generator)
print("Validation batch shape:", val_x.shape, "Validation labels shape:", val_y.shape)
print("Class indices:", val_generator.class_indices)"""),
    ]
    save_nb(cells, out_dir / "02_data_loading_and_augmentation_keras.ipynb")


def build_nb3(out_dir: Path) -> None:
    cells = [
        md("# Lab 3: Data Loading and Augmentation Using PyTorch\n\n"
           "This notebook demonstrates `torchvision.transforms`, `datasets.ImageFolder`, and `DataLoader`."),
        code("""import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)
dataset_path = "./images_dataSAT" """),
        md("## Task 1: Define transformation pipeline `custom_transform`"),
        code("""custom_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(45),
    transforms.ToTensor(),
])
print(custom_transform)"""),
        md("## Task 2: Load dataset using `datasets.ImageFolder` with `custom_transform`"),
        code("""imagefolder_dataset = datasets.ImageFolder(root=dataset_path, transform=custom_transform)
print("Total samples in imagefolder_dataset:", len(imagefolder_dataset))"""),
        md("## Task 3: Print class names and indices from `imagefolder_dataset`"),
        code("""print("Classes:", imagefolder_dataset.classes)
print("Class-to-index mapping:", imagefolder_dataset.class_to_idx)"""),
        md("## Task 4: Retrieve and display image shapes from a batch in `imagefolder_loader`"),
        code("""imagefolder_loader = DataLoader(imagefolder_dataset, batch_size=8, shuffle=True)
images_batch, labels_batch = next(iter(imagefolder_loader))
print("Batch images tensor shape:", images_batch.shape)
print("Batch labels tensor shape:", labels_batch.shape)
print("Individual image shape:", images_batch[0].shape)"""),
        md("## Task 5: Display images in the custom loader batch"),
        code("""idx_to_class = {v: k for k, v in imagefolder_dataset.class_to_idx.items()}
fig, axes = plt.subplots(1, 8, figsize=(16, 2.5))
for i, ax in enumerate(axes):
    img_np = images_batch[i].permute(1, 2, 0).numpy()
    ax.imshow(np.clip(img_np, 0, 1))
    ax.set_title(idx_to_class[int(labels_batch[i])], fontsize=8)
    ax.axis("off")
plt.suptitle("PyTorch DataLoader Augmented Batch (batch_size=8)")
plt.tight_layout()
plt.show()"""),
    ]
    save_nb(cells, out_dir / "03_data_loading_and_augmentation_pytorch.ipynb")


def build_nb4(out_dir: Path) -> None:
    cells = [
        md("# Lab 4: Train and Evaluate a Keras-Based Classifier\n\n"
           "This notebook builds, compiles, and trains a Keras CNN classifier with 4 `Conv2D` and 5 `Dense` layers."),
        code("""import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

tf.random.set_seed(42)
np.random.seed(42)
os.makedirs("models", exist_ok=True)
dataset_path = "./images_dataSAT" """),
        md("## Task 1: Walk through `dataset_path` to create list `fnames` of all image files"),
        code("""fnames = []
for root, _, files in os.walk(dataset_path):
    for file in sorted(files):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            fnames.append(os.path.join(root, file))
print(f"Total image files found: {len(fnames)}")
print("First 3 files:", fnames[:3])"""),
        md("## Task 2: Create `train_generator` and `validation_generator`"),
        code("""datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2,
    horizontal_flip=True,
    vertical_flip=True,
)
train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(64, 64),
    batch_size=16,
    class_mode="binary",
    subset="training",
    seed=42,
)
validation_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(64, 64),
    batch_size=16,
    class_mode="binary",
    subset="validation",
    shuffle=False,
    seed=42,
)"""),
        md("## Task 3 & Task 4: Create and compile a CNN with 4 `Conv2D` and 5 `Dense` layers, and count total layers"),
        code("""model = models.Sequential([
    layers.Input(shape=(64, 64, 3)),
    layers.Conv2D(16, (3, 3), activation="relu", padding="same", name="conv2d_1"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv2d_2"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2d_3"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv2d_4"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu", name="dense_1"),
    layers.Dense(64, activation="relu", name="dense_2"),
    layers.Dense(32, activation="relu", name="dense_3"),
    layers.Dense(16, activation="relu", name="dense_4"),
    layers.Dense(1, activation="sigmoid", name="dense_5_output"),
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
num_conv2d = sum(1 for l in model.layers if isinstance(l, layers.Conv2D))
num_dense = sum(1 for l in model.layers if isinstance(l, layers.Dense))
print(f"Total number of CNN model layers: {len(model.layers)}")
print(f"Conv2D layers: {num_conv2d}, Dense layers: {num_dense}")
model.summary()"""),
        md("## Task 5: Define a checkpoint callback with max accuracy and train the model"),
        code("""checkpoint_cb = ModelCheckpoint(
    filepath="models/keras_cnn_best.keras",
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1,
)

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=8,
    callbacks=[checkpoint_cb],
    verbose=1,
)"""),
        md("## Task 6: Plot training and validation loss"),
        code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history["loss"], label="Training Loss", marker="o")
axes[0].plot(history.history["val_loss"], label="Validation Loss", marker="s")
axes[0].set_title("Keras CNN: Training vs Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["accuracy"], label="Training Accuracy", marker="o")
axes[1].plot(history.history["val_accuracy"], label="Validation Accuracy", marker="s")
axes[1].set_title("Keras CNN: Training vs Validation Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()"""),
    ]
    save_nb(cells, out_dir / "04_train_evaluate_keras_classifier.ipynb")


def build_nb5(out_dir: Path) -> None:
    cells = [
        md("# Lab 5: Implement and Test a PyTorch-Based Classifier\n\n"
           "This notebook implements, trains, and evaluates a PyTorch CNN classifier on `images_dataSAT`."),
        md("## Task 1: Explain the usefulness of random initialization\n\n"
           "Random weight initialization breaks symmetry between neurons in the same layer. If all weights were initialized "
           "to zero or identical constants, every neuron in a layer would compute the same activation and receive identical "
           "gradients during backpropagation, preventing the network from learning diverse spatial features."),
        code("""import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
os.makedirs("models", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_path = "./images_dataSAT"
print("Using device:", device)"""),
        md("## Task 2 & Task 3: Define `train_transform` and `val_transform` pipelines"),
        code("""train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(30),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])"""),
        md("## Task 4: Create `train_loader` and `val_loader`"),
        code("""full_train = datasets.ImageFolder(root=dataset_path, transform=train_transform)
full_val = datasets.ImageFolder(root=dataset_path, transform=val_transform)

indices = np.arange(len(full_train))
rng = np.random.default_rng(42)
rng.shuffle(indices)
split = int(0.8 * len(indices))
train_idx, val_idx = indices[:split], indices[split:]

train_dataset = Subset(full_train, train_idx)
val_dataset = Subset(full_val, val_idx)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")"""),
        md("## Task 5, 6, 7, 8: Conceptual Explanations\n\n"
           "- **Task 5 (Purpose of `tqdm`):** `tqdm` wraps iterables (such as `train_loader` and `val_loader`) to display real-time progress bars, elapsed time, estimated time remaining (ETA), and iteration throughput during training and validation.\n"
           "- **Task 6 (Why `train_loss`, `train_correct`, and `train_total` are reset every epoch):** Resetting these accumulators at the start of each epoch ensures that loss and accuracy metrics reflect only the current epoch's performance rather than accumulating values across previous epochs.\n"
           "- **Task 7 (Why use `torch.no_grad()` in the validation loop):** `torch.no_grad()` disables gradient tracking and autograd graph construction during evaluation, significantly reducing memory consumption and speeding up forward-pass inference.\n"
           "- **Task 8 (Two metrics used to evaluate training performance):** **Training Loss** (e.g., Binary Cross-Entropy / BCEWithLogitsLoss) and **Training Accuracy** (percentage of correctly classified training samples)."),
        md("## Task 9: Train the PyTorch CNN Classifier and Plot Training Loss"),
        code("""class PyTorchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


model = PyTorchCNN().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

epochs = 8
train_losses, val_losses, train_accs, val_accs = [], [], [], []
best_val_acc = 0.0

for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [Train]", leave=False):
        images, labels = images.to(device), labels.float().to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) > 0.5).long()
        train_correct += (preds == labels.long()).sum().item()
        train_total += labels.size(0)

    epoch_train_loss = train_loss / train_total
    epoch_train_acc = train_correct / train_total
    train_losses.append(epoch_train_loss)
    train_accs.append(epoch_train_acc)

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.float().to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).long()
            val_correct += (preds == labels.long()).sum().item()
            val_total += labels.size(0)

    epoch_val_loss = val_loss / val_total
    epoch_val_acc = val_correct / val_total
    val_losses.append(epoch_val_loss)
    val_accs.append(epoch_val_acc)

    if epoch_val_acc >= best_val_acc:
        best_val_acc = epoch_val_acc
        torch.save(model.state_dict(), "models/pytorch_cnn_best.pth")

    print(f"Epoch {epoch}/{epochs} - Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.4f} | Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(range(1, epochs + 1), train_losses, label="Training Loss", marker="o")
plt.plot(range(1, epochs + 1), val_losses, label="Validation Loss", marker="s")
plt.title("PyTorch CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()"""),
        md("## Task 10: Retrieve `all_preds` and `all_labels` from `val_loader`"),
        code("""model.load_state_dict(torch.load("models/pytorch_cnn_best.pth", map_location=device))
model.eval()
all_preds, all_probs, all_labels = [], [], []
with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        probs = torch.sigmoid(model(images)).cpu().numpy()
        preds = (probs > 0.5).astype(int)
        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().astype(int).tolist())

np.savez("models/pytorch_cnn_val_preds.npz", y_true=np.array(all_labels), y_pred=np.array(all_preds), y_prob=np.array(all_probs))
print(f"Retrieved {len(all_preds)} predictions and {len(all_labels)} ground truth labels.")
print("Sample predictions:", all_preds[:10])
print("Sample labels     :", all_labels[:10])"""),
    ]
    save_nb(cells, out_dir / "05_implement_test_pytorch_classifier.ipynb")


def build_nb6(out_dir: Path) -> None:
    cells = [
        md("# Lab 6: Comparative Analysis of Keras and PyTorch Models\n\n"
           "This notebook compares the trained Keras CNN and PyTorch CNN models on validation data."),
        md("## Task 1: What does `preds > 0.5` do in `preds = (preds > 0.5).astype(int).flatten()`?\n\n"
           "`preds > 0.5` applies a binary classification decision threshold of 0.5 to the model's continuous sigmoid "
           "probability outputs, producing a boolean array (`True` where probability > 0.5, else `False`). "
           "`.astype(int)` converts `True`/`False` to integer class labels `1`/`0`, and `.flatten()` reshapes the array to 1D."),
        code("""import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, roc_curve, auc
from src.metrics_utils import print_metrics"""),
        md("## Task 2: Print Keras model metrics using `print_metrics`"),
        code("""keras_model = tf.keras.models.load_model("models/keras_cnn_best.keras")
val_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_gen = val_datagen.flow_from_directory(
    "./images_dataSAT",
    target_size=(64, 64),
    batch_size=16,
    class_mode="binary",
    subset="validation",
    shuffle=False,
)
keras_probs = keras_model.predict(val_gen, verbose=0).flatten()
keras_preds = (keras_probs > 0.5).astype(int).flatten()
keras_labels = val_gen.classes.astype(int)

keras_metrics = print_metrics(keras_labels, keras_preds, y_prob=keras_probs, label="Keras CNN Classifier")"""),
        md("## Task 3: Explain the significance of the F1-score\n\n"
           "The **F1-score** is the harmonic mean of Precision and Recall (`2 * Precision * Recall / (Precision + Recall)`). "
           "Unlike accuracy alone, it penalizes extreme imbalances between false positives and false negatives, making it "
           "a reliable single metric when both missed detections (false negatives) and false alarms (false positives) matter."),
        md("## Task 4: Print PyTorch model metrics using `print_metrics`"),
        code("""pt_data = np.load("models/pytorch_cnn_val_preds.npz")
pt_labels = pt_data["y_true"]
pt_preds = pt_data["y_pred"]
pt_probs = pt_data["y_prob"]

pt_metrics = print_metrics(pt_labels, pt_preds, y_prob=pt_probs, label="PyTorch CNN Classifier")"""),
        md("## Task 5: Count false negatives in the PyTorch confusion matrix and compare ROC curves"),
        code("""pt_cm = confusion_matrix(pt_labels, pt_preds)
# Confusion matrix layout: [[TN, FP], [FN, TP]]
false_negatives = int(pt_cm[1, 0])
print(f"PyTorch Confusion Matrix:\\n{pt_cm}")
print(f"False Negatives (actual=1, predicted=0): {false_negatives}")

fpr_k, tpr_k, _ = roc_curve(keras_labels, keras_probs)
fpr_p, tpr_p, _ = roc_curve(pt_labels, pt_probs)

plt.figure(figsize=(7, 5))
plt.plot(fpr_k, tpr_k, label=f"Keras CNN (AUC = {auc(fpr_k, tpr_k):.4f})", linewidth=2)
plt.plot(fpr_p, tpr_p, label=f"PyTorch CNN (AUC = {auc(fpr_p, tpr_p):.4f})", linewidth=2, linestyle="--")
plt.plot([0, 1], [0, 1], "k:", alpha=0.6)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison: Keras CNN vs PyTorch CNN")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()"""),
    ]
    save_nb(cells, out_dir / "06_comparative_analysis_keras_pytorch.ipynb")


def build_nb7(out_dir: Path) -> None:
    cells = [
        md("# Lab 7: Vision Transformers in Keras\n\n"
           "This notebook builds a Keras CNN-Vision Transformer (CNN-ViT) hybrid model by extracting feature maps "
           "from the pre-trained Keras CNN and passing them through Transformer encoder blocks."),
        code("""import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

tf.random.set_seed(42)
np.random.seed(42)
os.makedirs("models", exist_ok=True)"""),
        md("## Task 1: Load and summarize a pre-trained CNN model using `load_model()` and `summary()`"),
        code("""base_cnn = load_model("models/keras_cnn_best.keras")
base_cnn.summary()"""),
        md("## Task 2: Identify the feature extraction layer in `feature_layer_name`"),
        code("""feature_layer_name = "conv2d_4"
print("Selected feature extraction layer:", feature_layer_name)
feature_layer = base_cnn.get_layer(feature_layer_name)
print("Feature map output shape:", feature_layer.output.shape)"""),
        md("## Task 3: Define the hybrid model using `build_cnn_vit_hybrid`"),
        code("""def build_cnn_vit_hybrid(cnn_model, feature_layer_name, num_heads=4, embed_dim=64, num_blocks=2):
    cnn_model.trainable = False
    feat_output = cnn_model.get_layer(feature_layer_name).output
    # feat_output shape: (batch, H, W, C) -> flatten spatial dims into sequence of tokens
    h, w, c = feat_output.shape[1], feat_output.shape[2], feat_output.shape[3]
    num_tokens = h * w

    x = layers.Reshape((num_tokens, c))(feat_output)
    x = layers.Dense(embed_dim)(x)

    # Learnable positional embedding
    positions = tf.range(start=0, limit=num_tokens, delta=1)
    pos_embed = layers.Embedding(input_dim=num_tokens, output_dim=embed_dim)(positions)
    x = x + pos_embed

    for _ in range(num_blocks):
        x_norm = layers.LayerNormalization(epsilon=1e-6)(x)
        attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)(x_norm, x_norm)
        x = layers.Add()([x, attn_out])

        x_norm2 = layers.LayerNormalization(epsilon=1e-6)(x)
        mlp = layers.Dense(embed_dim * 2, activation="gelu")(x_norm2)
        mlp = layers.Dense(embed_dim)(mlp)
        x = layers.Add()([x, mlp])

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.2)(x)
    output = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inputs=cnn_model.inputs, outputs=output, name="Keras_CNN_ViT_Hybrid")


hybrid_model = build_cnn_vit_hybrid(base_cnn, feature_layer_name, num_heads=4, embed_dim=64, num_blocks=2)
hybrid_model.summary()"""),
        md("## Task 4: Compile `hybrid_model`"),
        code("""hybrid_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
print("hybrid_model compiled successfully.")"""),
        md("## Task 5: Set training configuration and train the Keras CNN-ViT Hybrid model"),
        code("""datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
train_gen = datagen.flow_from_directory(
    "./images_dataSAT", target_size=(64, 64), batch_size=16, class_mode="binary", subset="training", seed=42
)
val_gen = datagen.flow_from_directory(
    "./images_dataSAT", target_size=(64, 64), batch_size=16, class_mode="binary", subset="validation", shuffle=False, seed=42
)

epochs = 5
cb = ModelCheckpoint("models/keras_cnn_vit_hybrid.keras", monitor="val_accuracy", mode="max", save_best_only=True, verbose=1)
history = hybrid_model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=[cb], verbose=1)

plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Train Loss", marker="o")
plt.plot(history.history["val_loss"], label="Val Loss", marker="s")
plt.title("Keras CNN-ViT Hybrid Training & Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()"""),
    ]
    save_nb(cells, out_dir / "07_vision_transformers_keras.ipynb")


def build_nb8(out_dir: Path) -> None:
    cells = [
        md("# Lab 8: Vision Transformers in PyTorch\n\n"
           "This notebook implements and trains a PyTorch CNN-ViT hybrid model (`embed_dim=768`, `attn_heads=12`, `depth=12`) "
           "and compares it against a lighter `model_test` configuration."),
        code("""import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)
os.makedirs("models", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_path = "./images_dataSAT" """),
        md("## Task 1 & Task 2: Define `train_transform` and `val_transform`"),
        code("""train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])"""),
        md("## Task 3: Create `train_loader` and `val_loader`"),
        code("""full_train = datasets.ImageFolder(root=dataset_path, transform=train_transform)
full_val = datasets.ImageFolder(root=dataset_path, transform=val_transform)
indices = np.arange(len(full_train))
rng = np.random.default_rng(42)
rng.shuffle(indices)
split = int(0.8 * len(indices))

train_loader = DataLoader(Subset(full_train, indices[:split]), batch_size=32, shuffle=True)
val_loader = DataLoader(Subset(full_val, indices[split:]), batch_size=32, shuffle=False)
print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")"""),
        md("## Task 4: Train CNN-ViT model (`epochs=5`, `attn_heads=12`, `embed_dim=768`, `depth=12`) and `model_test`"),
        code("""class PyTorchCNNViT(nn.Module):
    def __init__(self, embed_dim=768, attn_heads=12, depth=12):
        super().__init__()
        self.cnn_stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=4),   # 64x64 -> 16x16
            nn.ReLU(),
            nn.Conv2d(64, embed_dim, kernel_size=4, stride=4),  # 16x16 -> 4x4 (16 tokens)
            nn.ReLU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=attn_heads, dim_feedforward=embed_dim * 2, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, 1)

    def forward(self, x):
        feats = self.cnn_stem(x)              # (B, E, 4, 4)
        tokens = feats.flatten(2).transpose(1, 2) + self.pos_embed  # (B, 16, E)
        encoded = self.transformer(tokens)
        pooled = self.norm(encoded.mean(dim=1))
        return self.head(pooled).squeeze(1)


def train_vit(model_obj, name, epochs=5, lr=3e-4):
    model_obj = model_obj.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model_obj.parameters(), lr=lr)
    val_losses = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model_obj.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.float().to(device)
            optimizer.zero_grad()
            loss = criterion(model_obj(imgs), lbls)
            loss.backward()
            optimizer.step()

        model_obj.eval()
        vloss, vcorrect, vtotal = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.float().to(device)
                out = model_obj(imgs)
                vloss += criterion(out, lbls).item() * imgs.size(0)
                vcorrect += ((torch.sigmoid(out) > 0.5).long() == lbls.long()).sum().item()
                vtotal += lbls.size(0)
        ep_vloss = vloss / vtotal
        ep_vacc = vcorrect / vtotal
        val_losses.append(ep_vloss)
        print(f"[{name}] Epoch {ep}/{epochs} - Val Loss: {ep_vloss:.4f}, Val Acc: {ep_vacc:.4f}")
    elapsed = time.perf_counter() - t0
    return val_losses, elapsed


model = PyTorchCNNViT(embed_dim=768, attn_heads=12, depth=12)
val_loss_main, time_main = train_vit(model, "PyTorchViT (768, 12h, d=12)", epochs=5)
torch.save(model.state_dict(), "models/pytorch_cnn_vit_hybrid.pth")

model_test = PyTorchCNNViT(embed_dim=192, attn_heads=6, depth=4)
val_loss_test, time_test = train_vit(model_test, "model_test (192, 6h, d=4)", epochs=5)"""),
        md("## Task 5: Plot validation loss comparison between `model` and `model_test`"),
        code("""plt.figure(figsize=(8, 4))
plt.plot(range(1, 6), val_loss_main, label="model (embed=768, heads=12, depth=12)", marker="o")
plt.plot(range(1, 6), val_loss_test, label="model_test (embed=192, heads=6, depth=4)", marker="s")
plt.title("Validation Loss Comparison: model vs model_test")
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()"""),
        md("## Task 6: Plot training time comparison"),
        code("""plt.figure(figsize=(6, 4))
names = ["model (768, 12h, d=12)", "model_test (192, 6h, d=4)"]
times = [time_main, time_test]
bars = plt.bar(names, times, color=["#1f77b4", "#ff7f0e"])
for bar, t in zip(bars, times):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f"{t:.2f}s", ha="center")
plt.title("Training Time Comparison (5 Epochs)")
plt.ylabel("Time (seconds)")
plt.grid(axis="y", alpha=0.3)
plt.show()"""),
    ]
    save_nb(cells, out_dir / "08_vision_transformers_pytorch.ipynb")


def build_nb9(out_dir: Path) -> None:
    cells = [
        md("# Lab 9: Land Classification: CNN-Transformer Integration Evaluation\n\n"
           "This notebook evaluates and compares the Keras CNN-ViT Hybrid model and the PyTorch CNN-ViT Hybrid model."),
        md("## Task 1: Define dataset directory, data loader, and model hyperparameters"),
        code("""import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from src.metrics_utils import print_metrics

dataset_dir = "./images_dataSAT"
embed_dim = 768
attn_heads = 12
depth = 12
batch_size = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

val_transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
full_val = datasets.ImageFolder(root=dataset_dir, transform=val_transform)
indices = np.arange(len(full_val))
np.random.default_rng(42).shuffle(indices)
val_loader = DataLoader(Subset(full_val, indices[int(0.8 * len(indices)):]), batch_size=batch_size, shuffle=False)
print(f"Dataset dir: {dataset_dir}, Validation samples: {len(val_loader.dataset)}")"""),
        md("## Task 2: Instantiate the PyTorch model"),
        code("""class PyTorchCNNViT(nn.Module):
    def __init__(self, embed_dim=768, attn_heads=12, depth=12):
        super().__init__()
        self.cnn_stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=4),
            nn.ReLU(),
            nn.Conv2d(64, embed_dim, kernel_size=4, stride=4),
            nn.ReLU(),
        )
        self.pos_embed = nn.Parameter(torch.randn(1, 16, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=attn_heads, dim_feedforward=embed_dim * 2, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, 1)

    def forward(self, x):
        feats = self.cnn_stem(x)
        tokens = feats.flatten(2).transpose(1, 2) + self.pos_embed
        encoded = self.transformer(tokens)
        pooled = self.norm(encoded.mean(dim=1))
        return self.head(pooled).squeeze(1)


pytorch_vit = PyTorchCNNViT(embed_dim=embed_dim, attn_heads=attn_heads, depth=depth).to(device)
pytorch_vit.load_state_dict(torch.load("models/pytorch_cnn_vit_hybrid.pth", map_location=device))
pytorch_vit.eval()
print("Instantiated and loaded PyTorch CNN-ViT Hybrid Model.")"""),
        md("## Task 3: Print evaluation metrics for the KerasViT model (`Keras CNN-ViT Hybrid Model`)"),
        code("""keras_vit = tf.keras.models.load_model("models/keras_cnn_vit_hybrid.keras")
val_datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.2)
val_gen = val_datagen.flow_from_directory(
    dataset_dir, target_size=(64, 64), batch_size=batch_size, class_mode="binary", subset="validation", shuffle=False
)
keras_probs = keras_vit.predict(val_gen, verbose=0).flatten()
keras_preds = (keras_probs > 0.5).astype(int)
keras_labels = val_gen.classes.astype(int)

keras_vit_metrics = print_metrics(keras_labels, keras_preds, y_prob=keras_probs, label="Keras CNN-ViT Hybrid Model")"""),
        md("## Task 4: Print evaluation metrics for the PyTorchViT model (`PyTorch CNN-ViT Hybrid Model`)"),
        code("""pt_probs, pt_preds, pt_labels = [], [], []
with torch.no_grad():
    for imgs, lbls in val_loader:
        probs = torch.sigmoid(pytorch_vit(imgs.to(device))).cpu().numpy()
        pt_probs.extend(probs.tolist())
        pt_preds.extend((probs > 0.5).astype(int).tolist())
        pt_labels.extend(lbls.numpy().astype(int).tolist())

pt_vit_metrics = print_metrics(pt_labels, pt_preds, y_prob=pt_probs, label="PyTorch CNN-ViT Hybrid Model")

fpr_k, tpr_k, _ = roc_curve(keras_labels, keras_probs)
fpr_p, tpr_p, _ = roc_curve(pt_labels, pt_probs)
plt.figure(figsize=(7, 5))
plt.plot(fpr_k, tpr_k, label=f"Keras CNN-ViT (AUC={auc(fpr_k, tpr_k):.4f})", linewidth=2)
plt.plot(fpr_p, tpr_p, label=f"PyTorch CNN-ViT (AUC={auc(fpr_p, tpr_p):.4f})", linewidth=2, linestyle="--")
plt.plot([0, 1], [0, 1], "k:", alpha=0.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Keras CNN-ViT vs PyTorch CNN-ViT")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()"""),
    ]
    save_nb(cells, out_dir / "09_land_classification_cnn_transformer_evaluation.ipynb")


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "notebooks"
    build_nb1(out_dir)
    build_nb2(out_dir)
    build_nb3(out_dir)
    build_nb4(out_dir)
    build_nb5(out_dir)
    build_nb6(out_dir)
    build_nb7(out_dir)
    build_nb8(out_dir)
    build_nb9(out_dir)


if __name__ == "__main__":
    main()
