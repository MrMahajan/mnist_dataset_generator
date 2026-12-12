
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

# ==========================================
# MNIST DATASET GENERATOR
# ==========================================

OUTPUT_DIR = "MNIST_Generated_Dataset"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nLoading MNIST Dataset...")

# Download and load original MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Dataset loaded successfully!")

# Normalize pixel values
x_train_norm = x_train.astype("float32") / 255.0
x_test_norm = x_test.astype("float32") / 255.0

# Flatten images: 28x28 = 784 features
x_train_flat = x_train_norm.reshape(-1, 784)
x_test_flat = x_test_norm.reshape(-1, 784)

# ==========================================
# 1. SAVE TRAINING CSV
# ==========================================

train_df = pd.DataFrame(x_train_flat)
train_df.insert(0, "label", y_train)

train_df.to_csv(
    os.path.join(OUTPUT_DIR, "MNIST_Train.csv"),
    index=False
)

print("Training CSV generated!")

# ==========================================
# 2. SAVE TESTING CSV
# ==========================================

test_df = pd.DataFrame(x_test_flat)
test_df.insert(0, "label", y_test)

test_df.to_csv(
    os.path.join(OUTPUT_DIR, "MNIST_Test.csv"),
    index=False
)

print("Testing CSV generated!")

# ==========================================
# 3. SAVE NUMPY DATASET
# ==========================================

np.savez_compressed(
    os.path.join(OUTPUT_DIR, "MNIST_Dataset.npz"),
    x_train=x_train_norm,
    y_train=y_train,
    x_test=x_test_norm,
    y_test=y_test
)

print("NPZ dataset generated!")

# ==========================================
# 4. GENERATE SAMPLE IMAGES
# ==========================================

image_dir = os.path.join(OUTPUT_DIR, "Sample_Images")
os.makedirs(image_dir, exist_ok=True)

for i in range(20):
    plt.imsave(
        os.path.join(image_dir, f"digit_{i}.png"),
        x_train[i],
        cmap="gray"
    )

print("Sample images generated!")

# ==========================================
# 5. GENERATE DATASET INFORMATION
# ==========================================

info = {
    "Dataset": ["MNIST"],
    "Training Samples": [len(x_train)],
    "Testing Samples": [len(x_test)],
    "Image Height": [28],
    "Image Width": [28],
    "Features": [784],
    "Classes": [10],
    "Labels": ["0 to 9"],
    "Pixel Range": ["0 to 255"],
    "Normalized Range": ["0 to 1"]
}

pd.DataFrame(info).to_csv(
    os.path.join(OUTPUT_DIR, "Dataset_Information.csv"),
    index=False
)

# ==========================================
# 6. DISPLAY SAMPLE DATASET
# ==========================================

plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "MNIST_Sample_Visualization.png")
)
plt.show()

print("\n================================")
print("MNIST DATASET GENERATION COMPLETE")
print("================================")
print("Output Folder:", OUTPUT_DIR)
print("Training Samples:", len(x_train))
print("Testing Samples:", len(x_test))
print("Total Samples:", len(x_train) + len(x_test))
print("Features per Image: 784")
print("Number of Classes: 10")
