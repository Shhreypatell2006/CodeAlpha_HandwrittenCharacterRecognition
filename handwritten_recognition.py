"""
CodeAlpha - Machine Learning Internship
Task 3: Handwritten Character Recognition
----------------------------------------
Objective: Identify handwritten digits/characters using image
processing and deep learning (CNN).

Dataset: scikit-learn's digit dataset (8x8 grayscale images, 0-9),
a classic offline subset in the same family as MNIST.
Model: Convolutional Neural Network (CNN) built with TensorFlow/Keras.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RANDOM_STATE = 42
tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# ------------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------------
digits = load_digits()
X, y = digits.images, digits.target   # X shape: (1797, 8, 8)

print(f"Dataset shape: {X.shape}, Classes: {np.unique(y)}")

# Visualize a few samples
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X[i], cmap="gray")
    ax.set_title(f"Label: {y[i]}")
    ax.axis("off")
plt.suptitle("Sample Handwritten Digits")
plt.tight_layout()
plt.savefig("sample_digits.png", dpi=150)
print("Saved -> sample_digits.png")

# ------------------------------------------------------------------
# 2. PREPROCESSING
# ------------------------------------------------------------------
X = X / 16.0  # normalize pixel values (0-16 range in this dataset)
X = X.reshape(-1, 8, 8, 1)  # add channel dimension for CNN

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ------------------------------------------------------------------
# 3. BUILD CNN MODEL
# ------------------------------------------------------------------
model = keras.Sequential([
    layers.Input(shape=(8, 8, 1)),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------------------------------------------------
# 4. TRAIN
# ------------------------------------------------------------------
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=60,
    batch_size=32,
    callbacks=[early_stop],
    verbose=2
)

# ------------------------------------------------------------------
# 5. EVALUATE
# ------------------------------------------------------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ------------------------------------------------------------------
# 6. VISUALIZATIONS
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Training curves
axes[0].plot(history.history["accuracy"], label="Train Acc")
axes[0].plot(history.history["val_accuracy"], label="Val Acc")
axes[0].set_title("Model Accuracy over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Train Loss")
axes[1].plot(history.history["val_loss"], label="Val Loss")
axes[1].set_title("Model Loss over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[2])
axes[2].set_title("Confusion Matrix")
axes[2].set_xlabel("Predicted")
axes[2].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("training_results.png", dpi=150)
print("Saved -> training_results.png")

# ------------------------------------------------------------------
# 7. SAVE MODEL
# ------------------------------------------------------------------
model.save("handwritten_cnn_model.keras")
print("\nModel saved as handwritten_cnn_model.keras")
