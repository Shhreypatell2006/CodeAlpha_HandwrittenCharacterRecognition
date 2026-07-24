# CodeAlpha_HandwrittenCharacterRecognition

## 📌 Task 3: Handwritten Character Recognition
**CodeAlpha Machine Learning Internship**

### 🎯 Objective
Identify handwritten digits (0-9) using image processing and a
Convolutional Neural Network (CNN).

### 🛠 Approach
- Used the **scikit-learn digits dataset** (1,797 8x8 grayscale images of
  handwritten digits) — the same family of dataset as MNIST, fully offline
  and reproducible.
- Normalized pixel values and reshaped images for CNN input.
- Built a CNN using **TensorFlow/Keras** with:
  - 2 Convolutional layers (32, 64 filters) + Batch Normalization
  - MaxPooling + Dropout for regularization
  - Dense layers ending in a 10-class softmax output
- Trained with early stopping on validation loss to prevent overfitting.

### 📊 Results
- **Test Accuracy: 99.44%**
- **Test Loss: 0.0249**
- Per-class precision/recall of 0.97–1.00 across all 10 digits.

![Sample Digits](sample_digits.png)
![Training Results](training_results.png)

### 🗂 Files
- `handwritten_recognition.py` — full data pipeline, CNN model, training & evaluation
- `sample_digits.png` — sample dataset visualization
- `training_results.png` — accuracy/loss curves + confusion matrix
- `handwritten_cnn_model.keras` — saved trained CNN model

### ▶️ How to Run
```bash
pip install numpy matplotlib seaborn scikit-learn tensorflow-cpu
python handwritten_recognition.py
```

### 🧠 Key Learnings
- Even a small CNN generalizes extremely well on clean, centered digit
  images once Batch Normalization and Dropout are used to control overfitting.
- Early stopping on validation loss avoided wasting epochs once the
  model converged.
- This pipeline is directly extendable to full MNIST (28x28) or EMNIST
  (letters) datasets, and to word/sentence recognition using a CRNN
  (CNN + RNN) architecture.

---
**Author:** Shrey Patel
**Internship:** Machine Learning Intern @ CodeAlpha
