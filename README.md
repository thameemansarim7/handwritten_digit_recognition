# Handwritten Digit Recognition Project

This project implements a **Convolutional Neural Network (CNN)** using **TensorFlow/Keras** to recognize handwritten digits. It includes scripts for training the model, evaluating its performance, and performing real-time prediction using a webcam and **OpenCV**.

> [!WARNING]
> **COMPATIBILITY NOTICE:**
> TensorFlow is **NOT** compatible with Python 3.14 (your current version).
> You **MUST** use **Python 3.9, 3.10, or 3.11** to run this project.

## Prerequisites

- **Python 3.9 - 3.11** (Required for TensorFlow)
- A working webcam.

## Setup

1.  Open a terminal in the project directory:
    `d:/Movies/181-1/handwritten_digit_recognition`

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Train the Model

Run the training script to download the MNIST dataset, train the CNN, and save the model to `mnist_cnn_model.keras`.

```bash
python train.py
```

### 2. Evaluate the Model

Run the evaluation script to check the accuracy of the trained model on the test dataset.

```bash
python evaluate.py
```

### 3. Real-time Prediction

Run the real-time prediction script to use your webcam.

```bash
python realtime.py
```

- A window will open showing your webcam feed.
- Hold a handwritten digit in the **green box**.
- The model will predict the digit.
- Press **'q'** to quit.

## Troubleshooting

-   **"No matching distribution found for tensorflow"**: You are likely using Python 3.12 or newer. Please downgrade to Python 3.11.
-   **"python" is not recognized**: Ensure valid Python version is in your PATH.
