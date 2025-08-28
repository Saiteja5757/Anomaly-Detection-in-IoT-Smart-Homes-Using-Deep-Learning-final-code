# Anomaly Detection in IoT Smart Homes Using Deep Learning

This repository contains reproducible code and assets for **anomaly detection in IoT smart-home telemetry** using deep learning. It implements multiple model families—**1D CNN**, **LSTM**, and a **dense Autoencoder**—and evaluates them with standard classification metrics (AUC, precision, recall, ROC curves, confusion matrices).

The project uses the **TON IoT** dataset and includes utilities for downloading via `kagglehub`, preprocessing, feature engineering, training, evaluation, and exporting trained models and plots.

---

## 🚀 Highlights

- Multiple architectures: **CNN‑1D**, **LSTM**, **Autoencoder (benign-only)**  
- Robust preprocessing: label encoding for categoricals, `StandardScaler` for numerics, optional feature engineering helpers  
- Class imbalance handling via **class_weight="balanced"**  
- Clear outputs: saved Keras models (`*.keras`), **training logs** (`*_train_log.csv`), **history** (`*_train_history.csv`), **plots** (loss/metrics, ROC, confusion matrices)  
- Simple, single‑notebook workflow you can run end‑to‑end

---

## 📦 Repository Structure

```
.
├── notebooks/
│   └── Anomaly Detection in IoT Smart Homes Using Deep Learning final code.ipynb
├── data/                      # created at runtime; train/test parquet files
├── models/                    # saved models (*.keras)
├── outputs/                   # logs (*.csv) and plots (*.png)
├── requirements.txt           # (see below)
└── README.md                  # this file
```

> Note: The repo ships with a single notebook under `notebooks/`. At runtime, helper code will create `data/`, `models/`, and `outputs/` if they don’t exist and write artifacts there.

---

## 🗂️ Data

- Source: **TON IoT** (Telemetry data for IoT/IIoT research).  
- Download method: `kagglehub.dataset_download("minhky0982/ton-iot-data")` inside the notebook.  
- Working files produced during preprocessing (parquet):  
  - `train.parquet`, `test.parquet` (and variants like `train10new.parquet`, `test10new.parquet`, etc.)

If `kagglehub` cannot download automatically (e.g., due to network/policy restrictions), manually download the dataset from Kaggle and place the relevant CSV/Parquet files under `data/` with the expected names. The notebook prints out what it expects if a file is missing.

---

## 🧰 Environment & Requirements

**Python:** 3.10+ recommended

Create and activate a virtual environment (any tool is fine). Example with `venv`:

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install --upgrade pip
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

If you are not using `requirements.txt`, install the minimal stack:

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn kagglehub joblib ipykernel jupyterlab
```

> **TensorFlow note:** The notebook targets `tf.keras` (TensorFlow 2.x). On Apple M‑series or GPUs, follow the official TensorFlow install guide for optimized wheels.

---

## 📝 How to Run

1. **Clone** the repo and create the environment (see above).
2. Launch Jupyter:
   ```bash
   jupyter lab
   ```
3. Open the notebook:
   - `notebooks/Anomaly Detection in IoT Smart Homes Using Deep Learning final code.ipynb`
4. Run all cells (top to bottom). The notebook will:
   - Download / load the dataset
   - Preprocess (drop obvious IDs/timestamps, encode categoricals, scale numerics)
   - Optionally apply feature engineering helpers (e.g., entropy, burstiness)
   - Train **CNN‑1D** and **LSTM** classifiers with `class_weight="balanced"`
   - Train a **dense Autoencoder** on benign-only data and derive anomaly scores via reconstruction MSE + **Youden’s J** thresholding
   - Save artifacts (models, logs, plots)

---

## 🧪 Models & Training

**Common:**  
- Optimizer: `Adam` (typical LR `1e-3`)  
- Losses: `binary_crossentropy` (CNN/LSTM) and `mse` (Autoencoder)  
- Metrics tracked: `AUC`, `Precision`, `Recall`  
- EarlyStopping / ModelCheckpoint / ReduceLROnPlateau used

**CNN‑1D (binary classifier)**  
- Input shape: `(n_features, 1)`  
- Stack: `Conv1D(64, k=3)` → BN → Dropout → `Conv1D(32, k=3)` → `GlobalMaxPooling1D` → Dense → Dropout → Sigmoid

**LSTM (binary classifier)**  
- Input shape: reshaped as `(n_features, 1)` (treating features as a sequence)  
- Stack: `LSTM(64)` → Dense → Dropout → Sigmoid

**Autoencoder (benign‑only)**  
- Dense encoder/decoder; anomaly score = reconstruction **MSE**  
- Threshold chosen on validation via **Youden’s J** to maximize `TPR - FPR`

---

## 📈 Evaluation & Outputs

Artifacts are written under `models/` and `outputs/` (created if missing). Typical files:

- **Models**  
  - `models/cnn_model_best.keras`  
  - `models/lstm_model_best.keras`  

- **Training logs & history**  
  - `outputs/cnn_train_log.csv`, `outputs/cnn_train_history.csv`  
  - `outputs/lstm_train_log.csv`, `outputs/lstm_train_history.csv`  

- **Plots (examples)**  
  - `outputs/cnn_loss_curve.png`, `outputs/cnn_auc_curve.png`, `outputs/cnn_precision_curve.png`, `outputs/cnn_recall_curve.png`  
  - `outputs/lstm_loss_curve.png`, `outputs/lstm_auc_curve.png`, `outputs/lstm_precision_curve.png`, `outputs/lstm_recall_curve.png`  
  - `outputs/*_train_confusion_matrix.png`, `outputs/*_val_confusion_matrix.png`, `outputs/*_test_confusion_matrix.png` (if test set provided)  
  - `outputs/*_roc.png`

The notebook also prints **classification reports**, **confusion matrices**, and **ROC AUC** for train/val (and test, if present).

---

## 🔮 Inference on New Data

1. Apply the **same preprocessing** used during training:
   - Drop ID/timestamp‑like columns
   - Encode categoricals consistently (fit encoders on train, then transform)
   - Scale numerics with the **trained StandardScaler** (the notebook saves/loads with `joblib`)
2. Load a trained model and predict:
   ```python
   import joblib, numpy as np, tensorflow as tf

   scaler = joblib.load("outputs/standard_scaler.pkl")   # if saved by the notebook
   model = tf.keras.models.load_model("models/cnn_model_best.keras")

   X = scaler.transform(new_df[feature_cols].values.astype(float))
   X_cnn = X.reshape(-1, X.shape[1], 1)                  # CNN/LSTM input
   y_prob = model.predict(X_cnn)                         # probabilities
   y_pred = (y_prob >= 0.5).astype(int)
   ```

For the **Autoencoder**, compute reconstruction MSE and compare to the saved threshold derived on validation (the notebook prints/saves it).

---

## 🔁 Reproducibility

- Random seeds are set where practical; cuDNN kernels may still be nondeterministic on GPU.  
- To fully reproduce, run on CPU or configure deterministic ops in your TF install.

---

## 🧪 Requirements File (example)

If you want to commit a `requirements.txt`, start with (pin/adjust per your setup):

```
tensorflow>=2.15.0
scikit-learn>=1.4.0
pandas>=2.2.0
numpy>=1.26.0
matplotlib>=3.8.0
seaborn>=0.13.0
kagglehub>=0.2.5
joblib>=1.3.2
jupyterlab>=4.1.0
ipykernel>=6.29.0
```

---

## 📄 Citation

If you use this code in academic work, please cite the **TON IoT** dataset and this repository:

```
@dataset{ton_iot,
  title  = {TON_IoT Datasets},
  author = {Asmaa Alsaedi et al.},
  year   = {2020},
  note   = {IoT/IIoT telemetry for cybersecurity research}
}

@software{iot_smart_home_anomaly_detection,
  title  = {Anomaly Detection in IoT Smart Homes Using Deep Learning},
  author = {Your Name},
  year   = {2025},
  url    = {https://github.com/your/repo}
}
```

---

## 📜 License

This project is licensed under the **MIT License** (see `LICENSE`). Dataset licenses/terms are controlled by their respective owners (e.g., TON IoT / Kaggle).

---

## 🙌 Acknowledgements

- **TON IoT dataset creators**
- TensorFlow / Scikit‑learn communities
- All open‑source contributors ❤️

