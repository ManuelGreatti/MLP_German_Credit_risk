# MLP_German_Credit_risk

This is a deep learning project that predicts whether a loan applicant represents a **good** or **bad** credit risk based on financial status, loan details, and personal attributes, using a **Multi-Layer Perceptron (MLP)** built in **PyTorch**.

## Dataset

This project uses the numerical version of the **UCI Statlog German Credit Data** (`german.data-numeric`).

* **Samples:** 1,000 loan applicants
* **Features:** 24 integer numerical features
* **Missing Values:** None (`0` missing entries)
* **Target (`credit_risk`):** Originally encoded as `1` (Good) and `2` (Bad), remapped for PyTorch binary classification:
  * `1` — Good credit risk: 700 samples (70.0%)
  * `0` — Bad credit risk: 300 samples (30.0%)

## Pipline

1. **Data Loading & Target Remapping:** Load the numerical dataset with explicit feature names and remap the target column (`1 -> 1`, `2 -> 0`).
2. **Exploratory Data Analysis (EDA):** check for missing values and xplore the distributions of key numerical features via histograms and feature relationships via a correlation heatmap.
3. **Preprocessing:** Split data into training, validation, and test sets, standardize numerical features, and convert arrays to PyTorch tensors / `DataLoader` batches.
4. **MLP Model & Training (PyTorch):** Define a Multi-Layer Perceptron, train with backpropagation and gradient descent, track loss/accuracy curves, and evaluate on the test set.

## Model Architecture & Hyperparameters

* **Architecture:** `[e.g., Linear(24, 64) -> ReLU -> Dropout -> Linear(64, 32) -> ReLU -> Linear(32, 1)]`
* **Loss Function:** `[e.g., BCEWithLogitsLoss]`
* **Optimizer:** `[e.g., Adam (lr=0.001)]`
* **Epochs / Batch Size:** `[e.g., 50 epochs, batch size 32]`

## Results

| Metric | Score |
|---|---|
| Test Accuracy | `75 %` |
| Precision | `75 %` |
| Recall | `75 %` |
| F1-Score | `75 %` |

## Run analysis

### Option 1: Run in Google Colab
Click the **Open in Colab** badge at the top of `german_credit_pytorch_mlp.ipynb` and upload `german.data-numeric` to the Colab session files.

### Option 2: Run Locally
```bash
git clone [https://github.com/](https://github.com/)<your-username>/german-credit-pytorch-mlp.git
cd german-credit-pytorch-mlp
pip install -r requirements.txt
jupyter notebook german_credit_pytorch_mlp.ipynb
