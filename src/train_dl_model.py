
# AI Cybersecurity Mini Project
# Task 4: Neural Network Threat Classification

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "cybersecurity_dataset.csv"
RESULTS_PATH = ROOT / "outputs" / "results"
PLOTS_PATH = ROOT / "outputs" / "plots"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)
PLOTS_PATH.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("NEURAL NETWORK - CYBER THREAT CLASSIFICATION")
print("=" * 60)

y = df["is_suspicious"].astype(int)

# Extract time-based features
df["login_timestamp"] = pd.to_datetime(
    df["login_timestamp"], errors="coerce"
)

df["login_hour"] = df["login_timestamp"].dt.hour
df["login_day"] = df["login_timestamp"].dt.dayofweek

# Remove target and identifiers
drop_columns = [
    "is_suspicious",
    "user_hash",
    "actor_email_anonymized",
    "ip_address_anonymized",
    "login_timestamp",
    "event_time_anonymized"
]

X = df.drop(columns=drop_columns, errors="ignore")

# --------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 5. BALANCE TRAINING DATA
# --------------------------------------------------

# Oversample suspicious records in the training set only
# The test set remains unchanged for fair evaluation

from sklearn.utils import resample

training_data = X_train.copy()
training_data["target"] = y_train.values

normal_data = training_data[training_data["target"] == 0]
suspicious_data = training_data[training_data["target"] == 1]

suspicious_oversampled = resample(
    suspicious_data,
    replace=True,
    n_samples=len(normal_data),
    random_state=42
)

balanced_data = pd.concat(
    [normal_data, suspicious_oversampled],
    ignore_index=True
)

X_train_balanced = balanced_data.drop(columns="target")
y_train_balanced = balanced_data["target"]

print("\nTraining class distribution after balancing:")
print(y_train_balanced.value_counts())

# --------------------------------------------------
# 6. BUILD NEURAL NETWORK
# --------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=300,
        early_stopping=True,
        random_state=42
    ))
])

# --------------------------------------------------
# 7. TRAIN
# --------------------------------------------------

start_time = time.time()

model.fit(X_train_balanced, y_train_balanced)

training_time = time.time() - start_time

print(f"\nTraining completed in {training_time:.2f} seconds")

# --------------------------------------------------
# 8. PREDICT
# --------------------------------------------------

y_pred = model.predict(X_test)

# --------------------------------------------------
# 9. EVALUATE
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\nBALANCED NEURAL NETWORK PERFORMANCE")
print("-" * 40)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"Training Time: {training_time:.2f} seconds")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Suspicious"],
    zero_division=0
))

# --------------------------------------------------
# 10. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=["Normal", "Suspicious"],
    yticklabels=["Normal", "Suspicious"]
)

plt.title("Balanced Neural Network - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    PLOTS_PATH / "neural_network_confusion_matrix.png",
    dpi=300
)

plt.show()

# --------------------------------------------------
# 11. SAVE METRICS
# --------------------------------------------------

metrics = {
    "Model": "Balanced Neural Network (MLP)",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Training Time (seconds)": training_time
}

pd.DataFrame([metrics]).to_csv(
    RESULTS_PATH / "dl_metrics.csv",
    index=False
)

with open(RESULTS_PATH / "dl_classification_report.txt", "w") as file:
    file.write("BALANCED NEURAL NETWORK RESULTS\n")
    file.write("=" * 40 + "\n\n")
    file.write(classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Suspicious"],
        zero_division=0
    ))
    file.write("\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n")
    file.write(f"Training Time: {training_time:.2f} seconds\n")

# --------------------------------------------------
# 12. SAVE MODEL
# --------------------------------------------------

joblib.dump(
    model,
    RESULTS_PATH / "neural_network_model.pkl"
)

print("\nSaved:")
print("- outputs/results/dl_metrics.csv")
print("- outputs/results/dl_classification_report.txt")
print("- outputs/results/neural_network_model.pkl")
print("- outputs/plots/neural_network_confusion_matrix.png")

print("\nBALANCED NEURAL NETWORK TRAINING COMPLETED!")
