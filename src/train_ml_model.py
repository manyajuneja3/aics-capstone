
# AI Cybersecurity Mini Project
# Task 3: Machine Learning Threat Classification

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
from sklearn.linear_model import LogisticRegression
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
print("LOGISTIC REGRESSION - CYBER THREAT CLASSIFICATION")
print("=" * 60)

# Target
y = df["is_suspicious"].astype(int)

# Extract useful time-based features
df["login_timestamp"] = pd.to_datetime(
    df["login_timestamp"], errors="coerce"
)

df["login_hour"] = df["login_timestamp"].dt.hour
df["login_day"] = df["login_timestamp"].dt.dayofweek

# Remove target and high-cardinality identifiers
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
# 3. FEATURE PREPROCESSING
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
# 5. BUILD AND TRAIN MODEL
# --------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# --------------------------------------------------
# 6. PREDICTIONS
# --------------------------------------------------

y_pred = model.predict(X_test)

# --------------------------------------------------
# 7. EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\nMODEL PERFORMANCE")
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
# 8. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Suspicious"],
    yticklabels=["Normal", "Suspicious"]
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(PLOTS_PATH / "logistic_regression_confusion_matrix.png", dpi=300)
plt.show()

# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

metrics = {
    "Model": "Logistic Regression",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Training Time (seconds)": training_time
}

metrics_df = pd.DataFrame([metrics])

metrics_df.to_csv(
    RESULTS_PATH / "ml_metrics.csv",
    index=False
)

with open(RESULTS_PATH / "ml_classification_report.txt", "w") as file:
    file.write("LOGISTIC REGRESSION RESULTS\n")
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
# 10. SAVE TRAINED MODEL
# --------------------------------------------------

joblib.dump(
    model,
    RESULTS_PATH / "logistic_regression_model.pkl"
)

print("\nSaved:")
print("- outputs/results/ml_metrics.csv")
print("- outputs/results/ml_classification_report.txt")
print("- outputs/results/logistic_regression_model.pkl")
print("- outputs/plots/logistic_regression_confusion_matrix.png")

print("\nML MODEL TRAINING COMPLETED!")
