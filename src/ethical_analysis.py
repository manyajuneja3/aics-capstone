
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "cybersecurity_dataset.csv"
MODEL_PATH = ROOT / "outputs" / "results" / "neural_network_model.pkl"
RESULTS_PATH = ROOT / "outputs" / "results"

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

# Recreate the features used during model training
df["login_timestamp"] = pd.to_datetime(
    df["login_timestamp"], errors="coerce"
)
df["login_hour"] = df["login_timestamp"].dt.hour
df["login_day"] = df["login_timestamp"].dt.day_of_week

y = df["is_suspicious"].astype(int)

drop_columns = [
    "is_suspicious",
    "user_hash",
    "actor_email_anonymized",
    "ip_address_anonymized",
    "login_timestamp",
    "event_time_anonymized"
]

X = df.drop(columns=drop_columns, errors="ignore")

# Recreate the stratified test set
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Identify corresponding test records for country analysis
test_indices = X_test.index
test_df = df.loc[test_indices].copy()

# Predict suspicious login probabilities on test data only
probabilities = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 1. THRESHOLD ANALYSIS
# --------------------------------------------------

thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]

threshold_results = []

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy": (tp + tn) / (tp + tn + fp + fn),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "False Positives": fp,
        "False Negatives": fn
    })

threshold_df = pd.DataFrame(threshold_results)

print("\nTHRESHOLD ANALYSIS (TEST SET)")
print("=" * 70)
print(threshold_df.round(4).to_string(index=False))

threshold_df.to_csv(
    RESULTS_PATH / "ethical_threshold_analysis.csv",
    index=False
)

# --------------------------------------------------
# 2. COUNTRY GROUP DETECTION RATE ANALYSIS
# --------------------------------------------------

ethical_threshold = 0.50
test_df["predicted_suspicious"] = (
    probabilities >= ethical_threshold
).astype(int)

group_results = []

for country, group in test_df.groupby("ip_country_anonymized"):
    total = len(group)

    actual_suspicious = int(
        group["is_suspicious"].sum()
    )

    predicted_suspicious = int(
        group["predicted_suspicious"].sum()
    )

    detection_rate = (
        group.loc[
            group["is_suspicious"] == 1,
            "predicted_suspicious"
        ].mean()
        if actual_suspicious > 0 else 0
    )

    false_positive_rate = (
        group.loc[
            group["is_suspicious"] == 0,
            "predicted_suspicious"
        ].mean()
        if (group["is_suspicious"] == 0).sum() > 0
        else 0
    )

    group_results.append({
        "Country Group": country,
        "Records": total,
        "Actual Suspicious": actual_suspicious,
        "Predicted Suspicious": predicted_suspicious,
        "Detection Rate": detection_rate,
        "False Positive Rate": false_positive_rate
    })

group_df = pd.DataFrame(group_results)

group_df = group_df.sort_values(
    "False Positive Rate",
    ascending=False
)

print("\nCOUNTRY GROUP ANALYSIS (TEST SET)")
print("=" * 70)
print(group_df.round(4).to_string(index=False))

group_df.to_csv(
    RESULTS_PATH / "ethical_country_analysis.csv",
    index=False
)

print("\nEthical analysis completed successfully.")
print("Saved:")
print("- outputs/results/ethical_threshold_analysis.csv")
print("- outputs/results/ethical_country_analysis.csv")
