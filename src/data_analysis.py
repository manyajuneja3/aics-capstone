
# AI Cybersecurity Mini Project
# Task 2: Exploratory Data Analysis (EDA)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_root = Path(__file__).resolve().parent.parent

dataset_path = project_root / "data" / "cybersecurity_dataset.csv"
plots_path = project_root / "outputs" / "plots"
results_path = project_root / "outputs" / "results"

plots_path.mkdir(parents=True, exist_ok=True)
results_path.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(dataset_path)

print("=" * 60)
print("CYBERSECURITY EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

# --------------------------------------------------
# 3. SUSPICIOUS VS NORMAL ACTIVITY
# --------------------------------------------------

print("\nSuspicious Activity Distribution:")

activity_counts = df["is_suspicious"].value_counts().sort_index()

print(activity_counts)

activity_percentages = (
    df["is_suspicious"].value_counts(normalize=True).sort_index() * 100
)

print("\nActivity Percentages:")
print(activity_percentages.round(2))

# Create readable labels
activity_labels = {
    0: "Normal",
    1: "Suspicious"
}

# Bar chart
plt.figure(figsize=(8, 5))

sns.barplot(
    x=activity_counts.index.astype(str),
    y=activity_counts.values
)

plt.title("Normal vs Suspicious Activity")
plt.xlabel("Activity Label (0 = Normal, 1 = Suspicious)")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(plots_path / "activity_distribution.png", dpi=300)
plt.show()

# --------------------------------------------------
# 4. EVENT TYPE ANALYSIS
# --------------------------------------------------

print("\nEvent Type Distribution:")

event_counts = df["event_name"].value_counts()

print(event_counts)

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y="event_name",
    order=df["event_name"].value_counts().index
)

plt.title("Distribution of Cybersecurity Event Types")
plt.xlabel("Number of Events")
plt.ylabel("Event Type")
plt.tight_layout()

plt.savefig(plots_path / "event_type_distribution.png", dpi=300)
plt.show()

# --------------------------------------------------
# 5. LOGIN CHALLENGE STATUS ANALYSIS
# --------------------------------------------------

print("\nLogin Challenge Status Distribution:")

challenge_counts = df["login_challenge_status"].value_counts()

print(challenge_counts)

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="login_challenge_status",
    order=df["login_challenge_status"].value_counts().index
)

plt.title("Login Challenge Status Distribution")
plt.xlabel("Challenge Status")
plt.ylabel("Number of Records")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(plots_path / "challenge_status_distribution.png", dpi=300)
plt.show()

# --------------------------------------------------
# 6. LOGIN TYPE ANALYSIS
# --------------------------------------------------

print("\nLogin Type Distribution:")

login_counts = df["login_type"].value_counts()

print(login_counts)

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="login_type",
    order=df["login_type"].value_counts().index
)

plt.title("Distribution of Login Types")
plt.xlabel("Login Type")
plt.ylabel("Number of Records")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(plots_path / "login_type_distribution.png", dpi=300)
plt.show()

# --------------------------------------------------
# 7. SUSPICIOUS ACTIVITY BY LOGIN TYPE
# --------------------------------------------------

login_suspicious = pd.crosstab(
    df["login_type"],
    df["is_suspicious"]
)

print("\nSuspicious Activity by Login Type:")
print(login_suspicious)

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="login_type",
    hue="is_suspicious"
)

plt.title("Suspicious vs Normal Activity by Login Type")
plt.xlabel("Login Type")
plt.ylabel("Number of Records")
plt.xticks(rotation=30)
plt.legend(title="Is Suspicious")

plt.tight_layout()

plt.savefig(plots_path / "suspicious_by_login_type.png", dpi=300)
plt.show()

# --------------------------------------------------
# 8. SUSPICIOUS ACTIVITY BY CHALLENGE STATUS
# --------------------------------------------------

challenge_suspicious = pd.crosstab(
    df["login_challenge_status"],
    df["is_suspicious"]
)

print("\nSuspicious Activity by Challenge Status:")
print(challenge_suspicious)

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="login_challenge_status",
    hue="is_suspicious"
)

plt.title("Suspicious vs Normal Activity by Challenge Status")
plt.xlabel("Login Challenge Status")
plt.ylabel("Number of Records")
plt.xticks(rotation=30)
plt.legend(title="Is Suspicious")

plt.tight_layout()

plt.savefig(plots_path / "suspicious_by_challenge_status.png", dpi=300)
plt.show()

# --------------------------------------------------
# 9. LOGIN ACTIVITY BY HOUR
# --------------------------------------------------

df["login_timestamp"] = pd.to_datetime(
    df["login_timestamp"],
    errors="coerce"
)

df["login_hour"] = df["login_timestamp"].dt.hour

hourly_activity = df.groupby("login_hour").size()

print("\nLogin Activity by Hour:")
print(hourly_activity)

plt.figure(figsize=(10, 5))

sns.lineplot(
    x=hourly_activity.index,
    y=hourly_activity.values,
    marker="o"
)

plt.title("Login Activity by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Login Events")
plt.xticks(range(0, 24))
plt.grid(True)

plt.tight_layout()

plt.savefig(plots_path / "login_activity_by_hour.png", dpi=300)
plt.show()

# --------------------------------------------------
# 10. SAVE EDA SUMMARY
# --------------------------------------------------

summary_path = results_path / "eda_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("CYBERSECURITY EDA SUMMARY\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Total Records: {len(df)}\n")
    file.write(f"Total Columns: {len(df.columns)}\n\n")

    file.write("Activity Distribution:\n")
    file.write(activity_counts.to_string())
    file.write("\n\n")

    file.write("Activity Percentages:\n")
    file.write(activity_percentages.round(2).to_string())
    file.write("\n\n")

    file.write("Event Type Distribution:\n")
    file.write(event_counts.to_string())
    file.write("\n\n")

    file.write("Login Challenge Status:\n")
    file.write(challenge_counts.to_string())
    file.write("\n\n")

    file.write("Login Type Distribution:\n")
    file.write(login_counts.to_string())
    file.write("\n\n")

    file.write("Suspicious Activity by Login Type:\n")
    file.write(login_suspicious.to_string())
    file.write("\n\n")

    file.write("Suspicious Activity by Challenge Status:\n")
    file.write(challenge_suspicious.to_string())
    file.write("\n\n")

    file.write("Login Activity by Hour:\n")
    file.write(hourly_activity.to_string())

# --------------------------------------------------
# 11. COMPLETION MESSAGE
# --------------------------------------------------

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 60)

print(f"\nPlots saved in: {plots_path}")
print(f"Summary saved in: {summary_path}")


# --------------------------------------------------
# 9B. SUSPICIOUS ACTIVITY RATE ANALYSIS
# --------------------------------------------------

# Calculate suspicious activity percentage for each login type
login_suspicious_rate = (
    df.groupby("login_type")["is_suspicious"]
    .mean() * 100
)

print("\nSuspicious Activity Rate by Login Type (%):")
print(login_suspicious_rate.round(2))

plt.figure(figsize=(9, 5))

sns.barplot(
    x=login_suspicious_rate.index,
    y=login_suspicious_rate.values
)

plt.title("Suspicious Activity Rate by Login Type")
plt.xlabel("Login Type")
plt.ylabel("Suspicious Activity Rate (%)")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(plots_path / "suspicious_rate_by_login_type.png", dpi=300)
plt.show()


# Calculate suspicious activity percentage for each challenge status
challenge_suspicious_rate = (
    df.groupby("login_challenge_status")["is_suspicious"]
    .mean() * 100
)

print("\nSuspicious Activity Rate by Challenge Status (%):")
print(challenge_suspicious_rate.round(2))

plt.figure(figsize=(10, 5))

sns.barplot(
    x=challenge_suspicious_rate.index,
    y=challenge_suspicious_rate.values
)

plt.title("Suspicious Activity Rate by Challenge Status")
plt.xlabel("Challenge Status")
plt.ylabel("Suspicious Activity Rate (%)")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(plots_path / "suspicious_rate_by_challenge_status.png", dpi=300)
plt.show()
