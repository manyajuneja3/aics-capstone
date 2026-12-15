
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "outputs" / "results"
PLOTS = ROOT / "outputs" / "plots"

RESULTS.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

# Load saved metrics
ml = pd.read_csv(RESULTS / "ml_metrics.csv")
dl = pd.read_csv(RESULTS / "dl_metrics.csv")

# Combine model results
comparison = pd.concat([ml, dl], ignore_index=True)

print("\nMODEL COMPARISON")
print("=" * 70)
print(comparison.to_string(index=False))

# Save comparison table
comparison.to_csv(RESULTS / "model_comparison.csv", index=False)

# Compare key metrics visually
metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

ax = comparison.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1),
    rot=0
)

plt.title("Machine Learning vs Neural Network Performance")
plt.ylabel("Score")
plt.xlabel("Model")
plt.legend(loc="best")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(PLOTS / "model_comparison.png", dpi=300)
plt.show()

print("\nComparison saved:")
print("- outputs/results/model_comparison.csv")
print("- outputs/plots/model_comparison.png")
