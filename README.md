# Building an AI-Driven Cyber Threat Awareness and Detection Prototype

**Course:** AI in Cyber Security Lab (`ENSP355`)  
**Submitted By:** Manya Juneja (Enrollment No. `2301730142`, Section `SEC-C`)  
**Faculty:** Mrs. Monika Ma'am  
**Department:** School of Engineering and Technology (SOET), K.R. Mangalam University  
**Repository:** [manyajuneja3/aics-capstone](https://github.com/manyajuneja3/aics-capstone)

---

## Project Overview
This project is an educational capstone prototype for the **AI in Cyber Security Lab (ENSP355)** that uses Machine Learning and Deep Learning techniques to analyse login-related security records and classify each event as **normal** or **suspicious**.

The workflow covers exploratory data analysis (EDA), a Logistic Regression baseline classifier, a Multi-Layer Perceptron (`MLPClassifier`) Neural Network, model comparison, classification threshold analysis, anonymised country-group evaluation, and an ethical review.

## Objectives
- Set up a reproducible Python workspace (virtual environment, project structure, version control).
- Explore the dataset and perform Exploratory Data Analysis (EDA), including class-imbalance inspection.
- Build a Machine Learning classifier using Logistic Regression (`class_weight="balanced"`).
- Build a Deep Learning prototype using a Neural Network (`MLPClassifier` on an oversampled training set).
- Compare both models using accuracy, precision, recall, F1-score, confusion matrices, and training time.
- Carry out threshold analysis (`0.30` to `0.70`) and country-group analysis for the Neural Network.
- Examine ethical considerations: false positives, false negatives, bias, privacy, explainability, and human oversight.

## Dataset
The project uses `data/cybersecurity_dataset.csv`, containing anonymised login and security event records with the binary target label `is_suspicious` (`1` = suspicious, `0` = normal).

- **Total records:** 48,711
- **Total columns:** 15 (11 input features after dropping identifiers/raw timestamps and deriving `login_hour` and `login_day`)
- **Normal records:** 45,116 (92.62%)
- **Suspicious records:** 3,595 (7.38%)
- **Train / Test split (stratified 80/20):** 38,968 training / 9,743 testing records
- **Missing values / duplicates:** None identified

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Project Structure

```text
aics-capstone/
├── data/
│   └── cybersecurity_dataset.csv
├── src/
│   ├── data_analysis.py
│   ├── train_ml_model.py
│   ├── train_dl_model.py
│   ├── compare_models.py
│   └── ethical_analysis.py
├── outputs/
│   ├── results/
│   │   ├── dataset_inspection.txt
│   │   ├── eda_summary.txt
│   │   ├── ml_metrics.csv
│   │   ├── dl_metrics.csv
│   │   ├── model_comparison.csv
│   │   ├── ml_classification_report.txt
│   │   ├── dl_classification_report.txt
│   │   ├── ethical_threshold_analysis.csv
│   │   ├── ethical_country_analysis.csv
│   │   ├── logistic_regression_model.pkl
│   │   └── neural_network_model.pkl
│   └── plots/
│       ├── activity_distribution.png
│       ├── event_type_distribution.png
│       ├── challenge_status_distribution.png
│       ├── login_type_distribution.png
│       ├── suspicious_by_login_type.png
│       ├── suspicious_by_challenge_status.png
│       ├── suspicious_rate_by_login_type.png
│       ├── suspicious_rate_by_challenge_status.png
│       ├── login_activity_by_hour.png
│       ├── logistic_regression_confusion_matrix.png
│       ├── neural_network_confusion_matrix.png
│       └── model_comparison.png
├── screenshots/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Model Results (Test Set: 9,743 Records)

| Model | Accuracy | Precision | Recall | F1-Score | Training Time |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (`class_weight='balanced'`) | 0.5048 | 0.0760 | 0.5118 | 0.1324 | ~0.35 sec |
| Neural Network (`MLPClassifier`, oversampled train) | 0.7679 | 0.0609 | 0.1488 | 0.0865 | ~41.52 sec |

> **Key takeaway:** Because 92.62% of records are normal, accuracy alone is misleading on this imbalanced dataset. Logistic Regression detects more suspicious logins (368 of 719) at the cost of 4,474 false positives, whereas the Neural Network has higher accuracy (0.7679) mainly because it flags fewer records overall (107 true positives, 1,649 false positives). Neither model is suitable for standalone production deployment.

## Threshold & Country-Group Analysis

### Neural Network Threshold Analysis (`outputs/results/ethical_threshold_analysis.csv`)
| Threshold | Accuracy | Precision | Recall | F1-Score | False Positives | False Negatives |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.7059 | 0.0635 | 0.2170 | 0.0982 | 2,302 | 563 |
| 0.40 | 0.7392 | 0.0612 | 0.1766 | 0.0909 | 1,949 | 592 |
| 0.50 | 0.7679 | 0.0609 | 0.1488 | 0.0865 | 1,649 | 612 |
| 0.60 | 0.7965 | 0.0629 | 0.1266 | 0.0841 | 1,355 | 628 |
| 0.70 | 0.8247 | 0.0658 | 0.1043 | 0.0807 | 1,064 | 644 |

### Country-Group Evaluation (Threshold `0.50`, `outputs/results/ethical_country_analysis.csv`)
| Measure | Country Group 14 | Country Group 36 |
|---|---:|---:|
| Test records | 5,956 | 2,796 |
| Actual suspicious records | 424 | 225 |
| Predicted suspicious records | 1,135 | 509 |
| Detection rate | 0.1675 | 0.1333 |
| False-positive rate | 0.1923 | 0.1863 |

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the full pipeline via `main.py`:
   ```bash
   python main.py
   ```

   Or run individual scripts in order:
   ```bash
   python src/data_analysis.py
   python src/train_ml_model.py
   python src/train_dl_model.py
   python src/compare_models.py
   python src/ethical_analysis.py
   ```
