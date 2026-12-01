import os
import re
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

# =========================================================
# 1. CONFIGURATION
# =========================================================

DATASET_PATH = "dataset/fake_job_postings.csv"
MODEL_DIR = "model"

MODEL_PATH = os.path.join(MODEL_DIR, "fake_job_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "risk_thresholds.pkl")

RANDOM_STATE = 42

# Risk-policy requirements used to select boundaries on validation data.
MAX_LOW_RISK_FAKE_RATE = 1.0       # LOW group: at most 1% fake jobs
MIN_HIGH_RISK_FAKE_RATE = 85.0     # HIGH group: at least 85% fake jobs
MIN_RISK_GROUP_SIZE = 20           # Avoid judging tiny groups

LOW_CANDIDATES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
HIGH_CANDIDATES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


# =========================================================
# 2. LOAD AND VALIDATE DATASET
# =========================================================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

data = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Original records:", len(data))

text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

required_columns = text_columns + ["fraudulent"]
missing_columns = [c for c in required_columns if c not in data.columns]

if missing_columns:
    raise ValueError(f"Missing dataset columns: {missing_columns}")

data = data.dropna(subset=["fraudulent"]).copy()
data["fraudulent"] = pd.to_numeric(data["fraudulent"], errors="raise")

if not set(data["fraudulent"].unique()).issubset({0, 1}):
    raise ValueError("The fraudulent column must contain only 0 and 1.")

data["fraudulent"] = data["fraudulent"].astype(int)

if data["fraudulent"].nunique() != 2:
    raise ValueError("Dataset must contain both classes: 0 and 1.")

# Empty strings are used for missing optional text fields.
for column in text_columns:
    data[column] = data[column].fillna("").astype(str)


# =========================================================
# 3. COMBINE AND NORMALIZE JOB TEXT
# =========================================================

# IMPORTANT: Keep this order identical to app.py at prediction time.
data["job_text"] = data[text_columns].agg(" ".join, axis=1)


def normalize_text(text):
    """Normalize casing and whitespace for duplicate detection."""
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


data["normalized_text"] = data["job_text"].apply(normalize_text)
data = data[data["normalized_text"] != ""].copy()

print("\nRecords before duplicate removal:", len(data))


# =========================================================
# 4. REMOVE EXACT DUPLICATES
# =========================================================

# Do not silently keep one label if identical text has conflicting labels.
label_counts = data.groupby("normalized_text")["fraudulent"].nunique()
conflicts = label_counts[label_counts > 1]

if not conflicts.empty:
    raise ValueError(
        f"Found {len(conflicts)} identical text entries with conflicting "
        "labels. Resolve these records before training."
    )

before = len(data)
data = data.drop_duplicates(subset=["normalized_text"], keep="first").copy()

print("Duplicate records removed:", before - len(data))
print("Unique records remaining:", len(data))

print("\nClass distribution:")
print(data["fraudulent"].value_counts().sort_index())
print("0 = Genuine job")
print("1 = Fake job")

if data["fraudulent"].value_counts().min() < 10:
    raise ValueError("Not enough records in the minority class.")


# =========================================================
# 5. INPUT AND TARGET
# =========================================================

X = data["job_text"]
y = data["fraudulent"]


# =========================================================
# 6. TRAIN / VALIDATION / TEST SPLIT
# =========================================================

# 60% training, 20% validation, 20% final testing.
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=RANDOM_STATE,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp,
)

print("\nDataset split:")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

if y_train.value_counts().min() < 5:
    raise ValueError(
        "Not enough minority-class training records for 5-fold calibration."
    )


# =========================================================
# 7. TF-IDF VECTORIZATION
# =========================================================

vectorizer = TfidfVectorizer(
    # Keep negation words such as 'no' and 'not'.
    stop_words=None,
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
)

# Fit vocabulary only on training data.
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform validation and test data using the training vocabulary.
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF conversion completed!")
print("Number of features:", len(vectorizer.get_feature_names_out()))


# =========================================================
# 8. TRAIN AND CALIBRATE MODEL
# =========================================================

base_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

# Calibration uses training data only.
model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=5,
)

model.fit(X_train_tfidf, y_train)

print("\nModel training and calibration completed!")
print("Model classes:", model.classes_)


# =========================================================
# 9. GET FAKE-JOB PROBABILITIES
# =========================================================

# Find the probability column corresponding to class 1 (fake).
fake_class_index = list(model.classes_).index(1)

val_probabilities = model.predict_proba(X_val_tfidf)[:, fake_class_index]
test_probabilities = model.predict_proba(X_test_tfidf)[:, fake_class_index]


# =========================================================
# 10. THREE-LEVEL RISK THRESHOLD OPTIMIZATION
# =========================================================

def classify_risk(probability, low_threshold, high_threshold):
    """Convert fake-job probability into LOW, MEDIUM, or HIGH risk."""
    if probability < low_threshold:
        return "LOW"
    if probability >= high_threshold:
        return "HIGH"
    return "MEDIUM"


def fake_rate(labels):
    """Return the percentage of fake jobs in a group."""
    if len(labels) == 0:
        return None
    return float(np.mean(labels) * 100)


print("\n========================================")
print(" THREE-LEVEL RISK THRESHOLD OPTIMIZATION")
print("========================================")

actual_val = np.asarray(y_val)
optimization_rows = []

for low in LOW_CANDIDATES:
    for high in HIGH_CANDIDATES:
        if low >= high:
            continue

        risks = np.array([
            classify_risk(p, low, high)
            for p in val_probabilities
        ])

        low_mask = risks == "LOW"
        medium_mask = risks == "MEDIUM"
        high_mask = risks == "HIGH"

        low_count = int(low_mask.sum())
        medium_count = int(medium_mask.sum())
        high_count = int(high_mask.sum())

        # Avoid using unstable rates from very small LOW/HIGH groups.
        if low_count < MIN_RISK_GROUP_SIZE or high_count < MIN_RISK_GROUP_SIZE:
            continue

        low_fake_rate = fake_rate(actual_val[low_mask])
        medium_fake_rate = fake_rate(actual_val[medium_mask])
        high_fake_rate = fake_rate(actual_val[high_mask])

        # A fake job is considered flagged if assigned MEDIUM or HIGH.
        flagged_mask = medium_mask | high_mask
        total_fake = int((actual_val == 1).sum())

        flagged_fake_recall = (
            float(((actual_val == 1) & flagged_mask).sum() / total_fake * 100)
            if total_fake else 0.0
        )

        optimization_rows.append({
            "low_threshold": low,
            "high_threshold": high,
            "low_fake_rate": low_fake_rate,
            "medium_fake_rate": medium_fake_rate,
            "high_fake_rate": high_fake_rate,
            "flagged_fake_recall": flagged_fake_recall,
            "low_count": low_count,
            "medium_count": medium_count,
            "high_count": high_count,
        })

if not optimization_rows:
    raise RuntimeError(
        "No valid threshold combinations found. Review candidate thresholds "
        "and MIN_RISK_GROUP_SIZE."
    )

optimization_df = pd.DataFrame(optimization_rows)

# Apply explicit quality constraints to LOW and HIGH categories.
eligible = optimization_df[
    (optimization_df["low_fake_rate"] <= MAX_LOW_RISK_FAKE_RATE)
    & (optimization_df["high_fake_rate"] >= MIN_HIGH_RISK_FAKE_RATE)
].copy()

if eligible.empty:
    # Clearly report that the desired policy could not be met.
    LOW_THRESHOLD = 0.20
    HIGH_THRESHOLD = 0.60
    threshold_method = "fallback_fixed_policy"

    print("\nWARNING: No pair met both risk-policy constraints.")
    print("Using fallback thresholds: LOW=0.20, HIGH=0.60")
else:
    # Among eligible pairs, maximize the percentage of fake jobs flagged.
    # Tie-break using a purer HIGH group, then a safer LOW group.
    eligible = eligible.sort_values(
        by=["flagged_fake_recall", "high_fake_rate", "low_fake_rate"],
        ascending=[False, False, True],
    )

    best = eligible.iloc[0]

    LOW_THRESHOLD = float(best["low_threshold"])
    HIGH_THRESHOLD = float(best["high_threshold"])
    threshold_method = "validation_policy_constrained_search"

    print("\nSelected thresholds from validation data:")
    print("LOW threshold:", LOW_THRESHOLD)
    print("HIGH threshold:", HIGH_THRESHOLD)
    print(f"LOW group fake rate: {best['low_fake_rate']:.2f}%")
    print(f"HIGH group fake rate: {best['high_fake_rate']:.2f}%")
    print(f"Fake-job recall flagged: {best['flagged_fake_recall']:.2f}%")

print("\nTop candidate combinations by flagged fake-job recall:")
print(
    optimization_df.sort_values(
        by="flagged_fake_recall",
        ascending=False,
    ).head(15).round(2).to_string(index=False)
)


# =========================================================
# 11. VALIDATION RISK ANALYSIS
# =========================================================

validation_risks = [
    classify_risk(p, LOW_THRESHOLD, HIGH_THRESHOLD)
    for p in val_probabilities
]

validation_results = pd.DataFrame({
    "actual_label": actual_val,
    "fake_probability": val_probabilities,
    "risk_level": validation_risks,
})

print("\n================================")
print(" VALIDATION RISK ANALYSIS")
print("================================")

print("\nRisk category counts:")
print(
    validation_results["risk_level"]
    .value_counts()
    .reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
)

print("\nActual labels by risk category:")
print(
    pd.crosstab(
        validation_results["risk_level"],
        validation_results["actual_label"],
        rownames=["Predicted Risk"],
        colnames=["Actual Label"],
        margins=True,
    )
)

print("\nFake-job percentage by risk category:")
for level in ["LOW", "MEDIUM", "HIGH"]:
    group = validation_results[
        validation_results["risk_level"] == level
    ]

    if len(group):
        print(
            f"{level}: {group['actual_label'].mean() * 100:.2f}% "
            f"({len(group)} records)"
        )
    else:
        print(f"{level}: No records")


# =========================================================
# 12. BINARY MODEL EVALUATION ON TEST DATA
# =========================================================

# 0.50 is used here only for standard binary classification metrics.
# It does not set the three displayed risk categories.
y_pred = (test_probabilities >= 0.50).astype(int)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

print("\n================================")
print(" BINARY MODEL TEST RESULTS")
print("================================")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Genuine Job", "Fake Job"],
        zero_division=0,
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))


# =========================================================
# 13. FINAL THREE-LEVEL TEST RISK ANALYSIS
# =========================================================

# The thresholds are now fixed. Test data is used only for final evaluation.
test_risks = [
    classify_risk(p, LOW_THRESHOLD, HIGH_THRESHOLD)
    for p in test_probabilities
]

test_results = pd.DataFrame({
    "actual_label": np.asarray(y_test),
    "fake_probability": test_probabilities,
    "risk_level": test_risks,
})

print("\n================================")
print(" FINAL TEST RISK ANALYSIS")
print("================================")

print("\nRisk category counts:")
print(
    test_results["risk_level"]
    .value_counts()
    .reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
)

print("\nActual labels in each risk group:")
print(
    pd.crosstab(
        test_results["risk_level"],
        test_results["actual_label"],
        rownames=["Predicted Risk"],
        colnames=["Actual Label"],
        margins=True,
    )
)

print("\nFake-job percentage by risk level:")
for level in ["LOW", "MEDIUM", "HIGH"]:
    group = test_results[test_results["risk_level"] == level]

    if len(group):
        print(
            f"{level}: {group['actual_label'].mean() * 100:.2f}% "
            f"({len(group)} records)"
        )
    else:
        print(f"{level}: No records")

fake_mask = test_results["actual_label"] == 1
flagged_mask = test_results["risk_level"].isin(["MEDIUM", "HIGH"])

if fake_mask.sum():
    flagged_recall = (
        (fake_mask & flagged_mask).sum() / fake_mask.sum() * 100
    )
    print(f"\nFake jobs assigned MEDIUM or HIGH: {flagged_recall:.2f}%")


# =========================================================
# 14. SAVE MODEL, VECTORIZER AND RISK THRESHOLDS
# =========================================================

os.makedirs(MODEL_DIR, exist_ok=True)

risk_thresholds = {
    "low_threshold": LOW_THRESHOLD,
    "high_threshold": HIGH_THRESHOLD,
    "method": threshold_method,
    "max_low_risk_fake_rate": MAX_LOW_RISK_FAKE_RATE,
    "min_high_risk_fake_rate": MIN_HIGH_RISK_FAKE_RATE,
}

joblib.dump(model, MODEL_PATH)
joblib.dump(vectorizer, VECTORIZER_PATH)
joblib.dump(risk_thresholds, THRESHOLDS_PATH)


# =========================================================
# 15. CONFIRM SAVED FILES
# =========================================================

print("\n================================")
print(" FILES SAVED")
print("================================")

print("Model:", MODEL_PATH)
print("Vectorizer:", VECTORIZER_PATH)
print("Risk thresholds:", THRESHOLDS_PATH)
print("\nSaved risk thresholds:")
print(risk_thresholds)

print("\nTraining and risk assessment setup completed!")
