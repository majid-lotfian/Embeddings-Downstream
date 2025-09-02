import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load the Excel file (relative to script location)
file_path = os.path.join(os.path.dirname(__file__), "bloodcountsdata_30000_labeled_by_SIV_2025-07-30.xlsx")
df_features = pd.read_excel(file_path, sheet_name=0)
df_labels = pd.read_excel(file_path, sheet_name="Labels")
df_features = pd.read_excel(file_path, sheet_name=0)
df_labels = pd.read_excel(file_path, sheet_name="Labels")

# Convert "sex" column to binary: male → 1, female → 0
if "gender" in df_features.columns:
    df_features["gender"] = df_features["gender"].str.lower().map({"male": 1, "female": 0})

# Combine features and label, drop rows with any missing data
df = pd.concat([df_features, df_labels[["label_inflammation"]]], axis=1)
df.dropna(inplace=True)

# Extract features and target
X = df[df_features.columns].select_dtypes(include=[np.number])  # keep numeric + encoded gender
y = df["label_inflammation"]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# Train Logistic Regression
clf = LogisticRegression()
clf.fit(X_train, y_train)

# Predict
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

# Metrics
acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)

# Print results
print(f"Accuracy: {acc:.4f}")
print(f"AUC: {auc:.4f}")
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")
print("Confusion Matrix:")
print(cm)

# Save predictions
output_df = pd.DataFrame({
    "ID": y_test.index,
    "Predicted": y_pred,
    "GroundTruth": y_test.values
})
output_df.to_csv("logreg_inflammation_predictions.csv", index=False)

# Plot confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("confusion_matrix_logreg.png")
plt.show()
