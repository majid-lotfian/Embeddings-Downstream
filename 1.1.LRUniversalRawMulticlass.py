import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# === Define Target ===
#target_col = "label_inflammation"
#target_col = "label_iron_deficiency"
#target_col = "label_folate_deficiency"
#target_col = "label_thrombocytopenia"
target_col = "anemia_type"



# === Setup Paths ===
base_dir = os.path.dirname(__file__)
file_path = os.path.join(base_dir, "bloodcountsdata_30000_labeled_by_SIV_2025-07-30.xlsx")
results_dir = os.path.join(base_dir, "results2", target_col)





# Create output directories if they don't exist
os.makedirs(results_dir, exist_ok=True)


# === Load Data ===
df_features = pd.read_excel(file_path, sheet_name=0)
df_labels = pd.read_excel(file_path, sheet_name="Labels")

# Convert "sex" to binary if exists
if "sex" in df_features.columns:
    df_features["sex"] = df_features["sex"].str.lower().map({"male": 1, "female": 0})



# Combine features and label, drop missing rows
df = pd.concat([df_features, df_labels[[target_col]]], axis=1)
df.dropna(inplace=True)

# Extract numeric features and target
X = df[df_features.columns].select_dtypes(include=[np.number])
y = df[target_col]

# === Standardize features ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === Train/test split ===
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# === Train Logistic Regression ===
clf = LogisticRegression()
clf.fit(X_train, y_train)

# === Predictions and Probabilities ===
#y_pred = clf.predict(X_test)
#y_proba = clf.predict_proba(X_test)[:, 1]
y_proba = clf.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.3).astype(int)  # Lowering threshold increases recall




# === Metrics ===
acc = accuracy_score(y_test, y_pred)
#auc = roc_auc_score(y_test, y_proba)

from sklearn.preprocessing import label_binarize

# Binarize the multiclass labels for AUC
classes = np.unique(y)
y_test_bin = label_binarize(y_test, classes=classes)
y_proba_full = clf.predict_proba(X_test)

auc = roc_auc_score(y_test_bin, y_proba_full, multi_class='ovr', average='macro')

cm = confusion_matrix(y_test, y_pred)
#tn, fp, fn, tp = cm.ravel()

from sklearn.metrics import ConfusionMatrixDisplay

# Just plot the full matrix without unpacking
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Blues")

#sensitivity = tp / (tp + fn)
#specificity = tn / (tn + fp)

from sklearn.metrics import recall_score

sensitivity = recall_score(y_test, y_pred, average='macro')
# No direct multiclass specificity — you may skip it or define per-class
from sklearn.metrics import multilabel_confusion_matrix

# Create multilabel confusion matrices (one per class)
mcm = multilabel_confusion_matrix(y_test, y_pred, labels=classes)

# Specificity = TN / (TN + FP) per class
specificities = []
for mat in mcm:
    tn, fp, fn, tp = mat.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    specificities.append(spec)

# Macro-average specificity
specificity = np.mean(specificities)



# === Save Metrics ===
metrics_path = os.path.join(results_dir, "logreg_"+target_col+"_metrics.txt")
with open(metrics_path, "w") as f:
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"AUC: {auc:.4f}\n")
    f.write(f"Sensitivity: {sensitivity:.4f}\n")
    f.write(f"Specificity: {specificity:.4f}\n")

# === Save Predictions ===
preds_path = os.path.join(results_dir, "logreg_"+target_col+"_predictions.csv")
pred_df = pd.DataFrame({
    "ID": y_test.index,
    "Predicted": y_pred,
    "GroundTruth": y_test.values
})
pred_df.to_csv(preds_path, index=False)

# === Plot and Save Confusion Matrix ===
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
plt.title("Confusion Matrix - Iron Deficiency")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()

fig_path = os.path.join(results_dir, "confusion_matrix_"+target_col+".png")
plt.savefig(fig_path)
plt.close()
