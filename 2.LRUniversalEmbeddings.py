import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

# === Config ===
target_col = "label_thrombocytopenia"
model_name = "tabnet"  # one of: transtab, tabnet, fttransformer, tabtransformer, saint
embedding_dim = 128

# === Setup Paths ===
base_dir = os.path.dirname(__file__)
embedding_dir = os.path.join(base_dir, "embeddings")
results_dir = os.path.join(base_dir, "resultsEmbeddings", f"{target_col}_{model_name}")
os.makedirs(results_dir, exist_ok=True)

# === Embedding Files ===
embed_file = os.path.join(embedding_dir, f"{model_name}_embeddings_{embedding_dim}d.npy")
index_file = os.path.join(embedding_dir, f"{model_name}_row_indices_{embedding_dim}d.npy")

# === Load Embeddings and Indices ===
X_full = np.load(embed_file)
row_indices = np.load(index_file)

# === Load Labels ===
label_file = os.path.join(base_dir, "bloodcountsdata_30000_labeled_by_SIV_2025-07-30.xlsx")
df_labels = pd.read_excel(label_file, sheet_name="Labels")

#print(f"Loaded {len(row_indices)} row indices.")
#print(f"Min index: {row_indices.min()}, Max index: {row_indices.max()}")
#print(f"Number of embeddings: {X_full.shape[0]}")

# Adjust if index file was offset due to header lines in CSV
row_indices = row_indices - 1

# Filter out any that are still invalid
valid_mask = (row_indices >= 0) & (row_indices < len(df_labels))
X_full = X_full[valid_mask]
row_indices = row_indices[valid_mask]


# === Debug print checks ===
print("✅ Shape of embeddings:", X_full.shape)
print("✅ Length of row_indices:", len(row_indices))
print("✅ Max index in row_indices:", row_indices.max())
print("✅ Min index in row_indices:", row_indices.min())


print("Row indices sample:", row_indices[:5])
print("Mapped labels:", df_labels.iloc[row_indices[:5]][target_col].tolist())
print("Label distribution:", df_labels[target_col].value_counts())

# Show first few mapped labels
print("🔍 First 5 row indices:", row_indices[:5])
print("🔍 Labels at those indices:", df_labels.iloc[row_indices[:5]][target_col].tolist())

# Overall label distribution for this target
print("📊 Label distribution (entire dataset):")
print(df_labels[target_col].value_counts())



# === Select aligned label rows ===
#y_full = df_labels.loc[row_indices, target_col].reset_index(drop=True)
y_full = df_labels.iloc[row_indices][target_col].reset_index(drop=True)

df = pd.DataFrame(X_full)
df[target_col] = y_full
df.dropna(inplace=True)


print("Target value distribution before dropna():")
print(df[target_col].value_counts())

# === Separate features and labels ===
X = df.drop(columns=[target_col])
y = df[target_col]

# === Train/test split ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# === Logistic Regression ===
clf = LogisticRegression()
clf.fit(X_train, y_train)

# === Predictions ===
y_proba = clf.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.1).astype(int)  # Adjust threshold as needed

# === Evaluation ===
acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)

# === Save Metrics ===
metrics_path = os.path.join(results_dir, f"logreg_{target_col}_{model_name}_metrics.txt")
with open(metrics_path, "w") as f:
    f.write(f"Accuracy: {acc:.4f}\n")
    f.write(f"AUC: {auc:.4f}\n")
    f.write(f"Sensitivity: {sensitivity:.4f}\n")
    f.write(f"Specificity: {specificity:.4f}\n")

# === Save Predictions ===
preds_path = os.path.join(results_dir, f"logreg_{target_col}_{model_name}_predictions.csv")
pred_df = pd.DataFrame({
    "ID": y_test.index,
    "Predicted": y_pred,
    "GroundTruth": y_test.values
})
pred_df.to_csv(preds_path, index=False)

# === Confusion Matrix Plot ===
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
plt.title(f"Confusion Matrix – {target_col} – {model_name}")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()

fig_path = os.path.join(results_dir, f"confusion_matrix_{target_col}_{model_name}.png")
plt.savefig(fig_path)
plt.close()
