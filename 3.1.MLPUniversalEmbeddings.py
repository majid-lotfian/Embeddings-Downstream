import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

# === Configuration ===
target_col = "label_thrombocytopenia"
model_name = "tabtransformer"
embedding_dim = 32

# === Paths ===
base_dir = os.path.dirname(__file__)
embedding_dir = os.path.join(base_dir, "embeddings")
#results_dir = os.path.join(base_dir, "resultsEmbeddings", f"{target_col}_{model_name}","tunedMLP")
#results_dir = os.path.join(base_dir, "resultsEmbeddings20D", f"{target_col}_{model_name}","tunedMLP")
results_dir = os.path.join(base_dir, "resultsEmbeddings32D", f"{target_col}_{model_name}","tunedMLP")


os.makedirs(results_dir, exist_ok=True)

embed_file = os.path.join(embedding_dir, f"{model_name}_embeddings_{embedding_dim}d.npy")
index_file = os.path.join(embedding_dir, f"{model_name}_row_indices_{embedding_dim}d.npy")
label_file = os.path.join(base_dir, "bloodcountsdata_30000_labeled_by_SIV_2025-07-30.xlsx")

# === Load embeddings and indices ===
X_full = np.load(embed_file)
row_indices = np.load(index_file) - 1  # Adjust for header row

# === Filter out invalid rows ===
valid_mask = (row_indices >= 0) & (row_indices < 30000)
X_full = X_full[valid_mask]
row_indices = row_indices[valid_mask]

# === Load labels ===
df_labels = pd.read_excel(label_file, sheet_name="Labels")
y_full = df_labels.iloc[row_indices][target_col].reset_index(drop=True)

# === Combine X and y ===
df = pd.DataFrame(X_full)
df[target_col] = y_full
df.dropna(inplace=True)

X = df.drop(columns=[target_col])
y = df[target_col]

# === Scale the features ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === Train/test split ===
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# === Tuned MLP ===
clf = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation='relu',
    solver='adam',
    alpha=1e-4,
    learning_rate_init=1e-4,
    max_iter=500,
    random_state=42,
    early_stopping=True
)
clf.fit(X_train, y_train)
y_proba = clf.predict_proba(X_test)[:, 1]

# === Evaluate over thresholds ===
thresholds = np.arange(0.01, 0.31, 0.01)
results = []

for threshold in thresholds:
    y_pred = (y_proba >= threshold).astype(int)
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": round(acc, 4),
        "AUC": round(auc, 4),
        "Sensitivity": round(sensitivity, 4),
        "Specificity": round(specificity, 4)
    })

# === Save CSV ===
metrics_df = pd.DataFrame(results)
csv_path = os.path.join(results_dir, f"tunedMLP_{target_col}_{model_name}_threshold_metrics.csv")
metrics_df.to_csv(csv_path, index=False)

# === Plot sensitivity ===
plt.figure(figsize=(8, 5))
plt.plot(metrics_df["Threshold"], metrics_df["Sensitivity"], marker='o', linewidth=2)
plt.title(f"Sensitivity vs. Threshold – Tuned MLP – {target_col} – {model_name}")
plt.xlabel("Threshold")
plt.ylabel("Sensitivity")
plt.xticks(thresholds)
plt.grid(True)
plt.tight_layout()

plot_path = os.path.join(results_dir, f"sensitivity_vs_threshold_tunedMLP_{target_col}_{model_name}.png")
plt.savefig(plot_path)
plt.close()

print("✅ CSV saved to:", csv_path)
print("✅ Plot saved to:", plot_path)
