import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score, roc_auc_score, recall_score, confusion_matrix
)

# === Configuration ===
target_col = "anemia_type"
embedding_dims = [8, 12,16, 20, 32, 64, 128]  # Add more if needed
model_names = ["tabnet", "fttransformer", "tabtransformer", "saint"]

# === Paths ===
base_dir = os.path.dirname(__file__)
embedding_dir = os.path.join(base_dir, "embeddings")
label_file = os.path.join(base_dir, "bloodcountsdata_30000_labeled_by_SIV_2025-07-30.xlsx")

# === Load Labels once ===
df_labels = pd.read_excel(label_file, sheet_name="Labels")

print("\ncount: ",df_labels["anemia_type"].value_counts())


# === Track results ===
results = []

# === Loop through models and embedding sizes ===
for model_name in model_names:
    for embedding_dim in embedding_dims:
        print(f"📦 Processing: {model_name} – {embedding_dim}d")

        # === Load embeddings and row indices ===
        embed_file = os.path.join(embedding_dir, f"{model_name}_embeddings_{embedding_dim}d.npy")
        index_file = os.path.join(embedding_dir, f"{model_name}_row_indices_{embedding_dim}d.npy")

        if not os.path.exists(embed_file) or not os.path.exists(index_file):
            print(f"⚠️ Missing files for {model_name} {embedding_dim}d – Skipping")
            continue

        X_full = np.load(embed_file)
        row_indices = np.load(index_file) - 1

        valid_mask = (row_indices >= 0) & (row_indices < 30000)
        X_full = X_full[valid_mask]
        row_indices = row_indices[valid_mask]

        y_full = df_labels.iloc[row_indices][target_col].reset_index(drop=True)

        df = pd.DataFrame(X_full)
        df[target_col] = y_full
        df.dropna(inplace=True)

        X = df.drop(columns=[target_col])
        y = df[target_col]

        # === Train/Test Split ===
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # === Train Logistic Regression ===
        clf = LogisticRegression(class_weight='balanced', max_iter=1000, multi_class='ovr')
        clf.fit(X_train, y_train)

        # === Predictions and Metrics ===
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)

        classes = np.unique(y)
        y_test_bin = label_binarize(y_test, classes=classes)
        auc = roc_auc_score(y_test_bin, y_proba, multi_class='ovr', average='macro')
        acc = accuracy_score(y_test, y_pred)
        sensitivity = recall_score(y_test, y_pred, average='macro')

        results.append({
            "Model": model_name,
            "EmbeddingDim": embedding_dim,
            "Accuracy": round(acc, 4),
            "AUC (macro)": round(auc, 4),
            "Sensitivity (macro recall)": round(sensitivity, 4)
        })

# === Save summary table ===
summary_df = pd.DataFrame(results)
summary_path = os.path.join(base_dir, f"summary_logreg_{target_col}_embeddings.csv")
summary_df.to_csv(summary_path, index=False)

print("\n✅ Summary table saved to:", summary_path)
print(summary_df)
