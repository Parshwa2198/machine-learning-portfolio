import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor

df = pd.read_csv("thyroid_dataset.csv")
print(df.head())

X = df.drop("Outlier_label", axis=1)
y = df["Outlier_label"]

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Isolation Forest
clf = IsolationForest(
    n_estimators=200,
    contamination=0.036,
    random_state=42
)

labels = clf.fit_predict(X_scaled)
print(labels)

# PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="coolwarm")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Isolation Forest Outlier Detection")
plt.show()

n_outliers = np.sum(labels == -1)
n_normal = np.sum(labels == 1)

print("Outliers:", n_outliers)
print("Normal:", n_normal)

# Local Outlier Factor (LOF)
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.036
)

lof_labels = lof.fit_predict(X_scaled)
print(lof_labels)

n_lof_outliers = np.sum(lof_labels == -1)
n_lof_normal = np.sum(lof_labels == 1)

print("LOF Outliers:", n_lof_outliers)
print("LOF Normal:", n_lof_normal)

# Optional: compare Isolation Forest and LOF results
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=lof_labels, cmap="coolwarm")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("LOF Outlier Detection")
plt.show()
