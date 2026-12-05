
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 1: Load Iris dataset
iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

print("Original dataset:")
print(X.head())
print("Original shape:", X.shape)

# Step 2: Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Apply PCA
pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print("PCA shape:", X_pca.shape)

# Step 4: Explained variance ratio
print("Explained variance ratio:")
print(pca.explained_variance_ratio_)

# Step 5: Principal components (eigenvectors)
print("Principal components:")
print(pca.components_)

# Step 6: Eigenvalues
print("Eigenvalues:")
print(pca.explained_variance_)

# Step 7: Visualize PCA
plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap="viridis"
)

plt.xlabel("Principal Component 1 (PC1)")
plt.ylabel("Principal Component 2 (PC2)")
plt.title("PCA Visualization of Iris Dataset")
plt.colorbar(scatter, ticks=[0, 1, 2], label="Iris Class")
plt.grid(True)
plt.show()
