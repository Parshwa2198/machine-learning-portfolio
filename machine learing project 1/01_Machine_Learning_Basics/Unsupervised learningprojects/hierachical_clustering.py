
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# Step 1: Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Step 2: Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Visualize original data
plt.figure(figsize=(8, 5))
sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 1])
plt.title("Original Iris Dataset")
plt.xlabel("Sepal Length (Scaled)")
plt.ylabel("Sepal Width (Scaled)")
plt.show()

# Step 4: Hierarchical clustering using Ward method
Z = linkage(X_scaled, method='ward')

# Step 5: Plot dendrogram
plt.figure(figsize=(12, 6))
dendrogram(Z)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()

# Step 6: Agglomerative clustering
agg = AgglomerativeClustering(
    n_clusters=2,
    linkage='ward'
)

# Step 7: Predict cluster labels
y_pred = agg.fit_predict(X_scaled)

# Step 8: Visualize clusters
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x=X_scaled[:, 0],
    y=X_scaled[:, 2],
    hue=y_pred,
    palette='Set1'
)

plt.title("Agglomerative Hierarchical Clustering")
plt.xlabel("Sepal Length (Scaled)")
plt.ylabel("Petal Length (Scaled)")
plt.legend(title="Cluster")
plt.show()

# Step 9: Print cluster labels
print("Cluster Labels:")
print(y_pred)
