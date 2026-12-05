import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from kneed import KneeLocator  # install first: pip install kneed

# Create sample data
X, y = make_blobs(
    n_samples=1000,
    n_features=2,
    centers=4,
    cluster_std=0.5,
    random_state=42
)

# Plot original data
sns.scatterplot(x=X[:, 0], y=X[:, 1])
plt.title("Original data")
plt.show()

# Apply KMeans
k = 4
kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
labels = kmeans.fit_predict(X)

# Plot clusters
sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=labels, palette="tab10")

# Plot centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    marker="X",
    c="black",
    label="Centroids"
)
plt.legend()
plt.title("KMeans clusters")
plt.show()

# Elbow method
wcss = []
k_range = range(1, 21)

for i in k_range:
    km = KMeans(n_clusters=i, n_init=10, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)

sns.lineplot(x=list(k_range), y=wcss, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS")
plt.title("Elbow method")
plt.show()

# Automatic elbow detection
knee_locator = KneeLocator(
    list(k_range),
    wcss,
    curve="convex",
    direction="decreasing"
)

print("Optimal k (elbow):", knee_locator.elbow)

# Silhouette score for chosen k
score = silhouette_score(X, labels)
print("Silhouette Score for k =", k, ":", score)

# Silhouette method: start from k = 2
ss = []
silhouette_k_range = range(2, 21)

for i in silhouette_k_range:
    km = KMeans(n_clusters=i, n_init=10, random_state=42)
    cluster_labels = km.fit_predict(X)
    score = silhouette_score(X, cluster_labels)
    ss.append(score)

sns.lineplot(x=list(silhouette_k_range), y=ss, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette method")
plt.show()

best_k = list(silhouette_k_range)[ss.index(max(ss))]
print("Best k by silhouette score:", best_k)
print("Best silhouette score:", max(ss))