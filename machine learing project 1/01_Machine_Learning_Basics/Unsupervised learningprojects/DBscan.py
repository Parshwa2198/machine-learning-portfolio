
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN

# 1. Generate nonlinear data
X, y = make_moons(
    n_samples=300,
    noise=0.05,
    random_state=42
)

# 2. Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Visualize original data
plt.figure(figsize=(6, 4))
sns.scatterplot(x=X_scaled[:, 0], y=X_scaled[:, 1])
plt.title("Original Nonlinear Data")
plt.show()

# 4. K-Means Clustering
kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(6, 4))
sns.scatterplot(
    x=X_scaled[:, 0],
    y=X_scaled[:, 1],
    hue=kmeans_labels,
    palette="viridis"
)
plt.title("K-Means Clustering")
plt.show()

# 5. DBSCAN Clustering
dbscan = DBSCAN(
    eps=0.3,
    min_samples=5
)

dbscan_labels = dbscan.fit_predict(X_scaled)

plt.figure(figsize=(6, 4))
sns.scatterplot(
    x=X_scaled[:, 0],
    y=X_scaled[:, 1],
    hue=dbscan_labels,
    palette="viridis"
)
plt.title("DBSCAN Clustering")
plt.show()
