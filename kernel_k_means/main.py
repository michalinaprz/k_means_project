import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.cluster import KMeans, SpectralClustering

# factor=0.3 to odległość między okręgami, noise=0.05 to lekki szum
X, prawdziwe_etykiety = make_circles(n_samples=400, factor=0.3, noise=0.05, random_state=42)

kmeans_zwykly = KMeans(n_clusters=2, random_state=42, n_init="auto")
etykiety_zwykle = kmeans_zwykly.fit_predict(X)

# affinity='rbf' to użycie jądra RBF (Radial Basis Function)
# gamma kontroluje "zasięg" sąsiedztwa punktów
kernel_kmeans = SpectralClustering(n_clusters=2, affinity='rbf', gamma=15, random_state=42)
etykiety_kernel = kernel_kmeans.fit_predict(X)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.scatter(X[:, 0], X[:, 1], c=etykiety_zwykle, cmap='viridis', s=30)
ax1.set_title("Zwykły K-means", fontsize=14)
ax1.grid(True, linestyle='--', alpha=0.5)

ax2.scatter(X[:, 0], X[:, 1], c=etykiety_kernel, cmap='viridis', s=30)
ax2.set_title("Kernel K-means (Spectral Clustering)", fontsize=14)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.show()