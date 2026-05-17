import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs


print("Generowanie trudniejszych danych (5 klastrów)...")
# 1000 punktów rozłożone na 5 klastrów
X_dane, prawdziwe_etykiety = make_blobs(
    n_samples=1000,
    centers=5,
    cluster_std=0.8,
    random_state=10
)

k_klastrow = 5

print("Obliczanie podziału za pomocą K-means++...")
kmeans_plus = KMeans(n_clusters=k_klastrow, init='k-means++', n_init=1, random_state=42)
etykiety_plus = kmeans_plus.fit_predict(X_dane)
centroidy_plus = kmeans_plus.cluster_centers_

print("Uruchamianie tradycyjnego K-means (losowy start)...")
kmeans_trad = KMeans(n_clusters=k_klastrow, init='random', n_init=1, random_state=42)
etykiety_trad = kmeans_trad.fit_predict(X_dane)
centroidy_trad = kmeans_trad.cluster_centers_

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Dlaczego wymyślono K-means++? (Problem wielu klastrów)", fontsize=18)

# Wykres 1: TRADYCYJNY K-MEANS
ax1.scatter(X_dane[:, 0], X_dane[:, 1], c=etykiety_trad, cmap='Set1', s=20, alpha=0.7)
ax1.scatter(centroidy_trad[:, 0], centroidy_trad[:, 1], c='black', marker='X', s=250, linewidths=3)
ax1.set_title("Tradycyjny K-means (init='random')", color='red', fontsize=14)
ax1.grid(True, linestyle='--', alpha=0.5)

# Wykres 2: K-MEANS++
ax2.scatter(X_dane[:, 0], X_dane[:, 1], c=etykiety_plus, cmap='Set1', s=20, alpha=0.7)
ax2.scatter(centroidy_plus[:, 0], centroidy_plus[:, 1], c='black', marker='X', s=250, linewidths=3)
ax2.set_title("K-means++ (init='k-means++')", color='green', fontsize=14)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

print(f"\nBłąd (inercja) tradycyjnego K-means: {kmeans_trad.inertia_:.0f}")
print(f"Błąd (inercja) K-means++: {kmeans_plus.inertia_:.0f}")