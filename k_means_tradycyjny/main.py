import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def generate_example_1_data():
    np.random.seed(42)
    n = 750
    n1, n2 = int(0.8 * n), int(0.2 * n)

    # widok 1
    mu1_v1, mu2_v1 = [-3, 3], [6, 6]
    cov1_v1 = [[0.85, -0.03], [-0.03, 0.85]]
    cov2_v1 = [[0.45, 0], [0, 0.25]]
    X1_v1 = np.random.multivariate_normal(mu1_v1, cov1_v1, n1)
    X2_v1 = np.random.multivariate_normal(mu2_v1, cov2_v1, n2)
    X_v1 = np.vstack((X1_v1, X2_v1))

    # widok 2
    mu1_v2, mu2_v2 = [-5.5, 5.5], [3, 3]
    cov1_v2 = [[1.45, -0.38], [-0.38, 1.45]]
    cov2_v2 = [[0.95, 0.35], [0.35, 0.65]]
    X1_v2 = np.random.multivariate_normal(mu1_v2, cov1_v2, n1)
    X2_v2 = np.random.multivariate_normal(mu2_v2, cov2_v2, n2)
    X_v2 = np.vstack((X1_v2, X2_v2))

    return [X_v1, X_v2], n

def generate_example_3_data():
    np.random.seed(42)
    n = 500
    n1, n2 = int(0.8 * n), int(0.2 * n)

    # widok 1
    mu1_v1, mu2_v1 = [1, 1], [-3, 3]
    cov1_v1 = [[1, 0.5], [0.5, 1.5]]
    cov2_v1 = [[0.3, 0.2], [0.2, 0.6]]
    X1_v1 = np.random.multivariate_normal(mu1_v1, cov1_v1, n1)
    X2_v1 = np.random.multivariate_normal(mu2_v1, cov2_v1, n2)
    X_v1 = np.vstack((X1_v1, X2_v1))

    # widok 2
    mu1_v2, mu2_v2 = [1, 2], [-2, -2]
    cov1_v2 = [[1.3, -0.8], [-0.8, 1.3]]
    cov2_v2 = [[0.6, -0.5], [-0.5, 0.8]]
    X1_v2 = np.random.multivariate_normal(mu1_v2, cov1_v2, n1)
    X2_v2 = np.random.multivariate_normal(mu2_v2, cov2_v2, n2)
    X_v2 = np.vstack((X1_v2, X2_v2))

    # widok 3
    mu1_v3, mu2_v3 = [2, 5], [-2, 1]
    cov1_v3 = [[2, 0], [0, 2.5]]
    cov2_v3 = [[0.8, 0], [0, 0.6]]
    X1_v3 = np.random.multivariate_normal(mu1_v3, cov1_v3, n1)
    X2_v3 = np.random.multivariate_normal(mu2_v3, cov2_v3, n2)
    X_v3 = np.vstack((X1_v3, X2_v3))

    return [X_v1, X_v2, X_v3], n

print("Testowanie klasycznego K-means dla 2 widoków...")
X_views_1, n_points_1 = generate_example_1_data()

# Klasyczny k-means potrzebuje jednej macierzy. Łączymy widoki w poziomie.
# Widok 1 ma wymiar (750, 2), Widok 2 ma (750, 2) -> połączone mają (750, 4)
X_połączone_1 = np.hstack(X_views_1)

kmeans_1 = KMeans(n_clusters=2, random_state=42, n_init="auto")
etykiety_1 = kmeans_1.fit_predict(X_połączone_1)

# Wyciągamy centroidy (mają 4 wymiary, musimy je rozdzielić z powrotem na widoki do wykresu)
centroidy_połączone_1 = kmeans_1.cluster_centers_
centroidy_v1_1 = centroidy_połączone_1[:, :2] # Pierwsze dwie kolumny to widok 1
centroidy_v2_1 = centroidy_połączone_1[:, 2:] # Kolejne dwie kolumny to widok 2

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Wynik klasycznego K-means (połączone widoki)", fontsize=16)

ax1.scatter(X_views_1[0][:, 0], X_views_1[0][:, 1], c=etykiety_1, cmap='winter', s=15, alpha=0.6)
ax1.scatter(centroidy_v1_1[:, 0], centroidy_v1_1[:, 1], c='red', marker='X', s=200, label='Centroidy')
ax1.set_title("Widok 1 (View 1)")
ax1.legend()

ax2.scatter(X_views_1[1][:, 0], X_views_1[1][:, 1], c=etykiety_1, cmap='winter', s=15, alpha=0.6)
ax2.scatter(centroidy_v2_1[:, 0], centroidy_v2_1[:, 1], c='red', marker='X', s=200)
ax2.set_title("Widok 2 (View 2)")

plt.show()

print("\nTestowanie klasycznego K-means dla 3 widoków...")
X_views_3, n_points_3 = generate_example_3_data()

# Łączymy 3 widoki (500, 2) * 3 -> (500, 6)
X_połączone_3 = np.hstack(X_views_3)

kmeans_3 = KMeans(n_clusters=2, random_state=42, n_init="auto")
etykiety_3 = kmeans_3.fit_predict(X_połączone_3)

# Rozdzielamy wyliczone 6-wymiarowe centroidy z powrotem na 3 widoki
centroidy_połączone_3 = kmeans_3.cluster_centers_
centroidy_v1_3 = centroidy_połączone_3[:, 0:2]
centroidy_v2_3 = centroidy_połączone_3[:, 2:4]
centroidy_v3_3 = centroidy_połączone_3[:, 4:6]
centroidy_rozdzielone_3 = [centroidy_v1_3, centroidy_v2_3, centroidy_v3_3]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Wynik klasycznego K-means (połączone widoki): ", fontsize=16)

for i in range(3):
    axes[i].scatter(X_views_3[i][:, 0], X_views_3[i][:, 1], c=etykiety_3, cmap='winter', s=15, alpha=0.6)
    axes[i].scatter(centroidy_rozdzielone_3[i][:, 0], centroidy_rozdzielone_3[i][:, 1], c='red', marker='X', s=200)
    axes[i].set_title(f"Widok {i+1}")

plt.show()