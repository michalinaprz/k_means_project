import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist


def generate_example_1_data():
    # Generuje dane z Przykładu 1 artykułu: 2 widoki, 2 klastry, 750 punktów
    np.random.seed(42)
    n = 750
    # Proporcje z artykułu: 80% (600 pkt) i 20% (150 pkt)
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
    # Generuje dane z Przykładu 3 artykułu: 3 widoki, 2 klastry, 500 punktów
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


def u_mv_km_simplified(X_views, n_points, max_iter=30):
    s = len(X_views)  # Liczba widoków (tutaj 2)
    d_h = X_views[0].shape[1]  # Wymiar danych (tutaj 2)

    # klastry = liczba punktów
    c = n_points
    initial_idx = np.random.choice(n_points, c, replace=False)

    alpha = np.ones(c) / c # siła klastrów, na początek każdy ma 1/n
    centroids = [X_views[h].copy() + np.random.normal(0, 0.5, X_views[h].shape) for h in range(s)]
    view_weights = np.ones(s) / s

    print("Początkowa liczba klastrów: ", c)

    for t in range(max_iter):
        omega_2 = np.exp(-c / 150.0)

        D_total = np.zeros((n_points, c))
        for h in range(s):
            dist_sq = cdist(X_views[h], centroids[h], metric='sqeuclidean')
            D_total += (view_weights[h] ** 2) * dist_sq

        # Kara za bycie małym klastrem
        penalty = -omega_2 * np.log(alpha + 1e-10)
        D_total += penalty

        labels = np.argmin(D_total, axis=1)

        new_alpha = np.zeros(c)
        for k in range(c):
            new_alpha[k] = np.sum(labels == k) / n_points

        # Klaster przeżywa jeśli ma wystarczająco dużo punktów
        threshold = 0 if t == 0 else (d_h / n_points)
        active_clusters = new_alpha > threshold

        # usuwamnie słabych klastrów z pamięci
        alpha = new_alpha[active_clusters]
        if np.sum(alpha) == 0:
            break
        alpha = alpha / np.sum(alpha)

        for h in range(s):
            centroids[h] = centroids[h][active_clusters]

        # kopia starych centroidów
        old_centroids = [centroids[h].copy() for h in range(s)]

        # Aktualizacja położeń ocalałych klastrów (nowe średnie)
        c = len(alpha)
        for k in range(c):
            pts_in_cluster = (labels == np.where(active_clusters)[0][k])
            if np.any(pts_in_cluster):
                for h in range(s):
                    centroids[h][k] = np.mean(X_views[h][pts_in_cluster], axis=0)

        # warunek zbieżności (krok8)
        epsilon = 1e-4
        max_shift = 0

        # jak daleko przesunęły się centroidy
        for h in range(s):
            # obliczenie odległości przestrzennej (Euklidesową)
            shifts = np.linalg.norm(centroids[h] - old_centroids[h], axis=1)
            if len(shifts) > 0:
                max_shift = max(max_shift, np.max(shifts))


        print("Iteracja ", t+1, ": Liczba ocalałych klastrów = ", c, "Największe przesunięcie: ", round(max_shift, 5))

        if max_shift < epsilon and t > 5:
            print("Algorytm zbiegł do optymalnej liczby klastrów")
            break

    final_labels = np.argmin(D_total[:, active_clusters], axis=1)
    return centroids, final_labels, c

print("Testowanie algorytmu dla 2 widoków: ")
X_views, n_points = generate_example_1_data()
final_centroids, labels, final_c = u_mv_km_simplified(X_views, n_points)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f"Wynik U-MV-KM", fontsize=16)

ax1.scatter(X_views[0][:, 0], X_views[0][:, 1], c=labels, cmap='winter', s=15, alpha=0.6)
ax1.scatter(final_centroids[0][:, 0], final_centroids[0][:, 1], c='red', marker='X', s=200, label='Centroidy')
ax1.set_title("Widok 1 (View 1)")
ax1.legend()

ax2.scatter(X_views[1][:, 0], X_views[1][:, 1], c=labels, cmap='winter', s=15, alpha=0.6)
ax2.scatter(final_centroids[1][:, 0], final_centroids[1][:, 1], c='red', marker='X', s=200)
ax2.set_title("Widok 2 (View 2)")

plt.show()

print("\nTestowanie algorytmu dla 3 widoków: ")
X_views, n_points = generate_example_3_data()
final_centroids, labels, final_c = u_mv_km_simplified(X_views, n_points)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(f"Wynik U-MV-KM: ", fontsize=16)

for i in range(3):
    axes[i].scatter(X_views[i][:, 0], X_views[i][:, 1], c=labels, cmap='winter', s=15, alpha=0.6)
    axes[i].scatter(final_centroids[i][:, 0], final_centroids[i][:, 1], c='red', marker='X', s=200)
    axes[i].set_title(f"Widok {i+1}")

plt.show()