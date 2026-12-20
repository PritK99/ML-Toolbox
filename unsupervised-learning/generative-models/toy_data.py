# The goal of this script is to generate 2D toy datasets (For e.g. Gaussian, spiral)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

# XOR like dataset
num_samples = 100    # This is num_samples per cluster
centers = [[1, 1], [-1, 1], [-1, -1], [1, -1]]
std_dev = [1, 1]

points = make_blobs(n_samples=num_samples, centers=centers, cluster_std=std_dev)



# Horizontal bar: wide X spread (2.0), tight Y spread (0.2)
X_horiz, _ = make_blobs(
    n_samples=250, centers=[[0, 0]], cluster_std=[[2.0, 0.2]], random_state=42
)

# Vertical bar: tight X spread (0.2), wide Y spread (2.0)
X_vert, _ = make_blobs(
    n_samples=250, centers=[[0, 0]], cluster_std=[[0.2, 2.0]], random_state=42
)

# Combine into a single cross dataset
X = np.vstack([X_horiz, X_vert])
y = np.array([0] * 250 + [1] * 250)  # 0 = horizontal bar, 1 = vertical bar

plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", s=30)
plt.title("2D Cross Shape via make_blobs")
plt.axis("equal")
plt.show()

