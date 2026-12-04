import numpy as np
import matplotlib.pyplot as plt

# Points
P1 = np.array([1, 2])
P2 = np.array([3, 4])

# Covariance matrix
S = np.array([
    [4, 0],
    [0, 4]
])

# Inverse covariance matrix
S_inv = np.linalg.inv(S)

# Difference
d = P2 - P1

# Euclidean distance
euclidean = np.linalg.norm(d)

# Mahalanobis distance
mahalanobis = np.sqrt(d.T @ S_inv @ d)

print("Euclidean Distance =", euclidean)
print("Mahalanobis Distance =", mahalanobis)

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(8, 8))

# Points
plt.scatter(P1[0], P1[1], s=120, label="P1 (1,2)")
plt.scatter(P2[0], P2[1], s=120, label="P2 (3,4)")

# Euclidean distance
plt.plot(
    [P1[0], P2[0]],
    [P1[1], P2[1]],
    linewidth=3,
    label=f"Euclidean = {euclidean:.3f}"
)

# Mahalanobis: scaled coordinate system
P1_scaled = P1 / 2
P2_scaled = P2 / 2

# Draw Mahalanobis representation
plt.plot(
    [P1_scaled[0], P2_scaled[0]],
    [P1_scaled[1], P2_scaled[1]],
    linestyle="--",
    linewidth=3,
    label=f"Mahalanobis = {mahalanobis:.3f}"
)

# Labels
plt.text(P1[0] + 0.1, P1[1], "P1")
plt.text(P2[0] + 0.1, P2[1], "P2")

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Euclidean vs Mahalanobis Distance")

plt.grid(True)
plt.legend()
plt.axis("equal")

plt.show()