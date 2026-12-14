import numpy as np

X = np.array([[1, 2], [2, 3], [3, 3],
              [6, 7], [7, 8], [8, 8]])

def kmeans(X, k):
    centroids = X[:k].astype(float)

    while True:
        dist = np.sqrt(
            np.sum((X[:, None] - centroids)**2, axis=2)
        )

        labels = np.argmin(dist, axis=1)

        new_centroids = np.array([
            X[labels == i].mean(axis=0)
            for i in range(k)
        ])

        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    return labels, centroids

labels, centroids = kmeans(X, 2)

print("Clusters:", labels)
print("Centroids:", centroids)