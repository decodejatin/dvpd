import numpy as np
from collections import Counter

X = np.array([[1, 2], [2, 3], [3, 3],
              [6, 7], [7, 8], [8, 8]])

y = np.array(['A', 'A', 'A', 'B', 'B', 'B'])

def knn(X, y, point, k):
    dist = np.sqrt(np.sum((X - point)**2, axis=1))
    idx = np.argsort(dist)[:k]
    labels = y[idx]
    return Counter(labels).most_common(1)[0][0]

point = np.array([4, 5])
print("Predicted class:", knn(X, y, point, 3))