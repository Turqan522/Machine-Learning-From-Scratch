"""Batch gradient descent and Lloyd's algorithm. Inputs are numeric matrices."""
import numpy as np


def fit(x, y, logistic=False, rate=0.1, steps=1000):
    """Return intercept followed by coefficients. Scale features before training."""
    design = np.column_stack((np.ones(len(x)), x))
    y = np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not len(x):
        raise ValueError("Expected one target per sample")
    if logistic and not np.isin(y, [0, 1]).all():
        raise ValueError("Binary labels required")
    weights = np.zeros(design.shape[1])
    for _ in range(steps):
        scores = design @ weights
        pred = sigmoid(scores) if logistic else scores
        weights -= rate * (design.T @ (pred - y)) / len(x)
    return weights


def sigmoid(scores):
    return np.exp(-np.logaddexp(0, -scores))


def kmeans(x, k, seed=42, steps=100):
    x = np.asarray(x, dtype=float)
    unique = np.unique(x, axis=0)
    if x.ndim != 2 or not 1 <= k <= len(unique):
        raise ValueError("Use a matrix with at least k distinct rows")
    centers = np.random.default_rng(seed).choice(unique, k, replace=False)

    def assign():
        return ((x[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)

    for _ in range(steps):
        labels = assign()
        new = np.array([x[labels == j].mean(axis=0) if (labels == j).any()
                        else centers[j] for j in range(k)])
        if np.allclose(centers, new):
            break
        centers = new
    return centers, assign()


if __name__ == "__main__":
    x = np.array([[-2.], [-1.], [1.], [2.]])
    w = fit(x, 3 * x[:, 0] + 2)
    np.testing.assert_allclose(w, [2, 3])
    b, slope = fit(x, [0, 0, 1, 1], logistic=True)
    np.testing.assert_array_equal(sigmoid(b + slope * x.ravel()) > .5, [0, 0, 1, 1])
    centers, labels = kmeans(x, 2)
    np.testing.assert_allclose(np.sort(centers.ravel()), [-1.5, 1.5])
    assert labels[0] == labels[1] != labels[2] == labels[3]
    print("Linear weights:", w, "Cluster centers:", centers.ravel())
