"""Numerical reference checks using the Iris dataset bundled with sklearn."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from models import fit, kmeans, sigmoid


def verify():
    iris = load_iris()
    x = StandardScaler().fit_transform(iris.data[:, :3])
    y = iris.data[:, 3]
    design = np.column_stack([np.ones(len(x)), x])
    predicted = design @ fit(x, y, steps=6000)
    ref = LinearRegression().fit(x, y).predict(x)
    delta = np.max(abs(predicted - ref))
    print(f'Linear max absolute prediction difference: {delta:.3g}')
    assert delta < 1e-6

    # Middle class vs rest avoids an easily separable first class.
    labels = (iris.target == 1).astype(int)
    ours = sigmoid(design @ fit(x, labels, logistic=True, steps=10000))
    lr = LogisticRegression(C=np.inf, tol=1e-10, max_iter=2000)
    probs = lr.fit(x, labels).predict_proba(x)[:, 1]
    gap = np.max(abs(ours - probs))
    print(f'Logistic max probability difference: {gap:.3g}')
    assert gap < 1e-5

    # Identical initial centers isolate the update rules from initialization.
    init = np.random.default_rng(42).choice(np.unique(x, axis=0), 3, replace=False)
    _, clusters = kmeans(x, 3)
    other = KMeans(3, init=init, n_init=1, tol=0).fit_predict(x)
    ari = adjusted_rand_score(other, clusters)
    print(f'Clustering agreement (ARI): {ari:.3f}')
    assert ari > .99
    np.testing.assert_allclose(sigmoid(np.array([-1000., 0., 1000.])), [0, .5, 1])


if __name__ == '__main__':
    verify()
