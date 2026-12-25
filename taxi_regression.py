"""Adapted from Turqan522/MachineLearning, Taxi_Price_pricing.ipynb.
Compare the original normal equation and batch gradient on a full-rank fixture.
"""
import numpy as np


def compare(X_train_b, y_train, eta=0.1, n_epochs=1000):
    # X_train_b already includes the intercept column.
    theta_best=np.linalg.inv(X_train_b.T@ X_train_b)@ X_train_b.T @ y_train
    m = len(X_train_b)
    theta = np.random.default_rng(42).standard_normal(X_train_b.shape[-1])
    for _ in range(n_epochs):
        gradient=1/m*2*X_train_b.T @ (X_train_b @ theta - y_train)
        theta=theta-eta*gradient
    return theta_best, theta


if __name__ == "__main__":
    X_train_b = np.array([[1., -1.], [1., 0.], [1., 1.]])
    y_train = np.array([2., 5., 8.])
    exact, learned = compare(X_train_b, y_train)
    np.testing.assert_allclose(exact, [5, 3])
    np.testing.assert_allclose(learned, exact)
    print("Normal equation:", exact, "Gradient descent:", learned)
