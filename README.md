# Machine learning from scratch

### From my taxi pricing notebook

[Original notebook](https://github.com/Turqan522/MachineLearning/blob/main/Taxi_Price_pricing.ipynb) · [NumPy adaptation](taxi_regression.py)

Run `python taxi_regression.py` to compare my original normal equation with batch gradient descent. Both recover an intercept of 5 and slope of 3 on a small test line. The adaptation uses seeded initialization and a learning rate chosen for this fixture. The explicit inverse requires independent columns. For ill-conditioned inputs, prefer a least-squares solver.

### Model implementations

Three models, one dependency. [Read the implementation](models.py) or run the numerical checks.

```sh
python -m pip install "numpy>=1.24"
python models.py
```

| Model | Update | Check |
| --- | --- | --- |
| Linear regression | Minimize half the mean squared error | Recover the line y = 3x + 2 |
| Logistic regression | Apply a stable sigmoid before the gradient step | Separate negative and positive inputs |
| K-means | Alternate nearest-center assignment and centroid updates | Recover centers −1.5 and 1.5 |

The two regressions share one update because the derivative with respect to each score is prediction minus target for both losses. The intercept is the first weight.

**Try it** — change the learning rate from 0.1 to 1 on the linear example. The steepest direction now overshoots the minimum. Standardize large inputs before fitting. K-means keeps an empty cluster's last center and can converge to a local minimum.
