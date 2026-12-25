# Machine learning from scratch

[**Live demo · Numerical model checks ↗**](https://turqan-data-lab.vercel.app/#ml)　·　[Full screenshot](demo.jpg)

**Business problem** · Can an implementation be trusted when an apparently reasonable output hides an incorrect update?

**My contribution** · I connected my taxi pricing notebook to numerical checks for regression and clustering. The implementation and documentation were developed with AI assistance.

**System architecture** · Iris measurements → feature scaling → matching initialization → independent implementations → tolerance checks.

<details>
<summary>Demo screenshot, scope and next steps</summary>

![Numerical model checks interactive demonstration](demo.jpg)

The 150-row Iris study compares training predictions and partitions. It cannot estimate unseen-data accuracy. Next, stress-test rank-deficient matrices and feature-scale imbalance.

</details>

## How close are the NumPy implementations to scikit-learn?

[Run the comparison](verify.py) on the 150 Iris observations. All three models use the first three standardized features. This is a numerical consistency check on the same inputs, so predictive generalization remains a separate question.

| Check | Reference | Observed agreement |
| --- | --- | ---: |
| Petal width regression | LinearRegression | Max prediction difference < 10⁻¹² |
| Versicolor vs rest | Unregularized logistic regression | Max probability difference < 10⁻⁶ |
| Three clusters | KMeans with identical starting centers | Adjusted Rand index 1.000 |

**Why compare assignments with ARI?** Two equivalent partitions can number their clusters differently. ARI is unaffected by that permutation. Reusing the same initial centers also keeps initialization from dominating the comparison.

```sh
python -m pip install -r requirements.txt
python verify.py
python taxi_regression.py
python models.py
```

The reference environment uses Python 3.12. The checks also exercise extreme sigmoid inputs (−1000 and 1000). [See the separate held-out classification study](https://github.com/Turqan522/MachineLearning).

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


