# Logistic Regression with Mini-Batch Adam

## Project Overview

This project estimates the probability that a mushroom is poisonous from numeric and categorical attributes. It implements binary logistic regression and the Adam optimizer directly in NumPy. The full log-likelihood provides a check on progress while mini-batches supply the parameter updates.

## Mathematical Background

Each row of the design matrix *A* begins with a 1 for the intercept. The model transforms the linear score *z* into the probability that a mushroom is poisonous.

> `Score` &nbsp; z = Aθ
>
> `Probability` &nbsp; pᵢ = 1 / (1 + exp(−zᵢ))

For independent observations, the log-likelihood sums the contribution of each binary label. Differentiating each term with respect to its score gives yᵢ − pᵢ. The chain rule then gives the gradient with respect to the coefficients.

> **Log-likelihood** &nbsp; ℓ(θ) = Σᵢ [yᵢ zᵢ − log(1 + exp(zᵢ))]
>
> `Gradient` &nbsp; ∇ℓ(θ) = Aᵀ(y − p)

Training minimizes the negative log-likelihood. For a batch of *b* rows from *n* observations, the implementation scales the sum of the batch gradients by *n/b*. Using every row recovers the exact loss gradient.

> **Mini-batch gradient** &nbsp; g = (n / b) A<sub>B</sub>ᵀ (p<sub>B</sub> − y<sub>B</sub>)

## Optimization Method

Adam starts with zero coefficients and two zero moment estimates. At step *t*, it updates the estimates using the current mini-batch gradient *g*. Squaring, division and square roots act componentwise.

| Step | Update |
| --- | --- |
| First moment | m ← 0.9m + 0.1g |
| Second moment | v ← 0.999v + 0.001g² |
| Bias correction | m̂ = m / (1 − 0.9<sup>t</sup>) and v̂ = v / (1 − 0.999<sup>t</sup>) |
| Parameter step | θ ← θ − 0.001 m̂ / (√v̂ + 10⁻⁸) |

The default batch size is 128. Training cycles through a single seeded shuffle. Negative row indices allow a batch to span the end and beginning of the array.

## Implementation

- `func_llh` evaluates the signed logistic losses with NumPy's logaddexp to avoid overflow.
- `mini_batch_grad_llh` clips logits to the range −700 to 700 before exponentiation and computes the intercept and slope gradients.
- `adam` stores the parameter trajectory. When the next batch wraps, it stops if the full loss decreases by less than 0.00000001. A loss increase also triggers this rule, and the final iterate is returned. There is no iteration cap.
- `logistic_prediction` assigns a probability of 0.5 or higher to the positive class.

## Dataset Description

Supply a headered, semicolon-delimited CSV. The first column must contain the exact label *poisonous* for positive examples. Every other value maps to zero, so validate the labels before fitting. Numeric predictors retain their original scale. Each categorical predictor uses its first sorted value as the reference category. Empty strings are preserved.

Load the table once before splitting so the feature columns match. For an independent evaluation, fit the category mapping on training data only. The dataset is excluded from the repository.

## Installation and Usage

From the repository root, create a Python environment and install the dependencies.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Place your CSV at `data/mushrooms.csv` and run this example from the repository root. The module exposes functions, so executing main.py alone produces no output.

~~~bash
python - <<'PY'
from main import accuracy, load_data, logit, logistic_prediction

X, y = load_data("data/mushrooms.csv", seed=42)
cut = int(0.8 * len(y))
theta = logit(X[:cut], y[:cut])
predictions = logistic_prediction(X[cut:], theta)
print("Holdout accuracy:", accuracy(y[cut:], predictions))
PY
~~~

The 80/20 split is an example. The source accepts any compatible training arrays.

## Academic Context

Developed for Nonlinear Optimization in the BSc Econometrics & Operations Research programme at Erasmus University Rotterdam. The implementation connects likelihood differentiation with stochastic optimization and numerical stability.
