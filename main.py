import numpy as np
import pandas as pd


def load_data(path, seed):
    """Read the CSV and return the shuffled arrays X and y."""
    data = pd.read_csv(path, sep=";", keep_default_na=False)
    y = (data.iloc[:, 0] == "poisonous").to_numpy(dtype=float)
    columns = []

    # The first column contains the class labels.
    for name in data.columns[1:]:
        feature = data[name]
        if pd.api.types.is_numeric_dtype(feature):
            columns.append(feature.to_numpy(dtype=float))
        else:
            values = sorted(feature.unique())
            # Skip the first value in alphabetical order.
            for value in values[1:]:
                columns.append((feature == value).to_numpy(dtype=float))

    if len(columns) == 0:
        X = np.zeros((len(data), 0))
    else:
        X = np.column_stack(columns)

    # Use the same order for X and y.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    return X[order], y[order]


def func_llh(theta, X, y):
    """Return the total log-likelihood for theta."""
    scores = theta[0] + np.dot(X, theta[1:])

    # Use the negative score when y is 1.
    loss_scores = np.where(y == 1, -scores, scores)
    # logaddexp computes log(1 + exp(score)) safely here.
    losses = np.logaddexp(0.0, loss_scores)
    return -float(np.sum(losses))


def mini_batch_grad_llh(theta, X, y, batch_bounds):
    """Return the mini-batch gradient of the log-likelihood."""
    start, end = batch_bounds
    # Negative indices select rows from the end of the data.
    rows = np.arange(start, end)
    batch_X = X[rows]
    batch_y = y[rows]

    scores = theta[0] + np.dot(batch_X, theta[1:])
    # Limit the scores so exp stays within the float range.
    safe_scores = np.clip(scores, -700.0, 700.0)
    probabilities = 1.0 / (1.0 + np.exp(-safe_scores))
    errors = batch_y - probabilities

    gradient = np.zeros(len(theta))
    gradient[0] = np.sum(errors)
    gradient[1:] = np.dot(batch_X.T, errors)
    return gradient * (len(y) / len(rows))


def next_batch_bounds(batch_bounds, num_obs):
    """Return the start and end of the next mini-batch."""
    start, end = batch_bounds
    next_start = end
    next_end = end + (end - start)

    if next_end >= num_obs:
        next_start = next_start - num_obs
        next_end = next_end - num_obs

    return next_start, next_end


def adam(
    theta0, func, mini_batch_grad, num_obs, batch_size=128,
    alpha=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, delta=1e-8
):
    """Minimize func with Adam and return all visited points."""
    theta = theta0.copy()
    points = [theta]
    first_moment = np.zeros(len(theta))
    second_moment = np.zeros(len(theta))
    batch_bounds = (0, min(num_obs, batch_size))
    last_value = func(theta)
    step = 1

    while True:
        gradient = mini_batch_grad(theta, batch_bounds)
        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = beta2 * second_moment + (1 - beta2) * gradient ** 2

        # Correct both moment estimates before taking a step.
        first_corrected = first_moment / (1 - beta1 ** step)
        second_corrected = second_moment / (1 - beta2 ** step)
        theta = theta - alpha * first_corrected / (np.sqrt(second_corrected) + epsilon)
        points.append(theta)

        next_bounds = next_batch_bounds(batch_bounds, num_obs)
        # Check the objective when the next batch wraps around.
        if next_bounds[0] < batch_bounds[1]:
            current_value = func(theta)
            if last_value - current_value < delta:
                return points
            last_value = current_value

        batch_bounds = next_bounds
        step = step + 1


def logit(X, y):
    """Fit the logistic regression model and return theta."""
    # Adam minimizes a function. Use the negative log-likelihood.
    def loss(theta):
        """Return the negative log-likelihood."""
        return -func_llh(theta, X, y)

    def loss_gradient(theta, batch_bounds):
        """Return the mini-batch gradient of the loss."""
        return -mini_batch_grad_llh(theta, X, y, batch_bounds)

    theta0 = np.zeros(X.shape[1] + 1)
    points = adam(theta0, loss, loss_gradient, len(y))
    return points[-1]


def logistic_prediction(X, theta):
    """Return 1 for poisonous and 0 for edible."""
    scores = theta[0] + np.dot(X, theta[1:])
    # A score of zero gives a probability of 0.5.
    return (scores >= 0).astype(float)


def accuracy(y, yhat):
    """Return the fraction of correct predictions."""
    return float(np.mean(y == yhat))
