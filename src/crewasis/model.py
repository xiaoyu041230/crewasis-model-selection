"""CPU challenger with exact count-likelihood gradients."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, digamma, expit, gammaln, ndtr, xlog1py, xlogy


def likelihood(logits, y, n, dispersion_logit):
    # Smoothly bound p away from singular beta shape parameters.
    soft = expit(logits)
    p = 1e-9 + (1 - 2e-9) * soft
    dp = (1 - 2e-9) * soft * (1 - soft)
    if dispersion_logit is None:
        return (
            -xlogy(y, p) - xlog1py(n - y, -p),
            ((n - y) / (1 - p) - y / p) * dp,
            None,
        )
    # Parameterize concentration directly. rho = 1 / (1 + concentration).
    concentration = np.exp(dispersion_logit)
    a, b = p * concentration, (1 - p) * concentration
    da = digamma(a) - digamma(a + y)
    db = digamma(b) - digamma(b + n - y)
    total = digamma(concentration + n) - digamma(concentration)
    return (
        betaln(a, b) - betaln(a + y, b + n - y),
        (da - db) * concentration * dp,
        (da * p + db * (1 - p) + total) * concentration,
    )


class Network:
    def __init__(self, width, pairs, hidden=(128, 64), beta=False):
        self.pairs = pairs
        self.beta = beta
        self.shapes = [
            (len(indices), 8) for pair in pairs for indices in pair
        ]
        self.shapes += [
            (width + 8 * len(pairs), hidden[0]), (hidden[0],),
            (hidden[0], hidden[1]), (hidden[1],), (hidden[1], 1), (1,),
        ]
        self.offsets = np.cumsum([int(np.prod(shape)) for shape in self.shapes])

    def initial(self, seed, rate):
        rng = np.random.default_rng(seed)
        parts = []
        for shape in self.shapes:
            if len(shape) == 2:
                weight = rng.normal(0, np.sqrt(1 / shape[0]), shape)
                if shape[1] == 1:
                    weight *= 0.05
                parts.append(weight.ravel())
            else:
                parts.append(np.zeros(shape))
        parts[-1][0] = np.log(rate / (1 - rate))
        if self.beta:
            parts.append(np.array([7.0]))
        return np.concatenate(parts)

    def weights(self, theta):
        parts = np.split(theta, self.offsets)
        return [part.reshape(shape) for part, shape in zip(parts, self.shapes)]

    def forward(self, theta, x):
        weights = self.weights(theta)
        products = []
        for index, (left, right) in enumerate(self.pairs):
            projected_left = x[:, left] @ weights[2 * index]
            projected_right = x[:, right] @ weights[2 * index + 1]
            products.append((projected_left, projected_right))
        value = np.column_stack([x, *(a * b for a, b in products)])
        stages = []
        for index in (-6, -4):
            w, bias = weights[index:index + 2]
            linear = value @ w + bias
            centered = linear - linear.mean(axis=1, keepdims=True)
            inverse_std = 1 / np.sqrt(np.mean(centered ** 2, axis=1, keepdims=True) + 1e-5)
            normalized = centered * inverse_std
            cdf = ndtr(normalized)
            stages.append((value, normalized, inverse_std, cdf))
            value = normalized * cdf
        logits = (value @ weights[-2] + weights[-1]).ravel()
        return logits, (weights, products, stages, value)

    def backward(self, x, cache, dlogits):
        weights, products, stages, value = cache
        grad = [None] * len(weights)
        upstream = dlogits[:, None]
        grad[-2] = value.T @ upstream
        grad[-1] = upstream.sum(axis=0)
        upstream = upstream @ weights[-2].T
        for index, stage in zip((-4, -6), reversed(stages)):
            inputs, z, inverse_std, cdf = stage
            upstream = upstream * (cdf + z * np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi))
            upstream = inverse_std * (
                upstream - upstream.mean(axis=1, keepdims=True)
                - z * np.mean(upstream * z, axis=1, keepdims=True)
            )
            grad[index] = inputs.T @ upstream
            grad[index + 1] = upstream.sum(axis=0)
            upstream = upstream @ weights[index].T
        for index, ((left, right), (a, b)) in enumerate(zip(self.pairs, products)):
            start = x.shape[1] + index * 8
            delta = upstream[:, start:start + 8]
            grad[index * 2] = x[:, left].T @ (delta * b)
            grad[index * 2 + 1] = x[:, right].T @ (delta * a)
        return np.concatenate([part.ravel() for part in grad])


def fit_member(net, train, validation, seed, max_steps):
    x, y, n = train
    vx, vy, vn = validation
    initial = net.initial(seed, (y.sum() + 0.5) / (n.sum() + 1))
    best = initial.copy()
    best_score = np.inf
    stale = 0
    regularization = 1e-4
    scale = n.mean() if not net.beta else 1.0

    def objective(theta):
        logits, cache = net.forward(theta, x)
        loss, dlogits, dispersion_gradient = likelihood(
            logits, y, n, theta[-1] if net.beta else None
        )
        network_theta = theta[:net.offsets[-1]]
        grad = net.backward(x, cache, dlogits / (len(y) * scale))
        grad += regularization * network_theta
        if net.beta:
            grad = np.append(grad, dispersion_gradient.mean())
        penalty = regularization * np.dot(network_theta, network_theta) / 2
        return loss.mean() / scale + penalty, grad

    def select(theta):
        nonlocal best, best_score, stale
        logits, _ = net.forward(theta, vx)
        loss, _, _ = likelihood(logits, vy, vn, theta[-1] if net.beta else None)
        score = float(np.mean(
            loss - (gammaln(vn + 1) - gammaln(vy + 1) - gammaln(vn - vy + 1))
        ))
        if score < best_score - 1e-8:
            best, best_score, stale = theta.copy(), score, 0
        else:
            stale += 1
        if stale >= 10:
            raise StopIteration

    bounds = [(None, None)] * len(initial)
    if net.beta:
        bounds[-1] = (-8, 16)
    select(initial)
    result = minimize(
        objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
        callback=select, options={"maxiter": max_steps, "maxcor": 5},
    )
    return best, {"validation_nll": best_score, "iterations": int(result.nit),
                  "optimizer_status": str(result.message)}


def interaction_indices(slices):
    def combine(*names):
        return [index for name in names for index in slices[name]]

    return [
        (combine("concept_attr"), combine("local_awareness", "local_trust",
         "channel_coverage", "tenure_months", "existing_customer_share")),
        (combine("rel_price_comp", "rel_price_own"),
         combine("purchasing_power_index", "segment_budget_index")),
    ]


def probabilities(logits):
    return 1e-9 + (1 - 2e-9) * expit(logits)
