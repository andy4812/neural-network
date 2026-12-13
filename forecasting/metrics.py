"""Metrics and resampling use paired forecast origins at a FIXED horizon."""

import numpy as np


def interval_scores(y: np.ndarray, quantiles: np.ndarray, alpha: float = .1) -> np.ndarray:
    y, q = np.asarray(y, dtype=np.float64), np.asarray(quantiles, dtype=np.float64)
    if q.shape != (*y.shape, 3) or not 0 < alpha < 1:
        raise ValueError("Expected y [...], quantiles [...,3] and 0 < alpha < 1")
    if not np.isfinite(y).all() or not np.isfinite(q).all():
        raise ValueError("Metrics require finite observations and predictions")
    lower, median, upper = np.moveaxis(q, -1, 0)
    if not np.all((lower <= median) & (median <= upper)):
        raise ValueError("Quantiles must be ordered")
    return upper-lower + 2/alpha * np.maximum(lower-y, 0) + 2/alpha * np.maximum(y-upper, 0)


def metric_arrays(y: np.ndarray, quantiles: np.ndarray) -> dict[str, np.ndarray]:
    y, q = np.asarray(y, dtype=np.float64), np.asarray(quantiles, dtype=np.float64)
    scores = interval_scores(y, q)
    residual = y[..., None] - q
    tau = np.array([.05, .5, .95])
    return {
        "mae": np.abs(y-q[..., 1]),
        "coverage90": ((y >= q[..., 0]) & (y <= q[..., 2])).astype(float),
        "width": q[..., 2]-q[..., 0],
        "interval_score": scores,
        "pinball": np.maximum(tau*residual, (tau-1)*residual).mean(axis=-1),
    }


def risk_retention(errors: np.ndarray, uncertainty: np.ndarray, fractions: list[float],
                    rng: np.random.Generator, random_repeats: int = 200) -> list[dict]:
    errors, uncertainty = np.asarray(errors), np.asarray(uncertainty)
    if errors.ndim != 1 or uncertainty.shape != errors.shape or len(errors) == 0:
        raise ValueError("Expected aligned nonempty fixed-horizon arrays")
    if not np.isfinite(errors).all() or not np.isfinite(uncertainty).all():
        raise ValueError("Nonfinite retention inputs")
    if random_repeats < 1 or any(not 0 < f <= 1 for f in fractions):
        raise ValueError("Invalid retention settings")
    # Random tie-breaks are independent of observed error, unlike sorting by truth.
    order = np.lexsort((rng.random(len(errors)), uncertainty))
    rows = []
    for fraction in fractions:
        n = max(1, int(np.ceil(fraction * len(errors))))
        random_maes = np.array([errors[rng.permutation(len(errors))[:n]].mean()
                               for _ in range(random_repeats)])
        rows.append({
            "retained_fraction_requested": fraction,
            "retained_fraction_actual": n/len(errors), "retained_count": n,
            "mae_retained": float(errors[order[:n]].mean()),
            "random_retention_mean": float(random_maes.mean()),
            "random_retention_p025": float(np.quantile(random_maes, .025)),
            "random_retention_p975": float(np.quantile(random_maes, .975)),
            "random_retention_note": "Monte Carlo random-subset reference, not a sampling confidence interval",
        })
    return rows


def paired_block_bootstrap(differences: np.ndarray, rng: np.random.Generator,
                           block_length: int, repetitions: int = 500) -> dict:
    """Circular moving-block bootstrap over consecutive origins; no IID window assumption.

    differences can be [origins] or [training_repetitions,origins]. For the latter,
    first average paired differences across fits, then resample time blocks. This is
    conditional on the observed fits and does NOT estimate all training uncertainty.
    """
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim == 2:
        values = values.mean(axis=0)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected finite paired differences along consecutive origins")
    if not 1 <= block_length <= len(values) or repetitions < 2:
        raise ValueError("Invalid bootstrap settings")
    n, length = len(values), block_length
    estimates = np.empty(repetitions)
    offsets = np.arange(length)
    for b in range(repetitions):
        starts = rng.integers(0, n, size=int(np.ceil(n/length)))
        indices = ((starts[:, None] + offsets) % n).ravel()[:n]
        estimates[b] = values[indices].mean()
    return {"mean_difference": float(values.mean()),
            "p025": float(np.quantile(estimates, .025)),
            "p975": float(np.quantile(estimates, .975)),
            "block_length_origins": block_length, "bootstrap_repetitions": repetitions,
            "note": "Conditional time-block sensitivity interval; approximate under nonstationarity; not a universal guarantee"}
