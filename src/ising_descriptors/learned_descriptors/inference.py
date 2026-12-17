"""Calibration-only grid inference for learned image descriptors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.covariance import LedoitWolf

Metric = Literal["mahalanobis", "bhattacharyya"]


@dataclass(frozen=True)
class GridDiscriminator:
    """Fitted nearest-grid classifier; all learned quantities use calibration data."""

    grid_values: np.ndarray
    class_means: np.ndarray
    metric: Metric
    precision: np.ndarray | None


@dataclass(frozen=True)
class GridPrediction:
    """Nearest-grid predictions and distances to every calibration class."""

    class_indices: np.ndarray
    values: np.ndarray
    distances: np.ndarray


def _validate_feature_tensor(
    values: np.ndarray,
    *,
    name: str,
    expected_classes: int | None = None,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 3:
        raise ValueError(f"{name} must have shape (classes, samples, features)")
    if array.shape[0] < 2 or array.shape[1] < 2 or array.shape[2] < 1:
        raise ValueError(
            f"{name} requires >=2 classes, >=2 samples/class and >=1 feature"
        )
    if expected_classes is not None and array.shape[0] != expected_classes:
        raise ValueError(f"{name} class count does not match grid_values")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def fit_grid_discriminator(
    calibration_features: np.ndarray,
    grid_values: np.ndarray,
    *,
    metric: Metric = "mahalanobis",
) -> GridDiscriminator:
    """Fit class means and, for pair moments, pooled within-class covariance."""
    calibration = _validate_feature_tensor(
        calibration_features,
        name="calibration_features",
    )
    grid = np.asarray(grid_values, dtype=float)
    if grid.shape != (calibration.shape[0],) or not np.isfinite(grid).all():
        raise ValueError("grid_values must be a finite vector with one value per class")
    if len(np.unique(grid)) != len(grid):
        raise ValueError("grid_values must be unique")
    if metric not in ("mahalanobis", "bhattacharyya"):
        raise ValueError("metric must be 'mahalanobis' or 'bhattacharyya'")

    means = calibration.mean(axis=1)
    if metric == "bhattacharyya":
        if np.any(calibration < 0) or not np.allclose(
            calibration.sum(axis=2), 1.0, atol=1e-6
        ):
            raise ValueError(
                "Bhattacharyya features must be non-negative normalized histograms"
            )
        return GridDiscriminator(grid.copy(), means, metric, None)

    residuals = np.concatenate(
        [
            calibration[index] - means[index]
            for index in range(len(grid))
        ],
        axis=0,
    )
    covariance = LedoitWolf().fit(residuals).covariance_
    dimension = covariance.shape[0]
    scale = max(float(np.trace(covariance)) / max(dimension, 1), 1e-12)
    covariance = covariance + np.eye(dimension) * scale * 1e-8
    precision = np.linalg.pinv(covariance, hermitian=True)
    return GridDiscriminator(grid.copy(), means, metric, precision)


def distance_matrix(
    model: GridDiscriminator,
    features: np.ndarray,
) -> np.ndarray:
    """Return target-by-class distances using the fitted calibration representation."""
    targets = np.asarray(features, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != model.class_means.shape[1]:
        raise ValueError("features must have shape (samples, fitted feature dimension)")
    if not np.isfinite(targets).all():
        raise ValueError("features contain non-finite values")

    if model.metric == "bhattacharyya":
        if np.any(targets < 0) or not np.allclose(
            targets.sum(axis=1), 1.0, atol=1e-6
        ):
            raise ValueError("Bhattacharyya targets must be normalized histograms")
        coefficient = np.sqrt(
            targets[:, None, :] * model.class_means[None, :, :]
        ).sum(axis=2)
        return np.arccos(np.clip(coefficient, 0.0, 1.0))

    delta = targets[:, None, :] - model.class_means[None, :, :]
    squared = np.einsum(
        "nki,ij,nkj->nk",
        delta,
        model.precision,
        delta,
        optimize=True,
    )
    return np.sqrt(np.maximum(squared, 0.0))


def predict_grid(
    model: GridDiscriminator,
    features: np.ndarray,
) -> GridPrediction:
    distances = distance_matrix(model, features)
    indices = np.argmin(distances, axis=1)
    return GridPrediction(
        class_indices=indices,
        values=model.grid_values[indices],
        distances=distances,
    )


def evaluate_grid(
    model: GridDiscriminator,
    test_features: np.ndarray,
    true_class_indices: np.ndarray,
) -> dict[str, object]:
    """Evaluate held-out predictions; truth is supplied as integer grid indices."""
    truth = np.asarray(true_class_indices, dtype=int)
    prediction = predict_grid(model, test_features)
    if truth.shape != prediction.class_indices.shape:
        raise ValueError("true_class_indices must have one entry per test row")
    if np.any((truth < 0) | (truth >= len(model.grid_values))):
        raise ValueError("true_class_indices contain an invalid grid index")
    errors = prediction.values - model.grid_values[truth]
    confusion = np.zeros((len(model.grid_values), len(model.grid_values)), dtype=int)
    np.add.at(confusion, (truth, prediction.class_indices), 1)
    return {
        "accuracy": float(np.mean(prediction.class_indices == truth)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "bias": float(np.mean(errors)),
        "confusion_matrix": confusion,
        "predicted_values": prediction.values,
        "true_values": model.grid_values[truth],
        "distances": prediction.distances,
    }


def bootstrap_grid_metrics(
    calibration_features: np.ndarray,
    test_features: np.ndarray,
    grid_values: np.ndarray,
    *,
    metric: Metric = "mahalanobis",
    replicates: int = 500,
    seed: int = 20_261_216,
) -> dict[str, list[float]]:
    """Two-stage stratified image bootstrap over calibration and test banks.

    Intervals are conditional on any discovery representation/codebook fitted
    before these banks; discovery uncertainty is not resampled here.
    """
    calibration = _validate_feature_tensor(
        calibration_features,
        name="calibration_features",
    )
    test = _validate_feature_tensor(
        test_features,
        name="test_features",
        expected_classes=calibration.shape[0],
    )
    if test.shape[2] != calibration.shape[2]:
        raise ValueError("calibration and test feature dimensions must match")
    if not isinstance(replicates, (int, np.integer)) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    grid = np.asarray(grid_values, dtype=float)
    if grid.shape != (calibration.shape[0],) or not np.isfinite(grid).all():
        raise ValueError("grid_values must be a finite vector with one value per class")

    rng = np.random.default_rng(seed)
    values = np.empty((replicates, 4), dtype=float)
    n_classes, n_calibration, _ = calibration.shape
    n_test = test.shape[1]

    for index in range(replicates):
        resampled_calibration = np.stack(
            [
                calibration[k, rng.integers(0, n_calibration, size=n_calibration)]
                for k in range(n_classes)
            ]
        )
        resampled_test = np.stack(
            [
                test[k, rng.integers(0, n_test, size=n_test)]
                for k in range(n_classes)
            ]
        )
        model = fit_grid_discriminator(
            resampled_calibration,
            grid,
            metric=metric,
        )
        rows = np.concatenate(
            [resampled_test[k] for k in range(n_classes)],
            axis=0,
        )
        truth = np.repeat(np.arange(n_classes), n_test)
        prediction = predict_grid(model, rows).class_indices
        errors = grid[prediction] - grid[truth]
        values[index] = (
            np.mean(prediction == truth),
            np.mean(np.abs(errors)),
            np.sqrt(np.mean(errors**2)),
            np.mean(errors),
        )

    return {
        name: [
            float(value)
            for value in np.quantile(values[:, column], [0.025, 0.975])
        ]
        for column, name in enumerate(("accuracy", "mae", "rmse", "bias"))
    }


__all__ = [
    "GridDiscriminator",
    "GridPrediction",
    "bootstrap_grid_metrics",
    "distance_matrix",
    "evaluate_grid",
    "fit_grid_discriminator",
    "predict_grid",
]
