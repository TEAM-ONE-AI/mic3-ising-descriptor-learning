"""Public image-first API for learned local-pair descriptors.

The validated statistical routines live in this package's source-pinned
``_core`` module. This module adds input validation, typed results and a
stable public interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from . import _core
from .simulator import Kawasaki as KawasakiSimulator

PITCH = int(_core.PITCH)
N_CANDIDATE_OFFSETS = len(_core.raw_sets)


@dataclass(frozen=True)
class DiscoveryResult:
    """Result of unlabeled discovery and independent confirmation."""

    axis: np.ndarray
    selected_offsets: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    discovery_coefficients: np.ndarray
    confirmation_coefficients: np.ndarray
    fit_success: tuple[float, float]
    diagnostics: dict[str, Any]
    equivalence_margin: float


def candidate_offsets() -> tuple[tuple[tuple[int, int], ...], ...]:
    """Return the 12 undirected offset classes from the 3x3 candidate window."""
    return tuple(
        tuple(tuple(int(v) for v in offset) for offset in group)
        for group in _core.raw_sets
    )


def _validated_images(images: Sequence[np.ndarray], name: str) -> tuple[np.ndarray, ...]:
    if images is None:
        raise ValueError(f"{name} must be a non-empty sequence of registered images")
    rows = tuple(np.asarray(image, dtype=float) for image in images)
    if not rows:
        raise ValueError(f"{name} must contain at least one image")
    shape = rows[0].shape
    if len(shape) != 2 or any(dim <= 0 or dim % PITCH for dim in shape):
        raise ValueError(
            f"{name} images must be 2D with dimensions divisible by pitch {PITCH}"
        )
    for index, image in enumerate(rows):
        if image.ndim != 2 or image.shape != shape:
            raise ValueError(f"{name}[{index}] has inconsistent image shape")
        if not np.isfinite(image).all():
            raise ValueError(f"{name}[{index}] contains non-finite pixels")
    return rows


def register_image(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Register a raw axis-aligned STM-like image to the package's lattice grid.

    The FFT-based estimator independently finds the two lattice periods and
    phases, then rectifies the image to ``PITCH`` pixels per lattice cell.
    It assumes a square, axis-aligned periodic lattice; it does not correct
    arbitrary rotation, shear, defects or non-periodic boundaries.
    """
    raw = np.asarray(image, dtype=float)
    if raw.ndim != 2:
        raise ValueError("image must be a 2D grayscale array")
    if min(raw.shape) < 18:
        raise ValueError("image dimensions must each be at least 18 pixels")
    if not np.isfinite(raw).all():
        raise ValueError("image contains non-finite pixels")
    if float(np.ptp(raw)) <= 1e-12:
        raise ValueError("image has no contrast for lattice registration")

    registered, estimates = _core.register(raw)
    estimates = tuple(tuple(float(value) for value in axis) for axis in estimates)
    lattice_shape = tuple(int(axis[0]) for axis in estimates)
    expected_shape = (lattice_shape[0] * PITCH, lattice_shape[1] * PITCH)
    registered = np.asarray(registered, dtype=float)
    if registered.shape != expected_shape or not np.isfinite(registered).all():
        raise RuntimeError("registration returned an invalid rectified image")
    metadata = {
        "estimated_lattice_shape": lattice_shape,
        "estimated_pixel_pitch": tuple(float(axis[1]) for axis in estimates),
        "estimated_phase": tuple(float(axis[2]) for axis in estimates),
        "registration_quality": tuple(float(axis[3]) for axis in estimates),
        "output_pitch_pixels_per_cell": PITCH,
    }
    return registered, metadata


def describe_raw_image(
    image: np.ndarray,
    axis: np.ndarray,
    groups: Sequence[Sequence[int]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Register one raw image and return its learned pair-group descriptor."""
    registered, metadata = register_image(image)
    return describe_image(registered, axis, groups), metadata


def fit_image_axis(discovery_images: Sequence[np.ndarray]) -> np.ndarray:
    """Fit the binary-intensity axis using only unlabeled discovery images."""
    images = _validated_images(discovery_images, "discovery_images")
    axis = np.asarray(_core.fit_axis(images), dtype=float)
    if axis.shape != (PITCH * PITCH,) or not np.isfinite(axis).all():
        raise RuntimeError("image-axis fit returned an invalid axis")
    return axis


def posterior_spins(image: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Return soft binary-state probabilities for one registered image."""
    image = np.asarray(image, dtype=float)
    axis = np.asarray(axis, dtype=float)
    if image.ndim != 2 or any(dim <= 0 or dim % PITCH for dim in image.shape):
        raise ValueError(
            f"image must be 2D with dimensions divisible by pitch {PITCH}"
        )
    if not np.isfinite(image).all():
        raise ValueError("image contains non-finite pixels")
    if axis.shape != (PITCH * PITCH,) or not np.isfinite(axis).all():
        raise ValueError(f"axis must be a finite vector of length {PITCH * PITCH}")
    posterior, _ = _core.posterior(image, axis)
    posterior = np.asarray(posterior, dtype=float)
    expected_shape = (image.shape[0] // PITCH, image.shape[1] // PITCH)
    if posterior.shape != expected_shape:
        raise RuntimeError("posterior map has an unexpected lattice shape")
    if not np.isfinite(posterior).all() or np.any(
        (posterior < 0) | (posterior > 1)
    ):
        raise RuntimeError("posterior map is not finite and bounded in [0, 1]")
    return posterior


def describe_posterior(
    posterior: np.ndarray,
    groups: Sequence[Sequence[int]],
) -> np.ndarray:
    """Compute one soft unlike-pair moment per discovered offset group."""
    q = np.asarray(posterior, dtype=float)
    normalized_groups = tuple(tuple(int(i) for i in group) for group in groups)
    if not normalized_groups or any(not group for group in normalized_groups):
        raise ValueError("groups must be non-empty and contain no empty group")
    flat = [index for group in normalized_groups for index in group]
    if len(flat) != len(set(flat)):
        raise ValueError("an offset index may appear in only one descriptor group")
    if any(index < 0 or index >= N_CANDIDATE_OFFSETS for index in flat):
        raise ValueError(
            f"offset indices must be in [0, {N_CANDIDATE_OFFSETS - 1}]"
        )
    return np.asarray(_core.pair_descriptor(q, normalized_groups), dtype=float)


def describe_image(
    image: np.ndarray,
    axis: np.ndarray,
    groups: Sequence[Sequence[int]],
) -> np.ndarray:
    """Map one registered image to its learned pair-group descriptor."""
    return describe_posterior(posterior_spins(image, axis), groups)


def describe_images(
    images: Sequence[np.ndarray],
    axis: np.ndarray,
    groups: Sequence[Sequence[int]],
) -> np.ndarray:
    """Map images to a (number of images x number of groups) feature matrix."""
    rows = _validated_images(images, "images")
    return np.stack(
        [describe_image(image, axis, groups) for image in rows],
        axis=0,
    )


def render_and_register(
    spins: np.ndarray,
    *,
    pitch: int = PITCH,
    noise: float = 0.12,
    seed: int = 0,
    salt: int = 10_000_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render a binary lattice as an STM-like image and register it."""
    lattice = np.asarray(spins)
    if lattice.ndim != 2 or min(lattice.shape) < 5:
        raise ValueError("spins must be a 2D lattice with both dimensions >= 5")
    if not np.all((lattice == 0) | (lattice == 1)):
        raise ValueError("spins must be binary")
    if not isinstance(pitch, (int, np.integer)) or pitch < 3:
        raise ValueError("pitch must be an integer >= 3")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and non-negative")
    image, shift = _core.render_shift(
        {"s": lattice.astype(np.int8), "seed": int(seed)},
        int(pitch),
        float(noise),
        int(salt),
    )
    registered, estimates = _core.register(image)
    recovered = tuple(int(axis_estimate[0]) for axis_estimate in estimates)
    if recovered != tuple(int(x) for x in lattice.shape):
        raise RuntimeError(
            f"registration failed: recovered {recovered}, expected {lattice.shape}"
        )
    return registered, {
        "applied_shift": tuple(int(v) for v in shift),
        "axis_estimates": estimates,
    }


def discover_pair_groups(
    discovery_images: Sequence[np.ndarray],
    confirmation_images: Sequence[np.ndarray],
    *,
    seed: int = 20_261_216,
    equivalence_margin: float = 0.06,
) -> DiscoveryResult:
    """Discover offset support/groups from unlabeled registered images.

    Discovery images determine the image axis and initial coefficient estimates.
    Independent confirmation images supply the simultaneous all-pair test.
    No interaction labels or exact spin maps are read. This is the expensive
    training stage; applying a fitted descriptor to one image is much cheaper.
    """
    discovery = _validated_images(discovery_images, "discovery_images")
    confirmation = _validated_images(confirmation_images, "confirmation_images")
    if discovery[0].shape != confirmation[0].shape:
        raise ValueError("discovery and confirmation image shapes must match")
    if not np.isfinite(equivalence_margin) or equivalence_margin <= 0:
        raise ValueError("equivalence_margin must be finite and positive")

    axis = fit_image_axis(discovery)
    discovery_posteriors = [posterior_spins(image, axis) for image in discovery]
    confirmation_posteriors = [
        posterior_spins(image, axis) for image in confirmation
    ]
    discovery_coefficients, discovery_success = _core.full_coefficients(
        discovery_posteriors, int(seed) + 1
    )
    confirmation_coefficients, confirmation_success = _core.full_coefficients(
        confirmation_posteriors, int(seed) + 2
    )
    selected, accepted, diagnostics = _core.all_pair_test(
        discovery_coefficients,
        confirmation_coefficients,
        int(seed) + 3,
        float(equivalence_margin),
    )
    groups = _core.descriptor_groups(selected, accepted)
    return DiscoveryResult(
        axis=axis.copy(),
        selected_offsets=tuple(int(i) for i in selected),
        groups=tuple(tuple(int(i) for i in group) for group in groups),
        discovery_coefficients=np.asarray(discovery_coefficients, dtype=float),
        confirmation_coefficients=np.asarray(confirmation_coefficients, dtype=float),
        fit_success=(float(discovery_success), float(confirmation_success)),
        diagnostics=diagnostics,
        equivalence_margin=float(equivalence_margin),
    )


__all__ = [
    "DiscoveryResult",
    "KawasakiSimulator",
    "N_CANDIDATE_OFFSETS",
    "PITCH",
    "candidate_offsets",
    "describe_image",
    "describe_images",
    "describe_posterior",
    "discover_pair_groups",
    "fit_image_axis",
    "posterior_spins",
    "render_and_register",
    "register_image",
    "describe_raw_image",
]
