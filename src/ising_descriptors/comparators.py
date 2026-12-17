"""Physics-codebook and pooled visual-patch comparator features.

Implements the four-neighbour dihedral codebook described in the supplied
FeSeTe challenge notebook, and the project's original normalized patch feature.
The full organizer notebook is not redistributed.
"""
from itertools import product
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def ring_key(ring):
    ring = tuple(ring)
    return min(r[i:] + r[:i] for r in (ring, ring[::-1]) for i in range(4))

RINGS = sorted({ring_key(ring) for ring in product((0, 1), repeat=4)})
RING_INDEX = {ring: i for i, ring in enumerate(RINGS)}
LOOKUP = np.array([RING_INDEX[ring_key(ring)] for ring in product((0, 1), repeat=4)])

def physics_histogram(spins):
    spins = np.asarray(spins, dtype=np.int64)
    n, e, s, w = (np.roll(spins, 1, 0), np.roll(spins, -1, 1),
                   np.roll(spins, -1, 0), np.roll(spins, 1, 1))
    codes = 6 * spins + LOOKUP[8*n + 4*e + 2*s + w]
    return np.bincount(codes.ravel(), minlength=12).astype(float) / spins.size

def patches(im):
    x = sliding_window_view(im, (18, 18))[::6, ::6].reshape(-1, 324).copy()
    x -= x.mean(axis=1, keepdims=True)
    x /= np.maximum(x.std(axis=1, keepdims=True), 1e-8)
    return x
