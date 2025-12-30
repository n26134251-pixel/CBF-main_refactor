"""Shared math helpers.

Created to remove duplicated code across main.py, SDF.py, and data_visualizing.py.
"""
from __future__ import annotations

import numpy as np

def euler_to_rot(alp: float, bet: float, gam: float) -> np.ndarray:
    """Euler (Z-Y-X) to rotation matrix.

    Matches the original implementation used throughout the project.
    alp, bet, gam correspond to rotations about z, y, x respectively.
    """
    cx = np.cos(gam); sx = np.sin(gam)
    cy = np.cos(bet); sy = np.sin(bet)
    cz = np.cos(alp); sz = np.sin(alp)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy,     cy * sx,                cy * cx],
    ])

def get_rotation_matrix(bx: np.ndarray) -> np.ndarray:
    """Build an orthonormal frame whose x-axis aligns with bx."""
    bx = np.asarray(bx, dtype=float)
    bx = bx / np.linalg.norm(bx)

    # pick any vector not parallel to bx
    if np.isclose(bx[0], 0.0) and np.isclose(bx[1], 0.0):
        v = np.array([1.0, 0.0, 0.0])
    else:
        v = np.array([0.0, 0.0, 1.0])

    by = np.cross(v, bx)
    by = by / np.linalg.norm(by)
    bz = np.cross(bx, by)

    return np.column_stack((bx, by, bz))
