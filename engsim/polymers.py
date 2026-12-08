"""Polymer simulation helpers: FENE-WCA Kremer-Grest chains, Rg/Re, and Casassa slit-pore partitioning."""

from __future__ import annotations

import numpy as np


def fene_bond_forces(pos: np.ndarray, k_fene: float = 30.0, R0: float = 1.5) -> tuple[np.ndarray, float]:
    """FENE bonded potential U = -0.5 * k * R0^2 * ln(1 - (r/R0)^2) along a linear chain of shape (N, 3)."""
    pos = np.asarray(pos, dtype=float)
    if pos.ndim != 2 or pos.shape[0] < 2:
        raise ValueError("pos must be a 2D array with at least 2 beads.")
    if k_fene <= 0.0 or R0 <= 0.0:
        raise ValueError("k_fene and R0 must be positive.")
    dr = pos[1:] - pos[:-1]
    r2 = np.sum(dr * dr, axis=1)
    R02 = R0 * R0
    ratio = r2 / R02
    if np.any(ratio >= 1.0):
        raise ValueError(f"FENE bond length r >= R0={R0} (max r={float(np.sqrt(np.max(r2))):.4f}); bond ruptured.")
    u_fene = float(-0.5 * k_fene * R02 * np.sum(np.log(1.0 - ratio)))
    f_bond = (-k_fene / (1.0 - ratio))[:, None] * dr  # force on bead i+1 from bead i
    forces = np.zeros_like(pos)
    forces[:-1] -= f_bond
    forces[1:] += f_bond
    return forces, u_fene


def radius_of_gyration_sq(pos: np.ndarray) -> float:
    """Compute squared radius of gyration R_g^2 = (1/N) sum_i |r_i - r_cm|^2."""
    pos = np.asarray(pos, dtype=float)
    if pos.ndim != 2 or pos.shape[0] < 1:
        raise ValueError("pos must be a non-empty 2D array.")
    cm = np.mean(pos, axis=0, keepdims=True)
    diff = pos - cm
    return float(np.mean(np.sum(diff * diff, axis=1)))


def sample_freely_jointed_chains(
    n_chains: int,
    n_bonds: int,
    bond_len: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate `n_chains` 3D ideal freely-jointed polymer chains with `n_bonds` steps (shape: n_chains, n_bonds+1, 3)."""
    if n_chains < 1 or n_bonds < 1 or bond_len <= 0.0:
        raise ValueError("n_chains >= 1, n_bonds >= 1, and bond_len > 0 are required.")
    gen = np.random.default_rng() if rng is None else rng
    # Uniform unit vectors on S^2
    u = gen.normal(0.0, 1.0, size=(n_chains, n_bonds, 3))
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    steps = bond_len * u
    chains = np.zeros((n_chains, n_bonds + 1, 3), dtype=float)
    chains[:, 1:, :] = np.cumsum(steps, axis=1)
    return chains


def cabs_slit_partition_coefficient(chains: np.ndarray, slit_widths: float | np.ndarray) -> float | np.ndarray:
    """Compute exact equilibrium slit-pore partition coefficients K(H) for all slit widths H from ONE bulk sample.

    For a chain whose z-coordinate span is S_z = max(z) - min(z), the fraction of valid
    center-of-mass placements inside a hard slit of width H is max(0, 1 - S_z / H).
    """
    is_scalar = np.ndim(slit_widths) == 0
    H_arr = np.atleast_1d(np.asarray(slit_widths, dtype=float))
    if np.any(H_arr <= 0.0):
        raise ValueError("All slit widths H must be positive.")
    z_coords = chains[:, :, 2]
    spans_z = np.max(z_coords, axis=1) - np.min(z_coords, axis=1)
    K_vals = np.array([float(np.mean(np.maximum(0.0, 1.0 - spans_z / H))) for H in H_arr])
    return float(K_vals[0]) if is_scalar else K_vals
