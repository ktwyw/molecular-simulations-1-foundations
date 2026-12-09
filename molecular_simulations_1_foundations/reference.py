"""Exact analytical statistical-mechanics solutions and published simulation benchmarks for molecular_simulations_1_foundations."""

from __future__ import annotations

import numpy as np

ONSAGER_TC_2D_ISING = float(2.0 / np.log(1.0 + np.sqrt(2.0)))  # 2.269185314213022


def second_virial_lj_numerical(
    T: float,
    r_max: float = 12.0,
    n_pts: int = 4000,
    rc: float | None = None,
    shifted: bool = False,
) -> float:
    """Exact numerical quadrature of the Lennard-Jones 12-6 second virial coefficient B2(T).

    When ``rc is None`` (default), integrates over ``[0.55, r_max]`` and adds the exact
    hard-core contribution ``[0, 0.55]`` plus the analytical asymptotic tail ``[r_max, inf)``.
    When ``rc`` is specified, evaluates B2(T) for the truncated (or truncated-and-shifted)
    potential up to ``rc``.
    """
    if T <= 0.0 or n_pts < 100:
        raise ValueError("T > 0 and n_pts >= 100 are required.")
    r_upper = float(r_max) if rc is None else float(rc)
    r_core = min(0.55, 0.5 * r_upper)
    if r_upper <= r_core:
        raise ValueError("Upper cutoff must exceed hard-core radius.")
    r = np.linspace(r_core, r_upper, n_pts)
    inv_r6 = (1.0 / r) ** 6
    u_shift = (4.0 * ((1.0 / r_upper) ** 12 - (1.0 / r_upper) ** 6)) if (rc is not None and shifted) else 0.0
    u = 4.0 * (inv_r6 * inv_r6 - inv_r6) - u_shift
    integrand = (1.0 - np.exp(-np.clip(u / T, -50.0, 100.0))) * (r**2)
    core = (2.0 * np.pi / 3.0) * (r_core**3)
    body = 2.0 * np.pi * float(np.trapezoid(integrand, r) if hasattr(np, "trapezoid") else np.trapz(integrand, r))
    if rc is None:
        # Analytical asymptotic tail 2*pi * int_{r_max}^inf (1 - exp(-u(r)/T)) r^2 dr
        tail_inf = 2.0 * np.pi * (-4.0 / (3.0 * T * r_upper**3) + (4.0 / T - 8.0 / (T**2)) / (9.0 * r_upper**9))
    else:
        tail_inf = 0.0
    return float(core + body + tail_inf)


def canonical_ke_variance_exact(n_atoms: int, T: float, dim: int = 3, remove_com: bool = True) -> float:
    """Exact canonical (NVT) variance of total kinetic energy Var(K) = (dof / 2) * T^2."""
    dof = dim * (n_atoms - 1) if (remove_com and n_atoms > 1) else dim * n_atoms
    return float(0.5 * dof * (T**2))


def langevin_vacf_exact(t: np.ndarray, T: float, gamma: float, dim: int = 3) -> np.ndarray:
    """Exact analytical VACF <v(0).v(t)> = (dim * T / m) * exp(-gamma * t) for a free Langevin particle (m=1)."""
    return (dim * T) * np.exp(-gamma * np.asarray(t, dtype=float))


def langevin_diffusion_exact(T: float, gamma: float) -> float:
    """Exact Einstein-Smoluchowski diffusion coefficient D = T / gamma (m = 1)."""
    return float(T / gamma)


def casassa_slit_partition_exact(Rg: float, H: float | np.ndarray, n_terms: int = 60) -> float | np.ndarray:
    """Casassa (1967) exact Gaussian-chain equilibrium partition coefficient K_slit(Rg / H) for a slit of width H."""
    if Rg < 0.0 or n_terms < 1:
        raise ValueError("Rg >= 0 and n_terms >= 1 are required.")
    is_scalar = np.ndim(H) == 0
    H_arr = np.atleast_1d(np.asarray(H, dtype=float))
    if np.any(H_arr <= 0.0):
        raise ValueError("All slit widths H must be positive.")
    n = np.arange(0, n_terms, dtype=float)
    odd = 2.0 * n + 1.0
    # K_slit(Rg / H) = (8 / pi^2) * sum_{n=0}^inf (2n+1)^(-2) * exp(-((2n+1) * pi * Rg / H)^2)
    exponents = -((odd[None, :] * np.pi * Rg / H_arr[:, None]) ** 2)
    vals = (8.0 / (np.pi**2)) * np.sum(np.exp(exponents) / (odd[None, :] ** 2), axis=1)
    return float(vals[0]) if is_scalar else vals


def ideal_chain_rg_re_exact(n_bonds: int, bond_len: float = 1.0) -> tuple[float, float]:
    """Exact mean-square end-to-end distance <R_e^2> = N b^2 and radius of gyration <R_g^2> = N b^2 / 6 (large N)."""
    re2 = float(n_bonds * (bond_len**2))
    # Exact discrete freely-jointed chain formula for (n_bonds + 1) beads: <Rg^2> = (N*(N+2)/(6*(N+1))) * b^2
    rg2 = float((n_bonds * (n_bonds + 2) / (6.0 * (n_bonds + 1))) * (bond_len**2))
    return re2, rg2


def yeh_hummer_correction(T: float, eta: float, box_L: float) -> float:
    """Yeh & Hummer (2004) hydrodynamic finite-size diffusion correction D_inf - D(L) = 2.837297 * kB*T / (6 * pi * eta * L)."""
    if T < 0.0 or eta <= 0.0 or box_L <= 0.0:
        raise ValueError("T >= 0, eta > 0, and box_L > 0 are required.")
    xi_ewald = 2.837297
    return float(xi_ewald * T / (6.0 * np.pi * eta * box_L))
