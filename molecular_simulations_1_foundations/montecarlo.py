"""Monte Carlo methods: NVT-MC, NPT-MC, Grand Canonical MC, 2D Ising (Metropolis & Wolff), and Widom insertion."""

from __future__ import annotations

from collections import deque
import numpy as np

from .potentials import lj_forces_all_pairs, lj_single_particle_energy, wrap_positions


def run_nvt_mc(
    pos_init: np.ndarray,
    box_L: float,
    T: float,
    n_sweeps: int,
    max_disp: float = 0.15,
    rc: float = 2.5,
    shifted: bool = True,
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Run Metropolis NVT Monte Carlo for a Lennard-Jones fluid (`n_sweeps * N` trial particle moves)."""
    pos = np.asarray(pos_init, dtype=float).copy()
    if pos.ndim != 2 or pos.shape[0] < 1:
        raise ValueError("pos_init must be a 2D array of shape (N, d) with N >= 1.")
    if T <= 0.0 or box_L <= 0.0 or n_sweeps < 0 or max_disp <= 0.0 or rc <= 0.0:
        raise ValueError("T > 0, box_L > 0, n_sweeps >= 0, max_disp > 0, and rc > 0 are required.")
    if rc > 0.5 * box_L + 1e-12:
        raise ValueError(f"Cutoff rc={rc} exceeds box_L/2={0.5 * box_L:.6g} (MIC violation).")
    gen = np.random.default_rng() if rng is None else rng
    n_atoms, dim = pos.shape
    beta = 1.0 / T
    _, u_curr, _ = lj_forces_all_pairs(pos, box_L, rc=rc, shifted=shifted)

    u_hist = np.zeros(n_sweeps, dtype=float)
    n_acc = 0
    n_tot = n_sweeps * n_atoms

    for sw in range(n_sweeps):
        for _ in range(n_atoms):
            idx = int(gen.integers(0, n_atoms))
            u_old = lj_single_particle_energy(pos, idx, pos[idx], box_L, rc=rc, shifted=shifted)
            trial = wrap_positions(pos[idx] + gen.uniform(-max_disp, max_disp, size=dim), box_L)
            u_new = lj_single_particle_energy(pos, idx, trial, box_L, rc=rc, shifted=shifted)
            du = u_new - u_old
            if du <= 0.0 or (np.isfinite(du) and gen.random() < np.exp(-beta * du)):
                pos[idx] = trial
                u_curr += du
                n_acc += 1
        u_hist[sw] = u_curr / n_atoms

    return {
        "pos": pos,
        "u_per_atom": u_hist,
        "acceptance": float(n_acc / max(n_tot, 1)),
    }


def widom_excess_chemical_potential(
    pos: np.ndarray,
    box_L: float,
    T: float,
    n_insertions: int = 500,
    rc: float = 2.5,
    shifted: bool = True,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimate excess chemical potential mu_ex = -T * ln <exp(-dU / T)> via Widom ghost-particle insertion."""
    pos = np.asarray(pos, dtype=float)
    if pos.ndim != 2 or pos.shape[0] < 1:
        raise ValueError("pos must be a 2D array of shape (N, d) with N >= 1.")
    if T <= 0.0 or box_L <= 0.0 or n_insertions < 1 or rc <= 0.0:
        raise ValueError("T > 0, box_L > 0, n_insertions >= 1, and rc > 0 are required.")
    if rc > 0.5 * box_L + 1e-12:
        raise ValueError(f"Cutoff rc={rc} exceeds box_L/2={0.5 * box_L:.6g} (MIC violation).")
    gen = np.random.default_rng() if rng is None else rng
    beta = 1.0 / T
    n_atoms, dim = pos.shape
    log_weights = np.full(n_insertions, -np.inf, dtype=float)
    # Append a dummy slot for calling lj_single_particle_energy cleanly
    pos_ext = np.vstack([pos, np.zeros((1, dim))])
    for k in range(n_insertions):
        trial = gen.uniform(0.0, box_L, size=dim)
        du = lj_single_particle_energy(pos_ext, n_atoms, trial, box_L, rc=rc, shifted=shifted)
        if np.isfinite(du):
            log_weights[k] = -beta * du
    max_lw = float(np.max(log_weights))
    if not np.isfinite(max_lw):
        return float(np.inf)
    log_mean = max_lw + float(np.log(np.mean(np.exp(log_weights - max_lw))))
    return float(-T * log_mean)


def ising_2d_energy_mag(spins: np.ndarray, J: float = 1.0) -> tuple[float, float]:
    """Compute energy per spin and absolute magnetization per spin for a 2D periodic Ising lattice."""
    s = np.asarray(spins)
    if s.ndim != 2 or s.size == 0:
        raise ValueError("spins must be a non-empty 2D array.")
    nn_sum = np.roll(s, 1, axis=0) + np.roll(s, 1, axis=1)
    energy = -J * float(np.sum(s * nn_sum))
    n_sites = s.size
    return energy / n_sites, float(abs(np.mean(s)))


def ising_2d_metropolis_sweep(
    spins: np.ndarray,
    beta: float,
    rng: np.random.Generator,
    J: float = 1.0,
) -> np.ndarray:
    """Metropolis sweep on a 2D periodic Ising lattice (checkerboard for even Lx, Ly; random-order exact sweep otherwise)."""
    s = np.asarray(spins).copy()
    if s.ndim != 2 or s.size == 0:
        raise ValueError("spins must be a non-empty 2D array.")
    Lx, Ly = s.shape
    if Lx % 2 == 0 and Ly % 2 == 0:
        ii, jj = np.indices((Lx, Ly))
        for parity in (0, 1):
            mask = (ii + jj) % 2 == parity
            nn = np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)
            dE = 2.0 * J * s * nn
            accept = (dE <= 0.0) | (rng.random((Lx, Ly)) < np.exp(-beta * np.maximum(dE, 0.0)))
            flip = mask & accept
            s[flip] *= -1
        return s

    # Periodic lattice with an odd side is not bipartite: update single sites in random order to preserve detailed balance
    for idx in rng.permutation(Lx * Ly):
        i, j = divmod(int(idx), Ly)
        nn_sum = int(s[(i + 1) % Lx, j] + s[(i - 1) % Lx, j] + s[i, (j + 1) % Ly] + s[i, (j - 1) % Ly])
        dE = 2.0 * J * int(s[i, j]) * nn_sum
        if dE <= 0.0 or rng.random() < np.exp(-beta * dE):
            s[i, j] = -s[i, j]
    return s


def ising_2d_wolff_step(
    spins: np.ndarray,
    beta: float,
    rng: np.random.Generator,
    J: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Single Wolff (1989) cluster flip on a 2D periodic ferromagnetic Ising lattice."""
    s = np.asarray(spins).copy()
    if s.ndim != 2 or s.size == 0:
        raise ValueError("spins must be a non-empty 2D array.")
    if beta * J < 0.0:
        raise ValueError("Wolff cluster updates require ferromagnetic coupling (beta * J >= 0).")
    Lx, Ly = s.shape
    p_add = 1.0 - float(np.exp(-2.0 * beta * J))
    i0, j0 = int(rng.integers(0, Lx)), int(rng.integers(0, Ly))
    spin0 = int(s[i0, j0])

    visited = np.zeros((Lx, Ly), dtype=bool)
    visited[i0, j0] = True
    queue: deque[tuple[int, int]] = deque([(i0, j0)])
    cluster: list[tuple[int, int]] = [(i0, j0)]

    while queue:
        ci, cj = queue.popleft()
        for ni, nj in (((ci + 1) % Lx, cj), ((ci - 1) % Lx, cj), (ci, (cj + 1) % Ly), (ci, (cj - 1) % Ly)):
            if not visited[ni, nj] and int(s[ni, nj]) == spin0:
                if rng.random() < p_add:
                    visited[ni, nj] = True
                    queue.append((ni, nj))
                    cluster.append((ni, nj))

    for ci, cj in cluster:
        s[ci, cj] = -spin0
    return s, len(cluster)
