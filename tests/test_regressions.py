"""Regression tests for audited physics, numerical, and input-validation fixes in molecular_simulations_1_foundations."""

from __future__ import annotations

import warnings
import numpy as np
import pytest

import molecular_simulations_1_foundations as ms
from molecular_simulations_1_foundations import reference as ref


def test_ising_odd_lattice_preserves_detailed_balance() -> None:
    """C1: Odd-L periodic Ising Metropolis must match Wolff (not break bipartiteness)."""
    rng_m = np.random.default_rng(101)
    rng_w = np.random.default_rng(202)
    beta = 0.44
    s_m = np.ones((5, 5), dtype=int)
    s_w = np.ones((5, 5), dtype=int)
    e_m, e_w = [], []
    for step in range(10000):
        s_m = ms.ising_2d_metropolis_sweep(s_m, beta, rng_m)
        s_w, _ = ms.ising_2d_wolff_step(s_w, beta, rng_w)
        if step >= 1500:
            e_m.append(ms.ising_2d_energy_mag(s_m)[0])
            e_w.append(ms.ising_2d_energy_mag(s_w)[0])
    assert np.isclose(np.mean(e_m), np.mean(e_w), atol=0.05)

    # Rectangular lattice & J parameter support
    rect = np.ones((4, 6), dtype=int)
    s_r = ms.ising_2d_metropolis_sweep(rect, beta=0.4, rng=rng_m, J=1.5)
    s_rw, c_sz = ms.ising_2d_wolff_step(s_r, beta=0.4, rng=rng_w, J=1.5)
    assert s_r.shape == (4, 6) and s_rw.shape == (4, 6) and c_sz >= 1
    with pytest.raises(ValueError):
        ms.ising_2d_wolff_step(rect, beta=0.4, rng=rng_w, J=-1.0)


def test_bussi_csvr_1dof_signed_sampling() -> None:
    """C2: 1-DOF Bussi CSVR must include Eq. (A8) sign flips so <v> == 0 and <v^2> == T."""
    rng = np.random.default_rng(7)
    v = np.array([[1.0]])
    samples = []
    for _ in range(8000):
        v = ms.bussi_csvr_thermostat(v, T_target=1.0, dt=0.1, tau_T=0.5, rng=rng)
        samples.append(float(v[0, 0]))
    arr = np.array(samples[500:])
    assert 0.35 < float(np.mean(arr < 0.0)) < 0.65
    assert abs(float(np.mean(arr))) < 0.15
    assert np.isclose(float(np.mean(arr**2)), 1.0, rtol=0.15)


def test_verlet_neighbor_list_rebuilds_on_box_change_and_shape_change() -> None:
    """C3: VerletNeighborList must invalidate when box_L (NPT) or atom count changes."""
    pos = np.array([[0.1, 0.0, 0.0], [7.7, 0.0, 0.0]])  # MIC dist at L=10 is 2.40 > rv=2.35
    vnl = ms.VerletNeighborList(rc=2.0, skin=0.35)
    _, u0, _ = vnl.forces(pos, box_L=10.0)
    assert u0 == 0.0 and vnl.n_rebuilds == 1

    # Shrink box_L to 9.5 -> MIC dist becomes 1.90 < rc=2.0 without moving coordinates
    f_v, u_v, w_v = vnl.forces(pos, box_L=9.5)
    f_r, u_r, w_r = ms.lj_forces_all_pairs(pos, box_L=9.5, rc=2.0)
    assert vnl.n_rebuilds == 2
    assert np.allclose(f_v, f_r, atol=1e-13)
    assert np.isclose(u_v, u_r, rtol=1e-13) and np.isclose(w_v, w_r, rtol=1e-13)

    # Atom-count change triggers rebuild
    pos3 = np.vstack([pos, [[4.5, 4.5, 4.5]]])
    vnl.forces(pos3, box_L=9.5)
    assert vnl.n_rebuilds == 3


def test_second_virial_tail_and_truncated_mode() -> None:
    """H1: second_virial_lj_numerical recovers exact Boyle T* = 3.417928 and supports truncated rc."""
    assert abs(ref.second_virial_lj_numerical(3.417928)) < 1e-4
    b2_inf = ref.second_virial_lj_numerical(2.0)
    b2_cut = ref.second_virial_lj_numerical(2.0, rc=2.5, shifted=False)
    u_tail_unit, _ = ms.lj_tail_corrections(1.0, rc=2.5)
    # 2*T*(B2_inf - B2_cut) ~= 2 * u_tail / rho for unshifted LJ
    assert np.isclose(2.0 * 2.0 * (b2_inf - b2_cut), 2.0 * u_tail_unit, rtol=5e-3)


def test_overlap_single_particle_energy_returns_inf_without_warnings() -> None:
    """H5: Exact overlap returns +inf cleanly (no NaN or RuntimeWarning)."""
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        u_ov = ms.lj_single_particle_energy(pos, 1, np.array([0.0, 0.0, 0.0]), box_L=10.0)
    assert u_ov == np.inf
    assert len(caught) == 0


def test_potentials_mic_guard_and_2d_stress_shape() -> None:
    """H5: MIC rc <= box_L/2 guard and dimension-consistent zero stress tensor."""
    pos_2d = np.array([[0.0, 0.0], [5.0, 5.0]])
    _, u, w, s_far = ms.lj_forces_all_pairs(pos_2d, box_L=10.0, rc=2.5, return_stress=True)
    assert u == 0.0 and w == 0.0 and s_far.shape == (2, 2)

    with pytest.raises(ValueError):
        ms.lj_forces_all_pairs(pos_2d, box_L=4.0, rc=2.5)
    with pytest.raises(ValueError):
        ms.lj_forces_cell_list(np.zeros((4, 3)), box_L=4.0, rc=2.5)


def test_thermostat_barostat_and_polymer_guards() -> None:
    """H5: Berendsen dt > tau_T, FENE bond rupture, Casassa/CABS scalar H, and lattice guards."""
    rng = np.random.default_rng(5)
    vel = ms.init_velocities(16, T_target=2.0, rng=rng)
    with pytest.raises(ValueError):
        ms.berendsen_thermostat(vel, T_target=1.0, dt=0.2, tau_T=0.1)

    with pytest.raises(ValueError):
        ms.fene_bond_forces(np.array([[0.0, 0.0, 0.0], [1.55, 0.0, 0.0]]), k_fene=30.0, R0=1.5)

    kc = ref.casassa_slit_partition_exact(2.0, 10.0)
    assert isinstance(kc, float) and 0.0 < kc < 1.0
    chains = ms.sample_freely_jointed_chains(50, 20, rng=rng)
    k_cabs_scalar = ms.cabs_slit_partition_coefficient(chains, 10.0)
    assert isinstance(k_cabs_scalar, float) and 0.0 <= k_cabs_scalar <= 1.0

    with pytest.raises(ValueError):
        ms.make_fcc_lattice(0, 0.8)
    with pytest.raises(ValueError):
        ms.make_sc_lattice(2, -0.5)
    with pytest.raises(ValueError):
        ms.init_velocities(4, -1.0, rng=rng)
    assert np.all(ms.init_velocities(4, 0.0, rng=rng) == 0.0)


def test_previously_untested_core_functions() -> None:
    """M2: Exercise run_nvt_mc, widom, berendsen_barostat_scale, andersen, nose_hoover_1d, compute_msd."""
    rng = np.random.default_rng(2026)

    # NVT-MC & Widom at low density
    pos, L = ms.make_fcc_lattice(3, rho=0.04)
    mc = ms.run_nvt_mc(pos, L, T=2.0, n_sweeps=15, max_disp=0.4, rc=2.5, shifted=False, rng=rng)
    assert 0.5 < mc["acceptance"] <= 1.0
    mu_ex = ms.widom_excess_chemical_potential(mc["pos"], L, T=2.0, n_insertions=200, rc=2.5, shifted=False, rng=rng)
    assert np.isfinite(mu_ex)

    # Berendsen barostat expands box when P_curr > P_target and contracts when P_curr < P_target
    _, L_exp = ms.berendsen_barostat_scale(pos, L, P_curr=2.0, P_target=1.0, dt=0.01, tau_P=0.2, kappa_T=0.1)
    _, L_con = ms.berendsen_barostat_scale(pos, L, P_curr=0.5, P_target=1.0, dt=0.01, tau_P=0.2, kappa_T=0.1)
    assert L_exp > L and L_con < L

    # Andersen thermostat preserves Maxwell-Boltzmann temperature
    v_a = ms.init_velocities(300, T_target=1.5, rng=rng)
    for _ in range(50):
        v_a = ms.andersen_thermostat(v_a, T_target=1.5, dt=0.01, nu=20.0, rng=rng)
    _, T_a = ms.kinetic_energy_and_temp(v_a, remove_com_dof=False)
    assert np.isclose(T_a, 1.5, rtol=0.15)

    # Single Nosé-Hoover conserved extended Hamiltonian H_NH
    x, v, z, eta = 1.0, 0.5, 0.0, 0.0
    dt = 0.005
    H_vals = []
    for _ in range(1000):
        z_prev = z
        x, v, z = ms.nose_hoover_1d_step(x, v, z, dt, T_target=1.0, Q=1.0, force_1d=lambda q: -q)
        eta += 0.5 * dt * (z_prev + z)
        H_vals.append(0.5 * v * v + 0.5 * x * x + 0.5 * z * z + eta)
    assert float(np.ptp(H_vals)) < 1e-4

    # compute_msd exact ballistic linear drift: r(t) = v0 * t -> MSD(t) = |v0|^2 * t^2
    t = np.arange(10, dtype=float)[:, None, None]
    traj = t * np.array([[[1.0, 2.0, 2.0]]])  # |v|^2 = 9
    msd = ms.compute_msd(traj)
    assert np.allclose(msd, 9.0 * (np.arange(10, dtype=float) ** 2), rtol=1e-13)


def test_galilean_invariance_under_com_drift() -> None:
    """Thermodynamic temperature and CSVR/Berendsen rescaling must be invariant to COM velocity drift."""
    rng = np.random.default_rng(42)
    vel0 = ms.init_velocities(64, T_target=1.4, rng=rng, exact_T=True)
    drift = np.array([[15.0, -8.0, 22.0]])
    vel_drifted = vel0 + drift

    ke0, T0 = ms.kinetic_energy_and_temp(vel0, remove_com_dof=True)
    ke_d, T_d = ms.kinetic_energy_and_temp(vel_drifted, remove_com_dof=True)
    assert np.isclose(ke0, ke_d, rtol=1e-13)
    assert np.isclose(T0, 1.4, rtol=1e-13) and np.isclose(T_d, 1.4, rtol=1e-13)

    v_ber = ms.berendsen_thermostat(vel_drifted, T_target=1.0, dt=0.02, tau_T=0.1, remove_com_dof=True)
    assert np.allclose(np.mean(v_ber, axis=0), drift[0], atol=1e-13)

    v_csvr = ms.bussi_csvr_thermostat(vel_drifted, T_target=1.0, dt=0.02, tau_T=0.1, rng=rng, remove_com_dof=True)
    assert np.allclose(np.mean(v_csvr, axis=0), drift[0], atol=1e-13)


def test_neighbor_overlap_guards_and_widom_log_sum_exp() -> None:
    """Zero-distance overlaps in cell/Verlet lists raise ValueError; Widom avoids overflow at low T."""
    # Intra-cell overlap (n_cells >= 3 since L=10, rc=2 -> n_cells=5)
    pos_ov = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [5.0, 5.0, 5.0], [8.0, 8.0, 8.0]])
    with pytest.raises(ValueError, match="Overlapping"):
        ms.lj_forces_cell_list(pos_ov, box_L=10.0, rc=2.0)

    # Inter-cell periodic image overlap across cell boundary
    pos_img = np.array([[0.0, 1.0, 1.0], [10.0, 1.0, 1.0], [5.0, 5.0, 5.0]])
    with pytest.raises(ValueError, match="Overlapping"):
        ms.lj_forces_cell_list(pos_img, box_L=10.0, rc=2.0)

    vnl = ms.VerletNeighborList(rc=2.0, skin=0.35)
    with pytest.raises(ValueError, match="Overlapping"):
        vnl.forces(pos_ov, box_L=10.0)

    # Widom low-temperature overflow check (T = 0.001, attractive LJ shell -> -beta*dU ~ +1000)
    pos_single = np.array([[5.0, 5.0, 5.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mu_low_t = ms.widom_excess_chemical_potential(
            pos_single,
            box_L=10.0,
            T=0.001,
            n_insertions=400,
            rc=2.5,
            shifted=False,
            rng=np.random.default_rng(19),
        )
    assert np.isfinite(mu_low_t) and mu_low_t < 0.0
    assert len(caught) == 0

    with pytest.raises(ValueError):
        ms.compute_rdf(np.zeros((2, 4, 3)), box_L=10.0, r_max=-1.0)
    with pytest.raises(ValueError):
        ms.flyvbjerg_petersen_block_errors(np.zeros((16, 2)))
    with pytest.raises(ValueError):
        ms.build_cell_list(np.zeros((4, 2)), box_L=10.0, rc=2.0)
