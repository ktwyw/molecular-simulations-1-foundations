#!/usr/bin/env python3
"""Generate docs/images/md_rdf_diffusion.gif showing FCC crystal melting and live g(r) evolution."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import molecular_simulations_1_foundations as ms
from molecular_simulations_1_foundations.plotting import panel_label, use_style


def main() -> None:
    use_style()
    rng = np.random.default_rng(7)
    pos, L_box = ms.make_fcc_lattice(3, rho=0.80)
    vel = ms.init_velocities(len(pos), 2.2, rng=rng)
    f_fn = lambda p, L: ms.lj_forces_all_pairs(p, L, rc=2.5, shifted=True)
    forces, u_pot, _ = f_fn(pos, L_box)

    dt = 0.005
    n_frames = 28
    steps_per_frame = 8
    pos_frames: list[np.ndarray] = []
    rdf_frames: list[tuple[np.ndarray, np.ndarray]] = []
    times: list[float] = []
    temps: list[float] = []

    for frame in range(n_frames):
        pos_frames.append(pos.copy())
        r_g, g_g = ms.compute_rdf(pos, L_box, n_bins=48)
        rdf_frames.append((r_g, g_g))
        times.append(frame * steps_per_frame * dt)
        _, T_i = ms.kinetic_energy_and_temp(vel)
        temps.append(T_i)
        for _ in range(steps_per_frame):
            pos, vel, forces, u_pot, _, _ = ms.velocity_verlet_step(pos, vel, forces, dt, L_box, f_fn)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6), dpi=110)

    r0, g0 = rdf_frames[0]
    p0 = pos_frames[0]
    scat = ax1.scatter(p0[:, 0], p0[:, 1], c=p0[:, 2], cmap="viridis", s=34, alpha=0.85, edgecolors="k", linewidths=0.35, vmin=0.0, vmax=L_box)
    ax1.set_xlim(0.0, L_box); ax1.set_ylim(0.0, L_box); ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x$ [$\sigma$]"); ax1.set_ylabel(r"$y$ [$\sigma$]")
    title1 = ax1.set_title(rf"LJTS Crystal Melting ($t^* = 0.00$, $N = {len(pos)}$)")
    panel_label(ax1, "(a)")

    (line_g,) = ax2.plot(r0, g0, "C3-", lw=1.8, label=r"Instantaneous $g(r)$")
    ax2.axhline(1.0, color="0.4", ls="--", lw=1.0, label="Ideal gas ($g=1$)")
    ax2.set_xlim(0.5, 0.5 * L_box); ax2.set_ylim(0.0, 5.2)
    ax2.set_xlabel(r"Pair separation $r$ [$\sigma$]"); ax2.set_ylabel(r"$g(r)$ [-]")
    ax2.set_title("Live Radial Distribution Function")
    ax2.legend(loc="upper right")
    panel_label(ax2, "(b)")

    def update(idx: int):
        p = pos_frames[idx]
        r_cur, g_cur = rdf_frames[idx]
        scat.set_offsets(p[:, :2])
        scat.set_array(p[:, 2])
        line_g.set_data(r_cur, np.minimum(g_cur, 5.2))
        title1.set_text(rf"(a) LJTS Crystal Melting ($t^* = {times[idx]:.2f}$, $T^* = {temps[idx]:.2f}$)")
        return scat, line_g, title1

    out_path = ROOT / "docs" / "images" / "md_rdf_diffusion.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=n_frames, interval=180, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=6), dpi=120)
    plt.close(fig)
    print(f"Wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size} bytes, {n_frames} frames); final U/N = {u_pot/len(pos):.3f}")


if __name__ == "__main__":
    main()
