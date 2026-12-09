# Molecular simulations in Python. Volume I: Foundations

*Molecular dynamics and Monte Carlo simulation from scratch, with every algorithm written out in NumPy and checked against exact statistical mechanics and LAMMPS.*

This book — **Volume I (Foundations)** of the *Molecular Simulations in Python* series — teaches molecular dynamics (MD) and Monte Carlo (MC) simulation by building every core algorithm from scratch in plain Python and NumPy across **16 worked chapters** and **16 executed solution notebooks**, accompanied by a compact, pure-NumPy package (`molecular_simulations_1_foundations`).

Before writing a LAMMPS input script, an engineer or scientist should understand why Velocity Verlet conserves a shadow Hamiltonian while explicit Euler spirals outward, why a Berendsen thermostat suppresses kinetic-energy fluctuations while Bussi–Donadio–Parrinello (CSVR) and BAOAB Langevin sample the exact canonical ensemble, why a single Nosé–Hoover thermostat fails ergodicity on a harmonic oscillator, and how microscopic autocorrelation functions yield macroscopic diffusion and shear viscosity.

## Structure of Volume I

- **Part I — Foundations and microcanonical MD ($NVE$, Chapters 1–4):**
  Lennard-Jones and LJTS pair potentials, reduced units, periodic boundary conditions, Velocity Verlet time integration, $O(N)$ linked-cell and Verlet neighbor lists, radial distribution functions $g(r)$, virial pressure, and Flyvbjerg–Petersen block-error analysis.
- **Part II — Ensembles, thermostats, and barostats ($NVT$ & $NPT$, Chapters 5–8):**
  Berendsen vs Bussi CSVR, Andersen and BAOAB Langevin dynamics, Nosé–Hoover and Nosé–Hoover chains, and isotropic $NPT$ barostats.
- **Part III — Monte Carlo simulation and free energy (Chapters 9–12):**
  Metropolis $NVT$-MC, $NPT$-MC and Grand Canonical ($\mu VT$) simulation, the 2D Ising phase transition (Metropolis vs Wolff cluster flips), and Widom test-particle insertion / Thermodynamic Integration.
- **Part IV — Transport, polymers, and bridging to LAMMPS (Chapters 13–16):**
  Einstein MSD vs Green–Kubo VACF self-diffusion, Green–Kubo shear viscosity and Müller–Plathe RNEMD, Kremer–Grest FENE-WCA polymer chains and Casassa slit-pore partitioning, and a capstone validation benchmark against LAMMPS with Yeh–Hummer $1/L$ finite-size scaling.

## Planned series roadmap

- **Volume I: Foundations** (`molecular-simulations-1-foundations`, this book) — Pair potentials, symplectic $NVE$ integrators, $O(N)$ neighbor lists, canonical/isobaric thermostats and barostats, Metropolis, cluster, and $\mu VT$ Monte Carlo, Widom free energy, Green–Kubo/RNEMD transport, polymer chains, and LAMMPS parity.
- **Volume II: Applied** (`molecular-simulations-2-applied`, planned) — Multi-component and molecular fluids, rigid-body / SHAKE / RATTLE constraints, long-range electrostatics (Ewald / PPPM), all-atom and coarse-grained force fields, interfacial tension, and production workflows with LAMMPS.
- **Volume III: Advanced** (`molecular-simulations-3-advanced`, planned) — Rare-event and enhanced sampling (umbrella sampling, WHAM/MBAR, metadynamics, Wang–Landau, transition path sampling), nonequilibrium thermodynamic work relations, and machine-learned interatomic potentials.

## Author and licence

**Yanwei Wang**, School of Engineering, Nazarbayev University, Astana, Kazakhstan ([wangyanwei@gmail.com](mailto:wangyanwei@gmail.com), [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/), ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)). Code is licensed under [MIT](https://github.com/ktwyw/molecular-simulations-1-foundations/blob/main/LICENSE); text, figures, and notebook outputs are under [CC BY 4.0](https://github.com/ktwyw/molecular-simulations-1-foundations/blob/main/DATA_LICENSE.md). Source repository: [github.com/ktwyw/molecular-simulations-1-foundations](https://github.com/ktwyw/molecular-simulations-1-foundations).
