# Changelog

All notable changes to `molecular-simulations-1-foundations` are documented in this file.

## [0.2.2] - 2026-12-09

### Fixed
- Fixed 6 percentage cells in the `README.md` verification table (`< 5%`, `< 8%`, `< 10%`, `< 6%`, `< 12%`, `< 5%`) and 5 inline percentages in notebooks where CommonMark unescaping of `\%` inside `$...$` caused GitHub's MathJax renderer to strip `%` as a LaTeX comment.
- Fixed unrendered inline math `Metropolis/Wolff/$\mu VT$` on GitHub `README.md` (and `Gamma/$\chi^2$` in Chapter 5) caused by `/` immediately preceding an opening `$` delimiter.
- Removed redundant manual `\tag{...}` labels from chapter display equations that produced duplicate equation numbers (`(7.1) (1)`) alongside Jupyter Book 2 (`mystmd`) automatic equation numbering.
- Updated `MIT` and `CC BY 4.0` links in `docs/intro.md` to point to readable GitHub pages instead of raw `_public/` file downloads, and added permanent Markdown math-rendering hygiene guards to `tests/test_notebooks.py`.

## [0.2.1] - 2026-12-09

### Fixed
- Fixed the `minimal-wheel` CI job in `.github/workflows/tests.yml` (which previously triggered a minimum-image cutoff check with `n_cells=2` at $r_c = 2.0\sigma$) by testing a 108-atom FCC box (`n_cells=3`, $L/2 = 2.565\sigma > r_c$) inside an isolated virtual environment, and lazy-loaded `.plotting` in `molecular_simulations_1_foundations/__init__.py`.
- Restored Galilean invariance under nonzero center-of-mass drift (`remove_com_dof=True`) in `kinetic_energy_and_temp`, `berendsen_thermostat`, and `bussi_csvr_thermostat` by subtracting $\mathbf{v}_{\mathrm{cm}}$ before evaluating thermal kinetic energy and rescaling peculiar velocities.
- Added explicit zero-distance particle-overlap (`r == 0`) `ValueError` guards in `lj_forces_cell_list` and `VerletNeighborList.forces` matching `lj_forces_all_pairs`, and input-validation guards in `build_cell_list`, `compute_rdf` (`r_max > 0`), and `flyvbjerg_petersen_block_errors` (1D series).
- Replaced raw Boltzmann summation in `widom_excess_chemical_potential` with an exact log-sum-exp estimator to prevent floating-point overflow at low temperature and clamping bias at high density.
- Updated `panel_label` in `plotting.py` to prefix titled subplot headings rather than drawing inside the upper-left data region where curves pass, fixed a residual `es.ARGON` code-span alias in Chapter 16 and Solution 16 Markdown, and standardized `μVT-MC` notation in Chapters 9–10.

## [0.2.0] - 2026-12-09

### Changed
- Renamed the repository and distribution to `molecular-simulations-1-foundations` and the companion pure-NumPy Python package to `molecular_simulations_1_foundations` (`import molecular_simulations_1_foundations as ms`).
- Framed the book as **Molecular simulations in Python. Volume I: Foundations**, establishing the foundation volume for the planned multi-volume series (*Volume II: Applied* and *Volume III: Advanced*).
- Updated all 32 executed notebooks (`16` chapters + `16` worked solutions) with Colab-ready setup cells and refreshed outputs, updated author metadata (`wangyanwei@gmail.com`, NU Researcher Profile, `School of Engineering, Nazarbayev University`), grouped appendix pages under *Appendices* in `myst.yml`, and hardened GitHub Actions CI with a minimal NumPy-only wheel verification job and gated GitHub Pages deployment.

## [0.1.0] - 2026-11-19

### Added
- Complete 16-chapter open book of executed Jupyter notebooks (`notebooks/part1_nve_md/` through `notebooks/part4_transport_lammps/`).
- Complete 16-chapter executed exercise solution notebooks (`solutions/part1_nve_md/` through `solutions/part4_transport_lammps/`).
- Core pure-NumPy Python package (`units`, `lattices`, `potentials`, `neighbors`, `integrators`, `analysis`, `montecarlo`, `polymers`, `plotting`, `reference`).
- Automated verification suite (`tests/reference_checks.py`, `tests/test_reference_checks.py`, `tests/test_book.py`, `tests/test_validation.py`).
- Jupyter Book 2 (`myst.yml`) configuration, documentation (`docs/intro.md`, `docs/notation.md`, `docs/references.md`), gallery extraction script (`scripts/make_readme_gallery.py`), and crystal-melting / $g(r)$ animation script (`scripts/make_readme_md_animation.py`).
