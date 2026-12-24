# he2e-iii-entanglement

**Full-Dimensional Two-Electron Quantum Entanglement in Strong-Field Helium** — dedicated *Physical Review Letters* (PRL + Supplemental Material) workspace unifying the full-dimensional (3D+3D linear-polarization & 6D elliptical-polarization) two-electron quantum entanglement results split out from Paper I (`he2e-i-linear-der`) and Paper II (`he2e-ii-elliptical-der`).

---

## Key Physics Highlights

| Static He Benchmark (vs. Hylleraas) | Linear Intensity Control ($I=0.90\to 2.00$) | Elliptical Switch ($\varepsilon=0\to 0.50$) | Physical Mechanism |
| :---: | :---: | :---: | :---: |
| **`0.0846 bits` / `0.01586`** (`<0.4%` vs. Kościk & Okopińska 2014; `0.05%` at $l_{\max}=3$) | **`3.55-fold` $S_{\mathrm{vN}}$ / `5.23-fold` $S_{\mathrm{lin}}$** surge | DER drops **`>10⁴`**, $P_{\mathrm{II}}$ drops **`220`**, yet $\Delta S_{\mathrm{vN}}, \Delta S_{\mathrm{lin}}$ stay **`67%–75%`** resilient | **Coulomb-blockaded single ionization + $\mathrm{He}^+$ core relaxation** ($S_{\mathrm{lin}}=2(1-s^2)p_1(1-p_1)+p_1^2/2$) |

- **Static vs. Dynamical Role of Angular Correlation ($k\ge 1$)**: Exact ground-state Schmidt decomposition ($\lambda_{1s}=0.9920$, $\lambda_{2s}=0.00370$, $\lambda_{2p}=3\times 0.00128$, $\lambda_{3d}=5\times 3.27\times 10^{-5}$) shows $k\ge 1$ angular repulsion supplies **half** of static helium entanglement, whereas disabling $k\ge 1$ ($K_{\max}=0$) *increases* laser-driven entanglement gain $\Delta S_{\mathrm{vN}}$ by `1.45-fold`, tracking its higher single ionization.
- **Exact Conventions & Conditional-Norm Transparency**: Explicitly reports both spatial von Neumann entropy $S_{\mathrm{vN}}$ (nats & base-2 bits, noting the $+\ln 2$ spin-singlet offset) and 3D linear entropy $S_{\mathrm{lin}} = 1 - \mathrm{Tr}[\rho_1^2]$ (purity), together with surviving norm $N(t)$ and CAP absorption diagnostics.

---

## Repository Map

| Module | What It Contains |
| :--- | :--- |
| [`paper/`](paper/) | PRL Main Text (`manuscript_prl.tex`), Supplemental Material (`supplemental_prl.tex`), verified bibliography (`refs_prl.bib`), compiled PDFs, and vector figures (`paper/figures/`). |
| [`scripts/`](scripts/) | Unified figure & metrics generator (`make_paper3_entanglement_figures.py`), deterministic quality gate (`verify_prl_quality.py`), Layer 1 (`audit_layer1_independent_6d.py`), Layer 2 (`audit_layer2_paper3_raw_to_latex.py`, 306/306 raw-to-LaTeX), and RDM/Schmidt cross-verification (`audit_swarm_p3_numerics.py`) suites, and LineShine launchers. |
| [`results/`](results/) | Archived static helium ground-state Schmidt spectra (`static_he_schmidt/`), Paper 1 linear 3D+3D entanglement summaries (`linear_3d_entanglement/`), and Paper 2 6D elliptical JSON/CSV datasets (`lineshine_real/`). |
| [`src/`](src/) + [`include/`](include/) | Full 6D unitary velocity-gauge C++17 MPI+OpenMP two-electron TDSE solver (`qprop2e_ellip`) with exact $z$-parity RDM block-diagonalization and Schmidt eigensolver. |
| [`formal/`](formal/) | Lean 4 machine-checked proofs of exact 3-mode Coulomb-blockade/core-relaxation RDM identities (`EntanglementModelProofs.lean`) and 6D symmetry/parity blocking (`EllipticalHHGProofs.lean`). |

---

## Paper Figures → Exact Reproducible Script

| Figure | Description | Replot Command |
| :--- | :--- | :--- |
| **Fig. 1** (`fig1_static_schmidt_and_intensity.pdf`) | Static He benchmark vs. Hylleraas (2014), exact Schmidt spectrum & 3D linear $S_{\mathrm{vN}}(t)$ / $S_{\mathrm{lin}}(t)$ intensity ladder | `python3 scripts/make_paper3_entanglement_figures.py` |
| **Fig. 2** (`fig2_ellipticity_switch.pdf`) | 6D elliptical switch ($\varepsilon=0\to 0.50$ + 293-ch check): DER & $P_{\mathrm{II}}$ collapse vs. resilient $\Delta S_{\mathrm{vN}}$ & $\Delta S_{\mathrm{lin}}$ | `python3 scripts/make_paper3_entanglement_figures.py` |
| **Fig. 3** (`fig3_ionization_mechanism_and_dial.pdf`) | Universal 3-mode Coulomb-blockade + core-relaxation collapse onto $P_{\mathrm{BI}}^{\max}$ & 1D $\lambda_{ee}$ correlation dial / surviving norm | `python3 scripts/make_paper3_entanglement_figures.py` |
| **Fig. S1** (`figS1_convergence_and_norm.pdf`) | Multi-intensity 52/88/fine convergence, 6D VG $V_{ee}=0$ floor & surviving norm $N(t)$ trajectories | `python3 scripts/make_paper3_entanglement_figures.py` |

---

## Quick Start

```bash
# 1. Regenerate all 4 figures and audited summary JSON
python3 scripts/make_paper3_entanglement_figures.py

# 2. Compile Main Text + Supplemental Material and run the deterministic quality gate
(cd paper && pdflatex manuscript_prl && bibtex manuscript_prl && pdflatex manuscript_prl && pdflatex manuscript_prl && \
             pdflatex supplemental_prl && bibtex supplemental_prl && pdflatex supplemental_prl && pdflatex supplemental_prl)
python3 scripts/verify_prl_quality.py
```
