# Final Pre-Submission Sign-Off Checklist — Paper III (`he2e-iii-entanglement`)

**Manuscript Title:** *Laser Control and Physical Origin of Full-Dimensional Two-Electron Entanglement in Strong-Field Helium*  
**Authors:** Rui Zhu and Marcelo F. Ciappina  
**Target Journal:** *Physical Review Letters* (Main Letter + Supplemental Material)  
**Repository & Branch:** `/home/marcelo-group/Desktop/he2e-iii-entanglement` (`swarm/zerg-referee-p3`, verified commits `4db5503` [manuscript/SM/figures/response] and `8f2f3af` [formal proofs & audit gates])  
**Final Referee Verdict:** **UNANIMOUS ACCEPT / PUBLISH AS IS**
- **Referee A (`@ref-p3-qi`, Quantum Information & Identical-Fermion Entanglement):** Round 1 Major Revision (`paper/review_round_1_qi.md`) $\to$ Round 2 **Accept / Publish As Is** (`paper/review_round_2_qi.md`)
- **Referee B (`@ref-p3-amo`, Strong-Field AMO & Full-Dimensional 6D TDSE):** Round 1 Major Revision (`paper/review_round_1_amo.md`) $\to$ Round 2 **Accept / Publish As-Is** (`paper/review_round_2_amo.md`, board `#47` `P3_REF_AMO_ACCEPT`)
- **Formal & Numerical Auditor (`@p3-formal`):** Final Audit **PASS** (board `#45`)

---

## 1. Manuscript Compilation, APS PRL Length Budget & Visual PDF Verification

| Check | Status | Verified Metric |
| :--- | :---: | :--- |
| `paper/manuscript_prl.pdf` compilation (`pdflatex` + `bibtex`) | **PASS** | 7 pages, `0` LaTeX errors, `0` undefined refs/cites, `0` Overfull `\hbox` |
| `paper/supplemental_prl.pdf` compilation (`pdflatex` + `bibtex`) | **PASS** | 9 pages, `0` LaTeX errors, `0` undefined refs/cites, `0` Overfull `\hbox` |
| Official APS PRL Word-Equivalent Budget ($\le 3{,}750$) | **PASS** | **`3,361 / 3,750`** (`texcount` body+captions `1,827` + 2-col figs `1,239` + Table I `247` + eqs `48`; **389 words headroom**) |
| Conservative Regex PRL Word-Equivalent Budget ($\le 3{,}750$) | **PASS** | **`3,700 / 3,750`** (`prose=2,288`, `caps=438`, `figs=679`, `tab=247`, `eqs=48`) |
| Deterministic PRL Quality Gate (`scripts/verify_prl_quality.py`) | **PASS** | **`51 / 51 PASS, 0 FAILED`** |
| Monotonic Citation Order (Main Text & SM) | **PASS** | Main: `Eq. (1)->(2)->(3)`, `Fig. 1->2->3`, subpanels `(a)->(b)->(c)->(d)`, `Table I`; SM: `Tables S1->S6`, `Figs. S1->S2` |
| Anti-Slop & Plain-Physics Hygiene | **PASS** | `0` forbidden CLI/code/MPI/Lean tokens, `0` dangling trailing `×`/`\times`, `DATA AVAILABILITY` & `Acknowledgments` preserved verbatim |
| Visual Inspection of Compiled PDFs (`pdftoppm` 180 DPI) | **PASS** | All **16 / 16** rendered pages (`ms-1..7`, `supp-1..9`) visually inspected: `0` subplot titles, `0.00 pt` panel-letter drift, `15.0 pt` panel letters, `13.0 pt` axis labels, `11.5 pt` ticks, `10.0 pt` uniform exterior legends, `0` page overhang, `0` marker collisions (color-matched black-edged 293-ch stars in Fig. 2(b)) |

---

## 2. Three-Layer Numerical & Formal Verification Summary

| Verification Suite | Status | Coverage & Key Results |
| :--- | :---: | :--- |
| **Layer 1: Independent 6D Solver & Deep Numerics** (`audit_layer1_independent_6d.py`, `audit_swarm_p3_numerics.py`) | **PASS** | **`28 / 28 PASS`** (C++ Strang vs. Python RK4 6D + CAP `err_svn <= 4.06e-6`, `O(dt^2)` Richardson order `2.06–2.07`, C++ vs. Python full-matrix SVD `2.16e-14`, 4-rank MPI vs. 1-rank `6.10e-15`, forbidden $z$-parity `<= 9.95e-33`) |
| **Layer 2: Live-Parsed Half-ULP Raw-to-LaTeX Traceability** (`audit_layer2_paper3_raw_to_latex.py`) | **PASS** | **`783 / 783 PASS, 0 FAILED`** (100% live-parsed coverage across Main Table I [16 rows], SM Tables S1–S6, and all Main/SM prose values and ratios) |
| **Layer 3: Lean 4 v4.35.0 Formal Verification** (`formal/EntanglementModelProofs.lean`, `formal/EllipticalHHGProofs.lean`) | **PASS** | **`165 / 165` theorems PASS** (`140` in `EntanglementModelProofs.lean` [2,358 lines] + `25` in `EllipticalHHGProofs.lean`), pure `Init` kernel over $\mathbb{Q}[i]$ / $\mathbb{Q}$ / $\mathbb{Z}$, **`0 sorry`**, **`0` custom axioms** (`#print axioms`: only `[propext, Classical.choice, Quot.sound]`) |

---

## 3. Core Quantum-Information & Strong-Field AMO Controls Verified (`results/zerg_audit/p3_deep_controls.json`)

1. **Identical-Fermion Slater-Rank Foundations (QI-M1):**
   - Exact Takagi factorization of spin-singlet ($S=0$) helium into doubly occupied Kramers pairs $|\Psi_{\mathrm{tot}}\rangle = \sum_k\sqrt{\lambda_k}\,c_{\psi_k\uparrow}^\dagger c_{\psi_k\downarrow}^\dagger|0\rangle$, arbitrary-dimension all-$2\times 2$-minors identity $2S_{\mathrm{lin}} = N^{-2}\sum|C_{ij}C_{kl}-C_{il}C_{kj}|^2$, and 4-spin-orbital ($K=2$) Pfaffian concurrence $\mathrm{Pf}(W)=-\det C$, $\mathcal{C}_F^2=2S_{\mathrm{lin}}$ machine-checked in Lean 4 (`Theorems 12a–12j`).
   - Across all 16 Table I driven runs, $\mathrm{Tr}[(\rho_1^{(\mathrm{so})})^2]=0.4930\text{--}0.4573 < 1/2$ and $\mathcal{C}_F=0.1674\text{--}0.4132$ (static $\mathrm{He}(1^1S)$ $l_{\max}=5$: $\mathrm{Tr}[(\rho_1^{(\mathrm{so})})^2]=0.49207$, $\mathcal{C}_F=0.1781$), certifying strict Slater rank $R_S\ge 2$.
2. **All-Time Local-Unitary Gauge Invariance & Matched-Timestamp LG/VG Convergence (QI-M2, AMO-B1):**
   - Arbitrary-dimension $\mathbb{Q}[i]$ proof of $\rho_1'=U_1\rho_1 U_1^\dagger$ and $\mathrm{Tr}[(\rho_1')^k]=\mathrm{Tr}[\rho_1^k]$ ($\forall k\in\mathbb{N}$) under $C'=U_1 C U_2^T$ (`Theorems 11a–11e`).
   - Complete-basis 1D+1D two-electron helium at $400\,\mathrm{nm}, I_{15}=0.90$ ($|\bm{A}|_{\max}=1.20\,\mathrm{a.u.}$): $\max_t|\Delta S_{\mathrm{vN}}^{\mathrm{LG}}-\Delta S_{\mathrm{vN}}^{\mathrm{VG}}|=4.23\times 10^{-11}$, $\max_t|\Delta S_{\mathrm{lin}}|=1.87\times 10^{-11}$, $\max_t|\Delta\lambda_k|=9.83\times 10^{-12}$.
   - Controlled 6D matched-grid flat-top ladder ($l_{\max}=1\to 3, L_{\max}=2l_{\max}$, Table S4 & Fig. S2(b)): $|\Delta S_{\mathrm{vN}}^{\mathrm{LG}}-\Delta S_{\mathrm{vN}}^{\mathrm{VG}}|$ collapses **$123$-fold** at E-crest ($2.00\,T_0$: $0.34\%$ match), **$26$-fold** at A-crest ($1.75\,T_0$), and **$44$-fold** post-pulse ($3.00\,T_0$), while $L_{\max}=4\to 6$ eliminates the $V_{ee}=0$ A-crest non-local truncation floor from $9.36\times 10^{-7}$ down to $<4.8\times 10^{-13}$. Complete 10-run matched-timestamp Table S3 accounts for all checkpoint-cadence and $(3,4)$ truncation effects in Table I.
3. **CAP-Free Giant-Box Global Entanglement & SLOCC Conditioning Bounds (QI-M3):**
   - Machine-checked three-mode selective continuum-absorption law $p_1^{\mathrm{cond}}=(p_1-\Delta N)/(1-\Delta N)\le p_1$ and dimension-independent two-sided envelope $N S_{\mathrm{lin}}(\rho_{\mathrm{in}})\le S_{\mathrm{lin}}(\rho_{\mathrm{glob}})\le S_{\mathrm{lin}}(\rho_{\mathrm{in}})+(1-N^2)[1-S_{\mathrm{lin}}(\rho_{\mathrm{in}})]$ (`Theorems 14a–14e`).
   - Converged 1D+1D helium control ($I_{15}=1.30$, Table S5 & Fig. S2(a)): reflection-free giant box ($X_{\max}=240\,\mathrm{a.u.}, N(T_p)=1.000000$) vs. CAP-active ($X_{\max}=120\,\mathrm{a.u.}, N(T_p)=0.7557$, $24.43\%$ loss) confirms $91.7\%\text{--}97.1\%$ mid-pulse conditional retention at $2.5\%\text{--}5.2\%$ loss and proves that global post-pulse entanglement persists on a high plateau ($S_{\mathrm{vN}}^{\mathrm{glob}}=0.7162$, $99.0\%$ of peak; $S_{\mathrm{lin}}^{\mathrm{glob}}=0.2619$, $95.9\%$ of peak) inside the proved envelope $[0.1226, 0.5216]$.
4. **Ab Initio Core Overlap $s_0$, Dynamic Schmidt Spectra, Full-Rank SVD & Angular Bounds (QI-M4, QI-m1/m2, AMO-B2/B3/B4):**
   - Exact fourth-order finite-difference radial overlap $s_0=\langle\phi_{\mathrm{He},0}|\phi_{\mathrm{He}^+,1s}\rangle = 0.98360$ ($\Delta r=0.10\,\mathrm{a.u.}, l_{\max}=5$) and $0.98348$ ($\Delta r=0.16\,\mathrm{a.u.}, l_{\max}=4$); in-situ $\mathrm{He}^+$ core projection yields $99.0\%\text{--}99.8\%$ $1s$ ($s_{\mathrm{in\text{-}situ}}=0.981\text{--}0.983$) at $I_{15}=0.90$ and $93.69\%$ $1s$ + $2.59\%$ $2s$ + $2.16\%$ $2p$ ($4.75\%$ shake-up, $s_{\mathrm{in\text{-}situ}}=0.9393$) at $I_{15}=2.00$. Neutral-depletion-corrected $\Delta S_{\mathrm{vN}}^{\mathrm{corr}}(t)$ collapses **100% of all plotted ionization-peak points** strictly inside $s\in[0.940, 0.987]$ in Fig. 3(a).
   - Dynamic full-rank SVD audit ($N_r=140$ 3D LG, $N_r=100$ 6D VG, Table S2): $99.99843\%\text{--}100.00000\%$ trace captured ($\varepsilon_{\mathrm{tr}}\le 1.57\times 10^{-5}$, Fannes–Audenaert tail bound $\le 3.02\times 10^{-4}\,\mathrm{nats}$, $\le 0.311\%$ relative $S_{\mathrm{vN}}$ error).
   - High-intensity angular bounds (Table S4): 3D SAE $l_{\max}=4\text{--}16$ ($-14.5\%$ at $l_{\max}=4$ vs. $l_{\max}=16$, $\le 0.5\%$ by $l_{\max}=12$) + compact 3-cycle 2e $I_{15}=2.00$ $52\to 88$-channel LG ($+1.8\%$ $\Delta S_{\mathrm{vN}}^{\mathrm{pk}}$, $-2.2\%$ $\Delta S_{\mathrm{lin}}^{\mathrm{pk}}$), bounding the $l_{\max}=4$ $I_{15}=2.00$ benchmark uncertainty to $\sim 15\%\text{--}20\%$.
   - Matched-intensity 1D+1D vs. 3D+3D benchmark across $I_{15}=0.90, 1.50, 2.00$ (Fig. 3(b), Table S6): 1D overestimates peak $S_{\mathrm{lin}}$ by factors of $5.36\text{--}9.25$ and post-pulse $S_{\mathrm{lin}}(T_p)$ by factors of $3.94\text{--}11.44$.

---

## 4. Citation Integrity & `[VERIFY_REF]` Audit

- **Main Text Citations (`manuscript_prl.bbl`):** **34 / 34 entries verified** (33 journal articles + `@misc{SM}`; all authors, titles, volumes, pages/article IDs, years, and DOIs cross-checked against Crossref/publisher records, including newly added `Grobe1994JPB` [`10.1088/0953-4075/27/16/001`], `Schliemann2001PRA` [`10.1103/PhysRevA.64.022303`], `Eckert2002AnnPhys` [`10.1006/aphy.2002.6268`], `Ghirardi2004PRA` [`10.1103/PhysRevA.70.012109`], and `Laurell2025NatPhot` [`10.1038/s41566-024-01607-8`], as well as `Wang2026NatPhot` [`10.1038/s41566-026-01976-2`]).
- **Supplemental Material Citations (`supplemental_prl.bbl`):** **14 / 14 entries verified**.
- **Unverified / `[VERIFY_REF]` Items:** **`NONE` (`0` unverified citations).**
