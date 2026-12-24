#!/usr/bin/env python3
"""
Unified publication figure & audited metrics generator for Paper 3 (PRL + SM):
  "Laser Control and Physical Origin of Full-Dimensional Two-Electron
   Quantum Entanglement in Strong-Field Helium"

Combines:
  - Linear-polarization 3D+3D TDSE entanglement datasets (I = 0.90, 1.50, 2.00 x 10^15 W/cm^2,
    52ch / 88ch / fine dr=0.128 / K_max=0 / V_ee=0) + 1D+1D continuous lambda_ee dial
  - Exact static He(1^1S) ground-state Schmidt decomposition (l_max = 0..5, dr = 0.10 a.u.)
    benchmarked against Koscik & Okopinska, Few-Body Syst. 55, 1151 (2014)
  - Elliptically polarized 6D velocity-gauge TDSE datasets (11-point eps = 0.00..0.50 scan,
    112ch Full / K_max=0 / V_ee=0 + 293ch basis-sensitivity check at eps = 0.00, 0.20)
  - Analytical 3-mode bipartite Coulomb-blockade + core-relaxation Schmidt model

Outputs:
  - paper/figures/fig1_static_schmidt_and_intensity.{pdf,png}
  - paper/figures/fig2_ellipticity_switch.{pdf,png}
  - paper/figures/fig3_ionization_mechanism_and_dial.{pdf,png}
  - paper/figures/figS1_convergence_and_norm.{pdf,png}
  - paper/figures/paper3_entanglement_summary.json
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent.parent
RES_LIN = ROOT / "results" / "linear_3d_entanglement"
RES_SCH = ROOT / "results" / "static_he_schmidt"
RES_6D_112 = ROOT / "results" / "lineshine_real" / "6d_ellip_vel_112ch_I090"
RES_6D_293 = ROOT / "results" / "lineshine_real" / "6d_ellip_vel_293ch_I090"
FIG_DIR = ROOT / "paper" / "figures"

OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
EV_PER_AU = 27.211386245988
LN2 = math.log(2.0)

# Exact Hylleraas benchmarks for He(1^1S) from Koscik & Okopinska, Few-Body Syst. 55, 1151 (2014)
KOSCIK_SVN_BITS = 0.0849
KOSCIK_SVN_NATS = KOSCIK_SVN_BITS * LN2
KOSCIK_SLIN = 0.01592

C = {
    "navy": "#1e3a8a",
    "blue": "#0284c7",
    "teal": "#0d9488",
    "green": "#059669",
    "amber": "#d97706",
    "orange": "#ea580c",
    "red": "#dc2626",
    "purple": "#7c3aed",
    "slate": "#475569",
    "grey": "#94a3b8",
    "black": "#0f172a",
}

LEGEND_STYLE = dict(
    frameon=True,
    facecolor="#f8fafc",
    edgecolor="#cbd5e1",
    framealpha=0.98,
    fancybox=False,
)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 13.0,
        "axes.titlesize": 13.0,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 9.4,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4.8,
        "ytick.major.size": 4.8,
        "xtick.minor.size": 2.6,
        "ytick.minor.size": 2.6,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.minor.width": 0.70,
        "ytick.minor.width": 0.70,
        "lines.linewidth": 1.9,
        "savefig.pad_inches": 0.0,
    })


def load_csv(path: Path) -> Dict[str, np.ndarray]:
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) > 3:
        t0, t1 = float(rows[0]["t"]), float(rows[1]["t"])
        tm2, tm1 = float(rows[-2]["t"]), float(rows[-1]["t"])
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            rows = rows[:-1]
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


def extract_trace_metrics(path: Path) -> dict:
    d = load_csv(path)
    t = d["t"]
    m = d["s_vn"] > -0.5
    tv = t[m] / T0_400
    sv = np.maximum(d["s_vn"][m], 0.0)
    sl = np.maximum(d["s_lin"][m], 0.0)
    pu = d["purity"][m]
    norm = d["norm"]
    pbi = d["p_bi"]
    pii = d["p_ii"]
    pbi_ck = pbi[m]
    ipbi_ck = int(np.argmax(pbi_ck))
    # For 6D 112ch (29 ckpts), 4.06 T0 is Stark crest and 5.22 T0 is ionization peak (argmax pbi_ck)
    i406 = int(np.argmin(np.abs(tv - 4.06)))
    return {
        "t_cyc_full": t / T0_400,
        "t_cyc": tv,
        "s_vn": sv,
        "s_lin": sl,
        "purity": pu,
        "norm": norm,
        "p_bi": pbi,
        "p_bi_ck": pbi_ck,
        "p_ii": pii,
        "norm_end": float(norm[-1]),
        "ion_loss": float(1.0 - norm[-1]),
        "s_vn_0": float(sv[0]),
        "s_vn_peak": float(sv.max()),
        "s_vn_end": float(sv[-1]),
        "d_s_vn": float(sv.max() - sv[0]),
        "s_lin_0": float(sl[0]),
        "s_lin_peak": float(sl.max()),
        "s_lin_end": float(sl[-1]),
        "d_s_lin": float(sl.max() - sl[0]),
        "p_bi_max": float(pbi.max()),
        "p_ii_max": float(pii.max()),
        "p_ii_post1_max": float(pii[t >= T0_400].max()),
        "t_peak_cyc": float(tv[int(np.argmax(sv))]),
        "t_ion_cyc": float(tv[ipbi_ck]),
        "p_bi_at_ion": float(pbi_ck[ipbi_ck]),
        "d_s_vn_ion": float(sv[ipbi_ck] - sv[0]),
        "d_s_lin_ion": float(sl[ipbi_ck] - sl[0]),
        "t_crest_cyc": float(tv[i406]),
        "p_bi_at_crest": float(pbi_ck[i406]),
        "d_s_vn_crest": float(sv[i406] - sv[0]),
        "d_s_lin_crest": float(sl[i406] - sl[0]),
    }


def hhg_der_yields_6d(path: Path) -> Tuple[float, float]:
    """Compute integrated (95-155 eV) and median (100-140 eV) DER yields from 6D Hann spectrum (matching Paper II)."""
    d = load_csv(path)
    t = d["t"]
    dt = float(t[1] - t[0])
    w = np.hanning(len(t))
    nfft = 1 << (len(t) - 1).bit_length()
    ax = (d["acc_x"] - float(np.mean(d["acc_x"]))) * w
    ay = (d["acc_y"] - float(np.mean(d["acc_y"]))) * w
    S0 = np.abs(np.fft.rfft(ax, n=nfft)) ** 2 + np.abs(np.fft.rfft(ay, n=nfft)) ** 2
    ev = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt) * EV_PER_AU
    m_int = (ev >= 95.0) & (ev <= 155.0)
    m_med = (ev >= 100.0) & (ev <= 140.0)
    return float(np.trapezoid(S0[m_int], ev[m_int])), float(np.median(S0[m_med]))


def analytical_3mode_entropy(p1: np.ndarray, s: float) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 3-mode bipartite single-ionization state:
      |Psi> = sqrt(1-p1)|g>|g> + sqrt(p1/2)(|phi_ion>|chi> + |chi>|phi_ion>),
    where |phi_ion> = s|g> + sqrt(1-s^2)|g_perp> models He^+ core relaxation + shake-up
    and double-continuum |chi>|chi> is suppressed by Coulomb blockade (Ip2 >> Ip1)."""
    svn_out = np.zeros_like(p1, dtype=float)
    slin_out = np.zeros_like(p1, dtype=float)
    sp = math.sqrt(max(1.0 - s * s, 0.0))
    for i, pv in enumerate(p1):
        c0 = math.sqrt(max(1.0 - float(pv), 0.0))
        c1 = math.sqrt(max(float(pv), 0.0) / 2.0)
        M = np.array([
            [c0, 0.0, c1 * s],
            [0.0, 0.0, c1 * sp],
            [c1 * s, c1 * sp, 0.0],
        ], dtype=float)
        ev = np.linalg.eigvalsh(M @ M.T)
        ev = ev[ev > 1e-15]
        svn_out[i] = -float(np.sum(ev * np.log(ev)))
        slin_out[i] = 1.0 - float(np.sum(ev * ev))
    return svn_out, slin_out


# ============================================================================
# FIGURE 1: Static He Benchmark, Exact Schmidt Spectrum & Linear Intensity Ladder
# ============================================================================
def make_fig1(lin_runs: dict, static_gs: list, schmidt_full: np.ndarray, schmidt_rad: np.ndarray) -> Path:
    fig = plt.figure(figsize=(10.0, 8.35))
    ax_a = fig.add_axes([0.095, 0.565, 0.355, 0.275])
    ax_b = fig.add_axes([0.585, 0.565, 0.375, 0.275])
    ax_c = fig.add_axes([0.095, 0.095, 0.375, 0.275])
    ax_d = fig.add_axes([0.585, 0.095, 0.375, 0.275])

    # ---- (a) Static He(1^1S) benchmark vs l_max (Koscik & Okopinska 2014) ----
    lm = np.array([r["lmax"] for r in static_gs], dtype=float)
    sv_bits = np.array([r["s_vn_bits"] for r in static_gs], dtype=float)
    sl_vals = np.array([r["s_lin"] for r in static_gs], dtype=float)

    h1, = ax_a.plot(lm, sv_bits, "o-", color=C["navy"], lw=2.0, ms=6.2, zorder=5,
                    label=r"$S_{\mathrm{vN}}$ (bits, left)")
    h2 = ax_a.axhline(KOSCIK_SVN_BITS, color=C["navy"], ls="--", lw=1.35, zorder=3,
                      label=r"Hylleraas $S_{\mathrm{vN}}$")
    ax_a.set_xlim(-0.3, 5.3)
    ax_a.set_ylim(0.030, 0.096)
    ax_a.set_xticks([0, 1, 2, 3, 4, 5])
    ax_a.set_xlabel(r"Angular cutoff $l_{\max}$", labelpad=3.5)
    ax_a.set_ylabel(r"Ground-state $S_{\mathrm{vN}}$ (bits)", color=C["navy"], labelpad=4.0)
    ax_a.tick_params(axis="y", colors=C["navy"])
    ax_a.tick_params(top=True)
    ax_a.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ax_ar = ax_a.twinx()
    h3, = ax_ar.plot(lm, sl_vals, "s--", color=C["red"], mfc="white", mew=1.5, lw=1.8, ms=5.8, zorder=4,
                     label=r"$S_{\mathrm{lin}}$ (right)")
    h4 = ax_ar.axhline(KOSCIK_SLIN, color=C["red"], ls=":", lw=1.45, zorder=2,
                       label=r"Hylleraas $S_{\mathrm{lin}}$")
    ax_ar.set_ylim(0.006, 0.0185)
    ax_ar.set_ylabel(r"Linear entropy $S_{\mathrm{lin}}$", color=C["red"], labelpad=4.0)
    ax_ar.tick_params(axis="y", colors=C["red"], direction="in")

    leg_a = ax_a.legend(
        [h1, h2, h3, h4],
        [r"$S_{\mathrm{vN}}$ (left)", r"Hylleraas $S_{\mathrm{vN}}$",
         r"$S_{\mathrm{lin}}$ (right)", r"Hylleraas $S_{\mathrm{lin}}$"],
        loc="lower left", bbox_to_anchor=(0.0, 1.055, 1.0, 0.24), mode="expand",
        ncol=2, fontsize=9.0, handlelength=1.35, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.24, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- (b) Exact ground-state Schmidt natural-orbital spectrum ----
    k_f = np.arange(min(21, len(schmidt_full)))
    k_r = np.arange(min(10, len(schmidt_rad)))
    ax_b.semilogy(k_f, schmidt_full[:len(k_f)], "o-", color=C["navy"], lw=1.8, ms=5.5, zorder=5,
                  label=r"Full 3D ($l_{\max}=5$)")
    ax_b.semilogy(k_r, schmidt_rad[:len(k_r)], "s--", color=C["green"], mfc="white", mew=1.5, lw=1.7, ms=5.4, zorder=4,
                  label=r"Radial only ($K_{\max}=0$)")
    # Mark exact angular shell degeneracies subtly via distinct markers on the Full curve
    ax_b.semilogy([2, 3, 4], schmidt_full[[2, 3, 4]], "D", color=C["orange"], ms=6.2, zorder=6,
                  label=r"$2p$ shell ($3$-fold)")
    ax_b.semilogy([9, 10, 11, 12, 13], schmidt_full[[9, 10, 11, 12, 13]], "^", color=C["purple"], ms=6.2, zorder=6,
                  label=r"$3d$ shell ($5$-fold)")
    ax_b.set_xlim(-0.7, 20.7)
    ax_b.set_ylim(1e-7, 3.0)
    ax_b.set_xticks([0, 4, 8, 12, 16, 20])
    ax_b.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
    ax_b.set_xlabel(r"Natural-orbital index $k$", labelpad=3.5)
    ax_b.set_ylabel(r"Schmidt occupation $\lambda_k$", labelpad=4.0)
    ax_b.tick_params(top=True, right=True, which="both")
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.055, 1.0, 0.24), mode="expand",
        ncol=2, fontsize=9.0, handlelength=1.40, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.24, labelspacing=0.18, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    # ---- (c) Real-time 3D+3D S_vN(t) intensity ladder & multipole controls ----
    series_c = [
        ("3D_I200_52", C["red"], "-", 2.1, r"$I_{15}=2.00$ (Full)"),
        ("3D_I150_52", C["blue"], "-", 1.95, r"$I_{15}=1.50$ (Full)"),
        ("3D_I090_52", C["navy"], "-", 1.90, r"$I_{15}=0.90$ (Full)"),
        ("3D_I090_kmax0", C["green"], "--", 1.75, r"$I_{15}=0.90$ ($K_{\max}=0$)"),
        ("3D_I090_vee0", C["grey"], ":", 1.65, r"Uncorrelated ($V_{ee}=0$)"),
    ]
    for key, col, ls, lw, lbl in series_c:
        r = lin_runs[key]
        ax_c.plot(r["t_cyc"], r["s_vn"], ls=ls, color=col, lw=lw, label=lbl)
    ax_c.axhline(lin_runs["3D_I090_52"]["s_vn_0"], color=C["slate"], ls="-.", lw=1.1, alpha=0.8,
                 label=r"Static $S_{\mathrm{vN}}(0)$")
    ax_c.set_xlim(0.0, 8.0)
    ax_c.set_ylim(-0.008, 0.235)
    ax_c.set_xticks([0, 2, 4, 6, 8])
    ax_c.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax_c.set_xlabel(r"Laser time $t/T_0$", labelpad=3.5)
    ax_c.set_ylabel(r"von Neumann entropy $S_{\mathrm{vN}}$ (nats)", labelpad=4.0)
    ax_c.tick_params(top=True, right=True)
    ax_c.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_c = ax_c.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.0, handlelength=1.35, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_c.get_frame().set_linewidth(0.85)

    # ---- (d) Matching real-time 3D+3D linear entropy S_lin(t) = 1 - Tr(rho_1^2) ----
    for key, col, ls, lw, lbl in series_c:
        r = lin_runs[key]
        ax_d.plot(r["t_cyc"], r["s_lin"], ls=ls, color=col, lw=lw, label=lbl)
    ax_d.axhline(lin_runs["3D_I090_52"]["s_lin_0"], color=C["slate"], ls="-.", lw=1.1, alpha=0.8,
                 label=r"Static $S_{\mathrm{lin}}(0)$")
    ax_d.set_xlim(0.0, 8.0)
    ax_d.set_ylim(-0.003, 0.095)
    ax_d.set_xticks([0, 2, 4, 6, 8])
    ax_d.set_yticks([0.00, 0.02, 0.04, 0.06, 0.08])
    ax_d.set_xlabel(r"Laser time $t/T_0$", labelpad=3.5)
    ax_d.set_ylabel(r"Linear entropy $S_{\mathrm{lin}}$", labelpad=4.0)
    ax_d.tick_params(top=True, right=True)
    ax_d.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_d = ax_d.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.045, 1.0, 0.25), mode="expand",
        ncol=2, fontsize=9.0, handlelength=1.35, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_d.get_frame().set_linewidth(0.85)

    fig.text(0.015, 0.975, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.505, 0.975, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.015, 0.500, "(c)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.505, 0.500, "(d)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_p = FIG_DIR / "fig1_static_schmidt_and_intensity.pdf"
    png_p = FIG_DIR / "fig1_static_schmidt_and_intensity.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    return pdf_p


# ============================================================================
# FIGURE 2: Ellipticity as an Ultrafast Switch Decoupling Entanglement from DER
# ============================================================================
def make_fig2(ellip_112: dict, ellip_293: dict, der_112: dict, der_293: dict) -> Path:
    fig = plt.figure(figsize=(10.0, 4.95))
    # Panel (a) split vertically into top S_vN(t) and bottom 10^5 P_II(t); Panel (b) 11-pt ellipticity scan
    ax_at = fig.add_axes([0.095, 0.440, 0.375, 0.285])
    ax_ab = fig.add_axes([0.095, 0.130, 0.375, 0.285])
    ax_b = fig.add_axes([0.585, 0.130, 0.340, 0.595])

    # ---- (a) Real-time 6D S_vN(t) (top) and 10^5 P_II(t) (bottom) ----
    for eps_k, col, ls, lbl in [
        ("000", C["navy"], "-", r"$\varepsilon=0.00$"),
        ("020", C["blue"], "--", r"$\varepsilon=0.20$"),
        ("045", C["red"], "-.", r"$\varepsilon=0.45$"),
    ]:
        r = ellip_112[eps_k]
        ax_at.plot(r["t_cyc"], r["s_vn"], ls=ls, color=col, lw=1.9, label=lbl)
        ax_ab.plot(r["t_cyc_full"], 1e5 * r["p_ii"], ls=ls, color=col, lw=1.8, label=lbl)
    ax_at.axhline(ellip_112["000"]["s_vn_0"], color=C["slate"], ls=":", lw=1.25, label=r"$S_{\mathrm{vN}}(0)$")

    # Pulse intensity envelope shading on bottom axis (included cleanly in legend!)
    t_env = np.linspace(0.0, 8.0, 400)
    env_p = 1.65 * (np.sin(math.pi * t_env / 8.0) ** 4)
    ax_ab.fill_between(t_env, 0.0, env_p, color="#cbd5e1", alpha=0.45, zorder=0, label=r"Pulse envelope")

    ax_at.set_xlim(0.0, 8.0)
    ax_at.set_ylim(0.0585, 0.0725)
    ax_at.set_yticks([0.060, 0.065, 0.070])
    ax_at.set_xticklabels([])
    ax_at.set_ylabel(r"$S_{\mathrm{vN}}(t)$ (nats)", labelpad=4.0)
    ax_at.tick_params(top=True, right=True)
    ax_at.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ax_ab.set_xlim(0.0, 8.0)
    ax_ab.set_ylim(-0.08, 1.85)
    ax_ab.set_xticks([0, 2, 4, 6, 8])
    ax_ab.set_yticks([0.0, 0.8, 1.6])
    ax_ab.set_xlabel(r"Laser time $t/T_0$", labelpad=3.5)
    ax_ab.set_ylabel(r"$10^5 P_{\mathrm{II}}(t)$", labelpad=4.0)
    ax_ab.tick_params(top=True, right=True)
    ax_ab.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ha, la = ax_at.get_legend_handles_labels()
    hb, lb = ax_ab.get_legend_handles_labels()
    leg_a = ax_at.legend(
        ha + [hb[-1]], la + [lb[-1]],
        loc="lower left", bbox_to_anchor=(0.0, 1.078, 1.0, 0.55), mode="expand",
        ncol=2, fontsize=9.0, handlelength=1.35, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- (b) 11-point ellipticity scan: DER & P_II collapse vs Stark-crest & ionization-peak Delta S_vN ----
    eps_keys = ["000", "005", "010", "015", "020", "025", "030", "035", "040", "045", "050"]
    eps_v = np.array([int(k) / 100.0 for k in eps_keys], dtype=float)
    y_der_int = np.array([der_112[k]["int_95_155"] / der_112["000"]["int_95_155"] for k in eps_keys])
    y_pii = np.array([ellip_112[k]["p_ii_max"] / ellip_112["000"]["p_ii_max"] for k in eps_keys])
    y_ion = np.array([ellip_112[k]["ion_loss"] / ellip_112["000"]["ion_loss"] for k in eps_keys])
    y_dsvn_crest = np.array([ellip_112[k]["d_s_vn_crest"] / ellip_112["000"]["d_s_vn_crest"] for k in eps_keys])
    y_dsvn_ion = np.array([ellip_112[k]["d_s_vn_ion"] / ellip_112["000"]["d_s_vn_ion"] for k in eps_keys])

    h_der, = ax_b.semilogy(eps_v, y_der_int, "v-", color=C["orange"], lw=1.9, ms=5.5, label=r"DER ($95$–$155\,\mathrm{eV}$)")
    h_pii, = ax_b.semilogy(eps_v, y_pii, "s--", color=C["red"], lw=1.8, ms=5.2, mfc="white", mew=1.4, label=r"Peak $P_{\mathrm{II}}$")
    h_ion, = ax_b.semilogy(eps_v, y_ion, "^:", color=C["teal"], lw=1.7, ms=5.2, label=r"Ionization $1-N$")

    # 293-channel gold stars at eps=0.20 (left axis: DER & P_II)
    r293_der = der_293["020"]["int_95_155"] / der_293["000"]["int_95_155"]
    r293_pii = ellip_293["020"]["p_ii_max"] / ellip_293["000"]["p_ii_max"]
    r293_dsvn = ellip_293["020"]["d_s_vn_ion"] / ellip_293["000"]["d_s_vn_ion"]
    ax_b.semilogy([0.20], [r293_der], "*", color=C["amber"], mec=C["black"], mew=0.6, ms=10.5, zorder=8)
    ax_b.semilogy([0.20], [r293_pii], "*", color=C["amber"], mec=C["black"], mew=0.6, ms=10.5, zorder=8)

    ax_b.set_xlim(-0.02, 0.52)
    ax_b.set_ylim(2e-5, 2.5)
    ax_b.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_b.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax_b.set_xlabel(r"Driving ellipticity $\varepsilon$", labelpad=3.5)
    ax_b.set_ylabel(r"Normalized yield / population", labelpad=4.0)
    ax_b.tick_params(top=True, which="both")
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ax_br = ax_b.twinx()
    h_sv_c, = ax_br.plot(eps_v, y_dsvn_crest, "o-", color=C["navy"], lw=2.1, ms=5.6, zorder=7,
                         label=r"Crest $\Delta S_{\mathrm{vN}}$ (right)")
    h_sv_i, = ax_br.plot(eps_v, y_dsvn_ion, "D--", color=C["purple"], mfc="white", mew=1.45, lw=1.8, ms=5.2, zorder=6,
                         label=r"Ion. $\Delta S_{\mathrm{vN}}$ (right)")
    h_293, = ax_br.plot([0.20], [r293_dsvn], "*", color=C["amber"], mec=C["black"], mew=0.6, ms=10.5, zorder=9,
                        label=r"293-ch ($\varepsilon=0.20$)")
    ax_br.set_ylim(0.00, 1.16)
    ax_br.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_br.set_ylabel(r"Entanglement retention (right)", color=C["navy"], labelpad=4.5)
    ax_br.tick_params(axis="y", colors=C["navy"], direction="in")

    leg_b = ax_b.legend(
        [h_der, h_pii, h_ion, h_sv_c, h_sv_i, h_293],
        [r"DER ($95$–$155\,\mathrm{eV}$)", r"Peak $P_{\mathrm{II}}$", r"Ionization $1-N$",
         r"Crest $\Delta S_{\mathrm{vN}}$ (right)", r"Ion. $\Delta S_{\mathrm{vN}}$ (right)", r"293-ch ($\varepsilon=0.20$)"],
        loc="lower left", bbox_to_anchor=(0.0, 1.038, 1.0, 0.30), mode="expand",
        ncol=2, fontsize=8.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.30, borderpad=0.22, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    fig.text(0.015, 0.965, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.505, 0.965, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_p = FIG_DIR / "fig2_ellipticity_switch.pdf"
    png_p = FIG_DIR / "fig2_ellipticity_switch.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    return pdf_p


# ============================================================================
# FIGURE 3: Universal Ionization-Entanglement Collapse & Continuous Correlation Dial
# ============================================================================
def make_fig3(lin_runs: dict, ellip_112: dict, ellip_293: dict, ellip_kmax0: dict, day1_dial: list) -> Path:
    fig = plt.figure(figsize=(10.0, 4.95))
    ax_a = fig.add_axes([0.095, 0.130, 0.380, 0.595])
    ax_b = fig.add_axes([0.585, 0.130, 0.340, 0.595])

    # ---- (a) Log-log separation of ionization-driven scaling vs bound-state Stark dressing ----
    p_grid = np.logspace(-3.4, -0.52, 260)
    sv_s95, _ = analytical_3mode_entropy(p_grid, s=0.95)
    sv_s985, _ = analytical_3mode_entropy(p_grid, s=0.985)
    sv_s100, _ = analytical_3mode_entropy(p_grid, s=1.00)

    ax_a.fill_between(p_grid, sv_s985, sv_s95, color="#dbeafe", alpha=0.85, zorder=1,
                      label=r"3-mode ($s=0.95$–$0.985$)")
    ax_a.loglog(p_grid, sv_s95, "-", color=C["blue"], lw=1.35, zorder=2)
    ax_a.loglog(p_grid, sv_s985, "--", color=C["blue"], lw=1.25, zorder=2)
    ax_a.loglog(p_grid, sv_s100, ":", color=C["slate"], lw=1.45, zorder=2, label=r"Pure blockade ($s=1.00$)")

    # Plot 3D linear Full at ionization-peak checkpoint (52ch + 88ch + dr128)
    lin_full_keys = ["3D_I090_52", "3D_I090_88", "3D_I090_dr128", "3D_I150_52", "3D_I150_88", "3D_I200_52"]
    ax_a.loglog([lin_runs[k]["p_bi_at_ion"] for k in lin_full_keys],
                [lin_runs[k]["d_s_vn_ion"] for k in lin_full_keys],
                "o", color=C["navy"], ms=6.6, zorder=6, label=r"3D linear (ion. peak)")

    # Plot Kmax=0 controls at ionization-peak checkpoint (3D linear + 6D elliptical)
    k0_pbi = [lin_runs["3D_I090_kmax0"]["p_bi_at_ion"]] + [ellip_kmax0[k]["p_bi_at_ion"] for k in ("000", "020", "030")]
    k0_dsv = [lin_runs["3D_I090_kmax0"]["d_s_vn_ion"]] + [ellip_kmax0[k]["d_s_vn_ion"] for k in ("000", "020", "030")]
    ax_a.loglog(k0_pbi, k0_dsv, "D", color=C["green"], ms=5.8, zorder=7, label=r"$K_{\max}=0$ (ion. peak)")

    # Plot 6D elliptical Full at ionization-peak checkpoint (112ch @ 5.22 T0 + 293ch @ 5.08 T0)
    e_pbi = [ellip_112[k]["p_bi_at_ion"] for k in ("000", "010", "020", "030", "040", "045", "050")] + \
            [ellip_293[k]["p_bi_at_ion"] for k in ("000", "020")]
    e_dsv = [ellip_112[k]["d_s_vn_ion"] for k in ("000", "010", "020", "030", "040", "045", "050")] + \
            [ellip_293[k]["d_s_vn_ion"] for k in ("000", "020")]
    ax_a.loglog(e_pbi, e_dsv, "s", color=C["red"], ms=5.4, zorder=7, label=r"6D ellip. (ion. peak)")

    # Plot 6D elliptical Stark field-crest points (112ch @ 4.06 T0) standing clearly ABOVE ionization band!
    c_pbi = [ellip_112[k]["p_bi_at_crest"] for k in ("000", "020", "030", "040", "045", "050")]
    c_dsv = [ellip_112[k]["d_s_vn_crest"] for k in ("000", "020", "030", "040", "045", "050")]
    ax_a.loglog(c_pbi, c_dsv, "^", color=C["orange"], mfc="white", mew=1.55, ms=6.4, zorder=8,
                label=r"6D Stark crest ($4.06\,T_0$)")

    ax_a.set_xlim(4.0e-4, 3.2e-1)
    ax_a.set_ylim(1.0e-3, 2.6e-1)
    ax_a.set_xlabel(r"Single-continuum $P_{\mathrm{BI}}(t)$", labelpad=3.5)
    ax_a.set_ylabel(r"Entanglement gain $\Delta S_{\mathrm{vN}}(t)$ (nats)", labelpad=4.0)
    ax_a.tick_params(top=True, right=True, which="both")
    ax_a.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_a = ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.038, 1.0, 0.30), mode="expand",
        ncol=2, fontsize=9.0, handlelength=1.35, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- (b) 1D+1D continuous correlation dial lambda_ee = 0 -> 1 & surviving norm ----
    lams = np.array([r["vee_scale"] for r in day1_dial], dtype=float)
    gs_sl = np.array([r["gs_s_lin"] for r in day1_dial], dtype=float)
    fin_sl = np.array([r["final_s_lin"] for r in day1_dial], dtype=float)
    fin_n = np.array([r["final_norm"] for r in day1_dial], dtype=float)

    h1, = ax_b.plot(lams, fin_sl, "o-", color=C["red"], lw=2.1, ms=6.2, zorder=6, label=r"1D post-pulse $S_{\mathrm{lin}}$")
    h2, = ax_b.plot(lams, gs_sl, "s--", color=C["navy"], lw=1.85, ms=5.8, mfc="white", mew=1.5, zorder=5,
                    label=r"1D ground-state $S_{\mathrm{lin}}$")
    # Overlay 3D ground-state & post-pulse S_lin at lambda_ee=1 (I=2.00) for direct dimensionality anchor!
    h3, = ax_b.plot([1.0], [lin_runs["3D_I200_52"]["s_lin_peak"]], "*", color=C["amber"], mec=C["black"], mew=0.6,
                    ms=11.0, zorder=8, label=r"3D peak $S_{\mathrm{lin}}$ ($I_{15}=2.00$)")
    h4, = ax_b.plot([1.0], [lin_runs["3D_I200_52"]["s_lin_0"]], "^", color=C["teal"], ms=6.8, zorder=7,
                    label=r"3D static $S_{\mathrm{lin}}(0)$")

    ax_b.set_xlim(-0.06, 1.08)
    ax_b.set_ylim(-0.02, 0.50)
    ax_b.set_xticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_b.set_xlabel(r"Interaction coupling $\lambda_{ee}$", labelpad=3.5)
    ax_b.set_ylabel(r"Linear entropy $S_{\mathrm{lin}}$", labelpad=4.0)
    ax_b.tick_params(top=True)
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    ax_br = ax_b.twinx()
    h5, = ax_br.plot(lams, fin_n, "D:", color=C["slate"], lw=1.7, ms=5.2, zorder=4, label=r"1D norm $N(T_p)$ (right)")
    h6, = ax_br.plot([1.0], [lin_runs["3D_I200_52"]["norm_end"]], "P", color=C["purple"], ms=6.8, zorder=7,
                     label=r"3D $N(T_p)$ ($I_{15}=2.00$)")
    ax_br.set_ylim(0.0, 1.12)
    ax_br.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_br.set_ylabel(r"Surviving norm $N(T_p)$ (right)", color=C["slate"], labelpad=4.5)
    ax_br.tick_params(axis="y", colors=C["slate"], direction="in")

    leg_b = ax_b.legend(
        [h1, h2, h3, h4, h5, h6],
        [r"1D post $S_{\mathrm{lin}}$", r"1D static $S_{\mathrm{lin}}(0)$",
         r"3D peak $S_{\mathrm{lin}}$", r"3D static $S_{\mathrm{lin}}(0)$",
         r"1D $N(T_p)$ (right)", r"3D $N(T_p)$ (right)"],
        loc="lower left", bbox_to_anchor=(0.0, 1.038, 1.0, 0.30), mode="expand",
        ncol=2, fontsize=8.8, handlelength=1.25, handletextpad=0.22,
        columnspacing=0.30, borderpad=0.22, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    fig.text(0.015, 0.965, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.505, 0.965, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_p = FIG_DIR / "fig3_ionization_mechanism_and_dial.pdf"
    png_p = FIG_DIR / "fig3_ionization_mechanism_and_dial.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    return pdf_p


# ============================================================================
# FIGURE S1 (SM): Convergence & Conditional-Norm / Velocity-Gauge Floor Diagnostics
# ============================================================================
def make_figS1(lin_runs: dict, ellip_112: dict, ellip_vee0: dict) -> Path:
    fig = plt.figure(figsize=(10.0, 4.95))
    ax_a = fig.add_axes([0.095, 0.130, 0.380, 0.595])
    ax_b = fig.add_axes([0.585, 0.130, 0.380, 0.595])

    # ---- (a) Multi-intensity angular & radial convergence of S_vN(t) ----
    for key, col, ls, lw, lbl in [
        ("3D_I150_52", C["red"], "-", 2.0, r"$I_{15}=1.50$ (52-ch)"),
        ("3D_I150_88", C["orange"], "--", 1.85, r"$I_{15}=1.50$ (88-ch)"),
        ("3D_I090_52", C["navy"], "-", 1.9, r"$I_{15}=0.90$ (52-ch)"),
        ("3D_I090_88", C["blue"], "--", 1.8, r"$I_{15}=0.90$ (88-ch)"),
        ("3D_I090_dr128", C["teal"], "-.", 1.75, r"$I_{15}=0.90$ ($\Delta r=0.128$)"),
    ]:
        r = lin_runs[key]
        ax_a.plot(r["t_cyc"], r["s_vn"], ls=ls, color=col, lw=lw, label=lbl)
    ax_a.plot(ellip_vee0["000"]["t_cyc"], ellip_vee0["000"]["s_vn"], ":", color=C["slate"], lw=1.6,
              label=r"6D VG $V_{ee}=0$ floor")

    ax_a.set_xlim(0.0, 8.0)
    ax_a.set_ylim(-0.005, 0.140)
    ax_a.set_xticks([0, 2, 4, 6, 8])
    ax_a.set_yticks([0.00, 0.03, 0.06, 0.09, 0.12])
    ax_a.set_xlabel(r"Laser time $t/T_0$", labelpad=3.5)
    ax_a.set_ylabel(r"von Neumann entropy $S_{\mathrm{vN}}$ (nats)", labelpad=4.0)
    ax_a.tick_params(top=True, right=True)
    ax_a.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_a = ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.038, 1.0, 0.30), mode="expand",
        ncol=2, fontsize=9.0, handlelength=1.35, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_a.get_frame().set_linewidth(0.85)

    # ---- (b) Surviving norm N(t) & CAP conditioning across 3D linear & 6D elliptical ----
    for r, col, ls, lw, lbl in [
        (lin_runs["3D_I200_52"], C["red"], "-", 2.0, r"3D $I_{15}=2.00$ ($\varepsilon=0$)"),
        (lin_runs["3D_I150_52"], C["blue"], "-", 1.9, r"3D $I_{15}=1.50$ ($\varepsilon=0$)"),
        (lin_runs["3D_I150_88"], C["amber"], "--", 1.75, r"3D $I_{15}=1.50$ (88-ch)"),
        (lin_runs["3D_I090_52"], C["navy"], "-", 1.9, r"3D $I_{15}=0.90$ ($\varepsilon=0$)"),
        (ellip_112["020"], C["teal"], "-.", 1.75, r"6D $I_{15}=0.90$ ($\varepsilon=0.20$)"),
        (ellip_112["045"], C["purple"], ":", 1.8, r"6D $I_{15}=0.90$ ($\varepsilon=0.45$)"),
    ]:
        ax_b.plot(r["t_cyc_full"], r["norm"], ls=ls, color=col, lw=lw, label=lbl)

    ax_b.set_xlim(0.0, 8.0)
    ax_b.set_ylim(0.68, 1.02)
    ax_b.set_xticks([0, 2, 4, 6, 8])
    ax_b.set_yticks([0.70, 0.80, 0.90, 1.00])
    ax_b.set_xlabel(r"Laser time $t/T_0$", labelpad=3.5)
    ax_b.set_ylabel(r"Surviving norm $N(t)$", labelpad=4.0)
    ax_b.tick_params(top=True, right=True)
    ax_b.grid(True, which="major", ls=":", lw=0.6, color="#cbd5e1", alpha=0.75)

    leg_b = ax_b.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.038, 1.0, 0.30), mode="expand",
        ncol=2, fontsize=9.0, handlelength=1.35, handletextpad=0.25,
        columnspacing=0.35, borderpad=0.24, labelspacing=0.16, **LEGEND_STYLE,
    )
    leg_b.get_frame().set_linewidth(0.85)

    fig.text(0.015, 0.965, "(a)", fontsize=15.0, fontweight="bold", va="top", ha="left")
    fig.text(0.505, 0.965, "(b)", fontsize=15.0, fontweight="bold", va="top", ha="left")

    pdf_p = FIG_DIR / "figS1_convergence_and_norm.pdf"
    png_p = FIG_DIR / "figS1_convergence_and_norm.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    return pdf_p


def main() -> int:
    t0 = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    # 1. Load static ground-state lmax=0..5 Schmidt benchmarks
    static_gs = []
    for l in range(6):
        j = json.loads((RES_SCH / f"he_gs_lmax{l}.json").read_text())
        static_gs.append({
            "lmax": l,
            "E0": j["imag_final_energy"],
            "s_vn_nats": j["gs_s_vn"],
            "s_vn_bits": j["gs_s_vn"] / LN2,
            "s_lin": j["gs_s_lin"],
            "channel_pops": j["channel_pops"],
        })
    sch_f_rows = list(csv.DictReader((RES_SCH / "he_gs_lmax5_schmidt.csv").open()))
    sch_r_rows = list(csv.DictReader((RES_SCH / "he_gs_lmax0_schmidt.csv").open()))
    schmidt_full = np.array([float(r["lambda_gs"]) for r in sch_f_rows], dtype=float)
    schmidt_rad = np.array([float(r["lambda_gs"]) for r in sch_r_rows], dtype=float)

    # 2. Load Project 1 linear-polarization 3D+3D datasets
    lin_map = {
        "3D_I090_52": RES_LIN / "he3d_52ch_I090_full.csv",
        "3D_I090_kmax0": RES_LIN / "he3d_52ch_I090_kmax0.csv",
        "3D_I090_vee0": RES_LIN / "he3d_52ch_I090_vee0.csv",
        "3D_I090_88": RES_LIN / "he3d_88ch_I090_full.csv",
        "3D_I090_dr128": RES_LIN / "he3d_52ch_I090_dr128.csv",
        "3D_I150_52": RES_LIN / "he3d_52ch_I150_full.csv",
        "3D_I150_88": RES_LIN / "he3d_88ch_I150_full.csv",
        "3D_I150_vee0": RES_LIN / "he3d_52ch_I150_vee0.csv",
        "3D_I200_52": RES_LIN / "he3d_52ch_I200_full.csv",
        "3D_I200_vee0": RES_LIN / "he3d_52ch_I200_vee0.csv",
    }
    lin_runs = {k: extract_trace_metrics(p) for k, p in lin_map.items()}
    day1_dial = json.loads((RES_LIN / "day1_study_summary.json").read_text())["vee_dial"]

    # 3. Load Project 2 elliptical 6D datasets
    eps_keys = ["000", "005", "010", "015", "020", "025", "030", "035", "040", "045", "050"]
    ellip_112, der_112 = {}, {}
    for k in eps_keys:
        p = RES_6D_112 / f"he6d_vel_112ch_I090_full_eps{k}.csv"
        ellip_112[k] = extract_trace_metrics(p)
        yi, ym = hhg_der_yields_6d(p)
        der_112[k] = {"int_95_155": yi, "med_100_140": ym}

    ellip_kmax0 = {k: extract_trace_metrics(RES_6D_112 / f"he6d_vel_112ch_I090_kmax0_eps{k}.csv")
                   for k in ("000", "020", "030")}
    ellip_vee0 = {k: extract_trace_metrics(RES_6D_112 / f"he6d_vel_112ch_I090_vee0_eps{k}.csv")
                  for k in ("000", "020")}
    ellip_293, der_293 = {}, {}
    for k in ("000", "020"):
        p = RES_6D_293 / f"he6d_vel_293ch_I090_full_eps{k}.csv"
        ellip_293[k] = extract_trace_metrics(p)
        yi, ym = hhg_der_yields_6d(p)
        der_293[k] = {"int_95_155": yi, "med_100_140": ym}

    # 4. Generate all 4 figures
    p1 = make_fig1(lin_runs, static_gs, schmidt_full, schmidt_rad)
    p2 = make_fig2(ellip_112, ellip_293, der_112, der_293)
    p3 = make_fig3(lin_runs, ellip_112, ellip_293, ellip_kmax0, day1_dial)
    ps1 = make_figS1(lin_runs, ellip_112, ellip_vee0)

    # 5. Export compact audited JSON summary (scalars only)
    def scalar_only(d: dict) -> dict:
        return {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool))}

    summary = {
        "static_he_benchmark_koscik2014": {
            "ref_s_vn_bits": KOSCIK_SVN_BITS,
            "ref_s_vn_nats": KOSCIK_SVN_NATS,
            "ref_s_lin": KOSCIK_SLIN,
            "lmax_sweep_dr010": static_gs,
            "lmax5_leading_schmidt": schmidt_full[:15].tolist(),
            "lmax0_leading_schmidt": schmidt_rad[:6].tolist(),
        },
        "linear_3d_runs": {k: scalar_only(v) for k, v in lin_runs.items()},
        "ellip_6d_112ch": {k: scalar_only(v) for k, v in ellip_112.items()},
        "ellip_6d_112ch_kmax0": {k: scalar_only(v) for k, v in ellip_kmax0.items()},
        "ellip_6d_112ch_vee0": {k: scalar_only(v) for k, v in ellip_vee0.items()},
        "ellip_6d_293ch": {k: scalar_only(v) for k, v in ellip_293.items()},
        "der_yields_112ch": der_112,
        "der_yields_293ch": der_293,
        "day1_1d_dial": day1_dial,
    }
    out_json = FIG_DIR / "paper3_entanglement_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Generated all 4 Paper 3 figures in {time.perf_counter() - t0:.2f} s:")
    for p in (p1, p2, p3, ps1):
        print(" ", p)
    print("Saved summary ->", out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
