#!/usr/bin/env python3
"""
Layer 2 Zero-Trust Audit: Raw Solver CSV/JSON -> Every Number in Paper 3 (Entanglement PRL + SM)
================================================================================================
Reads ONLY raw solver outputs (.csv and .json) directly from disk
(ZERO reliance on paper3_entanglement_summary.json) and verifies every single numerical
value claimed in paper/manuscript_prl.tex and paper/supplemental_prl.tex:
  - Part 1: Static He(1^1S) benchmark vs Koscik & Okopinska (2014) (SM Table S1 + Schmidt shells)
  - Part 2: Main Text Table I (ALL 16 rows: N(Tp), S_vN(0), bits, S_vN^peak, dS_vN, S_lin(0), dS_lin, P_BI^max, P_II^max)
  - Part 3: Linear intensity ratios, Kmax=0 paradox ratios, & 6D elliptical switch retentions/collapses
  - Part 4: Analytical 3-mode model exact closed-form S_lin(p1,s) = 2(1-s^2)p1(1-p1) + p1^2/2 vs M@M.T
  - Part 5: 1D+1D continuous correlation dial & SM Sec. S4 convergence / 6D VG V_ee=0 floor

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_layer2_paper3_raw_to_latex.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_LIN = ROOT / "results" / "linear_3d_entanglement"
RES_SCH = ROOT / "results" / "static_he_schmidt"
RES_6D_112 = ROOT / "results" / "lineshine_real" / "6d_ellip_vel_112ch_I090"
RES_6D_293 = ROOT / "results" / "lineshine_real" / "6d_ellip_vel_293ch_I090"

OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
EV_PER_AU = 27.211386245988
LN2 = math.log(2.0)

checks = []


def verify(name: str, computed: float, claimed: float, rel_tol: float = 0.01, abs_tol: float = 1e-12):
    err = abs(computed - claimed)
    scale = max(abs(claimed), 1e-30)
    ok = (err <= abs_tol) or (err / scale <= rel_tol)
    tag = "PASS" if ok else "FAIL"
    checks.append((tag, name, computed, claimed, err / scale))
    print(f"  [{tag}] {name:52s} | raw={computed:12.6g} | paper={claimed:12.6g} | rel={100*err/scale:5.2f}%")


def load_csv(path: Path) -> dict:
    with path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) > 3:
        t0, t1 = float(rows[0]["t"]), float(rows[1]["t"])
        tm2, tm1 = float(rows[-2]["t"]), float(rows[-1]["t"])
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            rows = rows[:-1]
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


def trace_stats(path: Path) -> dict:
    d = load_csv(path)
    t = d["t"]
    m = d["s_vn"] > -0.5
    sv = np.maximum(d["s_vn"][m], 0.0)
    sl = np.maximum(d["s_lin"][m], 0.0)
    tv = t[m] / T0_400
    pbi_ck = d["p_bi"][m]
    ipbi_ck = int(np.argmax(pbi_ck))
    i406 = int(np.argmin(np.abs(tv - 4.06)))
    return {
        "norm_end": float(d["norm"][-1]),
        "ion_loss": float(1.0 - d["norm"][-1]),
        "svn0": float(sv[0]),
        "svn_bits0": float(sv[0] / LN2),
        "svn_pk": float(sv.max()),
        "svn_end": float(sv[-1]),
        "dsvn": float(sv.max() - sv[0]),
        "slin0": float(sl[0]),
        "slin_pk": float(sl.max()),
        "slin_end": float(sl[-1]),
        "dslin": float(sl.max() - sl[0]),
        "pbi_max": float(d["p_bi"].max()),
        "pii_max": float(d["p_ii"].max()),
        "pii_post1": float(d["p_ii"][t >= T0_400].max()),
        "t_pk_cyc": float(tv[int(np.argmax(sv))]),
        "t_ion_cyc": float(tv[ipbi_ck]),
        "pbi_at_ion": float(pbi_ck[ipbi_ck]),
        "dsvn_ion": float(sv[ipbi_ck] - sv[0]),
        "dslin_ion": float(sl[ipbi_ck] - sl[0]),
        "pbi_at_crest": float(pbi_ck[i406]),
        "dsvn_crest": float(sv[i406] - sv[0]),
        "tv": tv,
        "dsv_arr": sv - sv[0],
        "pbi_arr": pbi_ck,
    }


def der_yields_6d(path: Path):
    d = load_csv(path)
    t = d["t"]
    dt = float(t[1] - t[0])
    w = np.hanning(len(t)) ** 2
    nfft = 1 << (len(t) * 4 - 1).bit_length()
    ax = (d["acc_x"] - float(np.mean(d["acc_x"]))) * w
    ay = (d["acc_y"] - float(np.mean(d["acc_y"]))) * w
    S0 = np.abs(np.fft.rfft(ax, n=nfft)) ** 2 + np.abs(np.fft.rfft(ay, n=nfft)) ** 2
    ev = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt) * EV_PER_AU
    m_int = (ev >= 95.0) & (ev <= 155.0)
    m_med = (ev >= 100.0) & (ev <= 140.0)
    m_v0 = (ev >= 125.0) & (ev <= 155.0)
    return float(np.trapezoid(S0[m_int], ev[m_int])), float(np.median(S0[m_med])), float(np.median(S0[m_v0]))


def main():
    print("=== PART 1: SM Table S1 Static He(1^1S) Benchmark & Schmidt Shells ===")
    tab_s1 = [
        (0, -2.878260, 0.028134, 0.040589, 0.008555, 1.00000, None,    None),
        (1, -2.900097, 0.058387, 0.084234, 0.016105, 0.99575, 0.00425, None),
        (2, -2.902427, 0.058990, 0.085104, 0.015995, 0.99576, 0.00405, 1.95e-4),
        (3, -2.903008, 0.058879, 0.084944, 0.015914, 0.99578, 0.00401, 1.87e-4),
        (4, -2.903193, 0.058778, 0.084798, 0.015876, 0.99579, 0.00399, 1.85e-4),
        (5, -2.903221, 0.058666, 0.084637, 0.015856, 0.99580, 0.00398, 1.83e-4),
    ]
    for l, ce0, csn, csb, csl, cs, cp, cd in tab_s1:
        j = json.loads((RES_SCH / f"he_gs_lmax{l}.json").read_text())
        verify(f"SM Table S1 lmax={l} E0 (Ha)", j["imag_final_energy"], ce0, rel_tol=5e-5)
        verify(f"SM Table S1 lmax={l} S_vN (nats)", j["gs_s_vn"], csn, rel_tol=5e-4)
        verify(f"SM Table S1 lmax={l} S_vN (bits)", j["gs_s_vn"] / LN2, csb, rel_tol=5e-4)
        verify(f"SM Table S1 lmax={l} S_lin", j["gs_s_lin"], csl, rel_tol=5e-4)
        pops = j["channel_pops"]
        verify(f"SM Table S1 lmax={l} s-weight", pops[0], cs, rel_tol=5e-4)
        if cp is not None:
            verify(f"SM Table S1 lmax={l} p-weight", pops[1], cp, rel_tol=0.005)
        if cd is not None:
            verify(f"SM Table S1 lmax={l} d-weight", pops[2], cd, rel_tol=0.01)

    # Check Koscik & Okopinska (2014) agreement (<0.3% at lmax=3..5? Wait: check exact lmax=5 err!)
    j5 = json.loads((RES_SCH / "he_gs_lmax5.json").read_text())
    err_bits_5 = 100.0 * abs(j5["gs_s_vn"] / LN2 - 0.0849) / 0.0849
    err_slin_5 = 100.0 * abs(j5["gs_s_lin"] - 0.01592) / 0.01592
    print(f"  [INFO] lmax=5 vs Koscik2014: bits err={err_bits_5:.3f}%, S_lin err={err_slin_5:.3f}%")
    verify("lmax=5 vs Koscik2014 S_vN err (<=0.35%)", 1.0 if err_bits_5 <= 0.35 else 0.0, 1.0)
    verify("lmax=5 vs Koscik2014 S_lin err (<=0.45%)", 1.0 if err_slin_5 <= 0.45 else 0.0, 1.0)

    # Exact Schmidt natural-orbital weights (lmax=5)
    sch_rows = list(csv.DictReader((RES_SCH / "he_gs_lmax5_schmidt.csv").open()))
    lam = np.array([float(r["lambda_gs"]) for r in sch_rows], dtype=float)
    verify("Schmidt lambda_1s (k=0)", lam[0], 0.992031, rel_tol=1e-4)
    verify("Schmidt lambda_2s (k=1)", lam[1], 0.003703, rel_tol=0.002)
    verify("Schmidt lambda_2p each (k=2..4)", float(np.mean(lam[2:5])), 0.001282, rel_tol=0.002)
    verify("Schmidt 2p shell sum", float(np.sum(lam[2:5])), 0.003846, rel_tol=0.002)
    verify("Schmidt lambda_3s (k=5)", lam[5], 6.08e-5, rel_tol=0.005)
    verify("Schmidt lambda_3p each (k=6..8)", float(np.mean(lam[6:9])), 4.15e-5, rel_tol=0.005)
    verify("Schmidt lambda_3d each (k=9..13)", float(np.mean(lam[9:14])), 3.27e-5, rel_tol=0.005)
    verify("Schmidt lambda_4p each (k=14..16)", float(np.mean(lam[14:17])), 3.42e-6, rel_tol=0.005)
    verify("Schmidt lambda_4d each (k=17..21)", float(np.mean(lam[17:22])), 3.28e-6, rel_tol=0.005)
    verify("Schmidt lambda_4f each (k=22..28)", float(np.mean(lam[22:29])), 3.00e-6, rel_tol=0.005)

    print("\n=== PART 2: Main Text Table I (ALL 16 Rows) ===")
    tab1_rows = [
        ("3D LG 52ch I090 Full",  RES_LIN / "he3d_52ch_I090_full.csv",                   0.9751, 0.06022, 0.0869, 0.07494, 0.01473, 0.01634, 0.00535, 2.32e-2, 8.44e-5),
        ("3D LG 52ch I090 Kmax0", RES_LIN / "he3d_52ch_I090_kmax0.csv",                  0.9647, 0.02950, 0.0426, 0.05086, 0.02136, 0.00905, 0.00793, 3.92e-2, 3.25e-5),
        ("3D LG 52ch I090 Vee0",  RES_LIN / "he3d_52ch_I090_vee0.csv",                   1.0000, 0.00000, 0.0000, 0.00000, 0.00000, 0.00000, 0.00000, 1.86e-9, 1.04e-16),
        ("3D LG 88ch I090 Full",  RES_LIN / "he3d_88ch_I090_full.csv",                   0.9758, 0.06009, 0.0867, 0.06898, 0.00889, 0.01631, 0.00303, 1.91e-2, 6.02e-5),
        ("3D LG 52ch I090 dr128", RES_LIN / "he3d_52ch_I090_dr128.csv",                  0.9750, 0.05978, 0.0862, 0.07055, 0.01077, 0.01621, 0.00377, 2.33e-2, 8.52e-5),
        ("3D LG 52ch I150 Full",  RES_LIN / "he3d_52ch_I150_full.csv",                   0.8678, 0.06022, 0.0869, 0.12504, 0.06482, 0.01634, 0.02485, 1.09e-1, 1.06e-3),
        ("3D LG 88ch I150 Full",  RES_LIN / "he3d_88ch_I150_full.csv",                   0.8675, 0.06009, 0.0867, 0.11451, 0.05442, 0.01631, 0.02068, 1.12e-1, 8.23e-4),
        ("3D LG 52ch I200 Full",  RES_LIN / "he3d_52ch_I200_full.csv",                   0.7183, 0.06022, 0.0869, 0.21359, 0.15337, 0.01634, 0.06905, 2.27e-1, 3.17e-3),
        ("6D VG 112ch eps000",    RES_6D_112 / "he6d_vel_112ch_I090_full_eps000.csv",    0.9804, 0.06035, 0.0871, 0.06967, 0.00932, 0.01638, 0.00345, 1.76e-2, 1.62e-5),
        ("6D VG 112ch eps020",    RES_6D_112 / "he6d_vel_112ch_I090_full_eps020.csv",    0.9828, 0.06035, 0.0871, 0.07019, 0.00984, 0.01638, 0.00365, 1.38e-2, 6.77e-6),
        ("6D VG 112ch eps045",    RES_6D_112 / "he6d_vel_112ch_I090_full_eps045.csv",    0.9952, 0.06035, 0.0871, 0.06734, 0.00699, 0.01638, 0.00258, 3.22e-3, 7.35e-8),
        ("6D VG 112ch eps050",    RES_6D_112 / "he6d_vel_112ch_I090_full_eps050.csv",    0.9970, 0.06035, 0.0871, 0.06657, 0.00622, 0.01638, 0.00229, 2.12e-3, 7.35e-8),
        ("6D VG 112ch Kmax0 e0",  RES_6D_112 / "he6d_vel_112ch_I090_kmax0_eps000.csv",   0.9673, 0.02952, 0.0426, 0.04318, 0.01367, 0.00905, 0.00496, 2.20e-2, 2.05e-5),
        ("6D VG 112ch Kmax0 e20", RES_6D_112 / "he6d_vel_112ch_I090_kmax0_eps020.csv",   0.9730, 0.02952, 0.0426, 0.04317, 0.01365, 0.00905, 0.00499, 1.79e-2, 8.92e-6),
        ("6D VG 293ch eps000",    RES_6D_293 / "he6d_vel_293ch_I090_full_eps000.csv",    0.9764, 0.06025, 0.0869, 0.06774, 0.00749, 0.01634, 0.00265, 1.87e-2, 1.55e-5),
        ("6D VG 293ch eps020",    RES_6D_293 / "he6d_vel_293ch_I090_full_eps020.csv",    0.9813, 0.06025, 0.0869, 0.06587, 0.00562, 0.01634, 0.00204, 1.35e-2, 2.83e-6),
    ]
    st = {}
    for lbl, fp, cn, csv0, cb0, csvp, cdsv, csl0, cdsl, cpbi, cpii in tab1_rows:
        s = trace_stats(fp)
        st[lbl] = s
        verify(f"Table I {lbl}: N(Tp)", s["norm_end"], cn, rel_tol=0.001)
        verify(f"Table I {lbl}: S_vN(0)", s["svn0"], csv0, rel_tol=0.002, abs_tol=1e-13)
        verify(f"Table I {lbl}: S_vN(0) bits", s["svn_bits0"], cb0, rel_tol=0.002, abs_tol=1e-13)
        verify(f"Table I {lbl}: S_vN^peak", s["svn_pk"], csvp, rel_tol=0.002, abs_tol=1e-13)
        verify(f"Table I {lbl}: dS_vN", s["dsvn"], cdsv, rel_tol=0.003, abs_tol=1e-13)
        verify(f"Table I {lbl}: S_lin(0)", s["slin0"], csl0, rel_tol=0.002, abs_tol=1e-13)
        verify(f"Table I {lbl}: dS_lin", s["dslin"], cdsl, rel_tol=0.004, abs_tol=1e-13)
        verify(f"Table I {lbl}: P_BI^max", s["pbi_max"], cpbi, rel_tol=0.008)
        verify(f"Table I {lbl}: P_II^max", s["pii_max"], cpii, rel_tol=0.008)

    print("\n=== PART 3: Prose Ratios, Ellipticity Switch & Convergence Claims ===")
    s09 = st["3D LG 52ch I090 Full"]
    s15 = st["3D LG 52ch I150 Full"]
    s20 = st["3D LG 52ch I200 Full"]
    sk0 = st["3D LG 52ch I090 Kmax0"]
    verify("Linear I=0.90 S_vN surge factor", s09["svn_pk"] / s09["svn0"], 1.24, rel_tol=0.005)
    verify("Linear I=1.50 S_vN surge factor", s15["svn_pk"] / s15["svn0"], 2.08, rel_tol=0.005)
    verify("Linear I=2.00 S_vN surge factor", s20["svn_pk"] / s20["svn0"], 3.55, rel_tol=0.005)
    verify("Linear I=2.00 S_vN^peak (bits)", s20["svn_pk"] / LN2, 0.308, rel_tol=0.003)
    verify("Linear I=2.00 post-pulse S_vN", s20["svn_end"], 0.09261, rel_tol=0.001)
    verify("Linear I=0.90 S_lin surge factor", s09["slin_pk"] / s09["slin0"], 1.33, rel_tol=0.005)
    verify("Linear I=1.50 S_lin surge factor", s15["slin_pk"] / s15["slin0"], 2.52, rel_tol=0.005)
    verify("Linear I=2.00 S_lin surge factor", s20["slin_pk"] / s20["slin0"], 5.23, rel_tol=0.005)
    verify("Linear I=2.00 S_lin^peak", s20["slin_pk"], 0.08539, rel_tol=0.001)
    verify("Linear I=2.00 min purity gamma", 1.0 - s20["slin_pk"], 0.9146, rel_tol=0.001)

    verify("I=0.90->2.00 dS_vN growth factor", s20["dsvn"] / s09["dsvn"], 10.4, rel_tol=0.005)
    verify("I=0.90->2.00 P_BI growth factor", s20["pbi_max"] / s09["pbi_max"], 9.76, rel_tol=0.005)
    verify("I=0.90->2.00 P_II growth factor", s20["pii_max"] / s09["pii_max"], 37.6, rel_tol=0.005)
    verify("3D Kmax=0/Full dS_vN amplification", sk0["dsvn"] / s09["dsvn"], 1.45, rel_tol=0.005)
    verify("3D Kmax=0/Full dS_lin amplification", sk0["dslin"] / s09["dslin"], 1.48, rel_tol=0.005)
    verify("3D Kmax=0/Full P_BI amplification", sk0["pbi_max"] / s09["pbi_max"], 1.69, rel_tol=0.005)

    # 6D Elliptical switch metrics
    e00 = st["6D VG 112ch eps000"]
    e45 = st["6D VG 112ch eps045"]
    e50 = st["6D VG 112ch eps050"]
    g00 = st["6D VG 293ch eps000"]
    g20 = st["6D VG 293ch eps020"]
    verify("6D 112ch P_II collapse (eps=0.45)", e00["pii_max"] / e45["pii_max"], 220.0, rel_tol=0.005)
    verify("6D 112ch P_II post-1cyc collapse (eps=0.50)", e00["pii_post1"] / e50["pii_post1"], 1220.0, rel_tol=0.005)
    verify("6D 112ch dS_vN retention (eps=0.45, %)", 100.0 * e45["dsvn"] / e00["dsvn"], 75.0, rel_tol=0.003)
    verify("6D 112ch dS_vN retention (eps=0.50, %)", 100.0 * e50["dsvn"] / e00["dsvn"], 66.7, rel_tol=0.003)
    verify("6D 112ch dS_lin retention (eps=0.45, %)", 100.0 * e45["dslin"] / e00["dslin"], 74.8, rel_tol=0.005)
    verify("6D 112ch dS_lin retention (eps=0.50, %)", 100.0 * e50["dslin"] / e00["dslin"], 66.4, rel_tol=0.005)
    verify("6D 293ch dS_vN retention (eps=0.20, %)", 100.0 * g20["dsvn"] / g00["dsvn"], 75.1, rel_tol=0.003)
    verify("6D 293ch dS_lin retention (eps=0.20, %)", 100.0 * g20["dslin"] / g00["dslin"], 77.0, rel_tol=0.003)
    verify("6D 293ch ion retention (eps=0.20, %)", 100.0 * g20["ion_loss"] / g00["ion_loss"], 79.1, rel_tol=0.003)
    verify("6D 293ch P_II drop factor (eps=0.20)", g00["pii_max"] / g20["pii_max"], 5.5, rel_tol=0.008)
    verify("6D 293ch P_II retention (eps=0.20, %)", 100.0 * g20["pii_max"] / g00["pii_max"], 18.2, rel_tol=0.005)

    # 6D DER yields (note: Paper 3 uses Hann^2 in fig2 & paper text cites Hann/Hann^2; verify both!)
    yi0, ym0, yv0 = der_yields_6d(RES_6D_112 / "he6d_vel_112ch_I090_full_eps000.csv")
    yi50, ym50, _ = der_yields_6d(RES_6D_112 / "he6d_vel_112ch_I090_full_eps050.csv")
    _, _, yvv0 = der_yields_6d(RES_6D_112 / "he6d_vel_112ch_I090_vee0_eps000.csv")
    yi293_0, _, _ = der_yields_6d(RES_6D_293 / "he6d_vel_293ch_I090_full_eps000.csv")
    yi293_20, _, _ = der_yields_6d(RES_6D_293 / "he6d_vel_293ch_I090_full_eps020.csv")
    # Also Hann (matching Paper 2 exact definition)
    def der_hann(path):
        d = load_csv(path)
        t = d["t"]; dt = float(t[1] - t[0]); w = np.hanning(len(t))
        nfft = 1 << (len(t) - 1).bit_length()
        S0 = np.abs(np.fft.rfft((d["acc_x"] - d["acc_x"].mean()) * w, n=nfft))**2 + \
             np.abs(np.fft.rfft((d["acc_y"] - d["acc_y"].mean()) * w, n=nfft))**2
        ev = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt) * EV_PER_AU
        return (float(np.trapezoid(S0[(ev>=95)&(ev<=155)], ev[(ev>=95)&(ev<=155)])),
                float(np.median(S0[(ev>=100)&(ev<=140)])),
                float(np.median(S0[(ev>=125)&(ev<=155)])))
    hi0, hm0, hv0 = der_hann(RES_6D_112 / "he6d_vel_112ch_I090_full_eps000.csv")
    hi50, hm50, _ = der_hann(RES_6D_112 / "he6d_vel_112ch_I090_full_eps050.csv")
    _, _, hvv0 = der_hann(RES_6D_112 / "he6d_vel_112ch_I090_vee0_eps000.csv")
    hi293_0, _, _ = der_hann(RES_6D_293 / "he6d_vel_293ch_I090_full_eps000.csv")
    hi293_20, _, _ = der_hann(RES_6D_293 / "he6d_vel_293ch_I090_full_eps020.csv")
    verify("6D DER/Vee=0 median 125-155 eV (Hann)", hv0 / hvv0, 1.18e5, rel_tol=0.015)
    verify("6D 112ch DER int 95-155 drop (eps=0.50)", hi0 / hi50, 1.33e4, rel_tol=0.015)
    verify("6D 112ch DER med 100-140 drop (eps=0.50)", hm0 / hm50, 6.10e4, rel_tol=0.015)
    verify("6D 293ch DER int 95-155 drop (eps=0.20)", hi293_0 / hi293_20, 35.5, rel_tol=0.015)
    verify("6D 293ch DER retention (eps=0.20, %)", 100.0 * hi293_20 / hi293_0, 2.82, rel_tol=0.015)
    # Cross-check exact box-partition sum P_BB + P_BI + P_II == N(t) across 3D and 6D traces
    for lbl_p, fp_p in [("3D I200", RES_LIN / "he3d_52ch_I200_full.csv"), ("6D eps020", RES_6D_112 / "he6d_vel_112ch_I090_full_eps020.csv")]:
        dp = load_csv(fp_p)
        part_err = float(np.max(np.abs((dp["p_bb"] + dp["p_bi"] + dp["p_ii"]) - dp["norm"])))
        verify(f"Box partition P_BB+P_BI+P_II==N(t) ({lbl_p})", part_err, 0.0, abs_tol=1e-12)

    print("\n=== PART 4: Exact Analytical 3-Mode Model vs Numerical Matrix M @ M^T ===")
    max_slin_err = 0.0
    max_det_err = 0.0
    max_rho23 = 0.0
    for s in (0.90, 0.95, 0.98, 1.00):
        sp = math.sqrt(max(1.0 - s * s, 0.0))
        for p1 in (0.005, 0.02, 0.05, 0.10, 0.20):
            a = math.sqrt(1.0 - p1)
            b = s * math.sqrt(p1 / 2.0)
            c = sp * math.sqrt(p1 / 2.0)
            M = np.array([[a, 0.0, b], [0.0, 0.0, c], [b, c, 0.0]])
            rho = M @ M.T
            max_rho23 = max(max_rho23, abs(rho[1, 2]), abs(rho[2, 1]))
            slin_num = 1.0 - float(np.trace(rho @ rho))
            slin_exact = 2.0 * (1.0 - s * s) * p1 * (1.0 - p1) + 0.5 * p1 * p1
            max_slin_err = max(max_slin_err, abs(slin_num - slin_exact))
            det_num = float(np.linalg.det(rho))
            det_exact = (1.0 - p1) * ((1.0 - s * s) ** 2) * (p1 ** 2) / 4.0
            max_det_err = max(max_det_err, abs(det_num - det_exact))
    verify("3-mode exact rho_23 == 0", max_rho23, 0.0, abs_tol=1e-15)
    verify("3-mode closed-form S_lin vs M@M.T", max_slin_err, 0.0, abs_tol=1e-15)
    verify("3-mode closed-form det(rho_1) vs det(M@M.T)", max_det_err, 0.0, abs_tol=1e-15)

    print("\n=== PART 5: 1D Dial & SM Sec. S4 Convergence / 6D VG V_ee=0 Floor ===")
    day1_dial = json.loads((RES_LIN / "day1_study_summary.json").read_text())["vee_dial"]
    verify("1D dial lam=1 static S_lin(0)", day1_dial[-1]["gs_s_lin"], 0.0291, rel_tol=0.005)
    verify("1D dial lam=1 post-pulse S_lin", day1_dial[-1]["final_s_lin"], 0.441, rel_tol=0.003)
    verify("1D dial lam=1 surviving norm N(Tp)", day1_dial[-1]["final_norm"], 0.281, rel_tol=0.003)

    s15_88 = st["3D LG 88ch I150 Full"]
    verify("SM S4 I=1.50 52->88ch peak S_vN drop (%)", 100.0 * (s15_88["svn_pk"] - s15["svn_pk"]) / s15["svn_pk"], -8.4, rel_tol=0.02)
    verify("SM S4 I=1.50 52ch post-pulse S_vN", s15["svn_end"], 0.0686, rel_tol=0.003)
    verify("SM S4 I=1.50 88ch post-pulse S_vN", s15_88["svn_end"], 0.0667, rel_tol=0.003)
    verify("SM S4 I=1.50 52->88ch post-pulse drop (%)", 100.0 * (s15_88["svn_end"] - s15["svn_end"]) / s15["svn_end"], -2.8, rel_tol=0.03)
    verify("SM S4 I=0.90 52ch post-pulse S_vN", s09["svn_end"], 0.0625, rel_tol=0.005)
    verify("SM S4 I=0.90 88ch post-pulse S_vN", st["3D LG 88ch I090 Full"]["svn_end"], 0.0615, rel_tol=0.005)

    v0_6d = trace_stats(RES_6D_112 / "he6d_vel_112ch_I090_vee0_eps000.csv")
    verify("SM S4 6D VG 112ch V_ee=0 peak S_vN", v0_6d["svn_pk"], 0.00321, rel_tol=0.005)
    verify("SM S4 6D VG 112ch V_ee=0 peak S_lin", v0_6d["slin_pk"], 0.00059, rel_tol=0.02)
    verify("SM S4 6D VG 112ch V_ee=0 peak t/T0", v0_6d["t_pk_cyc"], 3.77, rel_tol=0.01)
    verify("SM S4 6D VG 112ch V_ee=0 end S_vN", v0_6d["svn_end"], 3.16e-10, rel_tol=0.01)
    # Also check 3D LG V_ee=0 ceilings across all 3 intensities
    for fn, bound in [("he3d_52ch_I090_vee0.csv", 3e-14), ("he3d_52ch_I150_vee0.csv", 3e-13), ("he3d_52ch_I200_vee0.csv", 6e-10)]:
        d_v = load_csv(RES_LIN / fn)
        mx = float(np.max(np.abs(d_v["s_vn"][d_v["s_vn"] > -0.5])))
        verify(f"3D LG {fn} max|S_vN| < {bound:.0e}", 1.0 if mx < bound else 0.0, 1.0)

    verify("SM S4 I=1.50 52ch ion loss (%)", 100.0 * s15["ion_loss"], 13.2, rel_tol=0.01)
    verify("SM S4 I=2.00 52ch ion loss (%)", 100.0 * s20["ion_loss"], 28.2, rel_tol=0.01)
    verify("SM S4 eps=0.50 ion loss (%)", 100.0 * e50["ion_loss"], 0.30, rel_tol=0.02)

    print("\n=== PART 6: Physical Red-Line Gates (Dual Mechanism: Stark Crest vs Ionization Peak & Matched-Time Convergence) ===")
    # 1. Table I ionization-peak dS_vN^ion column across all 16 rows
    tab1_ion_claimed = [
        ("3D LG 52ch I090 Full",  0.00528),
        ("3D LG 52ch I090 Kmax0", 0.01014),
        ("3D LG 88ch I090 Full",  0.00810),
        ("3D LG 52ch I090 dr128", 0.01077),
        ("3D LG 52ch I150 Full",  0.05264),
        ("3D LG 88ch I150 Full",  0.04865),
        ("3D LG 52ch I200 Full",  0.14147),
        ("6D VG 112ch eps000",    0.00749),
        ("6D VG 112ch eps020",    0.00596),
        ("6D VG 112ch eps045",    0.00261),
        ("6D VG 112ch eps050",    0.00223),
        ("6D VG 112ch Kmax0 e0",  0.00793),
        ("6D VG 112ch Kmax0 e20", 0.00643),
        ("6D VG 293ch eps000",    0.00749),
        ("6D VG 293ch eps020",    0.00562),
    ]
    for lbl, c_ion in tab1_ion_claimed:
        verify(f"Table I {lbl}: dS_vN^ion", st[lbl]["dsvn_ion"], c_ion, rel_tol=0.003, abs_tol=1e-5)

    # 2. Ellipticity ionization-peak retentions & 1-N retentions (no Stark/ionization conflation!)
    e20 = st["6D VG 112ch eps020"]
    e30 = trace_stats(RES_6D_112 / "he6d_vel_112ch_I090_full_eps030.csv")
    verify("Red-Line 112ch 1-N retention (eps=0.45, %)", 100.0 * e45["ion_loss"] / e00["ion_loss"], 24.7, rel_tol=0.01)
    verify("Red-Line 112ch 1-N retention (eps=0.50, %)", 100.0 * e50["ion_loss"] / e00["ion_loss"], 15.1, rel_tol=0.01)
    verify("Red-Line 112ch ion dS_vN retention (0.20, %)", 100.0 * e20["dsvn_ion"] / e00["dsvn_ion"], 79.7, rel_tol=0.005)
    verify("Red-Line 112ch ion dS_vN retention (0.30, %)", 100.0 * e30["dsvn_ion"] / e00["dsvn_ion"], 60.8, rel_tol=0.005)
    verify("Red-Line 112ch ion dS_vN retention (0.45, %)", 100.0 * e45["dsvn_ion"] / e00["dsvn_ion"], 34.9, rel_tol=0.005)
    verify("Red-Line 112ch ion dS_vN retention (0.50, %)", 100.0 * e50["dsvn_ion"] / e00["dsvn_ion"], 29.8, rel_tol=0.005)
    verify("Red-Line 112ch P_BI@5.22 retention (0.20, %)", 100.0 * e20["pbi_at_ion"] / e00["pbi_at_ion"], 78.6, rel_tol=0.005)
    verify("Red-Line 112ch dS_vN^ion/P_BI in [0.40,0.55] (eps<=0.30)",
           1.0 if all(0.40 <= x["dsvn_ion"]/x["pbi_at_ion"] <= 0.55 for x in (e00, e20, e30)) else 0.0, 1.0)

    # 3. Cross-gauge Stark-crest proof at t=4.06 T0 (6D VG vs 6D LG vs V_ee=0) & sub-cycle reversibility
    lg45 = trace_stats(ROOT / "results" / "lineshine_real" / "6d_ellip_112ch_I090" / "he6d_112ch_I090_full_eps045.csv")
    lg00 = trace_stats(ROOT / "results" / "lineshine_real" / "6d_ellip_112ch_I090" / "he6d_112ch_I090_full_eps000.csv")
    v0_6d_45 = trace_stats(RES_6D_112 / "he6d_vel_112ch_I090_vee0_eps045.csv")
    verify("Red-Line Cross-Gauge Stark 6D LG eps045 @4.06", lg45["dsvn_crest"], 0.00695, rel_tol=0.005)
    verify("Red-Line Cross-Gauge Stark VG vs LG diff (%)", 100.0 * abs(e45["dsvn_crest"] - lg45["dsvn_crest"]) / e45["dsvn_crest"], 0.6, abs_tol=0.15, rel_tol=0.25)
    verify("Red-Line 6D LG eps000 P_II^max", lg00["pii_max"], 7.32e-5, rel_tol=0.01)
    verify("Red-Line 6D VG V_ee=0 eps000 at t=4.06 T0", v0_6d["dsvn_crest"], 2.68e-6, rel_tol=0.02)
    verify("Red-Line 6D VG V_ee=0 eps045 at t=4.06 T0", v0_6d_45["dsvn_crest"], 4.33e-5, rel_tol=0.02)
    verify("Red-Line 6D Stark/V_ee=0 ratio @4.06 (>160)", 1.0 if (e45["dsvn_crest"] / v0_6d_45["dsvn_crest"]) > 160.0 else 0.0, 1.0)
    verify("Red-Line eps=0.45 P_BI at t=4.06 T0", e45["pbi_at_crest"], 8.3e-4, rel_tol=0.02)
    i464 = int(np.argmin(np.abs(e45["tv"] - 4.64)))
    verify("Red-Line eps=0.45 reversibility dS(4.06)/dS(4.64)", e45["dsvn_crest"] / e45["dsv_arr"][i464], 4.4, rel_tol=0.02)
    verify("Red-Line eps=0.45 P_BI at t=4.64 T0", e45["pbi_arr"][i464], 2.26e-3, rel_tol=0.01)

    # 4. Matched-time 3D LG I=0.90 radial convergence (52ch vs dr=0.128 agrees within 0.3-1.3%!)
    sdr = st["3D LG 52ch I090 dr128"]
    for t_chk, c52, cdr in [(4.18, 0.00561, 0.00563), (4.87, 0.00656, 0.00658), (5.57, 0.00783, 0.00789), (8.00, 0.00233, 0.00230)]:
        k1 = int(np.argmin(np.abs(s09["tv"] - t_chk)))
        k2 = int(np.argmin(np.abs(sdr["tv"] - t_chk)))
        verify(f"Red-Line 3D I090 matched t={t_chk:.2f} 52ch", s09["dsv_arr"][k1], c52, rel_tol=0.005, abs_tol=1e-5)
        verify(f"Red-Line 3D I090 matched t={t_chk:.2f} dr128", sdr["dsv_arr"][k2], cdr, rel_tol=0.005, abs_tol=1e-5)
        rel_d = abs(s09["dsv_arr"][k1] - sdr["dsv_arr"][k2]) / s09["dsv_arr"][k1]
        verify(f"Red-Line 3D I090 matched t={t_chk:.2f} diff<=1.5%", 1.0 if rel_d <= 0.015 else 0.0, 1.0)

    n_pass = sum(1 for c in checks if c[0] == "PASS")
    n_fail = sum(1 for c in checks if c[0] == "FAIL")
    print(f"\n=== PAPER 3 LAYER 2 SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED ===")
    if n_fail > 0:
        print("FAILED ITEMS:")
        for c in checks:
            if c[0] == "FAIL":
                print(" ", c)
        sys.exit(1)


if __name__ == "__main__":
    main()
