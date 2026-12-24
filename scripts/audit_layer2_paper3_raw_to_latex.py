#!/usr/bin/env python3
"""
Layer 2 Zero-Trust Live-Parsing Audit: Raw Solver CSV/JSON + p3_deep_controls.json
  -> 100% of Tables & Prose Numbers in Paper 3 (manuscript_prl.tex + supplemental_prl.tex)
===========================================================================================
ZERO hardcoded claimed numbers: live-parses EVERY cell of Table I (Main Text) and
Tables S1, S2, S3, S4, S5, S6 (Supplemental Material), PLUS key Main Text and SM prose
numbers directly from the .tex sources, and verifies every number to strict half-ULP
rounding precision against raw solver outputs and results/zerg_audit/p3_deep_controls.json.

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_layer2_paper3_raw_to_latex.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MAIN_TEX_PATH = ROOT / "paper" / "manuscript_prl.tex"
SM_TEX_PATH = ROOT / "paper" / "supplemental_prl.tex"
RES_LIN = ROOT / "results" / "linear_3d_entanglement"
RES_SCH = ROOT / "results" / "static_he_schmidt"
RES_6D_112 = ROOT / "results" / "lineshine_real" / "6d_ellip_vel_112ch_I090"
RES_6D_293 = ROOT / "results" / "lineshine_real" / "6d_ellip_vel_293ch_I090"
RES_6D_LG = ROOT / "results" / "lineshine_real" / "6d_ellip_112ch_I090"
DEEP_JSON = ROOT / "results" / "zerg_audit" / "p3_deep_controls.json"

OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
EV_PER_AU = 27.211386245988
LN2 = math.log(2.0)

checks: list[tuple[str, str, float, float, float, str]] = []


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())


def parse_latex_num(token: str) -> tuple[float, float]:
    """Parse a single LaTeX numeric token and return (value, half_ulp_tolerance)."""
    s = token.strip()
    s = s.replace("$", "").replace("{", "").replace("}", "").replace(r"\,", "").replace(" ", "")
    s = s.replace(r"\%", "").replace("%", "")
    s = re.sub(r"\\cite\[?[^\]]*\]?[^ ]*$", "", s)
    # Scientific notation: a \times 10^b
    m_sci = re.match(r"^([+-]?\d+(?:\.\d+)?)\\times10\^([+-]?\d+)$", s)
    if m_sci:
        mant_str, exp_str = m_sci.group(1), m_sci.group(2)
        exp10 = int(exp_str)
        dec = len(mant_str.split(".")[1]) if "." in mant_str else 0
        val = float(mant_str) * (10.0 ** exp10)
        ulp = 10.0 ** (exp10 - dec)
        return val, 0.5005 * ulp + 1e-15
    # Plain decimal/integer
    m_dec = re.match(r"^([+-]?\d+(?:\.\d+)?)$", s)
    if m_dec:
        num_str = m_dec.group(1)
        dec = len(num_str.split(".")[1]) if "." in num_str else 0
        val = float(num_str)
        ulp = 10.0 ** (-dec)
        return val, 0.5005 * ulp + 1e-15
    raise ValueError(f"Could not parse LaTeX number token: {token!r} (cleaned={s!r})")


def verify_ulp(name: str, raw: float, latex_tok: str, extra_tol: float = 0.0):
    claimed, half_ulp = parse_latex_num(latex_tok)
    tol = half_ulp + extra_tol
    err = abs(raw - claimed)
    ok = err <= tol
    tag = "PASS" if ok else "FAIL"
    checks.append((tag, name, raw, claimed, err, f"tok={latex_tok.strip()} tol={tol:.3g}"))
    if not ok:
        print(f"  [FAIL] {name:62s} | raw={raw:13.7g} | tex={latex_tok.strip():>14s} | err={err:.3g} > tol={tol:.3g}")


def verify_exact(name: str, raw: float, expected: float, abs_tol: float = 1e-12):
    err = abs(raw - expected)
    ok = err <= abs_tol
    tag = "PASS" if ok else "FAIL"
    checks.append((tag, name, raw, expected, err, f"abs_tol={abs_tol:.3g}"))
    if not ok:
        print(f"  [FAIL] {name:62s} | raw={raw:13.7g} | exp={expected:13.7g} | err={err:.3g} > tol={abs_tol:.3g}")


def verify_bound(name: str, cond: bool, raw: float, desc: str):
    tag = "PASS" if cond else "FAIL"
    checks.append((tag, name, raw, 1.0 if cond else 0.0, 0.0, desc))
    if not cond:
        print(f"  [FAIL] {name:62s} | raw={raw:13.7g} | {desc}")


def extract_table_blocks(tex: str, label: str) -> list[list[list[str]]]:
    """Return list of tabular blocks inside the table environment with \\label{label}.
    Each tabular block is a list of rows, each row a list of cell strings."""
    m_env = re.search(
        rf"\\begin\{{table\*?\}}(?:(?!(?:\\end\{{table\*?\}})).)*?\\label\{{{re.escape(label)}\}}.*?\\end\{{table\*?\}}",
        tex,
        flags=re.S,
    )
    if not m_env:
        raise RuntimeError(f"Table with \\label{{{label}}} not found!")
    env_txt = m_env.group(0)
    blocks = []
    for m_tab in re.finditer(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", env_txt, flags=re.S):
        rows = []
        for raw_row in m_tab.group(1).split(r"\\"):
            r = raw_row.strip()
            r = re.sub(r"\\hline\s*", "", r)
            r = re.sub(r"\\rule\{[^}]*\}\{[^}]*\}\s*", "", r)
            r = r.strip()
            if not r:
                continue
            cells = [c.strip() for c in r.split("&")]
            rows.append(cells)
        blocks.append(rows)
    return blocks


def extract_prose_group(tex: str, pattern: str, desc: str) -> tuple[str, ...]:
    m = re.search(pattern, tex, flags=re.S)
    if not m:
        raise RuntimeError(f"Prose pattern not found for {desc}: {pattern}")
    return m.groups()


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


def der_hann(path: Path):
    d = load_csv(path)
    t = d["t"]
    dt = float(t[1] - t[0])
    w = np.hanning(len(t))
    nfft = 1 << (len(t) - 1).bit_length()
    S0 = (
        np.abs(np.fft.rfft((d["acc_x"] - d["acc_x"].mean()) * w, n=nfft)) ** 2
        + np.abs(np.fft.rfft((d["acc_y"] - d["acc_y"].mean()) * w, n=nfft)) ** 2
    )
    ev = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt) * EV_PER_AU
    return (
        float(np.trapezoid(S0[(ev >= 95) & (ev <= 155)], ev[(ev >= 95) & (ev <= 155)])),
        float(np.median(S0[(ev >= 100) & (ev <= 140)])),
        float(np.median(S0[(ev >= 125) & (ev <= 155)])),
    )


def main():
    main_tex = strip_comments(MAIN_TEX_PATH.read_text(encoding="utf-8"))
    sm_tex = strip_comments(SM_TEX_PATH.read_text(encoding="utf-8"))
    deep = json.loads(DEEP_JSON.read_text(encoding="utf-8"))

    # =========================================================================
    # PART 1: Main Text Table I (LIVE-PARSED ALL 16 ROWS x ALL COLUMNS)
    # =========================================================================
    print("=== PART 1: Main Text Table I (Live-Parsed Half-ULP, All 16 Rows) ===")
    t1_blocks = extract_table_blocks(main_tex, "tab:entanglement_all")
    assert len(t1_blocks) == 1
    t1_rows = t1_blocks[0][1:]  # skip header
    t1_files = [
        ("3D LG 52ch I090 Full",  RES_LIN / "he3d_52ch_I090_full.csv"),
        ("3D LG 52ch I090 Kmax0", RES_LIN / "he3d_52ch_I090_kmax0.csv"),
        ("3D LG 52ch I090 Vee0",  RES_LIN / "he3d_52ch_I090_vee0.csv"),
        ("3D LG 88ch I090 Full",  RES_LIN / "he3d_88ch_I090_full.csv"),
        ("3D LG 52ch I090 dr128", RES_LIN / "he3d_52ch_I090_dr128.csv"),
        ("3D LG 52ch I150 Full",  RES_LIN / "he3d_52ch_I150_full.csv"),
        ("3D LG 88ch I150 Full",  RES_LIN / "he3d_88ch_I150_full.csv"),
        ("3D LG 52ch I200 Full",  RES_LIN / "he3d_52ch_I200_full.csv"),
        ("6D VG 112ch eps000",    RES_6D_112 / "he6d_vel_112ch_I090_full_eps000.csv"),
        ("6D VG 112ch eps020",    RES_6D_112 / "he6d_vel_112ch_I090_full_eps020.csv"),
        ("6D VG 112ch eps045",    RES_6D_112 / "he6d_vel_112ch_I090_full_eps045.csv"),
        ("6D VG 112ch eps050",    RES_6D_112 / "he6d_vel_112ch_I090_full_eps050.csv"),
        ("6D VG 112ch Kmax0 e0",  RES_6D_112 / "he6d_vel_112ch_I090_kmax0_eps000.csv"),
        ("6D VG 112ch Kmax0 e20", RES_6D_112 / "he6d_vel_112ch_I090_kmax0_eps020.csv"),
        ("6D VG 293ch eps000",    RES_6D_293 / "he6d_vel_293ch_I090_full_eps000.csv"),
        ("6D VG 293ch eps020",    RES_6D_293 / "he6d_vel_293ch_I090_full_eps020.csv"),
    ]
    assert len(t1_rows) == len(t1_files), f"Table I row count {len(t1_rows)} != {len(t1_files)}"
    st = {}
    for (lbl, fp), cells in zip(t1_files, t1_rows):
        s = trace_stats(fp)
        st[lbl] = s
        verify_ulp(f"Table I [{lbl}] N(Tp)", s["norm_end"], cells[3])
        m_sv0 = re.match(r"^([0-9.]+)\s*\[([0-9.]+)\]$", cells[4])
        assert m_sv0, f"Bad S_vN(0) cell: {cells[4]}"
        verify_ulp(f"Table I [{lbl}] S_vN(0)", s["svn0"], m_sv0.group(1))
        verify_ulp(f"Table I [{lbl}] S_vN(0) bits", s["svn_bits0"], m_sv0.group(2))
        m_pk = re.match(r"^([0-9.]+)\s*\(([^)]+)\)$", cells[5])
        assert m_pk, f"Bad dS_vN^pk cell: {cells[5]}"
        verify_ulp(f"Table I [{lbl}] dS_vN^pk", s["dsvn"], m_pk.group(1))
        if "---" not in m_pk.group(2):
            verify_ulp(f"Table I [{lbl}] t_pk/T0", s["t_pk_cyc"], m_pk.group(2))
        verify_ulp(f"Table I [{lbl}] dS_vN^ion", s["dsvn_ion"], cells[6])
        verify_ulp(f"Table I [{lbl}] S_lin(0)", s["slin0"], cells[7])
        verify_ulp(f"Table I [{lbl}] dS_lin^pk", s["dslin"], cells[8])
        pbi_tok, pii_tok = [x.strip() for x in cells[9].split("/")]
        verify_ulp(f"Table I [{lbl}] P_BI^max", s["pbi_max"], pbi_tok)
        verify_ulp(f"Table I [{lbl}] P_II^max", s["pii_max"], pii_tok)

    # =========================================================================
    # PART 2: SM Table S1 Static He Benchmark + Schmidt Shells + Ab Initio s0
    # =========================================================================
    print("=== PART 2: SM Table S1 Static He, Schmidt Shells & Ab Initio s0 (Live-Parsed) ===")
    ts1_rows = extract_table_blocks(sm_tex, "tab:sm_static")[0][1:]
    for l in range(6):
        cells = ts1_rows[l]
        j = json.loads((RES_SCH / f"he_gs_lmax{l}.json").read_text())
        s_vn = float(j["gs_s_vn"])
        s_lin = float(j["gs_s_lin"])
        pur_so = 0.5 * (1.0 - s_lin)
        cf = math.sqrt(2.0 * s_lin)
        verify_ulp(f"Table S1 lmax={l} E0", float(j["imag_final_energy"]), cells[1])
        verify_ulp(f"Table S1 lmax={l} S_vN (nats)", s_vn, cells[2])
        verify_ulp(f"Table S1 lmax={l} S_vN (bits)", s_vn / LN2, cells[3])
        verify_ulp(f"Table S1 lmax={l} S_lin", s_lin, cells[4])
        verify_ulp(f"Table S1 lmax={l} Tr[(rho_1^so)^2]", pur_so, cells[5])
        verify_ulp(f"Table S1 lmax={l} C_F", cf, cells[6])
        w_parts = [x.strip() for x in cells[7].split("/")]
        pops = j["channel_pops"]
        verify_ulp(f"Table S1 lmax={l} s-weight", float(pops[0]), w_parts[0])
        if "---" not in w_parts[1]:
            verify_ulp(f"Table S1 lmax={l} p-weight", float(pops[1]), w_parts[1])
        if "---" not in w_parts[2]:
            verify_ulp(f"Table S1 lmax={l} d-weight", float(pops[2]), w_parts[2])
    # Exact benchmark row of Table S1 (Hylleraas derived pur_so & C_F)
    bench_cells = ts1_rows[6]
    verify_ulp("Table S1 Exact S_vN (nats) = 0.0849*ln2", 0.0849 * LN2, bench_cells[2])
    verify_ulp("Table S1 Exact Tr[(rho_1^so)^2]", 0.5 * (1.0 - 0.01592), bench_cells[5])
    verify_ulp("Table S1 Exact C_F", math.sqrt(2.0 * 0.01592), bench_cells[6])

    # Schmidt natural-orbital shells (SM Sec. S2 prose, live-parsed)
    sch_rows = list(csv.DictReader((RES_SCH / "he_gs_lmax5_schmidt.csv").open()))
    lam = np.array([float(r["lambda_gs"]) for r in sch_rows], dtype=float)
    g_sh = extract_prose_group(
        sm_tex,
        r"\\lambda_\{1s\}=([0-9.]+)\$.*?\\lambda_\{2s\}=([0-9.]+)\$.*?\\lambda_\{2p\}=3\\times ([0-9.]+)\$.*?"
        r"\\lambda_\{3s\}=([0-9.\\times 10^\{\}-]+)\$.*?\\lambda_\{3p\}=3\\times ([0-9.\\times 10^\{\}-]+)\$.*?"
        r"\\lambda_\{3d\}=5\\times ([0-9.\\times 10^\{\}-]+)\$.*?\\lambda_\{4p\}=3\\times ([0-9.\\times 10^\{\}-]+)\$.*?"
        r"\\lambda_\{4d\}=5\\times ([0-9.\\times 10^\{\}-]+)\$.*?\\lambda_\{4f\}=7\\times ([0-9.\\times 10^\{\}-]+)\$",
        "SM Sec. S2 Schmidt shells",
    )
    for nm, raw_v, tok in [
        ("SM S2 lambda_1s", lam[0], g_sh[0]),
        ("SM S2 lambda_2s", lam[1], g_sh[1]),
        ("SM S2 lambda_2p", float(np.mean(lam[2:5])), g_sh[2]),
        ("SM S2 lambda_3s", lam[5], g_sh[3]),
        ("SM S2 lambda_3p", float(np.mean(lam[6:9])), g_sh[4]),
        ("SM S2 lambda_3d", float(np.mean(lam[9:14])), g_sh[5]),
        ("SM S2 lambda_4p", float(np.mean(lam[14:17])), g_sh[6]),
        ("SM S2 lambda_4d", float(np.mean(lam[17:22])), g_sh[7]),
        ("SM S2 lambda_4f", float(np.mean(lam[22:29])), g_sh[8]),
    ]:
        verify_ulp(nm, raw_v, tok)

    # Ab initio radial-grid overlaps (SM Sec. S2 prose, live-parsed!)
    ab = deep["section_6_overlap_schmidt_svd"]["ab_initio_radial_overlaps"]
    g10 = ab["by_grid"]["dr_0.10"]
    g16 = ab["by_grid"]["dr_0.16"]
    g_ab = extract_prose_group(
        sm_tex,
        r"at \$\\Delta r=0\.10\\,\\mathrm\{a\.u\.\}\$ \(\$N_r=(\d+)\$\), full correlated helium \(\$l_\{\\max\}=5\$\) "
        r"gives \$s_0=([0-9.]+)\$ \(\$1-s_0\^2=([0-9.]+)\\%\$, with \$([0-9.]+)\\%\$ direct projection onto \$\\mathrm\{He\}\^\{?\+\}?\(2s\)\$\), "
        r"matching Hartree--Fock \(\$s_\{\\mathrm\{HF\}\}=([0-9.]+)\$\) and \$l_\{\\max\}=3\$ \(\$([0-9.]+)\$\), "
        r"while \$K_\{\\max\}=0\$ gives \$s_0=([0-9.]+)\$ \(\$1-s_0\^2=([0-9.]+)\\%\$\)\.\s*"
        r"On the production grid \(\$?\\Delta r=0\.16\\,\\mathrm\{a\.u\.\}\$?, \$N_r=(\d+)\$\), full helium \(\$l_\{\\max\}=4\$\) "
        r"yields \$s_0=([0-9.]+)\$ \(\$1-s_0\^2=([0-9.]+)\\%\$, \$([0-9.]+)\\%\$ \$\\mathrm\{He\}\^\{?\+\}?\(2s\)\$\), "
        r"\$l_\{\\max\}=3\$ yields \$([0-9.]+)\$, \$K_\{\\max\}=0\$ yields \$([0-9.]+)\$, "
        r"and Hartree--Fock yields \$([0-9.]+)\$.*?\$s_\{\\mathrm\{var\}\}=([0-9.]+)\$",
        "SM Sec. S2 ab initio s0",
    )
    verify_ulp("SM S2 dr=0.10 Nr", float(g10["Nr"]), g_ab[0])
    verify_ulp("SM S2 dr=0.10 lmax=5 s0", g10["correlated_natural_orbital"]["Full_lmax5"]["s_NO"], g_ab[1])
    verify_ulp("SM S2 dr=0.10 lmax=5 1-s0^2 (%)", 100.0 * g10["correlated_natural_orbital"]["Full_lmax5"]["shakeup_1_minus_s2"], g_ab[2])
    verify_ulp("SM S2 dr=0.10 lmax=5 P_2s (%)", 100.0 * g10["correlated_natural_orbital"]["Full_lmax5"]["P_He_plus_ns"][1], g_ab[3])
    verify_ulp("SM S2 dr=0.10 s_HF", g10["hartree_fock"]["s_HF"], g_ab[4])
    verify_ulp("SM S2 dr=0.10 lmax=3 s0", g10["correlated_natural_orbital"]["Full_lmax3"]["s_NO"], g_ab[5])
    verify_ulp("SM S2 dr=0.10 Kmax=0 s0", g10["correlated_natural_orbital"]["Kmax0_lmax0"]["s_NO"], g_ab[6])
    verify_ulp("SM S2 dr=0.10 Kmax=0 1-s0^2 (%)", 100.0 * g10["correlated_natural_orbital"]["Kmax0_lmax0"]["shakeup_1_minus_s2"], g_ab[7])
    verify_ulp("SM S2 dr=0.16 Nr", float(g16["Nr"]), g_ab[8])
    verify_ulp("SM S2 dr=0.16 lmax=4 s0", g16["correlated_natural_orbital"]["Full_lmax4"]["s_NO"], g_ab[9])
    verify_ulp("SM S2 dr=0.16 lmax=4 1-s0^2 (%)", 100.0 * g16["correlated_natural_orbital"]["Full_lmax4"]["shakeup_1_minus_s2"], g_ab[10])
    verify_ulp("SM S2 dr=0.16 lmax=4 P_2s (%)", 100.0 * g16["correlated_natural_orbital"]["Full_lmax4"]["P_He_plus_ns"][1], g_ab[11])
    verify_ulp("SM S2 dr=0.16 lmax=3 s0", g16["correlated_natural_orbital"]["Full_lmax3"]["s_NO"], g_ab[12])
    verify_ulp("SM S2 dr=0.16 Kmax=0 s0", g16["correlated_natural_orbital"]["Kmax0_lmax0"]["s_NO"], g_ab[13])
    verify_ulp("SM S2 dr=0.16 s_HF", g16["hartree_fock"]["s_HF"], g_ab[14])
    verify_ulp("SM S2 variational s_var", ab["analytical_variational_Zeff_27_16"]["s_var"], g_ab[15])

    # =========================================================================
    # PART 3: SM Table S2 Dynamic Schmidt Spectra, In-Situ Core & Full-SVD Audit
    # =========================================================================
    print("=== PART 3: SM Table S2 Dynamic Schmidt Spectra & SVD Audit (Live-Parsed) ===")
    ts2_rows = extract_table_blocks(sm_tex, "tab:sm_schmidt")[0][1:]
    dyn = deep["section_6_overlap_schmidt_svd"]["dynamic_schmidt_and_svd_audits"]
    ts2_map = [
        ("3D I090 Full t0",   dyn["3D_LG_52ch_I090_Full"]["t_0_gs"], None),
        ("3D I090 Full 1.53", dyn["3D_LG_52ch_I090_Full"]["checkpoints"]["crest_1.53T0"], "cpp_vs_full_svd_s_vn_rel_err"),
        ("3D I090 Full 2.05", dyn["3D_LG_52ch_I090_Full"]["checkpoints"]["ion_2.05T0"],   "cpp_vs_full_svd_s_vn_rel_err"),
        ("3D I090 Full 3.00", dyn["3D_LG_52ch_I090_Full"]["checkpoints"]["end_3.00T0"],   "cpp_vs_full_svd_s_vn_rel_err"),
        ("3D I090 K0 1.53",   dyn["3D_LG_52ch_I090_Kmax0"]["checkpoints"]["crest_1.53T0"],"cpp_vs_full_svd_s_vn_rel_err"),
        ("3D I090 K0 2.05",   dyn["3D_LG_52ch_I090_Kmax0"]["checkpoints"]["ion_2.05T0"],  "cpp_vs_full_svd_s_vn_rel_err"),
        ("3D I200 Full 1.75", dyn["3D_LG_52ch_I200_Full"]["checkpoints"]["peak_1.75T0"],  "cpp_vs_full_svd_s_vn_rel_err"),
        ("3D I200 Full 2.05", dyn["3D_LG_52ch_I200_Full"]["checkpoints"]["ion_2.05T0"],   "cpp_vs_full_svd_s_vn_rel_err"),
        ("3D I200 Full 3.00", dyn["3D_LG_52ch_I200_Full"]["checkpoints"]["end_3.00T0"],   "cpp_vs_full_svd_s_vn_rel_err"),
        ("6D 112ch e20 1.53", dyn["6D_VG_112ch_eps020"]["checkpoints"]["crest_1.53T0"],   "cpp_vs_full_svd_s_vn_rel_err"),
        ("6D 112ch e20 2.05", dyn["6D_VG_112ch_eps020"]["checkpoints"]["ion_2.05T0"],     "cpp_vs_full_svd_s_vn_rel_err"),
    ]
    assert len(ts2_rows) == len(ts2_map), f"Table S2 rows {len(ts2_rows)} != {len(ts2_map)}"
    for (lbl, rec, err_key), cells in zip(ts2_map, ts2_rows):
        sv = rec["svd_audit"]
        verify_ulp(f"Table S2 [{lbl}] lam_0", sv["lambda_0"], cells[1])
        verify_ulp(f"Table S2 [{lbl}] lam_1", sv["lambda_1"], cells[2])
        verify_ulp(f"Table S2 [{lbl}] lam_2", sv["lambda_2"], cells[3])
        verify_ulp(f"Table S2 [{lbl}] sum_ge3", sv["sum_lambda_ge_3"], cells[4])
        pur_tok, cf_tok = [x.strip() for x in cells[5].split("/")]
        verify_ulp(f"Table S2 [{lbl}] Tr[(rho_1^so)^2]", sv["fermionic"]["purity_spin_orbital"], pur_tok)
        verify_ulp(f"Table S2 [{lbl}] C_F", sv["fermionic"]["fermionic_concurrence_CF"], cf_tok)
        if "---" not in cells[6]:
            ic = sv["in_situ_core"]
            m_core = re.match(r"^\$([0-9.]+)\\%\$\s*\(\$([0-9.]+)/([0-9.]+)\$\)$", cells[6])
            if not m_core:
                m_core = re.match(r"^\$([0-9.]+)\\%\$\s*\(([0-9.]+)/([0-9.]+)\)$", cells[6])
            assert m_core, f"Bad Core cell in Table S2 [{lbl}]: {cells[6]}"
            verify_ulp(f"Table S2 [{lbl}] Core 1s (%)", 100.0 * ic["frac_he_plus_1s"], m_core.group(1))
            verify_ulp(f"Table S2 [{lbl}] Core 2s (%)", 100.0 * ic["frac_he_plus_2s"], m_core.group(2))
            p2p = 100.0 * (ic["frac_he_plus_2p_m0"] + ic["frac_he_plus_2p_m1"])
            verify_ulp(f"Table S2 [{lbl}] Core 2p (%)", p2p, m_core.group(3))
            verify_ulp(f"Table S2 [{lbl}] s_in_situ", ic["effective_s_in_situ_sqrt_frac_neutral"], cells[7])
        verify_ulp(f"Table S2 [{lbl}] 1-eps_tr (%)", 100.0 * sv["trace_captured"], cells[8])
        if err_key is not None and "---" not in cells[9]:
            err_pct = 100.0 * rec[err_key]
            if "<" in cells[9]:
                lim, _ = parse_latex_num(cells[9].replace("<", ""))
                verify_bound(f"Table S2 [{lbl}] SVD err < {lim}%", err_pct < lim, err_pct, f"expected < {lim}%")
            else:
                verify_ulp(f"Table S2 [{lbl}] SVD err (%)", err_pct, cells[9])

    # =========================================================================
    # PART 4: SM Table S3 Matched-Timestamp Cross-Gauge/Basis (Top & Bottom)
    # =========================================================================
    print("=== PART 4: SM Table S3 Matched-Timestamp LG/VG (Live-Parsed) ===")
    ts3_blocks = extract_table_blocks(sm_tex, "tab:sm_matched")
    assert len(ts3_blocks) == 2
    ts3_top_hdr_ea = ts3_blocks[0][1]  # |E| / |A| row
    ts3_top_rows = ts3_blocks[0][2:]
    mt = deep["section_2_lineshine_audit"]["matched_timestamps_eps0"]
    col_keys = [
        "t_192.00_au_3.481_T0",
        "t_224.00_au_4.061_T0",
        "t_240.00_au_4.351_T0",
        "t_256.00_au_4.641_T0",
        "t_288.00_au_5.221_T0",
        "t_441.28_au_8.000_T0",
    ]
    # Check |E|/|A| header against 3D_VG_25ch / 6D_VG_112ch
    for ci, ck in enumerate(col_keys, start=1):
        e_tok, a_tok = [x.strip() for x in ts3_top_hdr_ea[ci].split("/")]
        ref_run = "6D_VG_112ch" if "6D_VG_112ch" in mt[ck] else "3D_VG_25ch"
        verify_ulp(f"Table S3 hdr |E| @{ck}", mt[ck][ref_run]["E_mag"], e_tok, extra_tol=0.0006)
        verify_ulp(f"Table S3 hdr |A| @{ck}", mt[ck][ref_run]["A_mag"], a_tok, extra_tol=0.001)
    run_keys = [
        "3D_LG_52ch", "3D_LG_52ch_dr128", "3D_LG_88ch",
        "3D_VG_25ch", "3D_VG_52ch", "3D_VG_52ch_dt005", "3D_VG_88ch",
        "6D_LG_112ch", "6D_VG_112ch", "6D_VG_293ch",
    ]
    assert len(ts3_top_rows) == len(run_keys)
    for rk, cells in zip(run_keys, ts3_top_rows):
        for ci, ck in enumerate(col_keys, start=1):
            if "---" in cells[ci]:
                continue
            verify_ulp(f"Table S3 top [{rk}] @{ck}", mt[ck][rk]["dS_vn"], cells[ci])

    # Table S3 bottom: 6D 112ch LG/VG by eps + VG V_ee=0 row
    ts3_bot_rows = ts3_blocks[1][1:]
    m_eps = deep["section_2_lineshine_audit"]["matched_6d_112ch_lg_vs_vg_by_eps"]
    eps_keys = ["eps_000", "eps_020", "eps_030", "eps_045"]
    t_bot_keys = ["4.061_T0", "4.641_T0", "5.221_T0", "8.000_T0"]
    for ek, cells in zip(eps_keys, ts3_bot_rows[:4]):
        for ci, tk in enumerate(t_bot_keys, start=1):
            lg_tok, vg_tok = [x.strip() for x in cells[ci].split("/")]
            verify_ulp(f"Table S3 bot [{ek}] LG @{tk}", m_eps[ek][tk]["LG_dS_vn"], lg_tok)
            verify_ulp(f"Table S3 bot [{ek}] VG @{tk}", m_eps[ek][tk]["VG_dS_vn"], vg_tok)
    # VG V_ee=0 row (row index 4)
    v0_cells = ts3_bot_rows[4]
    # Col 1: 4.06 T0: 3 separate sci numbers; Col 2: 4.64 T0: (a,b,c)x10^-4; Col 3: 5.22 T0: (a,b,c)x10^-4; Col 4: 8.00 T0: 3 sci numbers
    for ci, tk in enumerate(t_bot_keys, start=1):
        cell = v0_cells[ci]
        m_grp = re.match(r"^\$\(([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\)\{\\times\}10\^\{([+-]?\d+)\}\$$", cell)
        if m_grp:
            exp_s = m_grp.group(4)
            toks = [f"{m_grp.group(i)}\\times 10^{{{exp_s}}}" for i in (1, 2, 3)]
        else:
            toks = [x.strip() for x in cell.split(",")]
        assert len(toks) == 3, f"Bad V_ee=0 cell @{tk}: {cell}"
        for ek, tok in zip(["eps_000", "eps_020", "eps_045"], toks):
            verify_ulp(f"Table S3 VG Vee0 [{ek}] @{tk}", m_eps[ek][tk]["VG_vee0_s_vn"], tok)

    # =========================================================================
    # PART 5: SM Table S4 6D LG/VG Ladder + 3D SAE l_max + Compact 2e I_15=2.00
    # =========================================================================
    print("=== PART 5: SM Table S4 6D LG/VG Ladder & Angular Bounds (Live-Parsed) ===")
    ts4_rows = extract_table_blocks(sm_tex, "tab:sm_gauge_ang")[0]
    lad = deep["section_3_cpp_6d_gauge"]["ladder"]
    lad_keys = [
        "l1_L2_complete", "l2_L4_complete", "l3_L4_trunc",
        "l3_L6_complete", "l3_L4_trunc_vee0", "l3_L6_complete_vee0",
    ]
    for idx, lk in enumerate(lad_keys, start=1):
        cells = ts4_rows[idx]
        rec = lad[lk]
        for ci, kp in [(1, "2.00T0_Ecrest"), (2, "1.75T0_Acrest"), (3, "3.00T0_end")]:
            lg_tok, vg_tok = [x.strip() for x in cells[ci].split("/")]
            verify_ulp(f"Table S4 [{lk}] LG {kp}", rec["length"]["key_points"][kp]["dS_vn"], lg_tok)
            verify_ulp(f"Table S4 [{lk}] VG {kp}", rec["velocity"]["key_points"][kp]["dS_vn"], vg_tok)
        diff2 = abs(rec["length"]["key_points"]["2.00T0_Ecrest"]["dS_vn"] - rec["velocity"]["key_points"]["2.00T0_Ecrest"]["dS_vn"])
        c4 = cells[4]
        if "---" in c4:
            pass
        elif "<" in c4:
            lim, _ = parse_latex_num(c4.replace("<", ""))
            verify_bound(f"Table S4 [{lk}] |dLG-dVG| < {lim}", diff2 < lim, diff2, f"expected < {lim}")
        else:
            m_dp = re.match(r"^\$([^$]+)\$\s*(?:\(\$([0-9.]+)\\%\$\))?$", c4)
            assert m_dp, f"Bad diff cell in Table S4 [{lk}]: {c4}"
            verify_ulp(f"Table S4 [{lk}] |dLG-dVG| @2T0", diff2, m_dp.group(1))
            if m_dp.group(2):
                rel_pct = 100.0 * diff2 / abs(rec["length"]["key_points"]["2.00T0_Ecrest"]["dS_vn"])
                verify_ulp(f"Table S4 [{lk}] rel% @2T0", rel_pct, m_dp.group(2))

    # Mid sub-table: 3D SAE 1-N(Tp) rows (indices 8, 9)
    sae = deep["section_4_angular_I200"]["sae_3d_lmax_convergence"]
    for row_idx, ikey in [(8, "I150"), (9, "I200")]:
        cells = ts4_rows[row_idx]
        srec = {item["lmax"]: item for item in sae[ikey]}
        # ref lmax=16
        ref16 = srec[16]["ionization_1_minus_N"]
        for ci, lmk in [(1, 4), (2, 5), (3, 8)]:
            m_val = re.match(r"^\$([0-9.]+)\$\s*\(\$([+-]?[0-9.]+)\\%\$\)$", cells[ci])
            assert m_val, f"Bad SAE cell {ikey} lmax={lmk}: {cells[ci]}"
            ion_v = srec[lmk]["ionization_1_minus_N"]
            verify_ulp(f"Table S4 SAE {ikey} lmax={lmk} 1-N", ion_v, m_val.group(1))
            verify_ulp(f"Table S4 SAE {ikey} lmax={lmk} rel%", 100.0 * (ion_v - ref16) / ref16, m_val.group(2))
        # col 4: lmax=12 (rel%) / lmax=16
        m_1216 = re.match(r"^\$([0-9.]+)\$\s*\(\$([+-]?[0-9.]+)\\%\$\)\s*/\s*\$([0-9.]+)\$$", cells[4])
        assert m_1216, f"Bad SAE 12/16 cell {ikey}: {cells[4]}"
        ion12 = srec[12]["ionization_1_minus_N"]
        verify_ulp(f"Table S4 SAE {ikey} lmax=12 1-N", ion12, m_1216.group(1))
        verify_ulp(f"Table S4 SAE {ikey} lmax=12 rel%", 100.0 * (ion12 - ref16) / ref16, m_1216.group(2))
        verify_ulp(f"Table S4 SAE {ikey} lmax=16 1-N", ref16, m_1216.group(3))

    # Bottom sub-table: Compact 2e I_15=2.00 3-cyc LG (row index 11)
    c2e = deep["section_4_angular_I200"]["compact_2e_Nr160_52ch_vs_88ch"]
    sh2e = deep["section_4_angular_I200"]["compact_2e_shifts_52_to_88"]["I200_length_52_to_88"]
    c2_cells = ts4_rows[11]
    v52, v88 = [x.strip() for x in c2_cells[1].split("/")]
    verify_ulp("Table S4 Compact 2e 52ch dS_vN_pk", c2e["I200_52ch_length"]["dS_vn_pk"], v52)
    verify_ulp("Table S4 Compact 2e 88ch dS_vN_pk", c2e["I200_88ch_length"]["dS_vn_pk"], v88)
    l52, l88 = [x.strip() for x in c2_cells[2].split("/")]
    verify_ulp("Table S4 Compact 2e 52ch dS_lin_pk", c2e["I200_52ch_length"]["dS_lin_pk"], l52)
    verify_ulp("Table S4 Compact 2e 88ch dS_lin_pk", c2e["I200_88ch_length"]["dS_lin_pk"], l88)
    n52, n88 = [x.strip() for x in c2_cells[3].split("/")]
    verify_ulp("Table S4 Compact 2e 52ch N(Tp)", c2e["I200_52ch_length"]["norm_end"], n52)
    verify_ulp("Table S4 Compact 2e 88ch N(Tp)", c2e["I200_88ch_length"]["norm_end"], n88)
    m_sh = re.match(r"^\$([+-]?[0-9.]+)\\%\$.*?\$([+-]?[0-9.]+)\\%\$", c2_cells[4])
    assert m_sh, f"Bad Compact 2e shift cell: {c2_cells[4]}"
    verify_ulp("Table S4 Compact 2e dS_vN shift (%)", 100.0 * sh2e["dS_vn_pk_rel_change"], m_sh.group(1))
    verify_ulp("Table S4 Compact 2e dS_lin shift (%)", 100.0 * sh2e["dS_lin_pk_rel_change"], m_sh.group(2))

    # =========================================================================
    # PART 6: SM Table S5 CAP-Free Giant-Box vs CAP-Active (Live-Parsed)
    # =========================================================================
    print("=== PART 6: SM Table S5 CAP-Free Giant-Box vs CAP-Active (Live-Parsed) ===")
    ts5_rows = extract_table_blocks(sm_tex, "tab:sm_cap")[0][1:]
    ctrace = deep["section_5_cap_1d_control"]["cap_free_vs_cap_active_I130"]["comparison_trace"]
    for cells in ts5_rows:
        t_tgt = float(cells[0])
        rec = min(ctrace, key=lambda r: abs(r["t_cyc"] - t_tgt))
        assert abs(rec["t_cyc"] - t_tgt) < 0.01, f"No trace point near t={t_tgt}"
        m_nc = re.match(r"^([0-9.]+)\s*\(\$([0-9.]+)\\%\$\)$", cells[1])
        assert m_nc, f"Bad N_cap cell @{t_tgt}: {cells[1]}"
        N_c = rec["norm_cap_active"]
        verify_ulp(f"Table S5 t={t_tgt} N_cap", N_c, m_nc.group(1))
        verify_ulp(f"Table S5 t={t_tgt} dN (%)", 100.0 * (1.0 - N_c), m_nc.group(2))

        m_sv = re.match(r"^([0-9.]+)\s*/\s*([0-9.]+)\s*\(\$([0-9.]+)\\%\$\)$", cells[2])
        assert m_sv, f"Bad S_vN cell @{t_tgt}: {cells[2]}"
        verify_ulp(f"Table S5 t={t_tgt} S_vN^glob", rec["S_vn_global"], m_sv.group(1))
        verify_ulp(f"Table S5 t={t_tgt} S_vN^cond", rec["S_vn_cond"], m_sv.group(2))
        verify_ulp(f"Table S5 t={t_tgt} S_vN ratio (%)", 100.0 * rec["S_vn_cond_over_global"], m_sv.group(3))

        m_sl = re.match(r"^([0-9.]+)\s*/\s*([0-9.]+)\s*\(\$([0-9.]+)\\%\$\)$", cells[3])
        assert m_sl, f"Bad S_lin cell @{t_tgt}: {cells[3]}"
        verify_ulp(f"Table S5 t={t_tgt} S_lin^glob", rec["S_lin_global"], m_sl.group(1))
        verify_ulp(f"Table S5 t={t_tgt} S_lin^cond", rec["S_lin_cond"], m_sl.group(2))
        verify_ulp(f"Table S5 t={t_tgt} S_lin ratio (%)", 100.0 * rec["S_lin_cond_over_global"], m_sl.group(3))

        verify_ulp(f"Table S5 t={t_tgt} P_BI^glob", rec["P_BI_global"], cells[4])
        m_pb = re.match(r"^([0-9.]+)\s*\(([0-9.]+)\)$", cells[5])
        assert m_pb, f"Bad P_BI^cond cell @{t_tgt}: {cells[5]}"
        verify_ulp(f"Table S5 t={t_tgt} P_BI^cond", rec["P_BI_cond_box_normed"], m_pb.group(1))
        verify_ulp(f"Table S5 t={t_tgt} P_BI^cond Eq.(S10)", rec["P_BI_cond_formula_pred"], m_pb.group(2))

        lb = N_c * rec["S_lin_cond"]
        ub = rec["S_lin_cond"] + (1.0 - N_c * N_c) * (1.0 - rec["S_lin_cond"])
        verify_ulp(f"Table S5 t={t_tgt} Lower N*S_lin^cond", lb, cells[6])
        verify_ulp(f"Table S5 t={t_tgt} Upper Eq.(S11)", ub, cells[7])
        verify_bound(f"Table S5 t={t_tgt} Envelope holds", lb <= rec["S_lin_global"] <= ub, rec["S_lin_global"], f"[{lb:.4f}, {ub:.4f}]")

    # =========================================================================
    # PART 7: SM Table S6 Matched-Intensity 1D vs 3D & 1D Correlation Dial
    # =========================================================================
    print("=== PART 7: SM Table S6 Matched-Intensity 1D/3D & 1D Dial (Live-Parsed) ===")
    ts6_rows = extract_table_blocks(sm_tex, "tab:sm_1d3d")[0]
    m1d = deep["section_5_cap_1d_control"]["matched_intensity_1d_vs_3d"]
    for row_idx, ikey in [(1, "I090"), (2, "I150"), (3, "I200")]:
        cells = ts6_rows[row_idx]
        r = m1d[ikey]
        # col 1: Peak S_lin (ratio)
        m1 = re.match(r"^([0-9.]+)/([0-9.]+)\s*\(([0-9.]+)\)$", cells[1])
        assert m1
        verify_ulp(f"Table S6 {ikey} 1D Peak S_lin", r["1D"]["peak_s_lin"], m1.group(1))
        verify_ulp(f"Table S6 {ikey} 3D Peak S_lin", r["3D_52ch"]["peak_s_lin"], m1.group(2))
        verify_ulp(f"Table S6 {ikey} Peak S_lin ratio", r["ratio_1D_over_3D_peak_s_lin"], m1.group(3))
        # col 2: Post S_lin (ratio)
        m2 = re.match(r"^([0-9.]+)/([0-9.]+)\s*\(([0-9.]+)\)$", cells[2])
        assert m2
        verify_ulp(f"Table S6 {ikey} 1D Post S_lin", r["1D"]["final_s_lin"], m2.group(1))
        verify_ulp(f"Table S6 {ikey} 3D Post S_lin", r["3D_52ch"]["final_s_lin"], m2.group(2))
        verify_ulp(f"Table S6 {ikey} Post S_lin ratio", r["ratio_1D_over_3D_final_s_lin"], m2.group(3))
        # col 3: Peak S_vN (ratio)
        m3 = re.match(r"^([0-9.]+)/([0-9.]+)\s*\(([0-9.]+)\)$", cells[3])
        assert m3
        verify_ulp(f"Table S6 {ikey} 1D Peak S_vN", r["1D"]["peak_s_vn"], m3.group(1))
        verify_ulp(f"Table S6 {ikey} 3D Peak S_vN", r["3D_52ch"]["peak_s_vn"], m3.group(2))
        verify_ulp(f"Table S6 {ikey} Peak S_vN ratio", r["ratio_1D_over_3D_peak_s_vn"], m3.group(3))
        # col 4: N(Tp)
        n1, n3 = cells[4].split("/")
        verify_ulp(f"Table S6 {ikey} 1D N(Tp)", r["1D"]["final_norm"], n1)
        verify_ulp(f"Table S6 {ikey} 3D N(Tp)", r["3D_52ch"]["final_norm"], n3)
        # col 5: Static S_lin(0)
        s1, s3 = cells[5].split("/")
        verify_ulp(f"Table S6 {ikey} 1D S_lin(0)", r["1D"]["gs_s_lin"], s1)
        verify_ulp(f"Table S6 {ikey} 3D S_lin(0)", r["3D_52ch"]["gs_s_lin"], s3)

    # Bottom sub-table: 1D dial at I_15 = 2.25
    day1_dial = json.loads((RES_LIN / "day1_study_summary.json").read_text())["vee_dial"]
    for idx_d, rec_d in enumerate(day1_dial):
        ci = idx_d + 1
        verify_ulp(f"Table S6 1D Dial lam={rec_d['vee_scale']} S_lin(0)", float(rec_d["gs_s_lin"]), ts6_rows[5][ci])
        verify_ulp(f"Table S6 1D Dial lam={rec_d['vee_scale']} S_lin(Tp)", float(rec_d["final_s_lin"]), ts6_rows[6][ci])
        verify_ulp(f"Table S6 1D Dial lam={rec_d['vee_scale']} N(Tp)", float(rec_d["final_norm"]), ts6_rows[7][ci])

    # =========================================================================
    # PART 8: Main Text & SM Prose Claims, Ratios, Exact Gauge, DER, 3-Mode Math
    # =========================================================================
    print("=== PART 8: Main & SM Prose Numbers, Ratios, Exact Gauge, DER, 3-Mode Algebra ===")
    s09 = st["3D LG 52ch I090 Full"]
    s15 = st["3D LG 52ch I150 Full"]
    s15_88 = st["3D LG 88ch I150 Full"]
    s20 = st["3D LG 52ch I200 Full"]
    sk0 = st["3D LG 52ch I090 Kmax0"]
    e00 = st["6D VG 112ch eps000"]
    e20 = st["6D VG 112ch eps020"]
    e30 = trace_stats(RES_6D_112 / "he6d_vel_112ch_I090_full_eps030.csv")
    e45 = st["6D VG 112ch eps045"]
    e50 = st["6D VG 112ch eps050"]
    g00 = st["6D VG 293ch eps000"]
    g20 = st["6D VG 293ch eps020"]

    # Main Text line 93 surge factors, C_F, spin-orbital purity, 52->88ch drop, growth ratios
    g_m93 = extract_prose_group(
        main_tex,
        r"peak \$S_\{\\mathrm\{vN\}\}\(t\)\$ surges by factors of \$([0-9.]+)\$, \$([0-9.]+)\$ \(\$([0-9.]+)\$ in 88ch\), "
        r"and \$([0-9.]+)\$ \(reaching \$([0-9.]+)\\,\\mathrm\{nats\}\$.*?"
        r"surges by factors of \$([0-9.]+)\$, \$([0-9.]+)\$, and \$([0-9.]+)\$ "
        r"\(reaching \$([0-9.]+)\$, \$\\mathcal\{C\}_F=([0-9.]+)\$, spin-orbital purity \$([0-9.]+)<1/2\$\).*?"
        r"reduces \$\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{pk\}\}\$ by \$([0-9.]+)\\%\$ \(\$([0-9.]+)\\%\$ in \$\\Delta S_\{\\mathrm\{lin\}\}\^\{\\mathrm\{pk\}\}\$\).*?"
        r"grows \$([0-9.]+)\$-fold from \$I_\{15\}=0\.90\$ to \$2\.00\$ \(tracking \$P_\{\\mathrm\{BI\}\}\^\{\\max\}\$'s \$([0-9.]+)\$-fold rise "
        r"rather than \$P_\{\\mathrm\{II\}\}\^\{\\max\}\$'s \$([0-9.]+)\$-fold rise\), while \$K_\{\\max\}=0\$ halves \$S_\{\\mathrm\{vN\}\}\(0\)\$ "
        r"yet amplifies \$\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{pk\}\}\$ \$([0-9.]+)\$-fold along its \$([0-9.]+)\$-fold larger \$P_\{\\mathrm\{BI\}\}\^\{\\max\}\$",
        "Main Text line 93 intensity metrics",
    )
    verify_ulp("Main L93 I=0.90 S_vN surge", s09["svn_pk"] / s09["svn0"], g_m93[0])
    verify_ulp("Main L93 I=1.50 52ch S_vN surge", s15["svn_pk"] / s15["svn0"], g_m93[1])
    verify_ulp("Main L93 I=1.50 88ch S_vN surge", s15_88["svn_pk"] / s15_88["svn0"], g_m93[2])
    verify_ulp("Main L93 I=2.00 S_vN surge", s20["svn_pk"] / s20["svn0"], g_m93[3])
    verify_ulp("Main L93 I=2.00 S_vN^pk", s20["svn_pk"], g_m93[4])
    verify_ulp("Main L93 I=0.90 S_lin surge", s09["slin_pk"] / s09["slin0"], g_m93[5])
    verify_ulp("Main L93 I=1.50 S_lin surge", s15["slin_pk"] / s15["slin0"], g_m93[6])
    verify_ulp("Main L93 I=2.00 S_lin surge", s20["slin_pk"] / s20["slin0"], g_m93[7])
    verify_ulp("Main L93 I=2.00 S_lin^pk", s20["slin_pk"], g_m93[8])
    verify_ulp("Main L93 I=2.00 C_F^pk", math.sqrt(2.0 * s20["slin_pk"]), g_m93[9])
    verify_ulp("Main L93 I=2.00 Tr[(rho_1^so)^2]", 0.5 * (1.0 - s20["slin_pk"]), g_m93[10])
    verify_ulp("Main L93 I=1.50 52->88 dS_vN^pk drop (%)", 100.0 * (s15["dsvn"] - s15_88["dsvn"]) / s15["dsvn"], g_m93[11])
    verify_ulp("Main L93 I=1.50 52->88 dS_lin^pk drop (%)", 100.0 * (s15["dslin"] - s15_88["dslin"]) / s15["dslin"], g_m93[12])
    verify_ulp("Main L93 I=0.90->2.00 dS_vN growth", s20["dsvn"] / s09["dsvn"], g_m93[13])
    verify_ulp("Main L93 I=0.90->2.00 P_BI growth", s20["pbi_max"] / s09["pbi_max"], g_m93[14])
    verify_ulp("Main L93 I=0.90->2.00 P_II growth", s20["pii_max"] / s09["pii_max"], g_m93[15])
    verify_ulp("Main L93 Kmax=0 dS_vN amp", sk0["dsvn"] / s09["dsvn"], g_m93[16])
    verify_ulp("Main L93 Kmax=0 P_BI amp", sk0["pbi_max"] / s09["pbi_max"], g_m93[17])

    # Ellipticity switch & DER yields (Main lines 104-107)
    hi0, hm0, hv0 = der_hann(RES_6D_112 / "he6d_vel_112ch_I090_full_eps000.csv")
    hi50, hm50, _ = der_hann(RES_6D_112 / "he6d_vel_112ch_I090_full_eps050.csv")
    _, _, hvv0 = der_hann(RES_6D_112 / "he6d_vel_112ch_I090_vee0_eps000.csv")
    hi293_0, _, _ = der_hann(RES_6D_293 / "he6d_vel_293ch_I090_full_eps000.csv")
    hi293_20, _, _ = der_hann(RES_6D_293 / "he6d_vel_293ch_I090_full_eps020.csv")
    g_der = extract_prose_group(
        main_tex,
        r"DER plateau \$([0-9.\\times 10^\{\}]+)\$ above \$V_\{ee\}=0\$.*?collapses \$\\max_t P_\{\\mathrm\{II\}\}\$ by a factor of \$([0-9.]+)\$ "
        r"\(\$([0-9.\\times 10^\{\}]+)\$ after cycle~1\).*?by factors of \$([0-9.\\times 10^\{\}]+)\$ and \$([0-9.\\times 10^\{\}]+)\$",
        "Main L104 DER/P_II drops",
    )
    verify_ulp("Main L104 DER/Vee0 125-155", hv0 / hvv0, g_der[0])
    verify_ulp("Main L104 P_II drop (eps=0.45)", e00["pii_max"] / e45["pii_max"], g_der[1])
    verify_ulp("Main L104 P_II post-1cyc drop (eps=0.50)", e00["pii_post1"] / e50["pii_post1"], g_der[2])
    verify_ulp("Main L104 DER int 95-155 drop (eps=0.50)", hi0 / hi50, g_der[3])
    verify_ulp("Main L104 DER med 100-140 drop (eps=0.50)", hm0 / hm50, g_der[4])

    # Main Text Abstract numbers (live-parsed!)
    g_abs = extract_prose_group(
        main_tex,
        r"\$S_\{\\mathrm\{vN\}\}=([0-9.]+)\\,\\mathrm\{bits\}\$, \$S_\{\\mathrm\{lin\}\}=([0-9.]+)\$ at angular cutoff \$l_\{\\max\}=5\$.*?"
        r"surge by factors of \$([0-9.]+)\$ and \$([0-9.]+)\$ at \$I=1\.50\\times 10\^\{15\}.*?"
        r"\$([0-9.]+)\$- and \$([0-9.]+)\$-fold.*?"
        r"by a factor of \$([0-9.]+)\$.*?"
        r"retaining \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ at \$\\varepsilon=0\.45\\text\{--\}0\.50\$.*?"
        r"retains \$([0-9.]+)\\%\$ at \$\\varepsilon=0\.20\$ \(\$([0-9.]+)\\%\$ in 293 channels\) and \$([0-9.]+)\\%\$ at \$\\varepsilon=0\.30\$.*?"
        r"core overlap \$s_0=([0-9.]+)\$",
        "Main Abstract metrics",
    )
    j_l5 = json.loads((RES_SCH / "he_gs_lmax5.json").read_text())
    verify_ulp("Main Abs lmax=5 S_vN (bits)", float(j_l5["gs_s_vn"]) / LN2, g_abs[0])
    verify_ulp("Main Abs lmax=5 S_lin", float(j_l5["gs_s_lin"]), g_abs[1])
    verify_ulp("Main Abs I=1.50 S_vN surge", s15["svn_pk"] / s15["svn0"], g_abs[2])
    verify_ulp("Main Abs I=1.50 S_lin surge", s15["slin_pk"] / s15["slin0"], g_abs[3])
    verify_ulp("Main Abs I=2.00 S_vN surge", s20["svn_pk"] / s20["svn0"], g_abs[4])
    verify_ulp("Main Abs I=2.00 S_lin surge", s20["slin_pk"] / s20["slin0"], g_abs[5])
    verify_ulp("Main Abs P_II drop factor", e00["pii_max"] / e45["pii_max"], g_abs[6])
    verify_ulp("Main Abs Stark eps=0.50 ret (%)", 100.0 * e50["dsvn"] / e00["dsvn"], g_abs[7])
    verify_ulp("Main Abs Stark eps=0.45 ret (%)", 100.0 * e45["dsvn"] / e00["dsvn"], g_abs[8])
    verify_ulp("Main Abs ion eps=0.20 ret (%)", 100.0 * e20["dsvn_ion"] / e00["dsvn_ion"], g_abs[9])
    verify_ulp("Main Abs ion 293ch ret (%)", 100.0 * g20["dsvn"] / g00["dsvn"], g_abs[10])
    verify_ulp("Main Abs ion eps=0.30 ret (%)", 100.0 * e30["dsvn_ion"] / e00["dsvn_ion"], g_abs[11])
    verify_ulp("Main Abs ab initio s0", g16["correlated_natural_orbital"]["Full_lmax4"]["s_NO"], g_abs[12])

    # Main L106-107 retentions & 293ch checks (100% live-parsed!)
    lg45 = trace_stats(RES_6D_LG / "he6d_112ch_I090_full_eps045.csv")
    lg20 = trace_stats(RES_6D_LG / "he6d_112ch_I090_full_eps020.csv")
    i464 = int(np.argmin(np.abs(e45["tv"] - 4.64)))
    g_m106 = extract_prose_group(
        main_tex,
        r"retaining \$([0-9.]+)\\%\$ at \$\\varepsilon=0\.45\$ and \$([0-9.]+)\\%\$ at \$\\varepsilon=0\.50\$ "
        r"\(\$\\Delta S_\{\\mathrm\{lin\}\}\$: \$([0-9.]+)\\%, ([0-9.]+)\\%\$\), "
        r"even as \$1-N\(T_p\)\$ falls to \$([0-9.]+)\\%\$ and \$([0-9.]+)\\%\$.*?"
        r"drops \$\\Delta S_\{\\mathrm\{vN\}\}\$ \$([0-9.]+)\$-fold to \$([0-9.]+)\$\.\s*"
        r"Matched 6D LG reproduces this crest spike within \$([0-9.]+)\\%\$ \(\$([0-9.]+)\$; \$([0-9.]+)\\%\$ at \$\\varepsilon=0\.20\$\).*?"
        r"slight \$\+([0-9.]+)\\%\$ 112ch VG rise",
        "Main L106 Stark retentions",
    )
    verify_ulp("Main L106 eps=0.45 crest retention (%)", 100.0 * e45["dsvn"] / e00["dsvn"], g_m106[0])
    verify_ulp("Main L106 eps=0.50 crest retention (%)", 100.0 * e50["dsvn"] / e00["dsvn"], g_m106[1])
    verify_ulp("Main L106 eps=0.45 dS_lin retention (%)", 100.0 * e45["dslin"] / e00["dslin"], g_m106[2])
    verify_ulp("Main L106 eps=0.50 dS_lin retention (%)", 100.0 * e50["dslin"] / e00["dslin"], g_m106[3])
    verify_ulp("Main L106 eps=0.45 1-N retention (%)", 100.0 * e45["ion_loss"] / e00["ion_loss"], g_m106[4])
    verify_ulp("Main L106 eps=0.50 1-N retention (%)", 100.0 * e50["ion_loss"] / e00["ion_loss"], g_m106[5])
    verify_ulp("Main L106 eps=0.45 reversibility 4.06/4.64", e45["dsvn_crest"] / e45["dsv_arr"][i464], g_m106[6])
    verify_ulp("Main L106 eps=0.45 dS_vN @4.64", e45["dsv_arr"][i464], g_m106[7])
    verify_ulp("Main L106 6D LG vs VG eps=0.45 diff (%)", 100.0 * abs(e45["dsvn_crest"] - lg45["dsvn_crest"]) / lg45["dsvn_crest"], g_m106[8])
    verify_ulp("Main L106 6D LG eps=0.45 crest", lg45["dsvn_crest"], g_m106[9])
    verify_ulp("Main L106 6D LG vs VG eps=0.20 diff (%)", 100.0 * abs(e20["dsvn_crest"] - lg20["dsvn_crest"]) / lg20["dsvn_crest"], g_m106[10])
    verify_ulp("Main L106 112ch VG eps 0->0.20 crest bump (%)", 100.0 * (e20["dsvn_crest"] - e00["dsvn_crest"]) / e00["dsvn_crest"], g_m106[11])

    g_m107 = extract_prose_group(
        main_tex,
        r"retaining \$([0-9.]+)\\%\$ \(\$([0-9.]+)\\%\$ \$P_\{\\mathrm\{BI\}\}\$ retention\) at \$\\varepsilon=0\.20\$ "
        r"and \$([0-9.]+)\\%\$ at \$\\varepsilon=0\.30\$, before reaching \$([0-9.]+)\\%\$ and \$([0-9.]+)\\%\$ at \$\\varepsilon=0\.45\\text\{--\}0\.50\$ "
        r"\(where rotating \$([^$]+)\\approx ([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{a\.u\.\}\$.*?"
        r"\$\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{ion\}\}\$ retains \$([0-9.]+)\\%\$ \(\$([0-9.]+)\\%\$ ionization retention\) "
        r"and \$\\Delta S_\{\\mathrm\{lin\}\}\$ retains \$([0-9.]+)\\%\$, "
        r"while \$P_\{\\mathrm\{II\}\}\$ drops \$([0-9.]+)\$-fold \(\$([0-9.]+)\\%\$\) "
        r"and DER drops \$([0-9.]+)\$-fold \(\$([0-9.]+)\\%\$\)",
        "Main L107 ion & 293ch retentions",
    )
    verify_ulp("Main L107 112ch ion dS_vN retention (0.20, %)", 100.0 * e20["dsvn_ion"] / e00["dsvn_ion"], g_m107[0])
    verify_ulp("Main L107 112ch P_BI@5.22 retention (0.20, %)", 100.0 * e20["pbi_at_ion"] / e00["pbi_at_ion"], g_m107[1])
    verify_ulp("Main L107 112ch ion dS_vN retention (0.30, %)", 100.0 * e30["dsvn_ion"] / e00["dsvn_ion"], g_m107[2])
    verify_ulp("Main L107 112ch ion dS_vN retention (0.45, %)", 100.0 * e45["dsvn_ion"] / e00["dsvn_ion"], g_m107[3])
    verify_ulp("Main L107 112ch ion dS_vN retention (0.50, %)", 100.0 * e50["dsvn_ion"] / e00["dsvn_ion"], g_m107[4])
    # Check rotating field label vs value at 5.22 T0!
    r45_ck = [r for r in csv.DictReader((RES_6D_112 / "he6d_vel_112ch_I090_full_eps045.csv").open()) if float(r["s_vn"]) >= 0]
    r50_ck = [r for r in csv.DictReader((RES_6D_112 / "he6d_vel_112ch_I090_full_eps050.csv").open()) if float(r["s_vn"]) >= 0]
    row45_522 = min(r45_ck, key=lambda r: abs(float(r["t"]) / T0_400 - 5.221))
    row50_522 = min(r50_ck, key=lambda r: abs(float(r["t"]) / T0_400 - 5.221))
    if "E_y" in g_m107[5]:
        raw_e45_522, raw_e50_522 = abs(float(row45_522["ey"])), abs(float(row50_522["ey"]))
    else:
        raw_e45_522 = math.hypot(float(row45_522["ex"]), float(row45_522["ey"]))
        raw_e50_522 = math.hypot(float(row50_522["ex"]), float(row50_522["ey"]))
    verify_ulp(f"Main L107 eps=0.45 {g_m107[5]} @5.22", raw_e45_522, g_m107[6])
    verify_ulp(f"Main L107 eps=0.50 {g_m107[5]} @5.22", raw_e50_522, g_m107[7])
    verify_ulp("Main L107 293ch ion dS_vN retention (0.20, %)", 100.0 * g20["dsvn"] / g00["dsvn"], g_m107[8])
    verify_ulp("Main L107 293ch ion 1-N retention (0.20, %)", 100.0 * g20["ion_loss"] / g00["ion_loss"], g_m107[9])
    verify_ulp("Main L107 293ch dS_lin retention (0.20, %)", 100.0 * g20["dslin"] / g00["dslin"], g_m107[10])
    verify_ulp("Main L107 293ch P_II drop factor (0.20)", g00["pii_max"] / g20["pii_max"], g_m107[11])
    verify_ulp("Main L107 293ch P_II retention (0.20, %)", 100.0 * g20["pii_max"] / g00["pii_max"], g_m107[12])
    verify_ulp("Main L107 293ch DER drop factor (0.20)", hi293_0 / hi293_20, g_m107[13])
    verify_ulp("Main L107 293ch DER retention (0.20, %)", 100.0 * hi293_20 / hi293_0, g_m107[14])

    # Main L130 & SM L188 shake-up sum (2s + 2p at I=2.00 end)
    ic_i200_end = dyn["3D_LG_52ch_I200_Full"]["checkpoints"]["end_3.00T0"]["svd_audit"]["in_situ_core"]
    shake_2sp_pct = 100.0 * (ic_i200_end["frac_he_plus_2s"] + ic_i200_end["frac_he_plus_2p_m0"] + ic_i200_end["frac_he_plus_2p_m1"])
    g_m130_sh = extract_prose_group(main_tex, r"shake-up \(\$([0-9.]+)\\%\$ \$2s/2p\$", "Main L130 2s/2p shake-up")
    verify_ulp("Main L130 I=2.00 2s+2p shake-up (%)", shake_2sp_pct, g_m130_sh[0])
    g_s188_sh = extract_prose_group(sm_tex, r"shake-up \(\$([0-9.]+)\\%\$ \$2s/2p\$ population", "SM L188 2s/2p shake-up")
    verify_ulp("SM L188 I=2.00 2s+2p shake-up (%)", shake_2sp_pct, g_s188_sh[0])

    # Main L128 & SM L304 peak CAP loss bound across I_15=0.90 runs
    t1f = deep["section_2_lineshine_audit"]["table1_fermionic_and_three_mode"]
    max_pk_loss_i090_all = max(100.0 * v["peak"]["cap_loss_at_pk"] for k, v in t1f.items() if "I090" in k or "6D" in k)
    g_m128_cap = extract_prose_group(main_tex, r"matching 3D \$I_\{15\}=2\.00\$'s \$([0-9.]+)\\%\$ peak loss and \$<([0-9.]+)\\%\$ at \$I_\{15\}=0\.90\$", "Main L128 peak CAP loss")
    verify_ulp("Main L128 3D I200 peak CAP loss (%)", 100.0 * t1f["3D_LG_52ch_I200_Full"]["peak"]["cap_loss_at_pk"], g_m128_cap[0])
    # Check whether the stated upper bound at I15=0.90 actually covers ALL I15=0.90 runs (or only 3D LG/6D 112ch if qualified)
    m128_lim = float(g_m128_cap[1])
    verify_bound(f"Main L128 I090 peak CAP loss < {m128_lim}% (all I090 runs, max=293ch {max_pk_loss_i090_all:.2f}%)", max_pk_loss_i090_all < m128_lim, max_pk_loss_i090_all, f"expected < {m128_lim}%")

    g_s304_cap = extract_prose_group(
        sm_tex,
        r"Across all ([^$]*)\$I_\{15\}=0\.90\$[^,]+,\s*\$1-N\(T_p\)\\le ([0-9.]+)\\%\$ \(\$([0-9.]+)\\%\$ at \$\\varepsilon=0\.50\$;\s*\$<([0-9.]+)\\%\$ at peak\)",
        "SM L304 I090 CAP summary",
    )
    qual_s304 = g_s304_cap[0].lower()
    i090_end_losses = [
        100.0 * v["end"]["cap_loss_end"]
        for k, v in t1f.items()
        if ("I090" in k or "6D" in k) and ("Kmax0" not in k or "full" not in qual_s304)
    ]
    verify_bound(f"SM L304 I090 end CAP loss <= {g_s304_cap[1]}%", max(i090_end_losses) <= float(g_s304_cap[1]) + 0.05, max(i090_end_losses), f"expected <= {g_s304_cap[1]}%")
    verify_ulp("SM L304 eps=0.50 end loss (%)", 100.0 * t1f["6D_VG_112ch_eps050"]["end"]["cap_loss_end"], g_s304_cap[2])
    verify_bound(f"SM L304 I090 peak CAP loss < {g_s304_cap[3]}% (all I090 runs)", max_pk_loss_i090_all < float(g_s304_cap[3]), max_pk_loss_i090_all, f"expected < {g_s304_cap[3]}%")

    # SM L246 6D collapse factors & P_{l=4}/P_{l=3} (live-parsed!)
    g_s246 = extract_prose_group(
        sm_tex,
        r"by a factor of \$([0-9.]+)\$ at the flat-top E-crest \(\$2\.00\\,T_0\$:\s*\$([0-9.]+)\$ vs\.\\\s*\$([0-9.]+)\$, \$([0-9.]+)\\%\$ agreement\), "
        r"\$([0-9.]+)\$-fold at the A-crest.*?\$([0-9.]+)\$-fold post-pulse \(\$3\.00\\,T_0\$:\s*\$([0-9.]+)\\%\$ agreement\).*?"
        r"reduces \$\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{pk\}\}\$ by \$([0-9.]+)\\%\$ and \$\\Delta S_\{\\mathrm\{lin\}\}\^\{\\mathrm\{pk\}\}\$ by \$([0-9.]+)\\%\$.*?"
        r"\(\$([0-9.]+)\$ vs\.\\\s*\$([0-9.]+)\$\)\.\s*At \$I_\{15\}=2\.00\$ \(barrier-suppression regime, \$P_\{l=4\}/P_\{l=3\}=([0-9.]+)\$\)",
        "SM L246 6D collapse & I150/I200 bounds",
    )
    j_i200 = json.loads((RES_LIN / "he3d_52ch_I200_full.json").read_text())
    r_l4_l3 = j_i200["channel_pops"][33] / j_i200["channel_pops"][23]
    verify_ulp("SM L246 I150 52->88 dS_vN drop (%)", 100.0 * (s15["dsvn"] - s15_88["dsvn"]) / s15["dsvn"], g_s246[7])
    verify_ulp("SM L246 I150 52->88 dS_lin drop (%)", 100.0 * (s15["dslin"] - s15_88["dslin"]) / s15["dslin"], g_s246[8])
    verify_ulp("SM L246 I150 52ch dS_ion/P_BI", s15["dsvn_ion"] / s15["pbi_at_ion"], g_s246[9])
    verify_ulp("SM L246 I150 88ch dS_ion/P_BI", s15_88["dsvn_ion"] / s15_88["pbi_at_ion"], g_s246[10])
    verify_ulp("SM L246 I200 P_{l=4}/P_{l=3}", r_l4_l3, g_s246[11])

    # SM Sec. S1.3 exact SVD bounds & R_c sensitivity (live-parsed!)
    g_s13 = extract_prose_group(
        sm_tex,
        r"captures \$([0-9.]+)\\%\\text\{--\}100\.00000\\%\$ of \$\\mathrm\{Tr\}\\,\\rho_1\(t\)\$ "
        r"\(worst-case discarded trace \$\\varepsilon_\{\\mathrm\{tr\}\}=([0-9.\\times 10^\{\}-]+)\$ at the \$I_\{15\}=2\.00\$ peak, "
        r"Fannes--Audenaert tail bound \$\\le ([0-9.\\times 10^\{\}-]+)\\,\\mathrm\{nats\}\$\).*?"
        r"P_\{\\mathrm\{BI\}\}=([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\\times 10\^\{-2\}\$",
        "SM Sec. S1.3 SVD & R_c",
    )
    i200_pk = dyn["3D_LG_52ch_I200_Full"]["checkpoints"]["peak_1.75T0"]["svd_audit"]
    verify_ulp("SM S1.3 min trace captured (%)", 100.0 * i200_pk["trace_captured"], g_s13[0])
    verify_ulp("SM S1.3 worst discarded trace", i200_pk["discarded_trace_eps"], g_s13[1])
    verify_ulp("SM S1.3 Fannes-Audenaert bound", i200_pk["fannes_tail_upper_bound"], g_s13[2])
    for rc_k, tok in zip(["Rc_8", "Rc_10", "Rc_12", "Rc_15"], g_s13[3:7]):
        verify_ulp(f"SM S1.3 I200 peak P_BI ({rc_k})", 100.0 * i200_pk["partitions"][rc_k]["P_BI"], tok)

    # SM Sec. S3 depletion-corrected s_eff values (live-parsed!)
    t1f = deep["section_2_lineshine_audit"]["table1_fermionic_and_three_mode"]
    g_s3 = extract_prose_group(
        sm_tex,
        r"adds \$([0-9.]+)\\,\\mathrm\{nats\}\$ at \$I_\{15\}=0\.90\$ and \$([0-9.]+)\\,\\mathrm\{nats\}\$ at \$I_\{15\}=2\.00\$.*?"
        r"3D LG 52ch Full \(\$\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{corr\}\}=([0-9.]+)\$, \$s_\{\\mathrm\{eff\}\}=([0-9.]+)\$\) "
        r"and \$K_\{\\max\}=0\$ \(\$\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{corr\}\}=([0-9.]+)\$, \$s_\{\\mathrm\{eff\}\}=([0-9.]+)\$\).*?"
        r"\$I_\{15\}=2\.00\$, \$s_\{\\mathrm\{eff\}\}=([0-9.]+)\$.*?\$s_\{\\mathrm\{eff\}\}=([0-9.]+)\\text\{--\}([0-9.]+)\$",
        "SM Sec. S3 depletion correction",
    )
    verify_ulp("SM S3 depl add I090", t1f["3D_LG_52ch_I090_Full"]["ion"]["P_BI"] * t1f["3D_LG_52ch_I090_Full"]["gs"]["s_vn_nats"], g_s3[0])
    verify_ulp("SM S3 depl add I200", t1f["3D_LG_52ch_I200_Full"]["ion"]["P_BI"] * t1f["3D_LG_52ch_I200_Full"]["gs"]["s_vn_nats"], g_s3[1])
    verify_ulp("SM S3 I090 Full dS_corr", t1f["3D_LG_52ch_I090_Full"]["ion"]["dS_vn_depletion_corr"], g_s3[2])
    verify_ulp("SM S3 I090 Full s_eff", t1f["3D_LG_52ch_I090_Full"]["ion"]["s_eff_from_depl_corr_dSvn"], g_s3[3])
    verify_ulp("SM S3 I090 Kmax0 dS_corr", t1f["3D_LG_52ch_I090_Kmax0"]["ion"]["dS_vn_depletion_corr"], g_s3[4])
    verify_ulp("SM S3 I090 Kmax0 s_eff", t1f["3D_LG_52ch_I090_Kmax0"]["ion"]["s_eff_from_depl_corr_dSvn"], g_s3[5])
    verify_ulp("SM S3 I200 Full s_eff", t1f["3D_LG_52ch_I200_Full"]["ion"]["s_eff_from_depl_corr_dSvn"], g_s3[6])
    verify_ulp("SM S3 6D eps=0.00 s_eff", t1f["6D_VG_112ch_eps000"]["ion"]["s_eff_from_depl_corr_dSvn"], g_s3[7])
    verify_ulp("SM S3 6D eps=0.50 s_eff", t1f["6D_VG_112ch_eps050"]["ion"]["s_eff_from_depl_corr_dSvn"], g_s3[8])

    # SM Sec. S4 exact 1D+1D gauge invariance & 6D collapse ratios (live-parsed!)
    g_s4 = extract_prose_group(
        sm_tex,
        r"\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{pk\}\}=([0-9.]+)\$[^)]*\) gives "
        r"\$\\max_t\|\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{LG\}\}-\\Delta S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{VG\}\}\|=([0-9.\\times 10^\{\}-]+)\$, "
        r"\$\\max_t\|\\Delta S_\{\\mathrm\{lin\}\}\|=([0-9.\\times 10^\{\}-]+)\$, "
        r"\$\\max_t\|\\Delta\\lambda_k\|=([0-9.\\times 10^\{\}-]+)\$, "
        r"and wavefunction transformation residual \$\\\|\\Psi_\{\\mathrm\{VG\}\}-e\^\{-iA\(x_1\+x_2\)\}\\Psi_\{\\mathrm\{LG\}\}\\\|_2\\le ([0-9.\\times 10^\{\}-]+)\$",
        "SM Sec. S4 exact 1D gauge",
    )
    s1g = deep["section_1_exact_1d_gauge"]["exact_1d_400nm_lg_vs_vg"]
    verify_ulp("SM S4 1D gauge pk dS_vN", s1g["peak_delta_s_vn"], g_s4[0])
    verify_ulp("SM S4 1D gauge max|dS_vN|", s1g["max_abs_diff_s_vn"], g_s4[1])
    verify_ulp("SM S4 1D gauge max|dS_lin|", s1g["max_abs_diff_s_lin"], g_s4[2])
    verify_ulp("SM S4 1D gauge max|dlam|", s1g["max_abs_diff_lambda"], g_s4[3])
    verify_ulp("SM S4 1D gauge wf L2 err", s1g["max_wf_local_unitary_l2_err"], g_s4[4])

    # 6D LG/VG collapse ratios (123-fold, 26-fold, 44-fold — live-parsed from g_s246!)
    d1_e = abs(lad["l1_L2_complete"]["length"]["key_points"]["2.00T0_Ecrest"]["dS_vn"] - lad["l1_L2_complete"]["velocity"]["key_points"]["2.00T0_Ecrest"]["dS_vn"])
    d3_e = abs(lad["l3_L6_complete"]["length"]["key_points"]["2.00T0_Ecrest"]["dS_vn"] - lad["l3_L6_complete"]["velocity"]["key_points"]["2.00T0_Ecrest"]["dS_vn"])
    d1_a = abs(lad["l1_L2_complete"]["length"]["key_points"]["1.75T0_Acrest"]["dS_vn"] - lad["l1_L2_complete"]["velocity"]["key_points"]["1.75T0_Acrest"]["dS_vn"])
    d3_a = abs(lad["l3_L6_complete"]["length"]["key_points"]["1.75T0_Acrest"]["dS_vn"] - lad["l3_L6_complete"]["velocity"]["key_points"]["1.75T0_Acrest"]["dS_vn"])
    d1_p = abs(lad["l1_L2_complete"]["length"]["key_points"]["3.00T0_end"]["dS_vn"] - lad["l1_L2_complete"]["velocity"]["key_points"]["3.00T0_end"]["dS_vn"])
    d3_p = abs(lad["l3_L6_complete"]["length"]["key_points"]["3.00T0_end"]["dS_vn"] - lad["l3_L6_complete"]["velocity"]["key_points"]["3.00T0_end"]["dS_vn"])
    verify_ulp("SM L246 6D E-crest collapse factor", d1_e / d3_e, g_s246[0])
    verify_ulp("SM L246 6D (3,6) E-crest LG", lad["l3_L6_complete"]["length"]["key_points"]["2.00T0_Ecrest"]["dS_vn"], g_s246[1])
    verify_ulp("SM L246 6D (3,6) E-crest VG", lad["l3_L6_complete"]["velocity"]["key_points"]["2.00T0_Ecrest"]["dS_vn"], g_s246[2])
    verify_ulp("SM L246 6D (3,6) E-crest rel%", 100.0 * d3_e / lad["l3_L6_complete"]["length"]["key_points"]["2.00T0_Ecrest"]["dS_vn"], g_s246[3])
    verify_ulp("SM L246 6D A-crest collapse factor", d1_a / d3_a, g_s246[4])
    verify_ulp("SM L246 6D post-pulse collapse factor", d1_p / d3_p, g_s246[5])
    verify_ulp("SM L246 6D (3,6) post-pulse rel%", 100.0 * d3_p / lad["l3_L6_complete"]["length"]["key_points"]["3.00T0_end"]["dS_vn"], g_s246[6])

    # Table I fermionic concurrence & spin-orbital purity spans (SM Sec. S5 prose, live-parsed!)
    g_cf = extract_prose_group(
        sm_tex,
        r"peak two-orbital fermionic concurrence spans \$\\mathcal\{C\}_F=([0-9.]+)\\text\{--\}([0-9.]+)\$ "
        r"with spin-orbital purity \$\\mathrm\{Tr\}\[\(\\rho_1\^\{\(\\mathrm\{so\}\)\}\)\^2\]=([0-9.]+)\\text\{--\}([0-9.]+)<1/2\$",
        "SM Sec. S5 Table I C_F range",
    )
    cf_vals = [v["peak"]["fermionic_concurrence_CF"] for k, v in t1f.items() if "Vee0" not in k]
    so_vals = [v["peak"]["purity_spin_orbital"] for k, v in t1f.items() if "Vee0" not in k]
    verify_ulp("SM S5 Table I min C_F", min(cf_vals), g_cf[0])
    verify_ulp("SM S5 Table I max C_F", max(cf_vals), g_cf[1])
    verify_ulp("SM S5 Table I max Tr[(rho_1^so)^2]", max(so_vals), g_cf[2])
    verify_ulp("SM S5 Table I min Tr[(rho_1^so)^2]", min(so_vals), g_cf[3])

    # CAP-free post-pulse plateau % of peak (SM Sec. S5 prose, live-parsed!)
    g_plat = extract_prose_group(
        sm_tex,
        r"\$S_\{\\mathrm\{vN\}\}\^\{\\mathrm\{global\}\}=([0-9.]+)\\,\\mathrm\{nats\}\$, \$([0-9.]+)\\%\$ of its \$([0-9.]+)\$ peak; "
        r"\$S_\{\\mathrm\{lin\}\}\^\{\\mathrm\{global\}\}=([0-9.]+)\$, \$([0-9.]+)\\%\$ of its \$([0-9.]+)\$ peak\)",
        "SM Sec. S5 global plateau",
    )
    c_end = min(ctrace, key=lambda r: abs(r["t_cyc"] - 6.0))
    pk_svn_g = max(r["S_vn_global"] for r in ctrace)
    pk_slin_g = max(r["S_lin_global"] for r in ctrace)
    verify_ulp("SM S5 global end S_vN", c_end["S_vn_global"], g_plat[0])
    verify_ulp("SM S5 global end/pk S_vN (%)", 100.0 * c_end["S_vn_global"] / pk_svn_g, g_plat[1])
    verify_ulp("SM S5 global pk S_vN", pk_svn_g, g_plat[2])
    verify_ulp("SM S5 global end S_lin", c_end["S_lin_global"], g_plat[3])
    verify_ulp("SM S5 global end/pk S_lin (%)", 100.0 * c_end["S_lin_global"] / pk_slin_g, g_plat[4])
    verify_ulp("SM S5 global pk S_lin", pk_slin_g, g_plat[5])

    # Analytical 3-mode M @ M^T & box partition exact identities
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
    verify_exact("3-mode exact rho_23 == 0", max_rho23, 0.0, abs_tol=1e-15)
    verify_exact("3-mode closed-form S_lin vs M@M^T", max_slin_err, 0.0, abs_tol=1e-15)
    verify_exact("3-mode closed-form det(rho_1)", max_det_err, 0.0, abs_tol=1e-15)

    for lbl_p, fp_p in [("3D I200", RES_LIN / "he3d_52ch_I200_full.csv"), ("6D eps020", RES_6D_112 / "he6d_vel_112ch_I090_full_eps020.csv")]:
        dp = load_csv(fp_p)
        part_err = float(np.max(np.abs((dp["p_bb"] + dp["p_bi"] + dp["p_ii"]) - dp["norm"])))
        verify_exact(f"Box partition P_BB+P_BI+P_II==N(t) ({lbl_p})", part_err, 0.0, abs_tol=1e-12)

    n_pass = sum(1 for c in checks if c[0] == "PASS")
    n_fail = sum(1 for c in checks if c[0] == "FAIL")
    print(f"\n=== PAPER 3 LAYER 2 LIVE-PARSED SUMMARY: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED ===")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
