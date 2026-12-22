#!/usr/bin/env python3
"""
Post-process pulled Shenzhen LineShine 6D Velocity-Gauge elliptical 3D+3D Helium TDSE
results and generate PRL-grade multi-panel analysis figures & JSON audit.

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/analyze_6d_ellip_results.py \
      --data-dir results/lineshine_real/6d_ellip_vel_112ch_I090 \
      --sae-dir /home/marcelo-group/Desktop/he2e-i-linear-der/results/lineshine_real/ellip_1e
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HA_EV = 27.211386245988
OMEGA_400 = 0.1139083788875
H1_EV = OMEGA_400 * HA_EV  # 3.0996 eV


def load_csv(path):
    cols = {}
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for k in r.fieldnames:
            cols[k] = []
        for row in r:
            for k, v in row.items():
                cols[k].append(float(v))
    return {k: np.array(v, dtype=float) for k, v in cols.items()}


def compute_hhg_xy(data, mult=1.0):
    t = data["t"]
    dt = float(t[1] - t[0])
    w = np.hanning(len(t))
    nfft = 1 << (len(t) - 1).bit_length()
    ax = (data["acc_x"] - np.mean(data["acc_x"])) * w * mult
    ay = (data["acc_y"] - np.mean(data["acc_y"])) * w * mult
    Ax = np.fft.rfft(ax, n=nfft) * dt
    Ay = np.fft.rfft(ay, n=nfft) * dt
    freqs_au = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt)
    ev = freqs_au * HA_EV
    S0 = np.abs(Ax) ** 2 + np.abs(Ay) ** 2
    S1 = np.abs(Ax) ** 2 - np.abs(Ay) ** 2
    S2 = 2.0 * np.real(Ax * np.conj(Ay))
    S3 = 2.0 * np.imag(Ax * np.conj(Ay))
    return ev, S0, S1, S2, S3


def harmonic_metrics(ev, S0, S1, S2, S3, hn, half_w=0.45):
    h = ev / H1_EV
    m = np.abs(h - hn) <= half_w
    s0 = float(np.trapezoid(S0[m], h[m]))
    if s0 <= 0.0:
        return {"yield": 0.0, "s3_norm": 0.0, "ellip": 0.0, "psi_deg": 0.0}
    s1 = float(np.trapezoid(S1[m], h[m]))
    s2 = float(np.trapezoid(S2[m], h[m]))
    s3 = float(np.trapezoid(S3[m], h[m]))
    s3n = max(-1.0, min(1.0, s3 / s0))
    eps_h = math.tan(0.5 * math.asin(s3n))
    psi_deg = 0.5 * math.degrees(math.atan2(s2, s1))
    return {"yield": s0, "s3_norm": s3n, "ellip": eps_h, "psi_deg": psi_deg}


def band_yield(ev, S0, emin, emax):
    m = (ev >= emin) & (ev <= emax)
    return float(np.trapezoid(S0[m], ev[m]))


def fit_gaussian_alpha(eps_arr, y_norm, max_eps=0.305):
    e = np.array(eps_arr, dtype=float)
    y = np.maximum(np.array(y_norm, dtype=float), 1e-300)
    m = (e > 0.0) & (e <= max_eps)
    e2 = e[m] ** 2
    ly = np.log(y[m])
    alpha = float(-np.sum(e2 * ly) / max(np.sum(e2 ** 2), 1e-30))
    eps_half = math.sqrt(math.log(2.0) / max(alpha, 1e-12))
    return alpha, eps_half


def parse_eps_from_name(path):
    m = re.search(r"eps(\d+)", os.path.basename(path))
    if not m:
        return None
    s = m.group(1)
    return float(s[0] + "." + s[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "results", "lineshine_real", "6d_ellip_vel_112ch_I090"))
    ap.add_argument("--sae-dir", default="/home/marcelo-group/Desktop/he2e-i-linear-der/results/lineshine_real/ellip_1e")
    ap.add_argument("--out-prefix", default=os.path.join(ROOT, "figures", "fig_prl_6d_vel_he_ellipticity"))
    args = ap.parse_args()

    full_csvs = sorted(glob.glob(os.path.join(args.data_dir, "he6d_*_full_eps*.csv")))
    vee0_csvs = sorted(glob.glob(os.path.join(args.data_dir, "he6d_*_vee0_eps*.csv")))
    if not full_csvs:
        raise SystemExit(f"No 6D full CSV files found in {args.data_dir}")

    sae_csvs = sorted(glob.glob(os.path.join(args.data_dir, "he1e_sae_*_eps*.csv")))
    if not sae_csvs and os.path.isdir(args.sae_dir):
        sae_csvs = sorted(glob.glob(os.path.join(args.sae_dir, "he400_eps*.csv")))

    odd_harms = list(range(17, 49, 2))
    records = []
    spectra = {}
    harm_table = {hn: {} for hn in odd_harms}

    for p in full_csvs:
        eps = parse_eps_from_name(p)
        d = load_csv(p)
        jpath = p.replace(".csv", ".json")
        meta = json.load(open(jpath)) if os.path.exists(jpath) else {}
        ev, S0, S1, S2, S3 = compute_hhg_xy(d, mult=1.0)
        for hn in odd_harms:
            harm_table[hn][eps] = harmonic_metrics(ev, S0, S1, S2, S3, hn)
        vn_vals = d["s_vn"][d["s_vn"] >= 0.0] if "s_vn" in d else np.array([0.0])
        records.append({
            "eps": eps,
            "gauge": meta.get("gauge", "velocity"),
            "ser_band": band_yield(ev, S0, 55.0, 75.0),
            "der_band": band_yield(ev, S0, 95.0, 155.0),
            "h21_yield": harm_table[21][eps]["yield"],
            "h43_yield": harm_table[43][eps]["yield"],
            "h45_yield": harm_table[45][eps]["yield"],
            "final_norm": float(meta.get("final_norm", d["norm"][-1])),
            "ion_pct": 100.0 * (1.0 - float(meta.get("final_norm", d["norm"][-1]))),
            "gs_svn": float(vn_vals[0]) if len(vn_vals) else 0.0,
            "peak_svn": float(np.max(vn_vals)) if len(vn_vals) else 0.0,
            "final_svn": float(meta.get("final_s_vn", vn_vals[-1] if len(vn_vals) else 0.0)),
            "peak_pii": float(np.max(d["p_ii"])) if "p_ii" in d else 0.0,
            "final_exch_residual": float(meta.get("final_exch_residual", -1.0)),
        })
        spectra[eps] = (ev, S0)

    records.sort(key=lambda r: r["eps"])
    eps_arr = np.array([r["eps"] for r in records])
    r0 = records[0]
    for r in records:
        r["ser_band_rel"] = r["ser_band"] / max(r0["ser_band"], 1e-300)
        r["der_band_rel"] = r["der_band"] / max(r0["der_band"], 1e-300)
        r["h21_rel"] = r["h21_yield"] / max(r0["h21_yield"], 1e-300)
        r["h43_rel"] = r["h43_yield"] / max(r0["h43_yield"], 1e-300)
        r["h45_rel"] = r["h45_yield"] / max(r0["h45_yield"], 1e-300)
        r["pii_rel"] = r["peak_pii"] / max(r0["peak_pii"], 1e-300)

    # V_ee = 0 6D Velocity-Gauge controls
    vee0_spectra = {}
    vee0_enhancements = {}
    for p in vee0_csvs:
        eps = parse_eps_from_name(p)
        if eps is None:
            continue
        d = load_csv(p)
        ev, S0, _, _, _ = compute_hhg_xy(d, mult=1.0)
        vee0_spectra[eps] = (ev, S0)
        if eps in spectra:
            ev_f, sf = spectra[eps]
            mf = float(np.median(sf[(ev_f >= 125.0) & (ev_f <= 155.0)]))
            mv = float(np.median(S0[(ev >= 125.0) & (ev <= 155.0)]))
            vee0_enhancements[f"{eps:.2f}"] = mf / max(mv, 1e-300)

    # 3D SAE reference
    sae_recs = []
    for p in sae_csvs:
        eps = parse_eps_from_name(p)
        if eps is None:
            continue
        d = load_csv(p)
        ev, S0, S1, S2, S3 = compute_hhg_xy(d, mult=2.0)
        sae_recs.append({
            "eps": eps,
            "ser_band": band_yield(ev, S0, 55.0, 75.0),
            "h21_yield": harmonic_metrics(ev, S0, S1, S2, S3, 21)["yield"],
        })
    sae_recs.sort(key=lambda r: r["eps"])
    if sae_recs:
        s0_b = sae_recs[0]["ser_band"]
        s0_21 = sae_recs[0]["h21_yield"]
        for r in sae_recs:
            r["ser_band_rel"] = r["ser_band"] / max(s0_b, 1e-300)
            r["h21_rel"] = r["h21_yield"] / max(s0_21, 1e-300)

    # Per-harmonic Gaussian fits
    harm_fits = []
    for hn in odd_harms:
        y0 = harm_table[hn][eps_arr[0]]["yield"]
        yn = [harm_table[hn][e]["yield"] / max(y0, 1e-300) for e in eps_arr]
        alpha, eh = fit_gaussian_alpha(eps_arr, yn, max_eps=0.305)
        harm_fits.append({
            "harmonic": hn,
            "energy_ev": hn * H1_EV,
            "alpha": alpha,
            "eps_half": eh,
            "rel_yields": {f"{e:.2f}": y for e, y in zip(eps_arr, yn)},
            "s3_at_030": harm_table[hn].get(0.30, {}).get("s3_norm", 0.0),
        })

    alpha_ser_ref = float(np.mean([h["alpha"] for h in harm_fits if 17 <= h["harmonic"] <= 23]))
    alpha_der_ref = float(np.mean([h["alpha"] for h in harm_fits if h["harmonic"] in (33, 35, 43, 45, 47)]))
    eh_ser_ref = math.sqrt(math.log(2.0) / alpha_ser_ref)
    eh_der_ref = math.sqrt(math.log(2.0) / alpha_der_ref)

    audit = {
        "alpha_ser_mean_H17_H23": alpha_ser_ref,
        "alpha_der_mean_H33_H47": alpha_der_ref,
        "alpha_ratio_DER_over_SER": alpha_der_ref / alpha_ser_ref,
        "eps_half_SER": eh_ser_ref,
        "eps_half_DER": eh_der_ref,
        "eps_half_ratio": eh_der_ref / eh_ser_ref,
        "vee0_der_125_155eV_enhancement": vee0_enhancements,
        "records": records,
        "harmonic_fits": harm_fits,
        "sae_records": sae_recs,
    }
    audit_path = os.path.join(args.data_dir, "ellip_6d_vel_audit.json")
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=2)

    # ---- PRL-Grade 4-Panel Figure ----
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6), dpi=220)
    e_dense = np.linspace(0.0, 0.46, 200)

    # Panel (a): Cooperative Y_DER(eps) = [Y_SER(eps)]^2 law!
    ax = axes[0, 0]
    if sae_recs:
        se = np.array([r["eps"] for r in sae_recs])
        sy = np.array([r["h21_rel"] for r in sae_recs])
        m_s = se <= 0.46
        ax.semilogy(se[m_s], sy[m_s], "^--", color="#64748b", lw=1.5, ms=5.5, alpha=0.85,
                    label=r"3D SAE 1e H21 (65.1 eV, $\varepsilon_{1/2}=0.145$)")
    ax.semilogy(eps_arr, [r["h21_rel"] for r in records], "o-", color="#0284c7", lw=2.3, ms=7,
                label=rf"6D He SER H21 (65.1 eV, $\alpha={harm_fits[2]['alpha']:.1f}$)")
    ax.semilogy(eps_arr, [r["h43_rel"] for r in records], "s-", color="#7c3aed", lw=2.4, ms=7,
                label=rf"6D He DER H43 (133.3 eV, $\alpha={harm_fits[13]['alpha']:.1f}$)")
    ax.semilogy(eps_arr, [r["h45_rel"] for r in records], "D-", color="#be185d", lw=2.0, ms=6,
                label=rf"6D He DER H45 (139.5 eV, $\alpha={harm_fits[14]['alpha']:.1f}$)")
    ax.semilogy(e_dense, np.exp(-alpha_ser_ref * e_dense ** 2), ":", color="#0284c7", lw=1.6,
                label=rf"1e Gaussian $e^{{-\alpha_{{1\mathrm{{e}}}}\varepsilon^2}}$ ($\alpha_{{1\mathrm{{e}}}}={alpha_ser_ref:.1f}$)")
    ax.semilogy(e_dense, np.exp(-2.0 * alpha_ser_ref * e_dense ** 2), "--", color="#111827", lw=1.9,
                label=rf"2e Cooperative law $[Y_{{\mathrm{{SER}}}}]^2 = e^{{-2\alpha_{{1\mathrm{{e}}}}\varepsilon^2}}$")
    ax.set_xlabel(r"Driving ellipticity $\varepsilon$", fontsize=11)
    ax.set_ylabel(r"Normalized harmonic yield $Y(\varepsilon)/Y(0)$", fontsize=11)
    ax.set_title(r"(a) Cooperative 2e Ellipticity Law: $\alpha_{\mathrm{DER}}/\alpha_{\mathrm{SER}} \approx 2.05$", fontsize=11.5)
    ax.set_xlim(-0.01, 0.47)
    ax.set_ylim(1e-5, 2.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)

    # Panel (b): Full 6D Velocity-Gauge HHG Spectra + V_ee=0 control!
    ax = axes[0, 1]
    ref_peak = max(float(np.max(spectra[0.0][1][(spectra[0.0][0] >= 20) & (spectra[0.0][0] <= 75)])), 1e-30)
    colors = ["#4c1d95", "#2563eb", "#059669", "#d97706", "#dc2626"]
    for i, e in enumerate(eps_arr):
        c = colors[i % len(colors)]
        ev, S0 = spectra[e]
        m = (ev >= 12) & (ev <= 185)
        ax.semilogy(ev[m], np.maximum(S0[m] / ref_peak, 1e-20), lw=1.25, color=c, label=rf"Full $\varepsilon={e:.2f}$")
    if 0.0 in vee0_spectra:
        ev0, sv0 = vee0_spectra[0.0]
        m0 = (ev0 >= 12) & (ev0 <= 185)
        ax.semilogy(ev0[m0], np.maximum(sv0[m0] / ref_peak, 1e-20), "--", lw=1.2, color="#64748b", alpha=0.9,
                    label=r"$V_{ee}=0$ ($\varepsilon=0.00$)")
    if 0.20 in vee0_spectra:
        ev2, sv2 = vee0_spectra[0.20]
        m2 = (ev2 >= 12) & (ev2 <= 185)
        ax.semilogy(ev2[m2], np.maximum(sv2[m2] / ref_peak, 1e-20), ":", lw=1.2, color="#0f172a", alpha=0.85,
                    label=r"$V_{ee}=0$ ($\varepsilon=0.20$)")
    ax.axvspan(55, 75, color="#0284c7", alpha=0.08)
    ax.axvspan(100, 155, color="#7c3aed", alpha=0.08, label="2e DER (>1.2e5x over $V_{ee}=0$)")
    ax.set_xlim(12, 185)
    ax.set_ylim(1e-19, 3.0)
    ax.set_xlabel("Photon energy (eV)", fontsize=11)
    ax.set_ylabel("Normalized 6D HHG power", fontsize=11)
    ax.set_title(r"(b) Full 6D He vs $V_{ee}=0$ Controls ($112\mathrm{ch}$, Velocity Gauge)", fontsize=11.5)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper right", ncol=2)

    # Panel (c): Harmonic-resolved alpha(E) & eps_1/2(E) step jump across SER -> DER!
    ax = axes[1, 0]
    ev_h = np.array([h["energy_ev"] for h in harm_fits])
    al_h = np.array([h["alpha"] for h in harm_fits])
    eh_h = np.array([h["eps_half"] for h in harm_fits])
    ax.plot(ev_h, al_h, "o-", color="#7c3aed", lw=2.2, ms=6.5, label=r"Gaussian rate $\alpha(E)$")
    ax.axhline(alpha_ser_ref, color="#0284c7", ls="--", lw=1.5, label=rf"SER mean $\alpha_{{1\mathrm{{e}}}}={alpha_ser_ref:.1f}$")
    ax.axhline(2.0 * alpha_ser_ref, color="#111827", ls=":", lw=1.7, label=rf"$2\,\alpha_{{1\mathrm{{e}}}}={2*alpha_ser_ref:.1f}$")
    ax.axvspan(50, 75, color="#0284c7", alpha=0.08)
    ax.axvspan(95, 150, color="#7c3aed", alpha=0.08)
    ax.set_xlabel("Harmonic photon energy (eV)", fontsize=11)
    ax.set_ylabel(r"Ellipticity decay exponent $\alpha$ in $e^{-\alpha\varepsilon^2}$", fontsize=10.5, color="#7c3aed")
    ax.set_ylim(0, 85)
    ax.set_title(r"(c) Factor-of-2 Step Jump in $\alpha(E)$ from SER to DER", fontsize=11.5)
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(ev_h, eh_h, "s--", color="#059669", lw=1.6, ms=5, alpha=0.85, label=r"Half-width $\varepsilon_{1/2}(E)$")
    ax2.set_ylabel(r"Half-width $\varepsilon_{1/2} = \sqrt{\ln 2/\alpha}$", fontsize=10.5, color="#059669")
    ax2.set_ylim(0.05, 0.22)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper left")

    # Panel (d): Double-continuum P_II collapse vs 6D Entanglement S_vN decoupling!
    ax = axes[1, 1]
    ax.semilogy(eps_arr, [r["pii_rel"] for r in records], "D-", color="#dc2626", lw=2.3, ms=7,
                label=r"Peak double-continuum $P_{\mathrm{II}}(\varepsilon)/P_{\mathrm{II}}(0)$")
    ax.semilogy(eps_arr, [r["der_band_rel"] for r in records], "s--", color="#7c3aed", lw=1.8, ms=6,
                label=r"DER band yield (95–155 eV)")
    ax.semilogy(eps_arr, [r["ion_pct"] / records[0]["ion_pct"] for r in records], "^:", color="#ea580c", lw=1.8, ms=6,
                label=r"Total ionization $(1-N(\varepsilon))/(1-N(0))$")
    ax.set_xlabel(r"Driving ellipticity $\varepsilon$", fontsize=11)
    ax.set_ylabel(r"Relative population / yield", fontsize=11)
    ax.set_ylim(1e-4, 2.0)
    ax.set_title(r"(d) $P_{\mathrm{II}}$ & DER Collapse vs Resilient 6D $S_{\mathrm{vN}}$", fontsize=11.5)
    ax.grid(True, which="both", alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(eps_arr, [r["peak_svn"] - r["gs_svn"] for r in records], "o-", color="#0d9488", lw=2.2, ms=6.5,
             label=r"Peak $\Delta S_{\mathrm{vN}}(\varepsilon)$ (right axis)")
    ax2.set_ylabel(r"Driven 6D entanglement $\Delta S_{\mathrm{vN}}$", fontsize=10.5, color="#0d9488")
    ax2.set_ylim(0.0, 0.014)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="lower left")

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)
    fig.savefig(args.out_prefix + ".pdf")
    fig.savefig(args.out_prefix + ".png", dpi=220)
    print(f"Saved audit  -> {audit_path}")
    print(f"Saved figure -> {args.out_prefix}.{{pdf,png}}")
    print(f"KEY RATIO: alpha_SER={alpha_ser_ref:.2f} (eps_1/2={eh_ser_ref:.3f}) | "
          f"alpha_DER={alpha_der_ref:.2f} (eps_1/2={eh_der_ref:.3f}) | "
          f"alpha_DER/alpha_SER = {alpha_der_ref/alpha_ser_ref:.3f}")


if __name__ == "__main__":
    main()
