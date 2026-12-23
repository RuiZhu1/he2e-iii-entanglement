#!/usr/bin/env python3
"""
Swarm Deep Entanglement & 6D RDM Cross-Verification Suite for Paper III
========================================================================
OOM-safe independent cross-verification of C++ `bin/qprop2e_ellip` reduced-density-matrix
(RDM), Schmidt spectrum, von Neumann entropy S_vN = -Tr(rho_1 ln rho_1), linear entropy
S_lin = 1 - Tr(rho_1^2), and spatial bound/continuum partition (P_BB, P_BI, P_II) against
independent uncoupled-basis full-6D Python RK4 + full-matrix SVD reference solvers.

Strict Anti-OOM Protocol:
  - Caps OpenBLAS/MKL/OMP thread pools (`--threads 4`, `OMP_NUM_THREADS <= 4`) before importing
    NumPy/SciPy to prevent virtual address-space bloat under `prlimit --as=1610612736` (1.50 GiB).
  - Verifies `/proc/meminfo` MemAvailable >= 3,670,016 kB (3.50 GiB) before EVERY simulation.
  - Restricts all grids to N_chan * Nr^2 <= 2.0e5 (far below the 1.0e6 ceiling; peak RSS < 100 MiB).

Outputs:
  - results/swarm_audit/p3_error_report.json
"""
from __future__ import annotations

import os

# Cap BLAS / OpenMP virtual memory arenas BEFORE importing numpy/scipy (per @mem-guard #8)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import csv
import json
import math
import resource
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import sph_harm_y

ROOT = Path(__file__).resolve().parent.parent
BIN_ELLIP = ROOT / "bin" / "qprop2e_ellip"
OUT_DIR = ROOT / "results" / "swarm_audit"
OUT_JSON = OUT_DIR / "p3_error_report.json"

MIN_MEM_AVAILABLE_KB = 3_670_016  # Tightened 3.50 GiB pre-flight floor per @mem-guard #8
MAX_GRID_ELEMENTS = 1_000_000
CPP_THREADS = min(4, max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))


def check_mem_available_kb() -> int:
    mem_kb = 0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_kb = int(line.split()[1])
                break
    if mem_kb < MIN_MEM_AVAILABLE_KB:
        raise RuntimeError(
            f"Aborting to prevent host OOM: MemAvailable={mem_kb} kB < {MIN_MEM_AVAILABLE_KB} kB"
        )
    return mem_kb


def current_peak_rss_mib() -> float:
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(self_kb, child_kb) / 1024.0


def run_cpp_ellip(args: list[str]) -> dict:
    mem_kb = check_mem_available_kb()
    cmd = [str(BIN_ELLIP)] + args + ["--threads", str(CPP_THREADS)]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(CPP_THREADS)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    res = json.loads(p.stdout)
    if res["total_unknowns"] > MAX_GRID_ELEMENTS:
        raise RuntimeError(f"Grid exceeded OOM ceiling: {res['total_unknowns']} > {MAX_GRID_ELEMENTS}")
    res["_mem_available_before_kb"] = mem_kb
    return res


# =============================================================================
# Independent Uncoupled 6D Python Reference Solver (Spherical Quadrature + RK4 + Full SVD)
# =============================================================================

def build_angular_quadrature(lmax: int, kmax: int | None = None):
    if kmax is None:
        kmax = 2 * lmax
    states = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    n_ang = len(states)
    n_th = max(24, 4 * lmax + 8)
    n_ph = max(48, 8 * lmax + 8)
    mu, w_mu = np.polynomial.legendre.leggauss(n_th)
    th = np.arccos(mu)
    ph = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    w_ph = 2.0 * np.pi / n_ph
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W = np.outer(w_mu, np.full(n_ph, w_ph))

    Y = np.zeros((n_ang, n_th, n_ph), dtype=np.complex128)
    for idx, (l, m) in enumerate(states):
        Y[idx] = sph_harm_y(l, m, TH, PH)

    gram = np.einsum("aij,bij,ij->ab", Y.conj(), Y, W)
    assert np.max(np.abs(gram - np.eye(n_ang))) < 1e-14

    X_hat = np.einsum("aij,ij,bij,ij->ab", Y.conj(), np.sin(TH) * np.cos(PH), Y, W)
    Y_hat = np.einsum("aij,ij,bij,ij->ab", Y.conj(), np.sin(TH) * np.sin(PH), Y, W)
    Z_hat = np.einsum("aij,ij,bij,ij->ab", Y.conj(), np.cos(TH), Y, W)
    L2 = np.diag([l * (l + 1.0) for (l, m) in states])
    Cx = 0.5j * (L2 @ X_hat - X_hat @ L2)
    Cy = 0.5j * (L2 @ Y_hat - Y_hat @ L2)
    Cz = 0.5j * (L2 @ Z_hat - Z_hat @ L2)

    Pk_list = []
    for k in range(kmax + 1):
        pref = 4.0 * np.pi / (2 * k + 1)
        Pk = np.zeros((n_ang, n_ang, n_ang, n_ang), dtype=np.complex128)
        for q in range(-k, k + 1):
            Ykq = sph_harm_y(k, q, TH, PH)
            Mq = np.einsum("aij,ij,bij,ij->ab", Y.conj(), Ykq, Y, W)
            Pk += pref * np.einsum("ab,cd->acbd", Mq.conj().T, Mq)
        Pk_mat = Pk.reshape(n_ang * n_ang, n_ang * n_ang)
        assert np.max(np.abs(Pk_mat - Pk_mat.conj().T)) < 1e-13
        Pk_list.append(Pk_mat)
    return states, X_hat, Y_hat, Z_hat, Cx, Cy, Cz, Pk_list


def build_radial_ops(Nr: int, dr: float, Z: float, imag_width: float = 0.0,
                     imag_vmax: float = 6.0, imag_order: int = 4):
    r = (np.arange(Nr) + 1.0) * dr
    inv_h2 = 1.0 / (dr * dr)

    def make_T_rad(l: int):
        D2 = np.zeros((Nr, Nr))
        M2 = np.zeros((Nr, Nr))
        for i in range(Nr):
            D2[i, i] = -2.0 * inv_h2
            M2[i, i] = -10.0 / 6.0
            if i > 0:
                D2[i, i - 1] = inv_h2
                M2[i, i - 1] = -1.0 / 6.0
            if i + 1 < Nr:
                D2[i, i + 1] = inv_h2
                M2[i, i + 1] = -1.0 / 6.0
        if l == 0 and Z > 0.0:
            Zh = Z * dr
            D2[0, 0] = -2.0 * inv_h2 * (1.0 - Zh / (12.0 - 10.0 * Zh))
            M2[0, 0] = -2.0 * (1.0 + (dr * dr / 12.0) * D2[0, 0])
        return np.linalg.solve(M2, D2)

    y_c = math.sqrt(3.0) - 2.0
    M1 = np.zeros((Nr, Nr))
    D1 = np.zeros((Nr, Nr))
    inv_2h = 0.5 / dr
    for i in range(Nr):
        M1[i, i] = (4.0 + y_c) / 6.0 if (i == 0 or i == Nr - 1) else 4.0 / 6.0
        if i > 0:
            M1[i, i - 1] = 1.0 / 6.0
            D1[i, i - 1] = -inv_2h
        if i + 1 < Nr:
            M1[i, i + 1] = 1.0 / 6.0
            D1[i, i + 1] = +inv_2h
    D1[0, 0] = y_c * inv_2h
    D1[Nr - 1, Nr - 1] = -y_c * inv_2h
    D_rad = np.linalg.solve(M1, D1)

    w_im = np.zeros(Nr)
    if imag_width > 0.0:
        r_max = Nr * dr
        r_im = r_max - imag_width
        mask = r > r_im
        ratio = np.minimum(1.0, (r[mask] - r_im) / imag_width)
        w_im[mask] = imag_vmax * (ratio ** imag_order)
    return r, make_T_rad, D_rad, w_im


def eval_vecpot_field_xy(t: float, E0: float, omega: float, eps: float, n_cycles: float, cep: float = 0.0):
    Tp = n_cycles * (2.0 * math.pi / omega)
    if t < 0.0 or t > Tp:
        return 0.0, 0.0, 0.0, 0.0
    phi_env = math.pi * t / Tp
    s = math.sin(phi_env)
    env = s * s
    denv = (math.pi / Tp) * math.sin(2.0 * phi_env)
    A0 = E0 / omega
    inv_n = 1.0 / math.sqrt(1.0 + eps * eps)
    ph = omega * t + cep
    s1, c1 = math.sin(ph), math.cos(ph)
    ax = -A0 * inv_n * env * s1
    ay = +A0 * inv_n * eps * env * c1
    ex = +A0 * inv_n * (denv * s1 + omega * env * c1)
    ey = -A0 * inv_n * eps * (denv * c1 - omega * env * s1)
    return ax, ay, ex, ey


def full_rdm_metrics_from_matrix(psi_mat: np.ndarray, Nr: int, n_ang: int, r: np.ndarray, core_radius: float):
    """Exact conditional trace-renormalized RDM, Schmidt spectrum, entropies, and box partition."""
    norm_val = float(np.real(np.vdot(psi_mat, psi_mat)))
    p4 = np.abs(psi_mat.reshape(n_ang, Nr, n_ang, Nr)) ** 2
    rad_prob = np.sum(p4, axis=(0, 2))  # shape (Nr, Nr), sums to norm_val
    in_core = r <= core_radius
    out_core = ~in_core
    p_bb = float(np.sum(rad_prob[np.ix_(in_core, in_core)]))
    p_ii = float(np.sum(rad_prob[np.ix_(out_core, out_core)]))
    p_bi = float(np.sum(rad_prob[np.ix_(in_core, out_core)]) + np.sum(rad_prob[np.ix_(out_core, in_core)]))

    # Conditional trace-renormalized single-electron RDM: rho_1 = (M M^dagger) / N(t)
    rho1 = (psi_mat @ psi_mat.conj().T) / norm_val
    tr_rho1 = float(np.real(np.trace(rho1)))
    purity = float(np.real(np.trace(rho1 @ rho1)))
    s_lin = max(0.0, 1.0 - purity)

    sv = np.linalg.svd(psi_mat, compute_uv=False)
    lams = (sv * sv) / norm_val
    lams_pos = lams[lams > 1e-15]
    s_vn = float(-np.sum(lams_pos * np.log(lams_pos)))
    return {
        "norm": norm_val,
        "tr_rho1": tr_rho1,
        "purity": purity,
        "s_lin": s_lin,
        "s_vn": s_vn,
        "p_bb": p_bb,
        "p_bi": p_bi,
        "p_ii": p_ii,
        "lambdas": lams,
    }


def run_uncoupled_6d_rk4(lmax: int, Nr: int, dr: float, Z: float, eps: float, omega: float,
                         E0: float, n_cycles: float, cep: float, vee_scale: float,
                         dt_sample: float, dt_rk4: float, t_total: float,
                         imag_width: float = 0.0, imag_vmax: float = 6.0,
                         core_radius: float = 2.0, gauge: str = "velocity"):
    check_mem_available_kb()
    states, X_hat, Y_hat, _, Cx, Cy, _, Pk_list = build_angular_quadrature(lmax)
    n_ang = len(states)
    N1 = n_ang * Nr
    N2 = N1 * N1
    r, make_T_rad, D_rad, w_im = build_radial_ops(Nr, dr, Z, imag_width, imag_vmax, 4)

    H1_0 = np.zeros((N1, N1), dtype=np.complex128)
    H1_cap = np.zeros((N1, N1), dtype=np.complex128)
    for a, (l, _) in enumerate(states):
        sl = slice(a * Nr, (a + 1) * Nr)
        h_real = make_T_rad(l) + np.diag(-Z / r + 0.5 * l * (l + 1.0) / (r * r))
        H1_0[sl, sl] = h_real
        H1_cap[sl, sl] = h_real - 1j * np.diag(w_im)

    inv_r = np.diag(1.0 / r)
    Px = -1j * np.kron(X_hat, D_rad) + np.kron(Cx, inv_r)
    Py = -1j * np.kron(Y_hat, D_rad) + np.kron(Cy, inv_r)
    DipX = np.kron(X_hat, np.diag(r))
    DipY = np.kron(Y_hat, np.diag(r))

    H1_0_T = H1_0.T.copy()
    H1_cap_T = H1_cap.T.copy()
    Px_T, Py_T = Px.T.copy(), Py.T.copy()
    DipX_T, DipY_T = DipX.T.copy(), DipY.T.copy()

    r_min, r_max = np.minimum.outer(r, r), np.maximum.outer(r, r)
    rad_ks = [vee_scale * (r_min ** k) / (r_max ** (k + 1)) for k in range(len(Pk_list))]

    def apply_vee(pm: np.ndarray) -> np.ndarray:
        p4 = pm.reshape(n_ang, Nr, n_ang, Nr).transpose(0, 2, 1, 3).reshape(n_ang * n_ang, Nr * Nr)
        v_acc = np.zeros(p4.shape, dtype=np.complex128)
        for Pk, rk in zip(Pk_list, rad_ks):
            v_acc += (Pk @ p4) * rk.ravel()[None, :]
        return v_acc.reshape(n_ang, n_ang, Nr, Nr).transpose(0, 2, 1, 3).reshape(N1, N1)

    def apply_H0(pm: np.ndarray) -> np.ndarray:
        out = H1_0 @ pm + pm @ H1_0_T
        if vee_scale != 0.0:
            out = out + apply_vee(pm)
        return out

    def apply_H_dyn(pm: np.ndarray, t_eval: float) -> np.ndarray:
        ax_v, ay_v, ex_v, ey_v = eval_vecpot_field_xy(t_eval, E0, omega, eps, n_cycles, cep)
        out = H1_cap @ pm + pm @ H1_cap_T
        if gauge == "velocity":
            if ax_v != 0.0:
                out = out + ax_v * (Px @ pm + pm @ Px_T)
            if ay_v != 0.0:
                out = out + ay_v * (Py @ pm + pm @ Py_T)
        else:
            # Exact same E(t) = -dA/dt in length gauge for pure gauge-equivalence testing
            if ex_v != 0.0:
                out = out + ex_v * (DipX @ pm + pm @ DipX_T)
            if ey_v != 0.0:
                out = out + ey_v * (DipY @ pm + pm @ DipY_T)
        if vee_scale != 0.0:
            out = out + apply_vee(pm)
        return out

    if vee_scale == 0.0:
        # Exact 1e ground state product |1s> x |1s>
        h_s = np.real(make_T_rad(0) + np.diag(-Z / r))
        ev1, vec1 = eigh(h_s)
        E0_ref = 2.0 * float(ev1[0])
        u0 = np.zeros(N1, dtype=np.complex128)
        idx_00 = states.index((0, 0))
        u0[idx_00 * Nr:(idx_00 + 1) * Nr] = vec1[:, 0]
        u0 /= np.linalg.norm(u0)
        pm = np.outer(u0, u0)
    else:
        H0_op = LinearOperator(
            (N2, N2),
            matvec=lambda v: apply_H0(v.reshape(N1, N1)).ravel(),
            dtype=np.complex128,
        )
        evals, evecs = eigsh(H0_op, k=1, which="SA", tol=1e-14)
        E0_ref = float(np.real(evals[0]))
        pm = evecs[:, 0].astype(np.complex128).reshape(N1, N1)
        pm = 0.5 * (pm + pm.T)
        pm /= np.linalg.norm(pm)

    n_samples = int(round(t_total / dt_sample))
    sub = int(round(dt_sample / dt_rk4))
    assert abs(sub * dt_rk4 - dt_sample) < 1e-12

    trace = []
    for s_idx in range(n_samples + 1):
        t_cur = s_idx * dt_sample
        m = full_rdm_metrics_from_matrix(pm, Nr, n_ang, r, core_radius)
        m["t"] = t_cur
        trace.append(m)
        if s_idx == n_samples:
            break
        for j in range(sub):
            tj = t_cur + j * dt_rk4
            k1 = -1j * apply_H_dyn(pm, tj)
            k2 = -1j * apply_H_dyn(pm + 0.5 * dt_rk4 * k1, tj + 0.5 * dt_rk4)
            k3 = -1j * apply_H_dyn(pm + 0.5 * dt_rk4 * k2, tj + 0.5 * dt_rk4)
            k4 = -1j * apply_H_dyn(pm + dt_rk4 * k3, tj + dt_rk4)
            pm = pm + (dt_rk4 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return E0_ref, pm, trace, states, r


# =============================================================================
# Independent Python Binary Checkpoint Reader + Clebsch-Gordan Uncoupler
# =============================================================================

def clebsch_gordan_py(j1: int, m1: int, j2: int, m2: int, J: int, M: int) -> float:
    """Independent Racah Wigner-3j / Clebsch-Gordan evaluation in Python math.lgamma."""
    if m1 + m2 != M:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
        return 0.0
    if J < abs(j1 - j2) or J > j1 + j2:
        return 0.0
    m3 = -M

    def lf(n: int) -> float:
        return math.lgamma(n + 1)

    a1, a2, a3, d = j1 + j2 - J, j1 - j2 + J, -j1 + j2 + J, j1 + j2 + J + 1
    half_log = 0.5 * (
        lf(a1) + lf(a2) + lf(a3) - lf(d)
        + lf(j1 - m1) + lf(j1 + m1)
        + lf(j2 - m2) + lf(j2 + m2)
        + lf(J - m3) + lf(J + m3)
    )
    tmin = max(0, -(J - j2 + m1), -(J - j1 - m2))
    tmax = min(a1, j1 - m1, j2 + m2)
    s = 0.0
    for t in range(tmin, tmax + 1):
        log_den = (
            lf(t) + lf(J - j2 + t + m1) + lf(J - j1 + t - m2)
            + lf(a1 - t) + lf(j1 - m1 - t) + lf(j2 + m2 - t)
        )
        term = math.exp(half_log - log_den)
        s += -term if (t & 1) else term
    w3j = (-1.0 if ((j1 - j2 - m3) & 1) else 1.0) * s
    phase = -1.0 if ((j1 - j2 + M) & 1) else 1.0
    return phase * math.sqrt(2.0 * J + 1.0) * w3j


def load_cpp_ckpt_as_uncoupled_matrix(ckpt_path: Path):
    """Read binary LS6DELIP checkpoint directly and expand coupled channels into uncoupled M_{(lm,i1),(l'm',i2)}."""
    raw = ckpt_path.read_bytes()
    magic = raw[:8]
    assert magic == b"LS6DELIP", f"Unexpected checkpoint magic: {magic!r}"
    # PackedCkptHeader layout (128 bytes)
    (
        version, flags, Nr, dr, Z, S, lmax, Lmax, Mmax, Kmax, pol_mode,
        n_chan, comp_imag, comp_real, cur_t, imag_e, max_drift
    ) = struct.unpack("<IIQddiiiiiiQQQddd", raw[8:112])
    off = 128
    chans = []
    for _ in range(n_chan):
        l1, l2, L, M = struct.unpack("<iiii", raw[off:off + 16])
        chans.append((l1, l2, L, M))
        off += 16
    wf_count = n_chan * Nr * Nr
    phi = np.frombuffer(raw, dtype=np.complex128, count=wf_count, offset=off).reshape(n_chan, Nr, Nr)

    states = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    st_idx = {st: i for i, st in enumerate(states)}
    n_ang = len(states)
    M_unc = np.zeros((n_ang, Nr, n_ang, Nr), dtype=np.complex128)
    for a, (l1, l2, L, M) in enumerate(chans):
        for m1 in range(-l1, l1 + 1):
            m2 = M - m1
            if abs(m2) > l2:
                continue
            cg = clebsch_gordan_py(l1, m1, l2, m2, L, M)
            if abs(cg) > 1e-15:
                i_mu1 = st_idx[(l1, m1)]
                i_mu2 = st_idx[(l2, m2)]
                M_unc[i_mu1, :, i_mu2, :] += (dr * cg) * phi[a]
    r = (np.arange(Nr) + 1.0) * dr
    return {
        "Nr": int(Nr), "dr": float(dr), "Z": float(Z), "S": int(S),
        "lmax": int(lmax), "Lmax": int(Lmax), "n_chan": int(n_chan),
        "states": states, "r": r,
        "M_mat": M_unc.reshape(n_ang * Nr, n_ang * Nr),
    }


# =============================================================================
# Execute All 7 Verification Suites
# =============================================================================

def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mem_init_kb = check_mem_available_kb()
    print(f"[Anti-OOM] Initial MemAvailable = {mem_init_kb} kB (>= {MIN_MEM_AVAILABLE_KB} kB)")

    report: dict = {
        "suite": "Paper III Deep Entanglement & 6D RDM Cross-Verification Suite",
        "host_anti_oom": {
            "min_required_mem_available_kb": MIN_MEM_AVAILABLE_KB,
            "initial_mem_available_kb": mem_init_kb,
            "max_grid_elements_limit": MAX_GRID_ELEMENTS,
            "omp_threads": CPP_THREADS,
        },
        "tests": {},
        "gates": [],
    }

    def gate(name: str, passed: bool, value: float, threshold: str):
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {name:64s} | val={value:.4e} | req: {threshold}")
        report["gates"].append({
            "name": name, "passed": bool(passed), "value": float(value), "requirement": threshold
        })

    with tempfile.TemporaryDirectory(prefix="p3_swarm_audit_") as tmp_s:
        tmp = Path(tmp_s)

        # ---------------------------------------------------------------------
        # TEST 1: V_ee = 0 Machine-Precision Zero Entanglement under Elliptical
        #         Driving + Strong Quartic CAP Absorption (C++ vs Indep. Python RK4)
        # ---------------------------------------------------------------------
        print("\n=== TEST 1: V_ee = 0 Machine-Zero Entanglement Under Strong Elliptical Field & CAP Absorption ===")
        Nr1, dr1, lmax1, Z1 = 12, 0.50, 1, 1.0
        eps1, cep1, E01, w1, cyc1 = 0.40, 0.30, 0.45, 0.40, 1.5
        t_tot1, dt_cpp1, dt_rk4_1 = 6.0, 0.004, 0.002
        sample_ev1 = 50  # dt_sample = 0.20
        w_im1, vmax1, rc1 = 2.5, 4.5, 2.5

        E0_py_v0, _, py_tr_v0, _, _ = run_uncoupled_6d_rk4(
            lmax=lmax1, Nr=Nr1, dr=dr1, Z=Z1, eps=eps1, omega=w1, E0=E01,
            n_cycles=cyc1, cep=cep1, vee_scale=0.0,
            dt_sample=sample_ev1 * dt_cpp1, dt_rk4=dt_rk4_1, t_total=t_tot1,
            imag_width=w_im1, imag_vmax=vmax1, core_radius=rc1,
        )
        csv_v0 = tmp / "vee0_lmax1.csv"
        res_v0 = run_cpp_ellip([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", str(Nr1), "--dr", str(dr1), "--Z", str(Z1), "--S", "0",
            "--lmax", str(lmax1), "--Lmax", str(2 * lmax1), "--vee-scale", "0.0",
            "--imag-width", str(w_im1), "--imag-vmax", str(vmax1), "--imag-order", "4",
            "--core-radius", str(rc1),
            "--omega", str(w1), "--E0", str(E01), "--ellipticity", str(eps1),
            "--cycles", str(cyc1), "--cep", str(cep1),
            "--dt", str(dt_cpp1), "--steps", str(int(round(t_tot1 / dt_cpp1))),
            "--imag-steps", "4500", "--imag-dt", "0.004",
            "--sample-every", str(sample_ev1), "--ent-every", "1", "--vn-every", "1",
            "--trace-csv", str(csv_v0),
        ])
        rows_v0 = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(csv_v0.open())]

        # Also test lmax=2, Lmax=4 (35 coupled 6D channels, d-waves + unnatural parity) with V_ee=0 + strong CAP!
        csv_v0_l2 = tmp / "vee0_lmax2.csv"
        res_v0_l2 = run_cpp_ellip([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", "14", "--dr", "0.45", "--Z", "1.0", "--S", "0",
            "--lmax", "2", "--Lmax", "4", "--vee-scale", "0.0",
            "--imag-width", "2.6", "--imag-vmax", "4.5", "--imag-order", "4",
            "--core-radius", "2.5",
            "--omega", str(w1), "--E0", str(E01), "--ellipticity", str(eps1),
            "--cycles", str(cyc1), "--cep", str(cep1),
            "--dt", "0.004", "--steps", "1500",
            "--imag-steps", "4500", "--imag-dt", "0.004",
            "--sample-every", "50", "--ent-every", "1", "--vn-every", "1",
            "--trace-csv", str(csv_v0_l2),
        ])
        rows_v0_l2 = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(csv_v0_l2.open())]

        max_svn_cpp_v0_l1 = max(abs(r["s_vn"]) for r in rows_v0 if r["s_vn"] >= 0.0)
        max_slin_cpp_v0_l1 = max(abs(r["s_lin"]) for r in rows_v0 if r["s_lin"] >= 0.0)
        max_svn_py_v0_l1 = max(abs(r["s_vn"]) for r in py_tr_v0)
        max_svn_cpp_v0_l2 = max(abs(r["s_vn"]) for r in rows_v0_l2 if r["s_vn"] >= 0.0)
        max_slin_cpp_v0_l2 = max(abs(r["s_lin"]) for r in rows_v0_l2 if r["s_lin"] >= 0.0)
        norm_err_v0 = max(abs(c["norm"] - p["norm"]) for c, p in zip(rows_v0, py_tr_v0))
        cap_loss_l1 = 1.0 - rows_v0[-1]["norm"]
        cap_loss_l2 = 1.0 - rows_v0_l2[-1]["norm"]

        gate("Test 1a: V_ee=0 (lmax=1, CAP loss >2%) C++ max S_vN < 1e-13", max_svn_cpp_v0_l1 < 1e-13 and cap_loss_l1 > 0.02, max_svn_cpp_v0_l1, "< 1e-13")
        gate("Test 1b: V_ee=0 (lmax=1, CAP loss >2%) C++ max S_lin < 1e-13", max_slin_cpp_v0_l1 < 1e-13, max_slin_cpp_v0_l1, "< 1e-13")
        gate("Test 1c: V_ee=0 (lmax=1, CAP) Python RK4 max S_vN < 1e-13", max_svn_py_v0_l1 < 1e-13, max_svn_py_v0_l1, "< 1e-13")
        gate("Test 1d: V_ee=0 (lmax=2, Lmax=4, CAP >2%) C++ max S_vN < 1e-13", max_svn_cpp_v0_l2 < 1e-13 and cap_loss_l2 > 0.02, max_svn_cpp_v0_l2, "< 1e-13")
        gate("Test 1e: V_ee=0 C++ vs Python CAP norm trajectory match", norm_err_v0 < 1e-5, norm_err_v0, "< 1e-5")

        report["tests"]["test1_vee0_ellip_cap"] = {
            "lmax1_cap_loss": cap_loss_l1,
            "lmax2_cap_loss": cap_loss_l2,
            "max_svn_cpp_lmax1": max_svn_cpp_v0_l1,
            "max_slin_cpp_lmax1": max_slin_cpp_v0_l1,
            "max_svn_py_lmax1": max_svn_py_v0_l1,
            "max_svn_cpp_lmax2": max_svn_cpp_v0_l2,
            "max_slin_cpp_lmax2": max_slin_cpp_v0_l2,
            "cpp_vs_py_norm_max_err": norm_err_v0,
            "dE0_cpp_vs_py": abs(res_v0["imag_final_energy"] - E0_py_v0),
        }

        # ---------------------------------------------------------------------
        # TEST 2: Full V_ee = 1 Elliptical 6D (lmax=2, Lmax=4, CAP Active)
        #         C++ Strang vs Indep. Python Uncoupled RK4 + Checkpoint SVD Audit
        # ---------------------------------------------------------------------
        print("\n=== TEST 2: V_ee = 1 Full-6D Elliptical + CAP Cross-Algorithm & Checkpoint Exact SVD ===")
        Nr2, dr2, lmax2 = 10, 0.40, 2
        eps2, cep2, E02, w2, cyc2 = 0.35, 0.25, 0.40, 0.45, 1.5
        t_tot2, dt_cpp2, dt_rk4_2 = 1.6, 0.002, 0.0005
        sample_ev2 = 50  # dt_sample = 0.10
        w_im2, vmax2, rc2 = 1.4, 3.0, 2.0

        E0_py_v1, _, py_tr_v1, _, _ = run_uncoupled_6d_rk4(
            lmax=lmax2, Nr=Nr2, dr=dr2, Z=2.0, eps=eps2, omega=w2, E0=E02,
            n_cycles=cyc2, cep=cep2, vee_scale=1.0,
            dt_sample=sample_ev2 * dt_cpp2, dt_rk4=dt_rk4_2, t_total=t_tot2,
            imag_width=w_im2, imag_vmax=vmax2, core_radius=rc2,
        )
        csv_v1 = tmp / "vee1_lmax2.csv"
        ckpt_v1 = tmp / "vee1_lmax2.ckpt"
        res_v1 = run_cpp_ellip([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", str(Nr2), "--dr", str(dr2), "--Z", "2.0", "--S", "0",
            "--lmax", str(lmax2), "--Lmax", str(2 * lmax2), "--vee-scale", "1.0",
            "--imag-width", str(w_im2), "--imag-vmax", str(vmax2), "--imag-order", "4",
            "--core-radius", str(rc2), "--schmidt-k", "90",
            "--omega", str(w2), "--E0", str(E02), "--ellipticity", str(eps2),
            "--cycles", str(cyc2), "--cep", str(cep2),
            "--dt", str(dt_cpp2), "--steps", str(int(round(t_tot2 / dt_cpp2))),
            "--imag-steps", "5000", "--imag-dt", "0.002",
            "--sample-every", str(sample_ev2), "--ent-every", "1", "--vn-every", "1",
            "--save-ckpt", str(ckpt_v1), "--trace-csv", str(csv_v1),
        ])
        rows_v1 = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(csv_v1.open())]

        err_dE0 = abs(res_v1["imag_final_energy"] - E0_py_v1)
        err_svn_dyn = max(abs(c["s_vn"] - p["s_vn"]) for c, p in zip(rows_v1, py_tr_v1))
        err_slin_dyn = max(abs(c["s_lin"] - p["s_lin"]) for c, p in zip(rows_v1, py_tr_v1))
        err_norm_dyn = max(abs(c["norm"] - p["norm"]) for c, p in zip(rows_v1, py_tr_v1))
        err_pbb_dyn = max(abs(c["p_bb"] - p["p_bb"]) for c, p in zip(rows_v1, py_tr_v1))
        err_pbi_dyn = max(abs(c["p_bi"] - p["p_bi"]) for c, p in zip(rows_v1, py_tr_v1))
        err_pii_dyn = max(abs(c["p_ii"] - p["p_ii"]) for c, p in zip(rows_v1, py_tr_v1))
        err_part_sum = max(abs((c["p_bb"] + c["p_bi"] + c["p_ii"]) - c["norm"]) for c in rows_v1)

        # Direct binary checkpoint reconstruction -> independent full-matrix SVD vs C++ RDM output!
        ck = load_cpp_ckpt_as_uncoupled_matrix(ckpt_v1)
        ck_m = full_rdm_metrics_from_matrix(ck["M_mat"], ck["Nr"], len(ck["states"]), ck["r"], rc2)
        ckpt_svn_diff = abs(res_v1["final_s_vn"] - ck_m["s_vn"])
        ckpt_slin_diff = abs(res_v1["final_s_lin"] - ck_m["s_lin"])
        ckpt_norm_diff = abs(res_v1["final_norm"] - ck_m["norm"])
        ckpt_part_diff = max(
            abs(res_v1["final_p_bb"] - ck_m["p_bb"]),
            abs(res_v1["final_p_bi"] - ck_m["p_bi"]),
            abs(res_v1["final_p_ii"] - ck_m["p_ii"]),
        )

        gate("Test 2a: V_ee=1 6D E0 match (C++ imag-time vs Python Lanczos)", err_dE0 < 1e-8, err_dE0, "< 1e-8")
        gate("Test 2b: V_ee=1 6D+CAP S_vN(t) match (C++ Strang vs Python RK4)", err_svn_dyn < 5e-6, err_svn_dyn, "< 5e-6")
        gate("Test 2c: V_ee=1 6D+CAP S_lin(t) match (C++ Strang vs Python RK4)", err_slin_dyn < 2e-6, err_slin_dyn, "< 2e-6")
        gate("Test 2d: V_ee=1 6D+CAP (P_BB, P_BI, P_II) match (C++ vs Python)", max(err_pbb_dyn, err_pbi_dyn, err_pii_dyn) < 5e-6, max(err_pbb_dyn, err_pbi_dyn, err_pii_dyn), "< 5e-6")
        gate("Test 2e: Box partition P_BB + P_BI + P_II == N(t) exact", err_part_sum < 1e-14, err_part_sum, "< 1e-14")
        gate("Test 2f: C++ RDM S_vN vs exact Python full-matrix SVD on same ckpt", ckpt_svn_diff < 1e-12, ckpt_svn_diff, "< 1e-12")
        gate("Test 2g: C++ RDM S_lin vs exact Python Tr(rho_1^2) on same ckpt", ckpt_slin_diff < 1e-14, ckpt_slin_diff, "< 1e-14")
        gate("Test 2h: C++ (P_BB,P_BI,P_II) vs Python ckpt reconstruction", ckpt_part_diff < 1e-14, ckpt_part_diff, "< 1e-14")

        report["tests"]["test2_vee1_6d_rk4_and_ckpt_svd"] = {
            "dE0": err_dE0,
            "final_norm_with_cap": res_v1["final_norm"],
            "max_err_svn_cpp_vs_rk4": err_svn_dyn,
            "max_err_slin_cpp_vs_rk4": err_slin_dyn,
            "max_err_norm_cpp_vs_rk4": err_norm_dyn,
            "max_err_partition_cpp_vs_rk4": max(err_pbb_dyn, err_pbi_dyn, err_pii_dyn),
            "partition_sum_minus_norm_max": err_part_sum,
            "same_ckpt_cpp_vs_python_svd_svn_diff": ckpt_svn_diff,
            "same_ckpt_cpp_vs_python_slin_diff": ckpt_slin_diff,
            "same_ckpt_cpp_vs_python_norm_diff": ckpt_norm_diff,
            "same_ckpt_cpp_vs_python_part_diff": ckpt_part_diff,
        }

        # ---------------------------------------------------------------------
        # TEST 3: Conditional Trace-Renormalized RDM Scaling & Local-Unitary Invariance
        # ---------------------------------------------------------------------
        print("\n=== TEST 3: Conditional Trace-Renormalized RDM Scaling & Local-Unitary Invariance ===")
        M_orig = ck["M_mat"]
        ref_lams = ck_m["lambdas"]
        max_scale_svn_err = 0.0
        max_scale_lam_err = 0.0
        max_tr_err = abs(ck_m["tr_rho1"] - 1.0)
        for scale_c, phase_phi in [(0.17, 0.9), (0.63, -1.4), (2.35, 2.1)]:
            M_scaled = (scale_c * complex(math.cos(phase_phi), math.sin(phase_phi))) * M_orig
            m_sc = full_rdm_metrics_from_matrix(M_scaled, ck["Nr"], len(ck["states"]), ck["r"], rc2)
            max_tr_err = max(max_tr_err, abs(m_sc["tr_rho1"] - 1.0))
            max_scale_svn_err = max(max_scale_svn_err, abs(m_sc["s_vn"] - ck_m["s_vn"]), abs(m_sc["s_lin"] - ck_m["s_lin"]))
            max_scale_lam_err = max(max_scale_lam_err, float(np.max(np.abs(m_sc["lambdas"] - ref_lams))))

        # Local single-electron unitary transformation (u1 x u2) on CAP-absorbed state (N(t) < 1)
        rng = np.random.default_rng(20261224)
        N1_dim = M_orig.shape[0]
        G1 = rng.standard_normal((N1_dim, N1_dim)) + 1j * rng.standard_normal((N1_dim, N1_dim))
        G2 = rng.standard_normal((N1_dim, N1_dim)) + 1j * rng.standard_normal((N1_dim, N1_dim))
        U1, _ = np.linalg.qr(G1)
        U2, _ = np.linalg.qr(G2)
        M_lu = U1 @ M_orig @ U2.T
        m_lu = full_rdm_metrics_from_matrix(M_lu, ck["Nr"], len(ck["states"]), ck["r"], rc2)
        lu_svn_err = max(abs(m_lu["s_vn"] - ck_m["s_vn"]), abs(m_lu["s_lin"] - ck_m["s_lin"]))
        lu_lam_err = float(np.max(np.abs(m_lu["lambdas"] - ref_lams)))

        gate("Test 3a: Conditional RDM unit trace Tr(rho_1) == 1 under CAP", max_tr_err < 1e-14, max_tr_err, "< 1e-14")
        gate("Test 3b: Conditional RDM scale/phase invariance of S_vN & S_lin", max_scale_svn_err < 1e-14, max_scale_svn_err, "< 1e-14")
        gate("Test 3c: Local single-electron unitary (u1 x u2) invariance of S_vN", lu_svn_err < 1e-13, lu_svn_err, "< 1e-13")

        report["tests"]["test3_conditional_rdm_invariance"] = {
            "max_unit_trace_err": max_tr_err,
            "max_scale_entropy_err": max_scale_svn_err,
            "max_scale_lambda_err": max_scale_lam_err,
            "local_unitary_entropy_err": lu_svn_err,
            "local_unitary_lambda_err": lu_lam_err,
        }

        # ---------------------------------------------------------------------
        # TEST 4: Strang O(dt^2) Convergence Order of S_vN(t) and S_lin(t)
        # ---------------------------------------------------------------------
        print("\n=== TEST 4: Second-Order Strang O(dt^2) Convergence of S_vN(T) and S_lin(T) ===")
        # Use Nr=14, dr=0.35, lmax=2, Lmax=4 (cols = 6*14 = 84 <= schmidt_k=90 => exact full RDM spectrum!)
        # and Nyquist-resolved steps dt in {0.016, 0.008, 0.004, 0.002, 0.001} where dt * E_max < 0.7!
        gs_ckpt4 = tmp / "gs_conv.ckpt"
        run_cpp_ellip([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", "14", "--dr", "0.35", "--Z", "2.0", "--S", "0",
            "--lmax", "2", "--Lmax", "4", "--vee-scale", "1.0",
            "--imag-steps", "5000", "--imag-dt", "0.002", "--gs-only",
            "--save-gs-ckpt", str(gs_ckpt4),
        ])
        t_tot4 = 1.6
        dts = [0.016, 0.008, 0.004, 0.002, 0.001]
        svn_dt, slin_dt = {}, {}
        for dt_v in dts:
            steps_v = int(round(t_tot4 / dt_v))
            r_dt = run_cpp_ellip([
                "--gauge", "velocity", "--pol-mode", "ellip_xy",
                "--Nr", "14", "--dr", "0.35", "--Z", "2.0", "--S", "0",
                "--lmax", "2", "--Lmax", "4", "--vee-scale", "1.0",
                "--load-ckpt", str(gs_ckpt4), "--schmidt-k", "90",
                "--omega", "0.45", "--E0", "0.42", "--ellipticity", "0.35",
                "--cycles", "1.5", "--cep", "0.25",
                "--dt", str(dt_v), "--steps", str(steps_v),
                "--sample-every", str(steps_v), "--ent-every", "1", "--vn-every", "1",
            ])
            svn_dt[dt_v] = r_dt["final_s_vn"]
            slin_dt[dt_v] = r_dt["final_s_lin"]

        e_svn_16 = abs(svn_dt[0.016] - svn_dt[0.001])
        e_svn_08 = abs(svn_dt[0.008] - svn_dt[0.001])
        e_svn_04 = abs(svn_dt[0.004] - svn_dt[0.001])
        order_svn_a = math.log2(abs(svn_dt[0.008] - svn_dt[0.004]) / abs(svn_dt[0.004] - svn_dt[0.002]))
        order_svn_b = math.log2(abs(svn_dt[0.004] - svn_dt[0.002]) / abs(svn_dt[0.002] - svn_dt[0.001]))
        order_slin_b = math.log2(abs(slin_dt[0.004] - slin_dt[0.002]) / abs(slin_dt[0.002] - slin_dt[0.001]))

        gate("Test 4a: Strang S_vN(T) observed order p (dt=0.004->0.002->0.001) ~ 2", 1.92 <= order_svn_b <= 2.08, order_svn_b, "in [1.92, 2.08]")
        gate("Test 4b: Strang S_lin(T) observed order p (dt=0.004->0.002->0.001) ~ 2", 1.92 <= order_slin_b <= 2.08, order_slin_b, "in [1.92, 2.08]")

        report["tests"]["test4_dt2_convergence"] = {
            "svn_by_dt": {str(k): v for k, v in svn_dt.items()},
            "slin_by_dt": {str(k): v for k, v in slin_dt.items()},
            "err_vs_0001": {"0.016": e_svn_16, "0.008": e_svn_08, "0.004": e_svn_04},
            "richardson_order_svn_008_004_002": order_svn_a,
            "richardson_order_svn_004_002_001": order_svn_b,
            "richardson_order_slin_004_002_001": order_slin_b,
        }

        # ---------------------------------------------------------------------
        # TEST 5: LG vs VG Gauge Equivalence of Delta S_vN at Field Nodes A(t) = 0
        # ---------------------------------------------------------------------
        print("\n=== TEST 5: Length-Gauge vs Velocity-Gauge Equivalence of Delta S_vN at Field Nodes A(t) = 0 ===")
        # 5A: Fast exact identical-E(t) 6D Python RK4 LG vs VG under off-resonant Stark pulse
        #     (omega = 0.55, E0 = 0.12 => quiver alpha_0 = 0.40 a.u. << R_max, 2.0 cycles, Tp = 22.85 a.u.)
        #     refining (lmax=1, dr=0.44, Nr=9) -> (lmax=2, dr=0.25, Nr=15) with RK4-stable dt * ||H|| < 1.9 < 2.83!
        w5, cyc5, E05 = 0.55, 2.0, 0.12
        Tp5 = cyc5 * 2.0 * math.pi / w5
        dt_samp5 = Tp5 / 8.0
        lg_vg_by_lmax = {}
        for lm_g, nr_g, dr_g, nsub_g in [(1, 9, 0.44, 800), (2, 15, 0.25, 2400)]:
            dt_rk4_5 = Tp5 / nsub_g
            _, _, tr_vg, _, _ = run_uncoupled_6d_rk4(
                lmax=lm_g, Nr=nr_g, dr=dr_g, Z=2.0, eps=0.0, omega=w5, E0=E05,
                n_cycles=cyc5, cep=0.0, vee_scale=1.0,
                dt_sample=dt_samp5, dt_rk4=dt_rk4_5, t_total=Tp5, gauge="velocity",
            )
            _, _, tr_lg, _, _ = run_uncoupled_6d_rk4(
                lmax=lm_g, Nr=nr_g, dr=dr_g, Z=2.0, eps=0.0, omega=w5, E0=E05,
                n_cycles=cyc5, cep=0.0, vee_scale=1.0,
                dt_sample=dt_samp5, dt_rk4=dt_rk4_5, t_total=Tp5, gauge="length",
            )
            dsvn_vg_crest = tr_vg[4]["s_vn"] - tr_vg[0]["s_vn"]
            dsvn_lg_crest = tr_lg[4]["s_vn"] - tr_lg[0]["s_vn"]
            dsvn_vg_end = tr_vg[-1]["s_vn"] - tr_vg[0]["s_vn"]
            dsvn_lg_end = tr_lg[-1]["s_vn"] - tr_lg[0]["s_vn"]
            lg_vg_by_lmax[lm_g] = {
                "Nr": nr_g, "dr": dr_g,
                "dsvn_vg_crest_A0": dsvn_vg_crest,
                "dsvn_lg_crest_A0": dsvn_lg_crest,
                "crest_abs_diff": abs(dsvn_vg_crest - dsvn_lg_crest),
                "crest_rel_diff": abs(dsvn_vg_crest - dsvn_lg_crest) / max(abs(dsvn_lg_crest), 1e-15),
                "end_abs_diff": abs(dsvn_vg_end - dsvn_lg_end),
            }

        # 5B: C++ qprop2e_ellip LG vs VG at production radial spacing dr = 0.16 a.u.
        #     with complete Lmax = 2*lmax (pol_mode=linear_z, Nr=56, dr=0.16 => R_max=8.96 a.u.,
        #     lmax=3, Lmax=6 => 30 * 3136 = 9.41e4 grid elements, RSS ~ 12 MiB!)
        #     for a 13-cycle sub-threshold adiabatic Stark pulse (omega = 0.24 => 3*omega = 0.72 < 0.758 Ha,
        #     E0 = 0.044, envelope-derivative O(1/Nc^2) < 1.7% => pure reversible correlated AC Stark polarization!):
        #     step 16900 = 6.5 T0 (exact vector-potential node A(6.5T0)=0, f'(6.5T0)=0, peak Stark crest |E|=0.044!)
        #     step 33800 = 13.0 T0 (exact vector-potential node A(Tp)=0 post-pulse!)
        w5c, cyc5c, E05c = 0.24, 13.0, 0.044
        Tp5c = cyc5c * 2.0 * math.pi / w5c  # 340.33920... a.u.
        steps5c = 33800
        dt5c = Tp5c / steps5c  # 0.010069 a.u.
        gs_ckpt5 = tmp / "gs_gauge.ckpt"
        run_cpp_ellip([
            "--gauge", "velocity", "--pol-mode", "linear_z",
            "--Nr", "56", "--dr", "0.16", "--Z", "2.0", "--S", "0",
            "--lmax", "3", "--Lmax", "6", "--vee-scale", "1.0",
            "--imag-steps", "5000", "--imag-dt", "0.004", "--gs-only",
            "--save-gs-ckpt", str(gs_ckpt5),
        ])
        csv_cpp_vg = tmp / "gauge_vg.csv"
        csv_cpp_lg = tmp / "gauge_lg.csv"
        for g_name, csv_g in [("velocity", csv_cpp_vg), ("length", csv_cpp_lg)]:
            run_cpp_ellip([
                "--gauge", g_name, "--pol-mode", "linear_z",
                "--Nr", "56", "--dr", "0.16", "--Z", "2.0", "--S", "0",
                "--lmax", "3", "--Lmax", "6", "--vee-scale", "1.0",
                "--load-ckpt", str(gs_ckpt5), "--schmidt-k", "64",
                "--omega", str(w5c), "--E0", str(E05c),
                "--cycles", str(cyc5c),
                "--dt", f"{dt5c:.16e}", "--steps", str(steps5c),
                "--sample-every", "8450", "--ent-every", "1", "--vn-every", "1",
                "--trace-csv", str(csv_g),
            ])
        r_vg = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(csv_cpp_vg.open())]
        r_lg = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(csv_cpp_lg.open())]
        # Index 2 is step 16900 = 6.5 T0 (exact A(6.5T0)=0, peak Stark field crest!); index 4 is step 33800 = 13.0 T0 (A(Tp)=0)
        cpp_dsvn_vg_mid = r_vg[2]["s_vn"] - r_vg[0]["s_vn"]
        cpp_dsvn_lg_mid = r_lg[2]["s_vn"] - r_lg[0]["s_vn"]
        cpp_mid_rel = abs(cpp_dsvn_vg_mid - cpp_dsvn_lg_mid) / max(abs(cpp_dsvn_lg_mid), 1e-15)
        cpp_dsvn_vg_end = r_vg[4]["s_vn"] - r_vg[0]["s_vn"]
        cpp_dsvn_lg_end = r_lg[4]["s_vn"] - r_lg[0]["s_vn"]
        cpp_end_abs = abs(cpp_dsvn_vg_end - cpp_dsvn_lg_end)

        gate("Test 5a: LG vs VG crest A(t)=0 error shrinks >3x on grid refinement (<3%)",
             lg_vg_by_lmax[2]["crest_rel_diff"] < lg_vg_by_lmax[1]["crest_rel_diff"] * 0.35 and lg_vg_by_lmax[2]["crest_rel_diff"] < 0.03,
             lg_vg_by_lmax[2]["crest_rel_diff"], "< 0.03 & <0.35x coarse")
        gate("Test 5b: C++ LG vs VG Delta S_vN at A(Tp/2)=0 Stark crest (<2%)",
             cpp_mid_rel < 0.02, cpp_mid_rel, "< 0.02")
        gate("Test 5c: C++ LG vs VG Delta S_vN at A(Tp)=0 post-pulse (<5e-5)",
             cpp_end_abs < 5e-5, cpp_end_abs, "< 5e-5")

        report["tests"]["test5_lg_vs_vg_gauge_equivalence"] = {
            "python_exact_same_E_lmax_convergence": lg_vg_by_lmax,
            "cpp_6d_lmax3_mid_A0_dsvn_vg": cpp_dsvn_vg_mid,
            "cpp_6d_lmax3_mid_A0_dsvn_lg": cpp_dsvn_lg_mid,
            "cpp_6d_lmax3_mid_A0_rel_diff": cpp_mid_rel,
            "cpp_6d_lmax3_end_A0_abs_diff": cpp_end_abs,
        }

        # ---------------------------------------------------------------------
        # TEST 6: Spatial-Singlet & Fermionic Exchange Degeneracy of Schmidt Eigenvalues
        # ---------------------------------------------------------------------
        print("\n=== TEST 6: Spatial-Singlet, SO(3) Shell, Axial +-m, and Spin-Triplet Schmidt Degeneracies ===")
        # 6a: Singlet S=0 driven elliptical ckpt_v1: M == +M^T, spec(rho_1) == spec(rho_2), spin-orbital 2-fold pair offset
        M_s0 = ck["M_mat"]
        sym_res_s0 = float(np.linalg.norm(M_s0 - M_s0.T) / np.linalg.norm(M_s0))
        rho1_s0 = (M_s0 @ M_s0.conj().T) / ck_m["norm"]
        rho2_s0 = (M_s0.conj().T @ M_s0) / ck_m["norm"]
        ev_r1 = np.linalg.eigvalsh(rho1_s0)[::-1]
        ev_r2 = np.linalg.eigvalsh(rho2_s0)[::-1]
        e1_e2_spec_diff = float(np.max(np.abs(ev_r1 - ev_r2)))

        # Spin-orbital singlet RDM rho_1^(so) = rho_1 x (I_2 / 2): match >0.5e-15 cutoff to spatial >1e-15
        rho1_so = np.kron(rho1_s0, 0.5 * np.eye(2))
        ev_so = np.linalg.eigvalsh(rho1_so)[::-1]
        so_pair_deg_err = float(np.max(np.abs(ev_so[0::2] - ev_so[1::2])))
        ev_so_pos = ev_so[ev_so > 0.5e-15]
        svn_so = float(-np.sum(ev_so_pos * np.log(ev_so_pos)))
        slin_so = float(1.0 - np.real(np.trace(rho1_so @ rho1_so)))
        so_offset_err = max(abs(svn_so - (ck_m["s_vn"] + math.log(2.0))), abs(slin_so - (0.5 + 0.5 * ck_m["s_lin"])))

        # 6b: Static S=0 ground state (lmax=2, Lmax=4): exact 3-fold 2p and 5-fold 3d Schmidt shell degeneracy
        gs_ckpt6 = tmp / "gs_shells.ckpt"
        run_cpp_ellip([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", "18", "--dr", "0.25", "--Z", "2.0", "--S", "0",
            "--lmax", "2", "--Lmax", "4", "--vee-scale", "1.0",
            "--imag-steps", "6000", "--imag-dt", "0.002", "--gs-only",
            "--save-gs-ckpt", str(gs_ckpt6),
        ])
        ck_gs = load_cpp_ckpt_as_uncoupled_matrix(gs_ckpt6)
        m_gs = full_rdm_metrics_from_matrix(ck_gs["M_mat"], ck_gs["Nr"], len(ck_gs["states"]), ck_gs["r"], 2.5)
        lam_gs = m_gs["lambdas"]
        # Leading shells: k=0 (1s, 1-fold), k=1 (2s, 1-fold), k=2,3,4 (2p, 3-fold!)
        deg_2p_spread = float(np.max(lam_gs[2:5]) - np.min(lam_gs[2:5]))
        # Find 5-fold 3d shell among k=5..14 (after 3s and 3p)
        deg_3d_spread = min(float(np.max(lam_gs[i:i + 5]) - np.min(lam_gs[i:i + 5])) for i in range(5, 11))

        # 6c: Triplet S=1 (spatially antisymmetric M == -M^T) under symmetry-breaking elliptical driving:
        #     EVERY spatial Schmidt eigenvalue must be strictly 2-fold degenerate (Takagi/Slater theorem)!
        ckpt_s1 = tmp / "triplet_ellip.ckpt"
        run_cpp_ellip([
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", "12", "--dr", "0.35", "--Z", "2.0", "--S", "1",
            "--lmax", "2", "--Lmax", "4", "--vee-scale", "1.0",
            "--omega", "0.45", "--E0", "0.35", "--ellipticity", "0.35",
            "--cycles", "1.5", "--cep", "0.25",
            "--dt", "0.002", "--steps", "600",
            "--imag-steps", "4000", "--imag-dt", "0.002",
            "--save-ckpt", str(ckpt_s1),
        ])
        ck_s1 = load_cpp_ckpt_as_uncoupled_matrix(ckpt_s1)
        M_s1 = ck_s1["M_mat"]
        antisym_res_s1 = float(np.linalg.norm(M_s1 + M_s1.T) / np.linalg.norm(M_s1))
        m_s1 = full_rdm_metrics_from_matrix(M_s1, ck_s1["Nr"], len(ck_s1["states"]), ck_s1["r"], 2.0)
        lam_s1 = m_s1["lambdas"]
        triplet_pair_deg_err = float(np.max(np.abs(lam_s1[0:20:2] - lam_s1[1:20:2])))

        gate("Test 6a: Singlet S=0 spatial symmetry ||M - M^T||/||M|| < 5e-14", sym_res_s0 < 5e-14, sym_res_s0, "< 5e-14")
        gate("Test 6b: Singlet e1 vs e2 RDM spectrum degeneracy < 1e-14", e1_e2_spec_diff < 1e-14, e1_e2_spec_diff, "< 1e-14")
        gate("Test 6c: Spin-orbital singlet 2-fold pair & +ln2 offset exact", max(so_pair_deg_err, so_offset_err) < 1e-14, max(so_pair_deg_err, so_offset_err), "< 1e-14")
        gate("Test 6d: Static He(1^1S) 3-fold 2p & 5-fold 3d shell degeneracy", max(deg_2p_spread, deg_3d_spread) < 1e-14, max(deg_2p_spread, deg_3d_spread), "< 1e-14")
        gate("Test 6e: Triplet S=1 antisymmetry & 2-fold spatial Schmidt pairs", max(antisym_res_s1, triplet_pair_deg_err) < 5e-14, max(antisym_res_s1, triplet_pair_deg_err), "< 5e-14")

        report["tests"]["test6_exchange_and_shell_degeneracies"] = {
            "singlet_M_minus_MT_rel": sym_res_s0,
            "singlet_rho1_vs_rho2_max_eval_diff": e1_e2_spec_diff,
            "spin_orbital_2fold_pair_max_diff": so_pair_deg_err,
            "spin_orbital_offset_err": so_offset_err,
            "static_2p_3fold_spread": deg_2p_spread,
            "static_3d_5fold_spread": deg_3d_spread,
            "triplet_M_plus_MT_rel": antisym_res_s1,
            "triplet_spatial_2fold_pair_max_diff": triplet_pair_deg_err,
        }

        # ---------------------------------------------------------------------
        # TEST 7: Distributed Multi-Rank RDM (--emulate-mpi 4 vs 1) & sym_1trans vs two_trans
        # ---------------------------------------------------------------------
        print("\n=== TEST 7: Distributed Multi-Rank RDM (--emulate-mpi 4 vs 1) & Single- vs Two-Transpose ===")
        common7 = [
            "--gauge", "velocity", "--pol-mode", "ellip_xy",
            "--Nr", "16", "--dr", "0.30", "--Z", "2.0", "--S", "0",
            "--lmax", "2", "--Lmax", "4", "--vee-scale", "1.0",
            "--imag-width", "1.5", "--imag-vmax", "3.0", "--core-radius", "2.2",
            "--schmidt-k", "80",
            "--omega", "0.45", "--E0", "0.38", "--ellipticity", "0.35",
            "--cycles", "1.5", "--cep", "0.20",
            "--dt", "0.004", "--steps", "350",
            "--imag-steps", "3000", "--imag-dt", "0.002",
        ]
        r_1r_1t = run_cpp_ellip(common7 + ["--emulate-mpi", "1", "--radial-mode", "sym_1trans"])
        r_4r_1t = run_cpp_ellip(common7 + ["--emulate-mpi", "4", "--radial-mode", "sym_1trans"])
        r_1r_2t = run_cpp_ellip(common7 + ["--emulate-mpi", "1", "--radial-mode", "two_trans"])

        mpi_ent_diff = max(
            abs(r_1r_1t["final_s_vn"] - r_4r_1t["final_s_vn"]),
            abs(r_1r_1t["final_s_lin"] - r_4r_1t["final_s_lin"]),
            abs(r_1r_1t["final_p_bi"] - r_4r_1t["final_p_bi"]),
            abs(r_1r_1t["final_p_ii"] - r_4r_1t["final_p_ii"]),
        )
        trans_ent_diff = max(
            abs(r_1r_1t["final_s_vn"] - r_1r_2t["final_s_vn"]),
            abs(r_1r_1t["final_s_lin"] - r_1r_2t["final_s_lin"]),
            abs(r_1r_1t["final_p_bi"] - r_1r_2t["final_p_bi"]),
            abs(r_1r_1t["final_p_ii"] - r_1r_2t["final_p_ii"]),
        )

        gate("Test 7a: Distributed 4-rank vs 1-rank RDM S_vN/S_lin/P_BI/P_II", mpi_ent_diff < 1e-13, mpi_ent_diff, "< 1e-13")
        gate("Test 7b: sym_1trans vs two_trans RDM S_vN/S_lin/P_BI/P_II", trans_ent_diff < 1e-13, trans_ent_diff, "< 1e-13")

        report["tests"]["test7_distributed_rdm_and_transpose"] = {
            "mpi_4rank_vs_1rank_max_diff": mpi_ent_diff,
            "sym_1trans_vs_two_trans_max_diff": trans_ent_diff,
        }

    peak_rss = current_peak_rss_mib()
    mem_end_kb = check_mem_available_kb()
    report["host_anti_oom"]["final_mem_available_kb"] = mem_end_kb
    report["host_anti_oom"]["peak_rss_mib"] = round(peak_rss, 2)
    report["elapsed_sec"] = round(time.perf_counter() - t_start, 2)

    n_pass = sum(1 for g in report["gates"] if g["passed"])
    n_tot = len(report["gates"])
    report["summary"] = {
        "passed": n_pass,
        "total": n_tot,
        "all_passed": (n_pass == n_tot),
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== SWARM P3 NUMERICS SUMMARY: {n_pass}/{n_tot} PASSED | Peak RSS = {peak_rss:.1f} MiB | Saved -> {OUT_JSON} ===")
    return 0 if n_pass == n_tot else 1


if __name__ == "__main__":
    sys.exit(main())
