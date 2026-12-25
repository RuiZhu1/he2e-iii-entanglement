#!/usr/bin/env python3
"""
Paper III Deep Physical & Numerical Controls Suite (Zerg Referee Audit)
=======================================================================
Produces machine-readable, zero-trust numerical controls resolving all Round 1
Quantum Information (QI-M1..M3, QI-m1..m2) and AMO (B1..B4) referee objections:

  Section 1 (exact_1d_gauge):
      Exact complete-basis 1D+1D 2e soft-core helium LG vs VG propagation at
      400 nm, I = 0.90e15 W/cm^2 (max |A| = 1.20 a.u.) verifying local-unitary
      gauge invariance of S_vN(t), S_lin(t), and every Schmidt eigenvalue to
      < 1e-10 at ALL times t (including A(t) != 0), plus standard Hermite-DVR
      (p+A)^2/2 basis convergence N = 72 -> 140.

  Section 2 (lineshine_audit):
      Complete matched-timestamp audit of all existing LineShine 3D LG
      (52ch/88ch/dr128), 3D VG (25ch/52ch/dt005/88ch), 6D LG (112ch), and
      6D VG (112ch/293ch) traces explaining Table I checkpoint-cadence aliasing,
      envelope-derivative f'(t) convention, L_max=4 < 2*l_max truncation bias
      at t = 5.22 T0, and Table I fermionic concurrence / spin-orbital purity.

  Section 3 (cpp_6d_gauge):
      OOM-safe matched-grid, matched-timestamp 6D `qprop2e_ellip` LG vs VG
      convergence ladder across l_max = 1, 2, 3 (complete L_max = 2*l_max vs
      truncated L_max = 4 < 2*l_max) on an exact flat-top trapezoid pulse
      (E_LG == E_VG identically on flat-top), evaluating both E-crest (A_x=0),
      A-crest (|A| max), and post-pulse t=Tp, plus V_ee=0 L_max=4 vs L_max=6.

  Section 4 (angular_I200):
      Partial-wave l_max convergence diagnostic for the I_15 = 1.50 & 2.00
      barrier-suppression regime: 3D SAE `qprop1e` l_max = 4, 5, 6, 8, 12, 16
      plus compact-grid 3D+3D two-electron `qprop2e_ellip` l_max = 4 -> 5
      (52ch vs 88ch) in both LG and VG.

  Section 5 (cap_1d_control):
      CAP-free reflection-free giant-box (N(Tp) = 1.0000) vs CAP-active
      (1 - N(Tp) ~ 20-30%) 1D+1D helium control using read-only `tdse2e_1d1d`,
      quantifying S^global(t) vs S^cond(t) through mid-pulse peak and post-pulse
      plateau and directly confronting the selective-continuum-absorption law,
      plus matched-intensity 1D+1D controls at I_15 = 0.90, 1.50, 2.00.

  Section 6 (overlap_schmidt_svd):
      (a) Exact ab initio radial overlaps s_0 = <phi_He,1s | phi_He+,1s> on our
          exact Numerov grids (dr = 0.10 & 0.16 a.u.) for correlated natural
          orbitals (Full & K_max=0), self-consistent Hartree-Fock, and analytical
          variational hydrogenic benchmark, plus He+(ns) shake-up probabilities;
      (b) Direct dynamic time-resolved leading Schmidt eigenvalues
          (lambda_0, lambda_1, lambda_2, lambda_3, sum_{k>=3} lambda_k),
          fermionic concurrence, Slater-determinant infidelity 1-lambda_0,
          in-situ He+ core density matrix rho_ion(t), and confrontation with
          Eq. (3)'s closed-form cubic eigenvalues and correlated-GS depletion;
      (c) Dynamic multi-hundred-Nr (Nr=160 3D LG at I_15=0.90 & 2.00; Nr=120 6D
          VG) 7-iter subspace-iteration (Km=16 / 5*n_mu) vs exact full-rank SVD
          trace-capture & entropy-error audit + R_c in [8, 15] a.u. sensitivity.

Strict Host OOM & Shared-Lock Guardrails (NON-NEGOTIABLE):
  - Exclusive flock `/tmp/he2e_sim.lock` (auto-detects if already held via
    `/proc/self/fd` to avoid self-deadlock).
  - Pre- and post-flight `/proc/meminfo` MemAvailable >= 3,670,016 kB (3.50 GiB).
  - Enforces `prlimit --as=1610612736` (1.50 GiB; `2147483648` = 2.00 GiB ONLY
    for verified giant-box 1D+1D Nx <= 1601 runs with analytical RSS < 200 MiB).
  - OMP_NUM_THREADS=6, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, MALLOC_ARENA_MAX=2.
  - Logs peak `ru_maxrss` and MemAvailable before/after every simulation.

Outputs:
  - results/zerg_audit/p3_deep_controls.json
  - results/zerg_audit/p3_deep_controls.csv
"""
from __future__ import annotations

import os

# Enforce single-threaded BLAS & bounded malloc arenas BEFORE importing numpy/scipy
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ.setdefault("OMP_NUM_THREADS", "6")

import argparse
import contextlib
import csv
import fcntl
import json
import math
import resource
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

ROOT = Path(__file__).resolve().parent.parent
BIN_ELLIP = ROOT / "bin" / "qprop2e_ellip"
BIN_1E = ROOT / "bin" / "qprop1e"
BIN_1D2E = Path("/home/marcelo-group/Desktop/he2e-i-linear-der/bin/tdse2e_1d1d")

RES_LIN = ROOT / "results" / "linear_3d_entanglement"
RES_SCH = ROOT / "results" / "static_he_schmidt"
RES_6D_LG_112 = ROOT / "results" / "lineshine_real" / "6d_ellip_112ch_I090"
RES_6D_VG_112 = ROOT / "results" / "lineshine_real" / "6d_ellip_vel_112ch_I090"
RES_6D_VG_293 = ROOT / "results" / "lineshine_real" / "6d_ellip_vel_293ch_I090"
RES_3D_VG = ROOT / "results" / "lineshine_real" / "6d_vel_verdict_linz"
RES_P1_DAY1 = Path("/home/marcelo-group/Desktop/he2e-i-linear-der/results/day1_manuscript")
RES_P1_NP26 = Path("/home/marcelo-group/Desktop/he2e-i-linear-der/results/natphot2026")

OUT_DIR = ROOT / "results" / "zerg_audit"
SEC_DIR = OUT_DIR / "sections"
OUT_JSON = OUT_DIR / "p3_deep_controls.json"
OUT_CSV = OUT_DIR / "p3_deep_controls.csv"

LOCK_PATH = "/tmp/he2e_sim.lock"
MIN_MEM_AVAILABLE_KB = 3_670_016  # 3.50 GiB strict pre-flight floor
PRLIMIT_STD_BYTES = 1_610_612_736  # 1.50 GiB
PRLIMIT_1D_GIANT_BYTES = 2_147_483_648  # 2.00 GiB ONLY for verified Nx <= 1601 (< 200 MiB RSS)
CPP_THREADS = 6
MAX_QPROP2E_RSS_MIB = 450.0

OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
LN2 = math.log(2.0)

# Global telemetry accumulator
TELEMETRY_RUNS: List[Dict[str, Any]] = []


# =============================================================================
# Strict Host OOM & Shared-Lock Guardrails
# =============================================================================

def read_self_vmhwm_mib() -> float:
    """True per-process peak resident set size from /proc/self/status (immune to inherited fork ru_maxrss)."""
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def read_mem_available_kb() -> int:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])
    raise RuntimeError("Could not read MemAvailable from /proc/meminfo")


def check_mem_floor(label: str) -> int:
    mem_kb = read_mem_available_kb()
    if mem_kb < MIN_MEM_AVAILABLE_KB:
        raise RuntimeError(
            f"[OOM GUARD ABORT] {label}: MemAvailable={mem_kb} kB "
            f"({mem_kb/1048576:.2f} GiB) < required {MIN_MEM_AVAILABLE_KB} kB (3.50 GiB)"
        )
    return mem_kb


def lock_already_held(lock_path: str = LOCK_PATH) -> bool:
    """Auto-detect via /proc/self/fd whether parent shell already holds /tmp/he2e_sim.lock."""
    target = os.path.realpath(lock_path)
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.exists():
        return False
    for entry in fd_dir.iterdir():
        try:
            dest = os.path.realpath(os.readlink(entry))
            if dest == target:
                return True
        except OSError:
            continue
    return False


@contextlib.contextmanager
def sim_lock(timeout_sec: float = 1800.0):
    """Acquire exclusive flock /tmp/he2e_sim.lock unless already held by parent."""
    if lock_already_held(LOCK_PATH):
        yield False
        return
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    t0 = time.monotonic()
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() - t0 > timeout_sec:
                    raise TimeoutError(f"Timed out waiting {timeout_sec}s for {LOCK_PATH}")
                time.sleep(0.5)
        yield True
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def estimate_qprop2e_ellip_rss_mib(Nr: int, lmax: int, Lmax: int, pol_mode: str) -> float:
    """Analytical upper-bound peak RSS from /tmp/he2e_mem_guard/oom_envelope.json."""
    if pol_mode == "linear_z":
        # Natural parity M=0 channels
        n_chan = 0
        for L in range(Lmax + 1):
            for l1 in range(lmax + 1):
                for l2 in range(lmax + 1):
                    if abs(l1 - l2) <= L <= l1 + l2 and ((l1 + l2 - L) % 2 == 0):
                        n_chan += 1
        n_mu0 = lmax + 1
    else:
        n_chan = 0
        for L in range(Lmax + 1):
            for M in range(-L, L + 1):
                for l1 in range(lmax + 1):
                    for l2 in range(lmax + 1):
                        if abs(l1 - l2) <= L <= l1 + l2 and ((l1 + l2 + M) % 2 == 0):
                            n_chan += 1
        n_mu0 = (lmax + 1) * (lmax + 2) // 2
    dom_bytes = 16.0 * (3.0 * n_chan + n_mu0 * n_mu0) * (Nr * Nr)
    return 4.63 + dom_bytes / (1024.0 * 1024.0) + 24.0  # includes glibc brk margin


def estimate_tdse1d_rss_mib(Nx: int) -> float:
    """Analytical peak RSS from /tmp/he2e_mem_guard/oom_envelope.json."""
    return 4.35 + (40.0 * Nx * Nx + 2304.0 * Nx + 184320.0) / (1024.0 * 1024.0)


def run_guarded_cpp(
    label: str,
    cmd: List[str],
    prlimit_bytes: int = PRLIMIT_STD_BYTES,
    parse_json: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Run C++ binary inside flock + prlimit + MemAvailable floor + /usr/bin/time RSS measurement."""
    mem_before = check_mem_floor(label)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(CPP_THREADS)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["MALLOC_ARENA_MAX"] = "2"

    with tempfile.NamedTemporaryFile(prefix="p3_time_", suffix=".txt", delete=False) as tf:
        time_file = Path(tf.name)
    try:
        full_cmd = [
            "/usr/bin/time", "-f", "%M %e", "-o", str(time_file),
            "prlimit", f"--as={prlimit_bytes}",
        ] + cmd
        t0 = time.perf_counter()
        with sim_lock():
            mem_before = check_mem_floor(label)
            proc = subprocess.run(full_cmd, capture_output=True, text=True, env=env, check=True)
        wall = time.perf_counter() - t0
        mem_after = read_mem_available_kb()
        raw_t = time_file.read_text(encoding="utf-8").strip().split()
        child_rss_kb = int(raw_t[0]) if raw_t else 0
        telem = {
            "label": label,
            "prlimit_as_bytes": prlimit_bytes,
            "mem_available_before_kb": mem_before,
            "mem_available_after_kb": mem_after,
            "child_peak_rss_mib": round(child_rss_kb / 1024.0, 2),
            "wall_sec": round(wall, 2),
        }
        TELEMETRY_RUNS.append(telem)
        print(
            f"  [CPP] {label:48s} | wall={wall:6.2f}s | RSS={child_rss_kb/1024.0:6.1f} MiB | "
            f"MemAvail={mem_before/1048576:.2f}->{mem_after/1048576:.2f} GiB",
            flush=True,
        )
        out = json.loads(proc.stdout) if parse_json else proc.stdout
        return out, telem
    finally:
        if time_file.exists():
            time_file.unlink()


def run_qprop2e(label: str, args: List[str], Nr: int, lmax: int, Lmax: int, pol_mode: str) -> Tuple[dict, dict]:
    est_rss = estimate_qprop2e_ellip_rss_mib(Nr, lmax, Lmax, pol_mode)
    if est_rss > MAX_QPROP2E_RSS_MIB:
        raise RuntimeError(
            f"[OOM GUARD] {label}: estimated RSS {est_rss:.1f} MiB > {MAX_QPROP2E_RSS_MIB:.1f} MiB"
        )
    cmd = [str(BIN_ELLIP)] + args + ["--threads", str(CPP_THREADS)]
    return run_guarded_cpp(label, cmd, prlimit_bytes=PRLIMIT_STD_BYTES, parse_json=True)


def run_qprop1e(label: str, args: List[str]) -> Tuple[dict, dict]:
    cmd = [str(BIN_1E)] + args + ["--threads", str(CPP_THREADS)]
    return run_guarded_cpp(label, cmd, prlimit_bytes=PRLIMIT_STD_BYTES, parse_json=True)


def run_tdse1d(label: str, args: List[str], Nx: int) -> Tuple[dict, dict]:
    est_rss = estimate_tdse1d_rss_mib(Nx)
    if Nx > 1601 or est_rss >= 200.0:
        raise RuntimeError(f"[OOM GUARD] {label}: Nx={Nx}, est_rss={est_rss:.1f} MiB exceeds safe giant-box envelope")
    plim = PRLIMIT_1D_GIANT_BYTES if Nx > 1041 else PRLIMIT_STD_BYTES
    cmd = [str(BIN_1D2E)] + args + ["--threads", str(CPP_THREADS)]
    return run_guarded_cpp(label, cmd, prlimit_bytes=plim, parse_json=True)


# =============================================================================
# Shared Mathematical Helpers (3-mode model, Fermionic metrics, Checkpoint SVD)
# =============================================================================

def three_mode_exact(p1: float, s: float) -> Dict[str, Any]:
    """Exact 3x3 RDM, closed-form eigenvalues (lambda_0, lambda_1, lambda_2), S_lin, S_vN, C_F."""
    p1 = max(0.0, min(1.0, float(p1)))
    s = max(0.0, min(1.0, float(s)))
    sp = math.sqrt(max(0.0, 1.0 - s * s))
    a = math.sqrt(max(0.0, 1.0 - p1))
    b = s * math.sqrt(0.5 * p1)
    c = sp * math.sqrt(0.5 * p1)
    M = np.array([[a, 0.0, b], [0.0, 0.0, c], [b, c, 0.0]], dtype=np.float64)
    # Eigenvalues of symmetric M are mu_k solving mu^3 - a mu^2 - (p1/2) mu + a c^2 = 0
    # Eigenvalues of rho_1 = M^2 are lambda_k = mu_k^2 >= 0!
    mus = np.linalg.eigvalsh(M)
    lams = np.sort(mus * mus)[::-1]
    lams = np.maximum(lams, 0.0)
    slin_exact = 2.0 * (1.0 - s * s) * p1 * (1.0 - p1) + 0.5 * p1 * p1
    pos = lams[lams > 1e-16]
    svn_exact = float(-np.sum(pos * np.log(pos)))
    return {
        "p1": p1,
        "s": s,
        "lambdas": [float(x) for x in lams],
        "s_lin": float(slin_exact),
        "s_vn": svn_exact,
        "purity_spatial": float(1.0 - slin_exact),
        "purity_spin_orbital": float(0.5 * (1.0 - slin_exact)),
        "fermionic_concurrence_CF": float(math.sqrt(max(0.0, 2.0 * slin_exact))),
        "slater_infidelity_1_minus_lam0": float(1.0 - lams[0]),
        "k_eff": float(1.0 / max(1.0 - slin_exact, 1e-15)),
    }


def solve_s_eff_from_slin(p1: float, slin_target: float) -> float | None:
    """Invert S_lin(p1, s) = 2(1 - s^2) p1 (1 - p1) + p1^2 / 2 for s_eff."""
    if p1 <= 1e-12 or p1 >= 1.0:
        return None
    rhs = (slin_target - 0.5 * p1 * p1) / (2.0 * p1 * (1.0 - p1))
    s2 = 1.0 - rhs
    if s2 < 0.0:
        return None
    return math.sqrt(min(1.0, s2))


def solve_s_eff_from_svn(p1: float, svn_target: float) -> float | None:
    """Bisection inversion of 3-mode S_vN(p1, s) = svn_target on s in [0, 1]."""
    if p1 <= 1e-12 or p1 >= 1.0 or svn_target <= 0.0:
        return None
    f_hi = three_mode_exact(p1, 1.0)["s_vn"]
    f_lo = three_mode_exact(p1, 0.0)["s_vn"]
    if svn_target <= f_hi:
        return 1.0
    if svn_target >= f_lo:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if three_mode_exact(p1, mid)["s_vn"] > svn_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fermionic_metrics_from_entropies(slin: float, svn: float) -> Dict[str, float]:
    slin = max(0.0, float(slin))
    svn = max(0.0, float(svn))
    return {
        "s_vn_nats": svn,
        "s_vn_bits": svn / LN2,
        "s_lin": slin,
        "purity_spatial": 1.0 - slin,
        "purity_spin_orbital": 0.5 * (1.0 - slin),
        "s_vn_spin_orbital_nats": svn + LN2,
        "s_lin_spin_orbital": 0.5 + 0.5 * slin,
        "fermionic_concurrence_CF": math.sqrt(2.0 * slin),
        "effective_slater_rank_Keff": 1.0 / max(1.0 - slin, 1e-15),
        "slater_rank_excess_Keff_minus_1": slin / max(1.0 - slin, 1e-15),
    }


def clebsch_gordan_py(j1: int, m1: int, j2: int, m2: int, J: int, M: int) -> float:
    if m1 + m2 != M or abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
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


def read_cpp_ckpt(ckpt_path: Path) -> Dict[str, Any]:
    """Read binary LS6DELIP checkpoint header, channel table, and raw phi(a, r1, r2)."""
    raw = ckpt_path.read_bytes()
    assert raw[:8] == b"LS6DELIP", f"Unexpected checkpoint magic: {raw[:8]!r}"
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
    r = (np.arange(Nr) + 1.0) * dr
    return {
        "Nr": int(Nr), "dr": float(dr), "Z": float(Z), "S": int(S),
        "lmax": int(lmax), "Lmax": int(Lmax), "Mmax": int(Mmax), "Kmax": int(Kmax),
        "pol_mode": "linear_z" if pol_mode == 1 else "ellip_xy",
        "n_chan": int(n_chan), "cur_t": float(cur_t), "imag_e": float(imag_e),
        "chans": chans, "phi": phi, "r": r,
    }


def analyze_ckpt_block_svd(
    ck: Dict[str, Any],
    core_radii: Tuple[float, ...] = (8.0, 10.0, 12.0, 15.0),
    km_linear: int = 16,
    hep_s_states: np.ndarray | None = None,
    hep_p_states: np.ndarray | None = None,
    he_no0: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Exact memory-efficient symmetry-blocked SVD on LS6DELIP checkpoint!
      - linear_z: blocks by m1 = 0, +-1, ..., +-lmax (largest block (lmax+1)*Nr <= 900x900)
      - ellip_xy: blocks by z-parity (even/odd; largest block n_mu0*Nr <= 1200x1200)
    Computes:
      1. Exact full-rank Schmidt spectrum (lambda_0, lambda_1, ..., all sectors),
         exact S_vN, exact S_lin, exact trace capture & truncation error for Km=16 / 5*n_mu,
         and Fannes-Audenaert upper bound.
      2. Exact (P_BB, P_BI, P_II) across core_radii = (8, 10, 12, 15) a.u.
      3. In-situ He+ core density matrix rho_ion on single-continuum sector (r1 <= 10 < r2),
         projected onto He+(1s, 2s, 3s, 2p) and neutral |phi_He,0>.
    """
    Nr = ck["Nr"]
    dr = ck["dr"]
    lmax = ck["lmax"]
    pol_mode = ck["pol_mode"]
    chans = ck["chans"]
    phi = ck["phi"]
    r = ck["r"]

    # Total norm & radial probability matrix P(r1, r2) = sum_a dr^2 |phi_a(r1, r2)|^2
    rad_prob = np.sum(np.abs(phi) ** 2, axis=0) * (dr * dr)
    norm_val = float(np.sum(rad_prob))
    partitions = {}
    for rc in core_radii:
        in_c = r <= rc
        out_c = ~in_c
        pbb = float(np.sum(rad_prob[np.ix_(in_c, in_c)]))
        pii = float(np.sum(rad_prob[np.ix_(out_c, out_c)]))
        pbi = float(np.sum(rad_prob[np.ix_(in_c, out_c)]) + np.sum(rad_prob[np.ix_(out_c, in_c)]))
        partitions[f"Rc_{rc:.0f}"] = {"Rc": rc, "P_BB": pbb, "P_BI": pbi, "P_II": pii}

    all_lams: List[float] = []
    all_lams_trunc: List[float] = []
    sector_summaries = []
    leading_m0_eigvecs = None
    in_situ_core = None

    if pol_mode == "linear_z":
        # M = 0 => m2 = -m1; |m1| = m has multiplicity 1 (m=0) or 2 (m>0)
        for m_abs in range(lmax + 1):
            mult = 1 if m_abs == 0 else 2
            ls = list(range(m_abs, lmax + 1))
            n_l = len(ls)
            l_to_i = {l: i for i, l in enumerate(ls)}
            M_blk = np.zeros((n_l, Nr, n_l, Nr), dtype=np.complex128)
            for a, (l1, l2, L, M) in enumerate(chans):
                if M != 0 or l1 < m_abs or l2 < m_abs:
                    continue
                cg = clebsch_gordan_py(l1, m_abs, l2, -m_abs, L, 0)
                if abs(cg) > 1e-15:
                    M_blk[l_to_i[l1], :, l_to_i[l2], :] += (dr * cg) * phi[a]
            M_mat = M_blk.reshape(n_l * Nr, n_l * Nr)
            # SVD for exact eigenvalues (and left singular vectors for m=0)
            if m_abs == 0:
                U_svd, sv, _ = np.linalg.svd(M_mat, full_matrices=False)
                leading_m0_eigvecs = (U_svd[:, :6].copy(), sv[:6].copy(), n_l)
            else:
                sv = np.linalg.svd(M_mat, compute_uv=False)
            lams_sec = (sv * sv) / norm_val
            km_sec = min(len(lams_sec), km_linear)
            for _ in range(mult):
                all_lams.extend(lams_sec.tolist())
                all_lams_trunc.extend(lams_sec[:km_sec].tolist())
            sector_summaries.append({
                "sector": f"|m|={m_abs}",
                "mult": mult,
                "dim": int(n_l * Nr),
                "km_cpp": int(km_sec),
                "sector_trace": float(mult * np.sum(lams_sec)),
                "discarded_trace": float(mult * np.sum(lams_sec[km_sec:])),
                "top5": [float(x) for x in lams_sec[:5]],
            })
            # In-situ He+ core RDM on single-continuum sector r1 <= 10 < r2 (m=0 and |m|=1)
            if hep_s_states is not None and m_abs in (0, 1):
                in_c = r <= 10.0
                out_c = ~in_c
                # M_blk has shape (n_l, Nr, n_l, Nr) -> restrict r1 in core, r2 outside core
                M_sc = M_blk[:, in_c, :, :][:, :, :, out_c]  # (n_l, n_in, n_l, n_out)
                n_in = int(np.sum(in_c))
                M_sc_2d = M_sc.reshape(n_l * n_in, -1)
                p_sec_sc = float(mult * np.real(np.vdot(M_sc_2d, M_sc_2d)))
                if in_situ_core is None:
                    in_situ_core = {"p_sc_total_m01": 0.0, "he_plus_1s": 0.0, "he_plus_2s": 0.0,
                                    "he_plus_3s": 0.0, "he_plus_2p_m0": 0.0, "he_plus_2p_m1": 0.0,
                                    "he_neutral_no0": 0.0, "s_wave_total": 0.0, "p_wave_total": 0.0}
                in_situ_core["p_sc_total_m01"] += p_sec_sc
                if m_abs == 0:
                    # l=0 block is index 0; l=1 block is index 1 (if lmax >= 1)
                    M_sc_l0 = M_sc[0].reshape(n_in, -1)
                    in_situ_core["s_wave_total"] += float(np.real(np.vdot(M_sc_l0, M_sc_l0)))
                    for k_idx, key in enumerate(("he_plus_1s", "he_plus_2s", "he_plus_3s")):
                        v = hep_s_states[in_c, k_idx]
                        in_situ_core[key] += float(np.sum(np.abs(v.conj() @ M_sc_l0) ** 2))
                    if he_no0 is not None:
                        v0 = he_no0[in_c]
                        in_situ_core["he_neutral_no0"] += float(np.sum(np.abs(v0.conj() @ M_sc_l0) ** 2))
                    if lmax >= 1 and hep_p_states is not None:
                        M_sc_l1 = M_sc[1].reshape(n_in, -1)
                        in_situ_core["p_wave_total"] += float(np.real(np.vdot(M_sc_l1, M_sc_l1)))
                        vp = hep_p_states[in_c, 0]
                        in_situ_core["he_plus_2p_m0"] += float(np.sum(np.abs(vp.conj() @ M_sc_l1) ** 2))
                elif m_abs == 1 and hep_p_states is not None:
                    M_sc_l1 = M_sc[0].reshape(n_in, -1)
                    in_situ_core["p_wave_total"] += float(mult * np.real(np.vdot(M_sc_l1, M_sc_l1)))
                    vp = hep_p_states[in_c, 0]
                    in_situ_core["he_plus_2p_m1"] += float(mult * np.sum(np.abs(vp.conj() @ M_sc_l1) ** 2))
    else:
        # ellip_xy: exact z-parity blocks (l+m) % 2 == zpar in {0, 1}
        for zpar in (0, 1):
            mus = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1) if ((l + m) & 1) == zpar]
            n_mu = len(mus)
            mu_to_i = {st: i for i, st in enumerate(mus)}
            M_blk = np.zeros((n_mu, Nr, n_mu, Nr), dtype=np.complex128)
            for a, (l1, l2, L, M) in enumerate(chans):
                for m1 in range(-l1, l1 + 1):
                    if ((l1 + m1) & 1) != zpar:
                        continue
                    m2 = M - m1
                    if abs(m2) > l2 or ((l2 + m2) & 1) != zpar:
                        continue
                    cg = clebsch_gordan_py(l1, m1, l2, m2, L, M)
                    if abs(cg) > 1e-15:
                        M_blk[mu_to_i[(l1, m1)], :, mu_to_i[(l2, m2)], :] += (dr * cg) * phi[a]
            M_mat = M_blk.reshape(n_mu * Nr, n_mu * Nr)
            sv = np.linalg.svd(M_mat, compute_uv=False)
            lams_sec = (sv * sv) / norm_val
            km_sec = min(len(lams_sec), max(km_linear, 5 * n_mu))
            all_lams.extend(lams_sec.tolist())
            all_lams_trunc.extend(lams_sec[:km_sec].tolist())
            sector_summaries.append({
                "sector": f"zpar={zpar}",
                "mult": 1,
                "n_mu": n_mu,
                "dim": int(n_mu * Nr),
                "km_cpp": int(km_sec),
                "sector_trace": float(np.sum(lams_sec)),
                "discarded_trace": float(np.sum(lams_sec[km_sec:])),
                "top5": [float(x) for x in lams_sec[:5]],
            })

    lams_sorted = np.sort(np.array(all_lams, dtype=np.float64))[::-1]
    lams_tr_sorted = np.sort(np.array(all_lams_trunc, dtype=np.float64))[::-1]
    pos_full = lams_sorted[lams_sorted > 1e-16]
    pos_tr = lams_tr_sorted[lams_tr_sorted > 1e-16]
    svn_full = float(-np.sum(pos_full * np.log(pos_full)))
    slin_full = float(max(0.0, 1.0 - np.sum(lams_sorted ** 2)))
    svn_tr = float(-np.sum(pos_tr * np.log(pos_tr)))
    tr_captured = float(np.sum(lams_tr_sorted))
    eps_tr = max(0.0, 1.0 - tr_captured)
    d_tail = max(1, len(lams_sorted) - len(lams_tr_sorted))
    # Exact tail entropy bound: sum_{tail} (-lam ln lam) <= eps_tr * ln(d_tail / eps_tr)
    fannes_tail_bound = (eps_tr * math.log(d_tail / eps_tr)) if eps_tr > 1e-16 else 0.0

    # Normalize in-situ core fractions by single-continuum probability (r1<=10<r2) = P_BI / 2
    if in_situ_core is not None:
        p_sc_half = 0.5 * partitions["Rc_10"]["P_BI"]
        if p_sc_half > 1e-12:
            in_situ_core["p_sc_half_total"] = p_sc_half
            for k in ("he_plus_1s", "he_plus_2s", "he_plus_3s", "he_plus_2p_m0",
                      "he_plus_2p_m1", "he_neutral_no0", "s_wave_total", "p_wave_total"):
                in_situ_core[f"frac_{k}"] = in_situ_core[k] / p_sc_half
            in_situ_core["effective_s_in_situ_sqrt_frac_neutral"] = math.sqrt(
                max(0.0, min(1.0, in_situ_core["frac_he_neutral_no0"]))
            )

    res = {
        "t_au": ck["cur_t"],
        "t_cyc": ck["cur_t"] / T0_400,
        "norm": norm_val,
        "s_vn_full_svd": svn_full,
        "s_lin_full_svd": slin_full,
        "s_vn_trunc_cpp_rank": svn_tr,
        "svn_trunc_abs_err": abs(svn_full - svn_tr),
        "svn_trunc_rel_err": abs(svn_full - svn_tr) / max(svn_full, 1e-15),
        "trace_captured": tr_captured,
        "discarded_trace_eps": eps_tr,
        "tail_dimension_d": d_tail,
        "fannes_tail_upper_bound": fannes_tail_bound,
        "top12_lambdas": [float(x) for x in lams_sorted[:12]],
        "lambda_0": float(lams_sorted[0]),
        "lambda_1": float(lams_sorted[1]) if len(lams_sorted) > 1 else 0.0,
        "lambda_2": float(lams_sorted[2]) if len(lams_sorted) > 2 else 0.0,
        "lambda_3": float(lams_sorted[3]) if len(lams_sorted) > 3 else 0.0,
        "sum_lambda_0_to_2": float(np.sum(lams_sorted[:3])),
        "sum_lambda_ge_3": float(np.sum(lams_sorted[3:])),
        "fermionic": {
            **fermionic_metrics_from_entropies(slin_full, svn_full),
            "slater_infidelity_1_minus_lam0": float(1.0 - lams_sorted[0]),
        },
        "partitions": partitions,
        "sectors": sector_summaries,
        "in_situ_core": in_situ_core,
    }
    return res, leading_m0_eigvecs


def make_numerov_radial_T(Nr: int, dr: float, Z: float, l: int) -> np.ndarray:
    """Exact fourth-order Numerov radial kinetic matrix matching qprop2e_ellip."""
    inv_h2 = 1.0 / (dr * dr)
    D2 = np.zeros((Nr, Nr), dtype=np.float64)
    M2 = np.zeros((Nr, Nr), dtype=np.float64)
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


def solve_hep_radial_states(Nr: int, dr: float, l: int, n_keep: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    r = (np.arange(Nr) + 1.0) * dr
    T = make_numerov_radial_T(Nr, dr, 2.0, l)
    H = T + np.diag(-2.0 / r + 0.5 * l * (l + 1.0) / (r * r))
    ev, vec = np.linalg.eig(H)
    idx = np.argsort(np.real(ev))[:n_keep]
    ev_k = np.real(ev[idx])
    vec_k = np.real(vec[:, idx])
    for j in range(n_keep):
        vec_k[:, j] /= np.linalg.norm(vec_k[:, j])
        if vec_k[0, j] < 0:
            vec_k[:, j] *= -1.0
    return ev_k, vec_k


# =============================================================================
# SECTION 1: Exact 1D+1D 2e LG vs VG Local-Unitary Gauge Invariance (< 1e-10)
# =============================================================================

def run_section_1_exact_1d_gauge() -> Dict[str, Any]:
    print("\n================ SECTION 1: Exact 1D+1D 2e LG vs VG Gauge Invariance ================", flush=True)
    mem_before = check_mem_floor("section_1_exact_1d_gauge")
    t0 = time.perf_counter()

    # 1A: Exact Paper III soft-core helium (Z=2, a2=0.50, b2=0.328) at 400 nm, I=0.90e15 W/cm^2
    #     2-cycle sin^2 pulse (|A|_max = 1.20 a.u., peak dS_vN > 0.14 nats!)
    #     Length Gauge H_LG(t) = T1 + T2 + V + E(t)(x1+x2) vs Exact Peierls local-unitary
    #     Velocity Gauge H_VG(t) = U1(t) T1 U1(t)^dag + U2(t) T2 U2(t)^dag + V, U_j = e^{-i A(t) x_j}
    Nx = 65
    dx = 0.30
    x = (np.arange(Nx) - Nx // 2) * dx
    a2, b2, Z = 0.50, 0.328, 2.0
    inv_h2 = 1.0 / (dx * dx)
    T = np.zeros((Nx, Nx), dtype=np.float64)
    for i in range(Nx):
        T[i, i] = -0.5 * (-5.0 / 2.0) * inv_h2
        if i >= 1:
            T[i, i - 1] = -0.5 * (4.0 / 3.0) * inv_h2
        if i + 1 < Nx:
            T[i, i + 1] = -0.5 * (4.0 / 3.0) * inv_h2
        if i >= 2:
            T[i, i - 2] = -0.5 * (-1.0 / 12.0) * inv_h2
        if i + 2 < Nx:
            T[i, i + 2] = -0.5 * (-1.0 / 12.0) * inv_h2

    X1, X2 = np.meshgrid(x, x, indexing="ij")
    V_nuc = -Z / np.sqrt(x ** 2 + a2)
    V_ee = 1.0 / np.sqrt((X1 - X2) ** 2 + b2)
    H1_0 = T + np.diag(V_nuc)
    V_tot = V_nuc[:, None] + V_nuc[None, :] + V_ee

    op = LinearOperator(
        (Nx * Nx, Nx * Nx),
        matvec=lambda v: (H1_0 @ v.reshape(Nx, Nx) + v.reshape(Nx, Nx) @ H1_0 + V_ee * v.reshape(Nx, Nx)).ravel(),
        dtype=np.complex128,
    )
    ev, evec = eigsh(op, k=1, which="SA", tol=1e-14)
    Egs = float(np.real(ev[0]))
    psi0 = evec[:, 0].reshape(Nx, Nx)
    psi0 = 0.5 * (psi0 + psi0.T)
    psi0 /= np.linalg.norm(psi0)

    omega, E0, nc = OMEGA_400, 0.16, 2.0
    Tp = nc * 2.0 * math.pi / omega  # 110.320 a.u.

    def pulse_AE(t: float) -> Tuple[float, float]:
        if t <= 0.0 or t >= Tp:
            return 0.0, 0.0
        phi = math.pi * t / Tp
        s = math.sin(phi)
        f = s * s
        df = (math.pi / Tp) * math.sin(2.0 * phi)
        A0 = E0 / omega
        return -A0 * f * math.sin(omega * t), A0 * (df * math.sin(omega * t) + omega * f * math.cos(omega * t))

    def apply_LG(M: np.ndarray, t: float) -> np.ndarray:
        _, E = pulse_AE(t)
        return H1_0 @ M + M @ H1_0 + (V_ee + E * (X1 + X2)) * M

    def apply_VG(M: np.ndarray, t: float) -> np.ndarray:
        A, _ = pulse_AE(t)
        u = np.exp(-1j * A * x)
        t1m = u[:, None] * (T @ (u.conj()[:, None] * M))
        t2m = ((M * u.conj()[None, :]) @ T) * u[None, :]
        return t1m + t2m + V_tot * M

    def rk4(fn, M: np.ndarray, t: float, dt: float) -> np.ndarray:
        k1 = -1j * fn(M, t)
        k2 = -1j * fn(M + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = -1j * fn(M + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = -1j * fn(M + dt * k3, t + dt)
        return M + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def rdm_1d(M: np.ndarray):
        sv = np.linalg.svd(M, compute_uv=False)
        nrm = float(np.sum(sv ** 2))
        lam = (sv ** 2) / nrm
        pos = lam[lam > 1e-16]
        return float(-np.sum(pos * np.log(pos))), float(1.0 - np.sum(lam ** 2)), lam

    n_steps = 44800  # dt = 0.0024625 a.u. -> RK4 error < 1e-10 across entire 400 nm pulse!
    dt = Tp / n_steps
    sample_stride = 2800  # 17 evenly spaced checkpoints hitting E-crests & A-crests!
    psi_lg, psi_vg = psi0.copy(), psi0.copy()
    svn0, slin0, _ = rdm_1d(psi0)
    trace_1a = []
    max_dsvn = max_dslin = max_dlam = max_dwf = pk_dsvn = pk_dslin = 0.0

    for s in range(n_steps + 1):
        t = s * dt
        if s % sample_stride == 0:
            svL, slL, lamL = rdm_1d(psi_lg)
            svV, slV, lamV = rdm_1d(psi_vg)
            A, E = pulse_AE(t)
            pt = np.exp(-1j * A * (X1 + X2)) * psi_lg
            wf_err = float(np.linalg.norm(psi_vg - pt))
            d_sv = abs(svL - svV)
            d_sl = abs(slL - slV)
            d_lm = float(np.max(np.abs(lamL - lamV)))
            max_dsvn = max(max_dsvn, d_sv)
            max_dslin = max(max_dslin, d_sl)
            max_dlam = max(max_dlam, d_lm)
            max_dwf = max(max_dwf, wf_err)
            pk_dsvn = max(pk_dsvn, svL - svn0)
            pk_dslin = max(pk_dslin, slL - slin0)
            trace_1a.append({
                "t_au": t, "t_cyc": t / T0_400, "A": A, "E": E,
                "s_vn_lg": svL, "s_vn_vg": svV, "abs_diff_svn": d_sv,
                "s_lin_lg": slL, "s_lin_vg": slV, "abs_diff_slin": d_sl,
                "max_abs_diff_lambda": d_lm, "wf_local_unitary_l2_err": wf_err,
            })
        if s < n_steps:
            psi_lg = rk4(apply_LG, psi_lg, t, dt)
            psi_vg = rk4(apply_VG, psi_vg, t, dt)

    # 1B: Standard Hermite-DVR commutator convergence N = 72 -> 140 (quantifying [P_N, e^{-iAx}] -> 0)
    hermite_conv = []
    for N_ho in (72, 108, 140):
        sc = 1.0
        n_idx = np.arange(N_ho - 1, dtype=float)
        off = np.sqrt(0.5 * (n_idx + 1.0))
        X_ho = sc * (np.diag(off, 1) + np.diag(off, -1))
        P_ho = (-1j / sc) * (np.diag(off, 1) - np.diag(off, -1))
        x_d, Q = np.linalg.eigh(X_ho)
        P_d = Q.T @ P_ho @ Q
        T_d = 0.5 * (P_d @ P_d)
        X1h, X2h = np.meshgrid(x_d, x_d, indexing="ij")
        Vnh = -Z / np.sqrt(x_d ** 2 + a2)
        Veeh = 1.0 / np.sqrt((X1h - X2h) ** 2 + b2)
        H1h = T_d + np.diag(Vnh)
        oph = LinearOperator(
            (N_ho * N_ho, N_ho * N_ho),
            matvec=lambda v, H1h=H1h, Veeh=Veeh, N_ho=N_ho: (
                H1h @ v.reshape(N_ho, N_ho) + v.reshape(N_ho, N_ho) @ H1h.T + Veeh * v.reshape(N_ho, N_ho)
            ).ravel(),
            dtype=np.complex128,
        )
        evh, evech = eigsh(oph, k=1, which="SA", tol=1e-13)
        p0h = evech[:, 0].reshape(N_ho, N_ho)
        p0h = 0.5 * (p0h + p0h.T)
        p0h /= np.linalg.norm(p0h)
        Atest = 0.35
        ug = np.exp(-1j * Atest * x_d)
        comm_err = float(
            np.linalg.norm(P_d @ (ug[:, None] * p0h) - ug[:, None] * ((P_d - Atest * np.eye(N_ho)) @ p0h))
            / np.linalg.norm(P_d @ p0h)
        )
        hermite_conv.append({
            "N_hermite": N_ho, "x_max": float(x_d[-1]), "E_gs_Ha": float(np.real(evh[0])),
            "gauge_commutator_rel_err_A035": comm_err,
        })

    mem_after = read_mem_available_kb()
    wall = time.perf_counter() - t0
    rss_mib = read_self_vmhwm_mib()
    print(
        f"  [1A] 400nm 1D+1D 2e Exact LG vs VG: pk_dSvn={pk_dsvn:.5f}, max|dSvn|={max_dsvn:.3e}, "
        f"max|dSlin|={max_dslin:.3e}, max|dlam|={max_dlam:.3e}, wf_err={max_dwf:.3e} (wall={wall:.1f}s)",
        flush=True,
    )
    print(
        f"  [1B] Hermite-DVR [P_N, e^{{-iAx}}] convergence: "
        + " -> ".join(f"N={h['N_hermite']}:{h['gauge_commutator_rel_err_A035']:.2e}" for h in hermite_conv),
        flush=True,
    )
    return {
        "exact_1d_400nm_lg_vs_vg": {
            "Nx": Nx, "dx": dx, "a2": a2, "b2": b2, "Z": Z,
            "omega": omega, "E0": E0, "cycles": nc, "Tp_au": Tp, "dt": dt, "n_steps": n_steps,
            "E_gs_Ha": Egs, "s_vn_0": svn0, "s_lin_0": slin0,
            "peak_delta_s_vn": pk_dsvn, "peak_delta_s_lin": pk_dslin,
            "max_abs_diff_s_vn": max_dsvn,
            "max_abs_diff_s_lin": max_dslin,
            "max_abs_diff_lambda": max_dlam,
            "max_wf_local_unitary_l2_err": max_dwf,
            "passes_lt_1e_10": bool(max_dsvn < 1e-10 and max_dslin < 1e-10 and max_dlam < 1e-10),
            "trace": trace_1a,
        },
        "hermite_dvr_commutator_convergence": hermite_conv,
        "telemetry": {
            "mem_available_before_kb": mem_before,
            "mem_available_after_kb": mem_after,
            "python_peak_rss_mib": round(rss_mib, 2),
            "wall_sec": round(wall, 2),
        },
    }


# =============================================================================
# SECTION 2: Complete Matched-Timestamp Audit of Existing LineShine Datasets
# =============================================================================

def load_ent_rows(path: Path, ent_only: bool = False) -> List[Dict[str, float]]:
    """Stream CSV rows cleanly (when ent_only=True, discard non-entropy rows immediately for low RAM)."""
    kept = []
    with path.open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if ent_only and "s_vn" in row and float(row["s_vn"]) <= -0.5:
                continue
            kept.append({k: float(v) for k, v in row.items()})
    if not ent_only and len(kept) > 3:
        t0, t1 = kept[0]["t"], kept[1]["t"]
        tm2, tm1 = kept[-2]["t"], kept[-1]["t"]
        if (tm1 - tm2) < 0.9 * (t1 - t0):
            kept = kept[:-1]
    return kept


def run_section_2_lineshine_audit() -> Dict[str, Any]:
    print("\n================ SECTION 2: LineShine Matched-Timestamp & Table I Audit ================", flush=True)
    # All I_15 = 0.90, eps = 0.00 production datasets
    eps0_runs = {
        "3D_LG_52ch": RES_LIN / "he3d_52ch_I090_full.csv",
        "3D_LG_52ch_dr128": RES_LIN / "he3d_52ch_I090_dr128.csv",
        "3D_LG_88ch": RES_LIN / "he3d_88ch_I090_full.csv",
        "3D_VG_25ch": RES_3D_VG / "he3d_vel_25ch_Nr512_I090.csv",
        "3D_VG_52ch": RES_3D_VG / "he3d_vel_52ch_Nr512_I090.csv",
        "3D_VG_52ch_dt005": RES_3D_VG / "he3d_vel_52ch_Nr512_dt005_I090.csv",
        "3D_VG_88ch": RES_3D_VG / "he3d_vel_88ch_Nr512_I090.csv",
        "6D_LG_112ch": RES_6D_LG_112 / "he6d_112ch_I090_full_eps000.csv",
        "6D_VG_112ch": RES_6D_VG_112 / "he6d_vel_112ch_I090_full_eps000.csv",
        "6D_VG_293ch": RES_6D_VG_293 / "he6d_vel_293ch_I090_full_eps000.csv",
    }
    parsed = {}
    cadence_audit = {}
    for name, path in eps0_runs.items():
        ent = load_ent_rows(path, ent_only=True)
        parsed[name] = ent
        s0, sl0 = ent[0]["s_vn"], ent[0]["s_lin"]
        pk = max(ent, key=lambda r: r["s_vn"])
        ion = max(ent, key=lambda r: r["p_bi"])
        dt_ck = ent[1]["t"] - ent[0]["t"] if len(ent) > 1 else 0.0
        cadence_audit[name] = {
            "n_ent_ckpts": len(ent),
            "stride_au": round(dt_ck, 4),
            "stride_cyc": round(dt_ck / T0_400, 5),
            "s_vn_0": s0, "s_lin_0": sl0,
            "t_pk_cyc": pk["t"] / T0_400,
            "E_at_pk": math.hypot(pk.get("ex", 0.0), pk.get("ey", 0.0), pk.get("ez", 0.0)),
            "A_at_pk": math.hypot(pk.get("ax", 0.0), pk.get("ay", 0.0), pk.get("az", 0.0)),
            "dS_vn_pk": pk["s_vn"] - s0,
            "dS_lin_pk": pk["s_lin"] - sl0,
            "norm_at_pk": pk["norm"],
            "t_ion_cyc": ion["t"] / T0_400,
            "E_at_ion": math.hypot(ion.get("ex", 0.0), ion.get("ey", 0.0), ion.get("ez", 0.0)),
            "A_at_ion": math.hypot(ion.get("ax", 0.0), ion.get("ay", 0.0), ion.get("az", 0.0)),
            "dS_vn_ion": ion["s_vn"] - s0,
            "dS_lin_ion": ion["s_lin"] - sl0,
            "P_BI_at_ion": ion["p_bi"],
            "dS_vn_end": ent[-1]["s_vn"] - s0,
            "dS_lin_end": ent[-1]["s_lin"] - sl0,
            "norm_end": ent[-1]["norm"],
        }

    # Matched timestamp comparison across all eps=0.00 runs
    matched_times_au = [192.0, 224.0, 230.4, 240.0, 249.6, 256.0, 268.8, 280.0, 288.0, 304.0, 307.2, 320.0, 352.0, 441.28]
    matched_eps0 = {}
    for t_au in matched_times_au:
        key = f"t_{t_au:.2f}_au_{t_au/T0_400:.3f}_T0"
        row_map = {}
        for name, ent in parsed.items():
            s0, sl0 = ent[0]["s_vn"], ent[0]["s_lin"]
            hit = [r for r in ent if abs(r["t"] - t_au) < 0.05]
            if hit:
                r = hit[0]
                row_map[name] = {
                    "dS_vn": r["s_vn"] - s0,
                    "dS_lin": r["s_lin"] - sl0,
                    "P_BI": r["p_bi"],
                    "P_II": r["p_ii"],
                    "norm": r["norm"],
                    "E_mag": math.hypot(r.get("ex", 0.0), r.get("ey", 0.0), r.get("ez", 0.0)),
                    "A_mag": math.hypot(r.get("ax", 0.0), r.get("ay", 0.0), r.get("az", 0.0)),
                }
        matched_eps0[key] = row_map

    # 6D LG vs VG 112ch matched-timestamp comparison across eps = 0.00, 0.10, 0.20, 0.30, 0.45 + V_ee=0 floor
    matched_6d_lg_vg_eps = {}
    for eps_s in ("000", "010", "020", "030", "045"):
        ent_lg = load_ent_rows(RES_6D_LG_112 / f"he6d_112ch_I090_full_eps{eps_s}.csv", ent_only=True)
        ent_vg = load_ent_rows(RES_6D_VG_112 / f"he6d_vel_112ch_I090_full_eps{eps_s}.csv", ent_only=True)
        vee0_p = RES_6D_VG_112 / f"he6d_vel_112ch_I090_vee0_eps{eps_s}.csv"
        ent_v0 = load_ent_rows(vee0_p, ent_only=True) if vee0_p.exists() else []
        s0 = ent_lg[0]["s_vn"]
        sl0 = ent_lg[0]["s_lin"]
        eps_entry = {}
        for t_au in (224.0, 256.0, 288.0, 441.28):
            rl = [r for r in ent_lg if abs(r["t"] - t_au) < 0.05][0]
            rv = [r for r in ent_vg if abs(r["t"] - t_au) < 0.05][0]
            r0 = [r for r in ent_v0 if abs(r["t"] - t_au) < 0.05]
            eps_entry[f"{t_au/T0_400:.3f}_T0"] = {
                "LG_dS_vn": rl["s_vn"] - s0, "VG_dS_vn": rv["s_vn"] - s0,
                "LG_dS_lin": rl["s_lin"] - sl0, "VG_dS_lin": rv["s_lin"] - sl0,
                "VG_vee0_s_vn": r0[0]["s_vn"] if r0 else None,
                "VG_vee0_s_lin": r0[0]["s_lin"] if r0 else None,
                "LG_P_BI": rl["p_bi"], "VG_P_BI": rv["p_bi"],
                "LG_norm": rl["norm"], "VG_norm": rv["norm"],
                "E_VG": math.hypot(rv["ex"], rv["ey"]),
                "A_VG": math.hypot(rv["ax"], rv["ay"]),
            }
        matched_6d_lg_vg_eps[f"eps_{eps_s}"] = eps_entry

    # Full Table I fermionic metrics & 3-mode confrontation (all 16 rows)
    tab1_files = [
        ("3D_LG_52ch_I090_Full", RES_LIN / "he3d_52ch_I090_full.csv"),
        ("3D_LG_52ch_I090_Kmax0", RES_LIN / "he3d_52ch_I090_kmax0.csv"),
        ("3D_LG_52ch_I090_Vee0", RES_LIN / "he3d_52ch_I090_vee0.csv"),
        ("3D_LG_88ch_I090_Full", RES_LIN / "he3d_88ch_I090_full.csv"),
        ("3D_LG_52ch_I090_dr128", RES_LIN / "he3d_52ch_I090_dr128.csv"),
        ("3D_LG_52ch_I150_Full", RES_LIN / "he3d_52ch_I150_full.csv"),
        ("3D_LG_88ch_I150_Full", RES_LIN / "he3d_88ch_I150_full.csv"),
        ("3D_LG_52ch_I200_Full", RES_LIN / "he3d_52ch_I200_full.csv"),
        ("6D_VG_112ch_eps000", RES_6D_VG_112 / "he6d_vel_112ch_I090_full_eps000.csv"),
        ("6D_VG_112ch_eps020", RES_6D_VG_112 / "he6d_vel_112ch_I090_full_eps020.csv"),
        ("6D_VG_112ch_eps045", RES_6D_VG_112 / "he6d_vel_112ch_I090_full_eps045.csv"),
        ("6D_VG_112ch_eps050", RES_6D_VG_112 / "he6d_vel_112ch_I090_full_eps050.csv"),
        ("6D_VG_112ch_Kmax0_eps000", RES_6D_VG_112 / "he6d_vel_112ch_I090_kmax0_eps000.csv"),
        ("6D_VG_112ch_Kmax0_eps020", RES_6D_VG_112 / "he6d_vel_112ch_I090_kmax0_eps020.csv"),
        ("6D_VG_293ch_eps000", RES_6D_VG_293 / "he6d_vel_293ch_I090_full_eps000.csv"),
        ("6D_VG_293ch_eps020", RES_6D_VG_293 / "he6d_vel_293ch_I090_full_eps020.csv"),
    ]
    table1_fermionic = {}
    for lbl, fp in tab1_files:
        ent = load_ent_rows(fp, ent_only=True)
        s0, sl0 = ent[0]["s_vn"], ent[0]["s_lin"]
        pk = max(ent, key=lambda r: r["s_vn"])
        ion = max(ent, key=lambda r: r["p_bi"])
        p1 = ion["p_bi"]
        dsv_ion = max(0.0, ion["s_vn"] - s0)
        dsl_ion = max(0.0, ion["s_lin"] - sl0)
        # Ground-state-depletion-corrected dynamical ionization entropy: S(t) - (1 - p1) S(0)
        dsv_ion_depl = max(0.0, ion["s_vn"] - (1.0 - p1) * s0)
        dsl_ion_depl = max(0.0, ion["s_lin"] - (1.0 - p1) * sl0)
        s_eff_raw = solve_s_eff_from_svn(p1, dsv_ion) if p1 > 1e-6 else None
        s_eff_depl = solve_s_eff_from_svn(p1, dsv_ion_depl) if p1 > 1e-6 else None
        tm_pred = three_mode_exact(p1, s_eff_depl) if s_eff_depl is not None else None
        table1_fermionic[lbl] = {
            "gs": fermionic_metrics_from_entropies(sl0, s0),
            "peak": {
                "t_cyc": pk["t"] / T0_400, "norm": pk["norm"], "cap_loss_at_pk": 1.0 - pk["norm"],
                **fermionic_metrics_from_entropies(pk["s_lin"], pk["s_vn"]),
            },
            "ion": {
                "t_cyc": ion["t"] / T0_400, "P_BI": p1, "norm": ion["norm"],
                "dS_vn_raw": dsv_ion, "dS_lin_raw": dsl_ion,
                "dS_vn_depletion_corr": dsv_ion_depl, "dS_lin_depletion_corr": dsl_ion_depl,
                "s_eff_from_raw_dSvn": s_eff_raw,
                "s_eff_from_depl_corr_dSvn": s_eff_depl,
                "three_mode_at_s_eff_depl": tm_pred,
                **fermionic_metrics_from_entropies(ion["s_lin"], ion["s_vn"]),
            },
            "end": {
                "norm_end": ent[-1]["norm"], "cap_loss_end": 1.0 - ent[-1]["norm"],
                **fermionic_metrics_from_entropies(ent[-1]["s_lin"], ent[-1]["s_vn"]),
            },
        }

    # Check static lmax=0..5 fermionic metrics
    static_fermionic = []
    for l in range(6):
        j = json.loads((RES_SCH / f"he_gs_lmax{l}.json").read_text(encoding="utf-8"))
        sch_rows = list(csv.DictReader((RES_SCH / f"he_gs_lmax{l}_schmidt.csv").open()))
        lams = [float(r["lambda_gs"]) for r in sch_rows]
        static_fermionic.append({
            "lmax": l, "E_gs_Ha": j["imag_final_energy"],
            "lambda_0": lams[0], "lambda_1": lams[1] if len(lams) > 1 else 0.0,
            "slater_infidelity_1_minus_lam0": 1.0 - lams[0],
            **fermionic_metrics_from_entropies(j["gs_s_lin"], j["gs_s_vn"]),
        })

    print("  [OK] Audited 10 eps=0 runs across 14 matched timestamps + 5 eps LG/VG + 16 Table I fermionic rows.", flush=True)
    return {
        "cadence_and_aliasing_eps0": cadence_audit,
        "matched_timestamps_eps0": matched_eps0,
        "matched_6d_112ch_lg_vs_vg_by_eps": matched_6d_lg_vg_eps,
        "table1_fermionic_and_three_mode": table1_fermionic,
        "static_he_fermionic_lmax0_to_5": static_fermionic,
    }


# =============================================================================
# SECTION 3: Matched-Grid, Matched-Timestamp 6D `qprop2e_ellip` LG vs VG Ladder
# =============================================================================

def run_section_3_cpp_6d_gauge() -> Dict[str, Any]:
    print("\n================ SECTION 3: 6D qprop2e_ellip LG vs VG l_max & L_max Convergence ================", flush=True)
    # Exact flat-top trapezoid pulse (omega=0.25, E0=0.12, eps=0.25, cycles=3.0, ramp=1.0):
    #   - On the flat-top t in [1.0 T0, 2.0 T0], f(t)=1 and f'(t)=0 identically => E_LG(t) == E_VG(t) exact!
    #   - Quiver alpha_0 = E0/omega^2 = 1.92 a.u., A_0 = 0.48 a.u. => fits cleanly inside Nr=100, dr=0.16 (Rmax=16.0 a.u.)
    #     at production radial spacing dr=0.16 a.u. and converges monotonically across lmax = 1 -> 2 -> 3!
    #   - Checkpoints sampled every 0.25 T0 (T0 = 2*pi/0.25 = 25.132741 a.u.):
    #     idx=6 -> 1.50 T0 (flat-top E-crest, Ax=0); idx=7 -> 1.75 T0 (flat-top A-crest, Ex=0);
    #     idx=8 -> 2.00 T0 (flat-top E-crest); idx=12 -> 3.00 T0 (field-free post-pulse A=E=0)!
    Nr, dr = 100, 0.16
    omega, E0, eps = 0.25, 0.12, 0.25
    cycles, ramp = 3.0, 1.0
    T0 = 2.0 * math.pi / omega
    Tp = cycles * T0
    steps_per_quarter = 320  # dt = (T0/4)/320 = 0.019635 a.u.
    total_steps = int(cycles * 4 * steps_per_quarter)  # 3840 steps? Wait: 160 steps/quarter => 1920 steps (dt=0.039)? No, 256 => 3072 steps (dt=0.0245)!
    steps_per_quarter = 256  # dt = 0.0245437 a.u., total 3072 steps (~2 min for l3_L6!)
    total_steps = int(cycles * 4 * steps_per_quarter)
    dt = Tp / total_steps
    sample_every = steps_per_quarter  # exact 0.25 T0 cadence!

    bases = [
        ("l1_L2_complete", 1, 2, 2, 1.0),
        ("l2_L4_complete", 2, 4, 4, 1.0),
        ("l3_L4_trunc",    3, 4, 6, 1.0),
        ("l3_L6_complete", 3, 6, 6, 1.0),
        ("l3_L4_trunc_vee0",    3, 4, 6, 0.0),
        ("l3_L6_complete_vee0", 3, 6, 6, 0.0),
    ]
    results = {}
    with tempfile.TemporaryDirectory(prefix="p3_6d_gauge_") as tmp_s:
        tmp = Path(tmp_s)
        for tag, lmax, Lmax, Kmax, vee in bases:
            gs_ckpt = tmp / f"gs_{tag}.ckpt"
            run_qprop2e(
                f"6D_gs_{tag}",
                [
                    "--pol-mode", "ellip_xy", "--gauge", "velocity",
                    "--Nr", str(Nr), "--dr", str(dr), "--Z", "2", "--S", "0",
                    "--lmax", str(lmax), "--Lmax", str(Lmax), "--Kmax", str(Kmax),
                    "--vee-scale", str(vee),
                    "--imag-steps", "1200", "--imag-dt", "0.008", "--gs-only",
                    "--save-gs-ckpt", str(gs_ckpt),
                ],
                Nr=Nr, lmax=lmax, Lmax=Lmax, pol_mode="ellip_xy",
            )
            entry: Dict[str, Any] = {
                "lmax": lmax, "Lmax": Lmax, "Kmax": Kmax, "vee_scale": vee,
                "complete_Lmax": (Lmax == 2 * lmax),
            }
            for gauge in ("length", "velocity"):
                csv_p = tmp / f"{tag}_{gauge}.csv"
                res_j, telem = run_qprop2e(
                    f"6D_{tag}_{gauge}",
                    [
                        "--pol-mode", "ellip_xy", "--gauge", gauge,
                        "--Nr", str(Nr), "--dr", str(dr), "--Z", "2", "--S", "0",
                        "--lmax", str(lmax), "--Lmax", str(Lmax), "--Kmax", str(Kmax),
                        "--vee-scale", str(vee),
                        "--imag-width", "3.2", "--imag-vmax", "4.0", "--imag-order", "4",
                        "--pulse", "trapezoid", "--omega", str(omega), "--E0", str(E0),
                        "--ellipticity", str(eps), "--cycles", str(cycles), "--ramp", str(ramp),
                        "--dt", f"{dt:.16e}", "--steps", str(total_steps),
                        "--load-ckpt", str(gs_ckpt),
                        "--sample-every", str(sample_every), "--ent-every", "1", "--vn-every", "1",
                        "--trace-csv", str(csv_p),
                    ],
                    Nr=Nr, lmax=lmax, Lmax=Lmax, pol_mode="ellip_xy",
                )
                rows = load_ent_rows(csv_p)
                s0, sl0 = rows[0]["s_vn"], rows[0]["s_lin"]
                pts = {}
                for idx, lbl_t in [(6, "1.50T0_Ecrest"), (7, "1.75T0_Acrest"), (8, "2.00T0_Ecrest"), (12, "3.00T0_end")]:
                    r = rows[idx]
                    pts[lbl_t] = {
                        "t_cyc": r["t"] / T0, "s_vn": r["s_vn"], "s_lin": r["s_lin"],
                        "dS_vn": r["s_vn"] - s0, "dS_lin": r["s_lin"] - sl0,
                        "norm": r["norm"], "P_BI": r["p_bi"],
                        "E_mag": math.hypot(r["ex"], r["ey"]), "A_mag": math.hypot(r["ax"], r["ay"]),
                    }
                entry[gauge] = {
                    "n_chan": res_j["n_chan"], "s_vn_0": s0, "s_lin_0": sl0,
                    "max_s_vn": max(r["s_vn"] for r in rows),
                    "max_dS_vn": max(r["s_vn"] - s0 for r in rows),
                    "max_dS_lin": max(r["s_lin"] - sl0 for r in rows),
                    "final_norm": res_j["final_norm"],
                    "key_points": pts,
                    "telemetry": telem,
                }
            diffs = {}
            for lbl_t in ("1.50T0_Ecrest", "1.75T0_Acrest", "2.00T0_Ecrest", "3.00T0_end"):
                pl = entry["length"]["key_points"][lbl_t]
                pv = entry["velocity"]["key_points"][lbl_t]
                d_sv = abs(pl["dS_vn"] - pv["dS_vn"])
                d_sl = abs(pl["dS_lin"] - pv["dS_lin"])
                diffs[lbl_t] = {
                    "LG_dS_vn": pl["dS_vn"], "VG_dS_vn": pv["dS_vn"],
                    "abs_diff_dS_vn": d_sv,
                    "rel_diff_dS_vn": d_sv / max(abs(pv["dS_vn"]), 1e-12),
                    "LG_dS_lin": pl["dS_lin"], "VG_dS_lin": pv["dS_lin"],
                    "abs_diff_dS_lin": d_sl,
                    "rel_diff_dS_lin": d_sl / max(abs(pv["dS_lin"]), 1e-12),
                }
            entry["lg_vs_vg_diffs"] = diffs
            results[tag] = entry
            print(
                f"  [{tag:20s}] Ecrest(1.50T0): LG={diffs['1.50T0_Ecrest']['LG_dS_vn']:.6f} vs VG={diffs['1.50T0_Ecrest']['VG_dS_vn']:.6f} "
                f"(rel={100*diffs['1.50T0_Ecrest']['rel_diff_dS_vn']:.2f}%) | "
                f"Acrest(1.75T0): LG={diffs['1.75T0_Acrest']['LG_dS_vn']:.6f} vs VG={diffs['1.75T0_Acrest']['VG_dS_vn']:.6f} "
                f"(rel={100*diffs['1.75T0_Acrest']['rel_diff_dS_vn']:.2f}%)",
                flush=True,
            )

    return {
        "pulse": {
            "shape": "trapezoid", "omega": omega, "E0": E0, "ellipticity": eps,
            "cycles": cycles, "ramp": ramp, "Nr": Nr, "dr": dr, "dt": dt,
            "note": "Exact flat-top f(t)=1, f'(t)=0 on [1T0, 2T0] ensures E_LG(t) == E_VG(t) identically.",
        },
        "ladder": results,
    }


# =============================================================================
# SECTION 4: Angular Convergence at I_15 = 1.50 & 2.00 (AMO-B2)
# =============================================================================

def run_section_4_angular_I200() -> Dict[str, Any]:
    print("\n================ SECTION 4: Partial-Wave l_max Convergence at I_15 = 1.50 & 2.00 ================", flush=True)
    # 4A: 3D SAE qprop1e --he-sae (velocity gauge) l_max = 4, 5, 6, 8, 12, 16 at I_15 = 1.50 and 2.00
    sae_results = {}
    for itag, E0 in [("I150", 0.206741), ("I200", 0.238724)]:
        sae_rows = []
        for lmax in (4, 5, 6, 8, 12, 16):
            # In qprop1e dim=34, --L sets number of l-channels (0..L-1), so L = lmax + 1
            res_j, telem = run_qprop1e(
                f"SAE_3D_{itag}_lmax{lmax}",
                [
                    "--dim", "34", "--he-sae",
                    "--Nr", "1200", "--dr", "0.16", "--L", str(lmax + 1), "--m0", "0",
                    "--imag-width", "44.0", "--imag-vmax", "6.0", "--imag-order", "4",
                    "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", str(E0),
                    "--cycles", "8", "--dt", "0.02", "--steps", "22064",
                    "--imag-steps", "1200", "--imag-dt", "0.02",
                    "--backend", "omp_exact",
                ],
            )
            ion_prob = 1.0 - float(res_j["final_norm"])
            sae_rows.append({
                "lmax": lmax, "L_channels": lmax + 1,
                "imag_energy_Ha": res_j["imag_final_energy"],
                "final_norm": res_j["final_norm"],
                "ionization_1_minus_N": ion_prob,
                "final_p_init": res_j.get("final_p_init", None),
                "telemetry": telem,
            })
        ref_ion = sae_rows[-1]["ionization_1_minus_N"]
        for r in sae_rows:
            r["rel_err_vs_lmax16"] = (r["ionization_1_minus_N"] - ref_ion) / max(ref_ion, 1e-15)
        sae_results[itag] = sae_rows
        print(
            f"  [4A SAE {itag}] 1-N(Tp): "
            + ", ".join(f"l={r['lmax']}:{r['ionization_1_minus_N']:.4f}({100*r['rel_err_vs_lmax16']:+.1f}%)" for r in sae_rows),
            flush=True,
        )

    # 4B: Compact-grid 3D+3D two-electron qprop2e_ellip (Nr=128, dr=0.16 -> Rmax=20.48, CAP=5.5)
    #     comparing lmax=4 (52ch) vs lmax=5 (88ch) in BOTH LG and VG at exact BSI intensity I_15 = 2.00
    #     (400 nm, 3-cycle sin^2 pulse; full 8-cycle Nr=512 52ch vs 88ch at I_15=1.50 already archived!).
    #     Analytical RSS at Nr=128, 88ch linear_z = 83 MiB (<< 450 MiB!).
    Nr_c, dr_c = 128, 0.16
    cycles_c = 3.0
    dt_c = 0.02
    steps_c = int(round(cycles_c * T0_400 / dt_c))  # 8274 steps (~2.5-4 min/run)
    samp_c = 345  # 25 matched checkpoints across the 3-cycle pulse
    compact_2e = {}
    with tempfile.TemporaryDirectory(prefix="p3_ang2e_") as tmp_s:
        tmp = Path(tmp_s)
        for lmax, Lmax, Kmax, btag in [(4, 6, 8, "52ch"), (5, 8, 10, "88ch")]:
            gs_p = tmp / f"gs_{btag}.ckpt"
            run_qprop2e(
                f"2e_compact_gs_{btag}",
                [
                    "--pol-mode", "linear_z", "--gauge", "length",
                    "--Nr", str(Nr_c), "--dr", str(dr_c), "--Z", "2", "--S", "0",
                    "--lmax", str(lmax), "--Lmax", str(Lmax), "--Kmax", str(Kmax),
                    "--imag-steps", "1000", "--imag-dt", "0.01", "--gs-only",
                    "--save-gs-ckpt", str(gs_p),
                ],
                Nr=Nr_c, lmax=lmax, Lmax=Lmax, pol_mode="linear_z",
            )
            for itag, E0 in [("I200", 0.238724)]:
                for gauge in ("length", "velocity"):
                    key = f"{itag}_{btag}_{gauge}"
                    csv_p = tmp / f"{key}.csv"
                    res_j, telem = run_qprop2e(
                        f"2e_compact_{key}",
                        [
                            "--pol-mode", "linear_z", "--gauge", gauge,
                            "--Nr", str(Nr_c), "--dr", str(dr_c), "--Z", "2", "--S", "0",
                            "--lmax", str(lmax), "--Lmax", str(Lmax), "--Kmax", str(Kmax),
                            "--imag-width", "5.5", "--imag-vmax", "5.5", "--imag-order", "4",
                            "--core-radius", "10.0", "--schmidt-k", "16",
                            "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", str(E0), "--cycles", str(cycles_c),
                            "--dt", str(dt_c), "--steps", str(steps_c),
                            "--load-ckpt", str(gs_p),
                            "--sample-every", str(samp_c), "--ent-every", "1", "--vn-every", "1",
                            "--trace-csv", str(csv_p),
                        ],
                        Nr=Nr_c, lmax=lmax, Lmax=Lmax, pol_mode="linear_z",
                    )
                    rows = load_ent_rows(csv_p)
                    s0, sl0 = rows[0]["s_vn"], rows[0]["s_lin"]
                    pk = max(rows, key=lambda r: r["s_vn"])
                    pbi_max = max(r["p_bi"] for r in rows)
                    compact_2e[key] = {
                        "I15": 2.00, "cycles": cycles_c, "Nr": Nr_c, "dr": dr_c,
                        "basis": btag, "gauge": gauge,
                        "lmax": lmax, "Lmax": Lmax, "n_chan": res_j["n_chan"],
                        "s_vn_0": s0, "s_lin_0": sl0,
                        "s_vn_pk": pk["s_vn"], "dS_vn_pk": pk["s_vn"] - s0, "t_pk_cyc": pk["t"] / T0_400,
                        "s_lin_pk": max(r["s_lin"] for r in rows), "dS_lin_pk": max(r["s_lin"] - sl0 for r in rows),
                        "s_vn_end": rows[-1]["s_vn"], "s_lin_end": rows[-1]["s_lin"],
                        "norm_end": res_j["final_norm"], "P_BI_max": pbi_max,
                        "surge_s_vn": pk["s_vn"] / s0, "surge_s_lin": max(r["s_lin"] for r in rows) / sl0,
                        "telemetry": telem,
                    }

    # Compute 52ch -> 88ch relative shifts for I200 (compact 3-cyc) + archived I150 (full 8-cyc Nr=512)
    shifts = {}
    for gauge in ("length", "velocity"):
        a = compact_2e[f"I200_52ch_{gauge}"]
        b = compact_2e[f"I200_88ch_{gauge}"]
        shifts[f"I200_{gauge}_52_to_88"] = {
            "dS_vn_pk_rel_change": (b["dS_vn_pk"] - a["dS_vn_pk"]) / a["dS_vn_pk"],
            "dS_lin_pk_rel_change": (b["dS_lin_pk"] - a["dS_lin_pk"]) / a["dS_lin_pk"],
            "s_vn_pk_rel_change": (b["s_vn_pk"] - a["s_vn_pk"]) / a["s_vn_pk"],
            "s_lin_pk_rel_change": (b["s_lin_pk"] - a["s_lin_pk"]) / a["s_lin_pk"],
            "norm_end_diff": b["norm_end"] - a["norm_end"],
            "P_BI_max_rel_change": (b["P_BI_max"] - a["P_BI_max"]) / a["P_BI_max"],
        }
        print(
            f"  [4B 2e I200 {gauge:8s}] 52->88ch: dS_vn_pk {a['dS_vn_pk']:.5f}->{b['dS_vn_pk']:.5f} "
            f"({100*shifts[f'I200_{gauge}_52_to_88']['dS_vn_pk_rel_change']:+.1f}%), "
            f"dS_lin_pk {a['dS_lin_pk']:.5f}->{b['dS_lin_pk']:.5f} "
            f"({100*shifts[f'I200_{gauge}_52_to_88']['dS_lin_pk_rel_change']:+.1f}%)",
            flush=True,
        )

    return {
        "sae_3d_lmax_convergence": sae_results,
        "compact_2e_Nr160_52ch_vs_88ch": compact_2e,
        "compact_2e_shifts_52_to_88": shifts,
    }


# =============================================================================
# SECTION 5: CAP-Free Giant-Box vs CAP-Active Control & Matched 1D vs 3D
# =============================================================================

def run_section_5_cap_1d_control() -> Dict[str, Any]:
    print("\n================ SECTION 5: CAP-Free Giant-Box vs CAP-Active & Matched 1D vs 3D ================", flush=True)
    # 5A: CAP-free giant box vs probe-CAP giant box vs CAP-active smaller box at 400 nm, 6-cyc sin^2, I_15 = 1.30
    #     E0 = sqrt(1.30e15 / 3.5094452e16) = 0.192465 a.u.
    #     6-cycle pulse (Tp = 330.96 a.u.) guarantees that escaped photoelectrons never reach |x| > 215 a.u.
    #     before t = Tp (verified explicitly by giant_probe_cap_X240!), while CAP-active Xmax = 120 a.u., W_CAP = 55 a.u.
    #     yields significant norm loss 1 - N(Tp) ~ 25-30% directly matching 3D I_15 = 2.00's 28.2% loss!
    #     Using dx = 0.30 a.u., Nx = 1601 => Xmax = 240.0 a.u. (analytical peak RSS = 105 MiB < 200 MiB!).
    E0_130 = math.sqrt(1.30e15 / 3.5094452e16)
    dx_g = 0.30
    dt_g = 0.05
    cycles_g = 6.0
    steps_g = int(math.ceil(cycles_g * T0_400 / dt_g))  # 6620 steps (~4.5 min at Nx=1601!)
    samp_g = 276  # 25 exact matched timestamps from t=0 to Tp (~0.25 T0 spacing)

    cap_runs = {}
    with tempfile.TemporaryDirectory(prefix="p3_cap1d_") as tmp_s:
        tmp = Path(tmp_s)
        configs_5a = [
            ("giant_cap_free_X240",    1601, dx_g, 0.0,  0.0),
            ("giant_probe_cap_X240",   1601, dx_g, 25.0, 5.0),
            ("cap_active_X120_W55",     801, dx_g, 55.0, 5.0),
        ]
        for tag, Nx, dx, iw, iv in configs_5a:
            csv_p = tmp / f"{tag}.csv"
            sch_p = tmp / f"{tag}_schmidt.csv"
            res_j, telem = run_tdse1d(
                f"1D_CAP_{tag}",
                [
                    "--Nx", str(Nx), "--dx", str(dx), "--Z", "2.0", "--a2", "0.50", "--b2", "0.328",
                    "--imag-width", str(iw), "--imag-vmax", str(iv), "--imag-order", "8",
                    "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", f"{E0_130:.8f}", "--cycles", str(cycles_g),
                    "--dt", str(dt_g), "--steps", str(steps_g),
                    "--imag-steps", "800", "--imag-dt", "0.05",
                    "--core-radius", "10.0", "--extended-trace",
                    "--sample-every", str(samp_g), "--ent-every", "1", "--vn-every", "1",
                    "--trace-csv", str(csv_p), "--schmidt-csv", str(sch_p),
                ],
                Nx=Nx,
            )
            rows = load_ent_rows(csv_p)
            sch_rows = list(csv.DictReader(sch_p.open()))
            s0_vn, s0_lin = rows[0]["s_vn"], rows[0]["s_lin"]
            pk_vn = max(rows, key=lambda r: r["s_vn"])
            pk_lin = max(rows, key=lambda r: r["s_lin"])
            cap_runs[tag] = {
                "Nx": Nx, "dx": dx, "Xmax": 0.5 * (Nx - 1) * dx,
                "imag_width": iw, "imag_vmax": iv,
                "E_gs_Ha": res_j["imag_final_energy"],
                "gs_s_vn": s0_vn, "gs_s_lin": s0_lin,
                "peak_s_vn": pk_vn["s_vn"], "peak_s_vn_t_cyc": pk_vn["t"] / T0_400,
                "peak_s_lin": pk_lin["s_lin"], "peak_s_lin_t_cyc": pk_lin["t"] / T0_400,
                "final_norm": res_j["final_norm"], "norm_loss_end": 1.0 - res_j["final_norm"],
                "final_s_vn": res_j["final_s_vn"], "final_s_lin": res_j["final_s_lin"],
                "final_p_bb": res_j["final_p_bb"], "final_p_bi": res_j["final_p_bi"], "final_p_ii": res_j["final_p_ii"],
                "final_top10_lambdas": [float(r["lambda_final"]) for r in sch_rows[:10]],
                "gs_top10_lambdas": [float(r["lambda_gs"]) for r in sch_rows[:10]],
                "trace": [
                    {
                        "t_cyc": r["t"] / T0_400, "norm": r["norm"],
                        "s_vn": r["s_vn"], "s_lin": r["s_lin"],
                        "p_bb": r["p_bb"], "p_bi": r["p_bi"], "p_ii": r["p_ii"],
                    }
                    for r in rows
                ],
                "telemetry": telem,
            }

        # Compare global (CAP-free) vs conditional (CAP-active) across all timestamps & test QI-M3 conditioning formula
        g_tr = cap_runs["giant_cap_free_X240"]["trace"]
        c_tr = cap_runs["cap_active_X120_W55"]["trace"]
        p_tr = cap_runs["giant_probe_cap_X240"]["trace"]
        cap_comparison_trace = []
        for g, c, p in zip(g_tr, c_tr, p_tr):
            dN = 1.0 - c["norm"]
            # Selective continuum absorption formula: p1_cond_pred = (p1_glob - dN) / (1 - dN)
            p1_glob = g["p_bi"]
            p1_cond_pred = max(0.0, (p1_glob - dN) / max(1.0 - dN, 1e-12))
            cap_comparison_trace.append({
                "t_cyc": g["t_cyc"],
                "norm_global": g["norm"], "norm_probe_X240": p["norm"], "norm_cap_active": c["norm"],
                "S_vn_global": g["s_vn"], "S_vn_probe_X240": p["s_vn"], "S_vn_cond": c["s_vn"],
                "S_lin_global": g["s_lin"], "S_lin_probe_X240": p["s_lin"], "S_lin_cond": c["s_lin"],
                "S_vn_cond_over_global": c["s_vn"] / max(g["s_vn"], 1e-15),
                "S_lin_cond_over_global": c["s_lin"] / max(g["s_lin"], 1e-15),
                "P_BI_global": p1_glob, "P_BI_cond_box_normed": c["p_bi"] / max(c["norm"], 1e-15),
                "P_BI_cond_formula_pred": p1_cond_pred,
            })

        # 5B: Exact matched-intensity 1D+1D controls (Nx=1041, dx=0.25, Xmax=130, W_CAP=55, Vmax=5.0)
        #     at I_15 = 0.90, 1.50, 2.00 (8-cycle 400 nm sin^2, dt=0.05) recording BOTH mid-pulse peak AND post-pulse!
        steps_8c = int(math.ceil(8.0 * T0_400 / 0.05))  # 8826 steps (~2.3 min each at Nx=1041!)
        samp_8c = 368  # 25 checkpoints across the 8-cycle pulse
        matched_1d_vs_3d = {}
        for itag, I15, E0 in [("I090", 0.90, 0.160000), ("I150", 1.50, 0.206741), ("I200", 2.00, 0.238724)]:
            csv_p = tmp / f"1d_matched_{itag}.csv"
            res_j, telem = run_tdse1d(
                f"1D_matched_{itag}",
                [
                    "--Nx", "1041", "--dx", "0.25", "--Z", "2.0", "--a2", "0.50", "--b2", "0.328",
                    "--imag-width", "55.0", "--imag-vmax", "5.0", "--imag-order", "8",
                    "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", f"{E0:.6f}", "--cycles", "8",
                    "--dt", "0.05", "--steps", str(steps_8c),
                    "--imag-steps", "800", "--imag-dt", "0.05",
                    "--core-radius", "10.0", "--extended-trace",
                    "--sample-every", str(samp_8c), "--ent-every", "1", "--vn-every", "1",
                    "--trace-csv", str(csv_p),
                ],
                Nx=1041,
            )
            rows = load_ent_rows(csv_p)
            pk_vn = max(rows, key=lambda r: r["s_vn"])
            pk_lin = max(rows, key=lambda r: r["s_lin"])
            # Load matching 3D LG 52ch trace for exact apples-to-apples ratios
            r3d = load_ent_rows(RES_LIN / f"he3d_52ch_{itag}_full.csv", ent_only=True)
            pk3_vn = max(r3d, key=lambda r: r["s_vn"])
            pk3_lin = max(r3d, key=lambda r: r["s_lin"])
            matched_1d_vs_3d[itag] = {
                "I15": I15, "E0": E0,
                "1D": {
                    "gs_s_vn": rows[0]["s_vn"], "gs_s_lin": rows[0]["s_lin"],
                    "peak_s_vn": pk_vn["s_vn"], "peak_s_vn_t_cyc": pk_vn["t"] / T0_400,
                    "peak_s_lin": pk_lin["s_lin"], "peak_s_lin_t_cyc": pk_lin["t"] / T0_400,
                    "final_s_vn": res_j["final_s_vn"], "final_s_lin": res_j["final_s_lin"],
                    "final_norm": res_j["final_norm"],
                },
                "3D_52ch": {
                    "gs_s_vn": r3d[0]["s_vn"], "gs_s_lin": r3d[0]["s_lin"],
                    "peak_s_vn": pk3_vn["s_vn"], "peak_s_vn_t_cyc": pk3_vn["t"] / T0_400,
                    "peak_s_lin": pk3_lin["s_lin"], "peak_s_lin_t_cyc": pk3_lin["t"] / T0_400,
                    "final_s_vn": r3d[-1]["s_vn"], "final_s_lin": r3d[-1]["s_lin"],
                    "final_norm": r3d[-1]["norm"],
                },
                "ratio_1D_over_3D_peak_s_lin": pk_lin["s_lin"] / pk3_lin["s_lin"],
                "ratio_1D_over_3D_final_s_lin": res_j["final_s_lin"] / r3d[-1]["s_lin"],
                "ratio_1D_over_3D_peak_s_vn": pk_vn["s_vn"] / pk3_vn["s_vn"],
                "ratio_1D_over_3D_final_s_vn": res_j["final_s_vn"] / r3d[-1]["s_vn"],
                "telemetry": telem,
            }

    g = cap_runs["giant_cap_free_X240"]
    p = cap_runs["giant_probe_cap_X240"]
    c = cap_runs["cap_active_X120_W55"]
    print(
        f"  [5A CAP-free vs CAP-active I15=1.30 6-cyc] Global N(Tp)={g['final_norm']:.6f} (probe N={p['final_norm']:.6f}) vs CAP N(Tp)={c['final_norm']:.4f}\n"
        f"     S_vN: peak Global={g['peak_s_vn']:.5f} vs Cond={c['peak_s_vn']:.5f} | end Global={g['final_s_vn']:.5f} vs Cond={c['final_s_vn']:.5f}\n"
        f"     S_lin: peak Global={g['peak_s_lin']:.5f} vs Cond={c['peak_s_lin']:.5f} | end Global={g['final_s_lin']:.5f} vs Cond={c['final_s_lin']:.5f}",
        flush=True,
    )
    for itag, d in matched_1d_vs_3d.items():
        print(
            f"  [5B Matched {itag}] 1D vs 3D: peak S_lin {d['1D']['peak_s_lin']:.4f} vs {d['3D_52ch']['peak_s_lin']:.4f} "
            f"({d['ratio_1D_over_3D_peak_s_lin']:.2f}x) | end S_lin {d['1D']['final_s_lin']:.4f} vs {d['3D_52ch']['final_s_lin']:.4f} "
            f"({d['ratio_1D_over_3D_final_s_lin']:.2f}x)",
            flush=True,
        )

    return {
        "cap_free_vs_cap_active_I130": {
            "I15": 1.30, "E0": E0_130, "cycles": cycles_g, "dx": dx_g, "dt": dt_g,
            "runs": cap_runs,
            "comparison_trace": cap_comparison_trace,
        },
        "matched_intensity_1d_vs_3d": matched_1d_vs_3d,
    }


# =============================================================================
# SECTION 6: Ab Initio Overlap s_0 + Dynamic Schmidt Eigenvalues + SVD Audit
# =============================================================================

def run_section_6_overlap_schmidt_svd() -> Dict[str, Any]:
    print("\n================ SECTION 6: Ab Initio s_0, Dynamic Schmidt Eigenvalues & SVD Audit ================", flush=True)
    # 6A: Exact ab initio radial overlap s_0 = <phi_He,0 | phi_He+,1s> on dr=0.10 and dr=0.16 Numerov grids
    #     for: (i) analytical variational (Z_eff = 27/16), (ii) self-consistent HF, (iii) correlated NO (Full & Kmax=0)
    z_eff = 27.0 / 16.0
    s_var = 8.0 * ((2.0 * z_eff) ** 1.5) / ((2.0 + z_eff) ** 3)
    overlap_results: Dict[str, Any] = {
        "analytical_variational_Zeff_27_16": {
            "Z_eff": z_eff, "s_var": s_var, "s_var_sq": s_var * s_var, "shakeup_1_minus_s2": 1.0 - s_var * s_var
        },
        "by_grid": {},
    }

    with tempfile.TemporaryDirectory(prefix="p3_schmidt_") as tmp_s:
        tmp = Path(tmp_s)
        he_no0_by_dr = {}
        hep_s_by_dr = {}
        hep_p_by_dr = {}

        for dr, Nr, lmax_list in [(0.10, 140, [0, 3, 5]), (0.16, 160, [0, 3, 4])]:
            r = (np.arange(Nr) + 1.0) * dr
            ev_s, vec_s = solve_hep_radial_states(Nr, dr, l=0, n_keep=4)
            ev_p, vec_p = solve_hep_radial_states(Nr, dr, l=1, n_keep=2)
            hep_s_by_dr[dr] = (ev_s, vec_s)
            hep_p_by_dr[dr] = (ev_p, vec_p)
            phi_hep_1s = vec_s[:, 0]

            # Self-consistent radial Hartree-Fock He 1s on exact same Numerov grid
            T0 = make_numerov_radial_T(Nr, dr, 2.0, l=0)
            H_hep = T0 + np.diag(-2.0 / r)
            inv_rmax = 1.0 / np.maximum.outer(r, r)
            u_hf = phi_hep_1s.copy()
            for _ in range(120):
                J = inv_rmax @ (u_hf * u_hf)
                ev_h, vec_h = np.linalg.eig(H_hep + np.diag(J))
                ih = int(np.argmin(np.real(ev_h)))
                u_new = np.real(vec_h[:, ih])
                u_new /= np.linalg.norm(u_new)
                if u_new[0] < 0:
                    u_new *= -1.0
                if np.linalg.norm(u_new - u_hf) < 1e-13:
                    u_hf = u_new
                    break
                u_hf = 0.5 * u_hf + 0.5 * u_new
                u_hf /= np.linalg.norm(u_hf)
            J_hf = inv_rmax @ (u_hf * u_hf)
            E_hf = float(2.0 * (u_hf @ (H_hep @ u_hf)) + (u_hf * u_hf) @ J_hf)
            s_hf = float(abs(np.dot(u_hf, phi_hep_1s)))

            grid_entry: Dict[str, Any] = {
                "dr": dr, "Nr": Nr,
                "E_He_plus_1s_Ha": float(ev_s[0]),
                "E_He_plus_2s_Ha": float(ev_s[1]),
                "E_He_plus_2p_Ha": float(ev_p[0]),
                "hartree_fock": {
                    "E_HF_Ha": E_hf, "s_HF": s_hf, "s_HF_sq": s_hf * s_hf,
                    "shakeup_1_minus_s2": 1.0 - s_hf * s_hf,
                    "P_He_plus_ns": [float(abs(np.dot(u_hf, vec_s[:, k])) ** 2) for k in range(4)],
                },
                "correlated_natural_orbital": {},
            }

            # Exact correlated He(1^1S) 1st natural orbital via qprop2e_ellip --gs-only (Lmax=0 => tiny RSS!)
            for lm in lmax_list:
                gs_ckpt = tmp / f"gs_dr{dr:.2f}_l{lm}.ckpt"
                res_j, _ = run_qprop2e(
                    f"GS_NO_dr{dr:.2f}_lmax{lm}",
                    [
                        "--pol-mode", "linear_z", "--gauge", "length",
                        "--Nr", str(Nr), "--dr", str(dr), "--Z", "2", "--S", "0",
                        "--lmax", str(lm), "--Lmax", "0", "--Kmax", str(2 * lm),
                        "--imag-steps", "2000", "--imag-dt", "0.005", "--gs-only",
                        "--save-gs-ckpt", str(gs_ckpt),
                    ],
                    Nr=Nr, lmax=lm, Lmax=0, pol_mode="linear_z",
                )
                ck = read_cpp_ckpt(gs_ckpt)
                svd_m, m0_vecs = analyze_ckpt_block_svd(ck, core_radii=(10.0,))
                # Extract 1st natural orbital (l=0 slice of leading left singular vector in m=0 block)
                U0 = m0_vecs[0][:, 0]
                u_no0 = np.real(U0[:Nr])
                # Verify s-wave purity of 1st natural orbital
                s_frac = float(np.sum(np.abs(U0[:Nr]) ** 2))
                u_no0 = u_no0 / np.linalg.norm(u_no0)
                if u_no0[0] < 0:
                    u_no0 *= -1.0
                if lm == max(lmax_list):
                    he_no0_by_dr[dr] = u_no0.copy()
                s_no = float(abs(np.dot(u_no0, phi_hep_1s)))
                p_ns = [float(abs(np.dot(u_no0, vec_s[:, k])) ** 2) for k in range(4)]
                lbl_lm = "Kmax0_lmax0" if lm == 0 else f"Full_lmax{lm}"
                grid_entry["correlated_natural_orbital"][lbl_lm] = {
                    "lmax": lm, "E_gs_Ha": res_j["imag_final_energy"],
                    "s_vn_0": svd_m["s_vn_full_svd"], "s_lin_0": svd_m["s_lin_full_svd"],
                    "lambda_0": svd_m["lambda_0"], "lambda_1": svd_m["lambda_1"], "lambda_2": svd_m["lambda_2"],
                    "no0_s_wave_purity": s_frac,
                    "s_NO": s_no, "s_NO_sq": s_no * s_no, "shakeup_1_minus_s2": 1.0 - s_no * s_no,
                    "P_He_plus_ns": p_ns,
                }
                print(
                    f"  [6A Overlap dr={dr:.2f} {lbl_lm:11s}] s_NO={s_no:.6f} (s^2={s_no**2:.6f}, 1-s^2={1-s_no**2:.5f}, "
                    f"P_2s={p_ns[1]:.5f}) | s_HF={s_hf:.6f}",
                    flush=True,
                )
            overlap_results["by_grid"][f"dr_{dr:.2f}"] = grid_entry

        # 6B + 6C: Dynamic multi-hundred-Nr checkpoint extraction -> Exact Schmidt eigenvalues (lambda_0,1,2,3..),
        #          in-situ He+ core RDM, exact Km=16 / 5*n_mu subspace-iteration vs full-rank SVD truncation audit,
        #          and R_c in [8, 10, 12, 15] a.u. box-partition sensitivity!
        dynamic_audits = {}

        # (i) 3D LG linear_z at Nr=140, dr=0.16 (Rmax=22.4 a.u., CAP=6.4, lmax=4, Lmax=6, 52ch, 3-cycle 400 nm sin^2)
        #     at I_15 = 0.90 (Full & Kmax=0) and I_15 = 2.00 (Full): multi-hundred-Nr exact full-rank block SVD!
        Nr3, dr3 = 140, 0.16
        dt3 = 0.02
        cycles3 = 3.0
        hep_s_16 = solve_hep_radial_states(Nr3, dr3, l=0, n_keep=4)[1]
        hep_p_16 = solve_hep_radial_states(Nr3, dr3, l=1, n_keep=2)[1]
        no0_16 = he_no0_by_dr[0.16][:Nr3]
        no0_16 = no0_16 / np.linalg.norm(no0_16)

        runs_3d_ckpt = [
            ("3D_LG_52ch_I090_Full",  0.160000, 8, [(1.525, "crest_1.53T0"), (2.050, "ion_2.05T0"), (3.000, "end_3.00T0")]),
            ("3D_LG_52ch_I090_Kmax0", 0.160000, 0, [(1.525, "crest_1.53T0"), (2.050, "ion_2.05T0"), (3.000, "end_3.00T0")]),
            ("3D_LG_52ch_I200_Full",  0.238724, 8, [(1.750, "peak_1.75T0"),  (2.050, "ion_2.05T0"), (3.000, "end_3.00T0")]),
        ]
        for rname, E0, Kmax, ck_list in runs_3d_ckpt:
            gs_p = tmp / f"dyn_{rname}_gs.ckpt"
            res_gs, _ = run_qprop2e(
                f"Dyn_{rname}_gs",
                [
                    "--pol-mode", "linear_z", "--gauge", "length",
                    "--Nr", str(Nr3), "--dr", str(dr3), "--Z", "2", "--S", "0",
                    "--lmax", "4", "--Lmax", "6", "--Kmax", str(Kmax),
                    "--imag-steps", "1000", "--imag-dt", "0.01", "--gs-only",
                    "--save-gs-ckpt", str(gs_p),
                ],
                Nr=Nr3, lmax=4, Lmax=6, pol_mode="linear_z",
            )
            ck_gs = read_cpp_ckpt(gs_p)
            svd_gs, _ = analyze_ckpt_block_svd(ck_gs, core_radii=(8.0, 10.0, 12.0, 15.0), km_linear=16,
                                               hep_s_states=hep_s_16, hep_p_states=hep_p_16, he_no0=no0_16)
            s_ref = overlap_results["by_grid"]["dr_0.16"]["correlated_natural_orbital"][
                "Kmax0_lmax0" if Kmax == 0 else "Full_lmax4"
            ]["s_NO"]
            rec: Dict[str, Any] = {
                "Nr": Nr3, "dr": dr3, "cycles": cycles3, "E0": E0, "Kmax": Kmax, "s_NO_ab_initio": s_ref,
                "t_0_gs": {
                    "cpp_s_vn_km16": res_gs["final_s_vn"],
                    "cpp_s_lin": res_gs["final_s_lin"],
                    "svd_audit": svd_gs,
                },
                "checkpoints": {},
            }
            prev_ckpt = gs_p
            for t_cyc, ctag in ck_list:
                n_stp = int(round(t_cyc * T0_400 / dt3))
                out_ckpt = tmp / f"dyn_{rname}_{ctag}.ckpt"
                res_j, telem = run_qprop2e(
                    f"Dyn_{rname}_{ctag}",
                    [
                        "--pol-mode", "linear_z", "--gauge", "length",
                        "--Nr", str(Nr3), "--dr", str(dr3), "--Z", "2", "--S", "0",
                        "--lmax", "4", "--Lmax", "6", "--Kmax", str(Kmax),
                        "--imag-width", "6.4", "--imag-vmax", "5.5", "--imag-order", "4",
                        "--core-radius", "10.0", "--schmidt-k", "16",
                        "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", str(E0), "--cycles", str(cycles3),
                        "--dt", str(dt3), "--steps", str(n_stp),
                        "--load-ckpt", str(prev_ckpt), "--save-ckpt", str(out_ckpt),
                        "--sample-every", str(n_stp), "--ent-every", "0", "--vn-every", "0",
                    ],
                    Nr=Nr3, lmax=4, Lmax=6, pol_mode="linear_z",
                )
                ck_t = read_cpp_ckpt(out_ckpt)
                svd_t, _ = analyze_ckpt_block_svd(ck_t, core_radii=(8.0, 10.0, 12.0, 15.0), km_linear=16,
                                                  hep_s_states=hep_s_16, hep_p_states=hep_p_16, he_no0=no0_16)
                p1_rc10 = svd_t["partitions"]["Rc_10"]["P_BI"]
                dsv_full = svd_t["s_vn_full_svd"] - svd_gs["s_vn_full_svd"]
                dsv_cpp = res_j["final_s_vn"] - res_gs["final_s_vn"]
                dsv_depl = svd_t["s_vn_full_svd"] - (1.0 - p1_rc10) * svd_gs["s_vn_full_svd"]
                s_eff_d = solve_s_eff_from_svn(p1_rc10, dsv_depl)
                tm_ab = three_mode_exact(p1_rc10, s_ref)
                tm_eff = three_mode_exact(p1_rc10, s_eff_d) if s_eff_d is not None else None
                rec["checkpoints"][ctag] = {
                    "cpp_s_vn_km16": res_j["final_s_vn"],
                    "cpp_s_lin": res_j["final_s_lin"],
                    "cpp_vs_full_svd_s_vn_abs_err": abs(res_j["final_s_vn"] - svd_t["s_vn_full_svd"]),
                    "cpp_vs_full_svd_s_vn_rel_err": abs(res_j["final_s_vn"] - svd_t["s_vn_full_svd"]) / max(svd_t["s_vn_full_svd"], 1e-15),
                    "cpp_vs_full_svd_dS_vn_rel_err": abs(dsv_cpp - dsv_full) / max(abs(dsv_full), 1e-12),
                    "dS_vn_full_svd": dsv_full,
                    "dS_vn_cpp_km16": dsv_cpp,
                    "dS_vn_depletion_corr": dsv_depl,
                    "three_mode_at_ab_initio_s": tm_ab,
                    "s_eff_depl_fit": s_eff_d,
                    "three_mode_at_s_eff": tm_eff,
                    "svd_audit": svd_t,
                    "telemetry": telem,
                }
                print(
                    f"  [6B/C {rname:21s} {ctag:13s}] lam0..2=({svd_t['lambda_0']:.5f}, {svd_t['lambda_1']:.5f}, {svd_t['lambda_2']:.5f}), "
                    f"sum>=3={svd_t['sum_lambda_ge_3']:.5f} | Cpp_Km16 vs FullSVD: tr={100*svd_t['trace_captured']:.4f}%, "
                    f"err_Svn={100*rec['checkpoints'][ctag]['cpp_vs_full_svd_s_vn_rel_err']:.3f}%, "
                    f"err_dSvn={100*rec['checkpoints'][ctag]['cpp_vs_full_svd_dS_vn_rel_err']:.3f}%",
                    flush=True,
                )
                prev_ckpt = out_ckpt
            dynamic_audits[rname] = rec

        # (ii) 6D VG ellip_xy (Nr=100, dr=0.16, lmax=3, Lmax=4, 112ch, eps=0.20, 3-cyc 400 nm sin^2) dynamic checkpoint SVD audit
        #      verifying exact 5*n_mu (50/30) subspace-iteration capture & leading Schmidt spectrum in 6D!
        Nr6, dr6 = 100, 0.16
        dt6 = 0.025
        cycles6 = 3.0
        gs_6d = tmp / "dyn_6d_gs.ckpt"
        res_6gs, _ = run_qprop2e(
            "Dyn_6D_112ch_eps020_gs",
            [
                "--pol-mode", "ellip_xy", "--gauge", "velocity",
                "--Nr", str(Nr6), "--dr", str(dr6), "--Z", "2", "--S", "0",
                "--lmax", "3", "--Lmax", "4", "--Kmax", "6",
                "--imag-steps", "1000", "--imag-dt", "0.01", "--gs-only",
                "--save-gs-ckpt", str(gs_6d),
            ],
            Nr=Nr6, lmax=3, Lmax=4, pol_mode="ellip_xy",
        )
        svd_6gs, _ = analyze_ckpt_block_svd(read_cpp_ckpt(gs_6d), core_radii=(8.0, 10.0, 12.0, 15.0), km_linear=16)
        rec6: Dict[str, Any] = {
            "Nr": Nr6, "dr": dr6, "cycles": cycles6, "lmax": 3, "Lmax": 4, "eps": 0.20,
            "t_0_gs": {"cpp_s_vn": res_6gs["final_s_vn"], "svd_audit": svd_6gs},
            "checkpoints": {},
        }
        prev6 = gs_6d
        for t_cyc, ctag in [(1.530, "crest_1.53T0"), (2.050, "ion_2.05T0")]:
            n_stp = int(round(t_cyc * T0_400 / dt6))
            out6 = tmp / f"dyn_6d_{ctag}.ckpt"
            res_j, telem = run_qprop2e(
                f"Dyn_6D_112ch_eps020_{ctag}",
                [
                    "--pol-mode", "ellip_xy", "--gauge", "velocity",
                    "--Nr", str(Nr6), "--dr", str(dr6), "--Z", "2", "--S", "0",
                    "--lmax", "3", "--Lmax", "4", "--Kmax", "6",
                    "--imag-width", "4.0", "--imag-vmax", "5.0", "--imag-order", "4",
                    "--core-radius", "10.0", "--schmidt-k", "16",
                    "--pulse", "sin2", "--omega", str(OMEGA_400), "--E0", "0.160141", "--ellipticity", "0.20", "--cycles", str(cycles6),
                    "--dt", str(dt6), "--steps", str(n_stp),
                    "--load-ckpt", str(prev6), "--save-ckpt", str(out6),
                    "--sample-every", str(n_stp), "--ent-every", "0", "--vn-every", "0",
                ],
                Nr=Nr6, lmax=3, Lmax=4, pol_mode="ellip_xy",
            )
            svd_t, _ = analyze_ckpt_block_svd(read_cpp_ckpt(out6), core_radii=(8.0, 10.0, 12.0, 15.0), km_linear=16)
            dsv_full = svd_t["s_vn_full_svd"] - svd_6gs["s_vn_full_svd"]
            dsv_cpp = res_j["final_s_vn"] - res_6gs["final_s_vn"]
            rec6["checkpoints"][ctag] = {
                "cpp_s_vn_5nmu": res_j["final_s_vn"],
                "cpp_s_lin": res_j["final_s_lin"],
                "cpp_vs_full_svd_s_vn_abs_err": abs(res_j["final_s_vn"] - svd_t["s_vn_full_svd"]),
                "cpp_vs_full_svd_s_vn_rel_err": abs(res_j["final_s_vn"] - svd_t["s_vn_full_svd"]) / max(svd_t["s_vn_full_svd"], 1e-15),
                "cpp_vs_full_svd_dS_vn_rel_err": abs(dsv_cpp - dsv_full) / max(abs(dsv_full), 1e-12),
                "dS_vn_full_svd": dsv_full, "dS_vn_cpp_5nmu": dsv_cpp,
                "svd_audit": svd_t, "telemetry": telem,
            }
            print(
                f"  [6B/C 6D_112ch_eps020 {ctag:13s}] lam0..2=({svd_t['lambda_0']:.5f}, {svd_t['lambda_1']:.5f}, {svd_t['lambda_2']:.5f}) | "
                f"5n_mu vs FullSVD: tr={100*svd_t['trace_captured']:.4f}%, "
                f"err_Svn={100*rec6['checkpoints'][ctag]['cpp_vs_full_svd_s_vn_rel_err']:.3f}%, "
                f"err_dSvn={100*rec6['checkpoints'][ctag]['cpp_vs_full_svd_dS_vn_rel_err']:.3f}%",
                flush=True,
            )
            prev6 = out6
        dynamic_audits["6D_VG_112ch_eps020"] = rec6

    return {
        "ab_initio_radial_overlaps": overlap_results,
        "dynamic_schmidt_and_svd_audits": dynamic_audits,
    }


# =============================================================================
# Unified JSON & Flat CSV Export
# =============================================================================

def export_flat_csv(master: Dict[str, Any], out_csv: Path) -> None:
    """Export a clean machine-readable flat CSV summary of all headline control metrics."""
    rows = []

    def add(section: str, item: str, metric: str, value: Any, units: str = "", notes: str = ""):
        rows.append({
            "section": section, "item": item, "metric": metric,
            "value": f"{value:.12g}" if isinstance(value, float) else str(value),
            "units": units, "notes": notes,
        })

    if "section_1_exact_1d_gauge" in master:
        s1 = master["section_1_exact_1d_gauge"]["exact_1d_400nm_lg_vs_vg"]
        add("1_exact_1d_gauge", "400nm_I090_2cyc", "max_abs_diff_s_vn", s1["max_abs_diff_s_vn"], "nats", "All-time LG vs VG incl. |A|=1.20")
        add("1_exact_1d_gauge", "400nm_I090_2cyc", "max_abs_diff_s_lin", s1["max_abs_diff_s_lin"], "dimless", "All-time LG vs VG incl. |A|=1.20")
        add("1_exact_1d_gauge", "400nm_I090_2cyc", "max_abs_diff_lambda", s1["max_abs_diff_lambda"], "dimless", "Max Schmidt eigenvalue diff")
        add("1_exact_1d_gauge", "400nm_I090_2cyc", "max_wf_local_unitary_l2_err", s1["max_wf_local_unitary_l2_err"], "dimless", "||Psi_VG - e^{-iA(x1+x2)} Psi_LG||_2")
        add("1_exact_1d_gauge", "400nm_I090_2cyc", "peak_delta_s_vn", s1["peak_delta_s_vn"], "nats", "Strong dynamical entanglement surge")

    if "section_3_cpp_6d_gauge" in master:
        for tag, d in master["section_3_cpp_6d_gauge"]["ladder"].items():
            for tk in ("1.50T0_Ecrest", "1.75T0_Acrest", "3.00T0_end"):
                df = d["lg_vs_vg_diffs"][tk]
                add("3_cpp_6d_gauge", f"{tag}_{tk}", "LG_dS_vn", df["LG_dS_vn"], "nats")
                add("3_cpp_6d_gauge", f"{tag}_{tk}", "VG_dS_vn", df["VG_dS_vn"], "nats")
                add("3_cpp_6d_gauge", f"{tag}_{tk}", "rel_diff_dS_vn", df["rel_diff_dS_vn"], "ratio")
                add("3_cpp_6d_gauge", f"{tag}_{tk}", "rel_diff_dS_lin", df["rel_diff_dS_lin"], "ratio")

    if "section_4_angular_I200" in master:
        for itag, srows in master["section_4_angular_I200"]["sae_3d_lmax_convergence"].items():
            for r in srows:
                add("4_angular_SAE", f"{itag}_lmax{r['lmax']}", "ionization_1_minus_N", r["ionization_1_minus_N"], "prob", f"rel_vs_l16={100*r['rel_err_vs_lmax16']:+.2f}%")
        for k, sh in master["section_4_angular_I200"]["compact_2e_shifts_52_to_88"].items():
            add("4_angular_2e", k, "dS_vn_pk_rel_change", sh["dS_vn_pk_rel_change"], "ratio")
            add("4_angular_2e", k, "dS_lin_pk_rel_change", sh["dS_lin_pk_rel_change"], "ratio")

    if "section_5_cap_1d_control" in master:
        c5 = master["section_5_cap_1d_control"]["cap_free_vs_cap_active_I130"]["runs"]
        for tag, d in c5.items():
            add("5_cap_control", tag, "final_norm", d["final_norm"], "prob")
            add("5_cap_control", tag, "peak_s_vn", d["peak_s_vn"], "nats")
            add("5_cap_control", tag, "final_s_vn", d["final_s_vn"], "nats")
            add("5_cap_control", tag, "peak_s_lin", d["peak_s_lin"], "dimless")
            add("5_cap_control", tag, "final_s_lin", d["final_s_lin"], "dimless")
        for itag, d in master["section_5_cap_1d_control"]["matched_intensity_1d_vs_3d"].items():
            add("5_matched_1d_3d", itag, "ratio_1D_over_3D_peak_s_lin", d["ratio_1D_over_3D_peak_s_lin"], "ratio")
            add("5_matched_1d_3d", itag, "ratio_1D_over_3D_final_s_lin", d["ratio_1D_over_3D_final_s_lin"], "ratio")

    if "section_6_overlap_schmidt_svd" in master:
        ov = master["section_6_overlap_schmidt_svd"]["ab_initio_radial_overlaps"]
        add("6_overlap", "variational_27_16", "s_var", ov["analytical_variational_Zeff_27_16"]["s_var"], "dimless")
        for gkey, gd in ov["by_grid"].items():
            add("6_overlap", f"{gkey}_HF", "s_HF", gd["hartree_fock"]["s_HF"], "dimless")
            for ckey, cd in gd["correlated_natural_orbital"].items():
                add("6_overlap", f"{gkey}_{ckey}", "s_NO", cd["s_NO"], "dimless")
        for rname, rd in master["section_6_overlap_schmidt_svd"]["dynamic_schmidt_and_svd_audits"].items():
            for ctag, cd in rd["checkpoints"].items():
                sa = cd["svd_audit"]
                add("6_dynamic_schmidt", f"{rname}_{ctag}", "lambda_0", sa["lambda_0"], "prob")
                add("6_dynamic_schmidt", f"{rname}_{ctag}", "lambda_1", sa["lambda_1"], "prob")
                add("6_dynamic_schmidt", f"{rname}_{ctag}", "lambda_2", sa["lambda_2"], "prob")
                add("6_dynamic_schmidt", f"{rname}_{ctag}", "sum_lambda_ge_3", sa["sum_lambda_ge_3"], "prob")
                add("6_dynamic_schmidt", f"{rname}_{ctag}", "fermionic_concurrence_CF", sa["fermionic"]["fermionic_concurrence_CF"], "dimless")
                add("6_dynamic_schmidt", f"{rname}_{ctag}", "trace_captured", sa["trace_captured"], "prob")
                add("6_dynamic_schmidt", f"{rname}_{ctag}", "cpp_vs_full_svd_s_vn_rel_err", cd["cpp_vs_full_svd_s_vn_rel_err"], "ratio")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "item", "metric", "value", "units", "notes"])
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Paper III Deep Physical & Numerical Controls Suite")
    parser.add_argument(
        "--section",
        default="all",
        choices=["all", "exact_1d_gauge", "lineshine_audit", "cpp_6d_gauge", "angular_I200", "cap_1d_control", "overlap_schmidt_svd", "merge"],
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SEC_DIR.mkdir(parents=True, exist_ok=True)

    section_map = [
        ("exact_1d_gauge",      "section_1_exact_1d_gauge",      run_section_1_exact_1d_gauge),
        ("lineshine_audit",     "section_2_lineshine_audit",     run_section_2_lineshine_audit),
        ("cpp_6d_gauge",        "section_3_cpp_6d_gauge",        run_section_3_cpp_6d_gauge),
        ("angular_I200",        "section_4_angular_I200",        run_section_4_angular_I200),
        ("cap_1d_control",      "section_5_cap_1d_control",      run_section_5_cap_1d_control),
        ("overlap_schmidt_svd", "section_6_overlap_schmidt_svd", run_section_6_overlap_schmidt_svd),
    ]

    t_start = time.perf_counter()
    mem_init_kb = check_mem_floor("suite_start")

    if args.section != "merge":
        for cli_name, json_key, fn in section_map:
            if args.section in ("all", cli_name):
                res = fn()
                (SEC_DIR / f"{json_key}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    # Assemble unified master JSON from all completed section JSONs
    master: Dict[str, Any] = {
        "suite": "Paper III Zerg Referee Deep Physical & Numerical Controls",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host_guardrails": {
            "lock_path": LOCK_PATH,
            "min_mem_available_kb": MIN_MEM_AVAILABLE_KB,
            "prlimit_std_bytes": PRLIMIT_STD_BYTES,
            "prlimit_1d_giant_bytes": PRLIMIT_1D_GIANT_BYTES,
            "omp_threads": CPP_THREADS,
            "initial_mem_available_kb": mem_init_kb,
        },
    }
    for _, json_key, _ in section_map:
        sp = SEC_DIR / f"{json_key}.json"
        if sp.exists():
            master[json_key] = json.loads(sp.read_text(encoding="utf-8"))

    # Aggregate peak RSS across Python + all child C++ runs
    self_rss = read_self_vmhwm_mib()
    child_rss_list = [t["child_peak_rss_mib"] for t in TELEMETRY_RUNS]
    # Also scan nested telemetry in loaded sections when merging
    def scan_rss(obj: Any):
        if isinstance(obj, dict):
            if "child_peak_rss_mib" in obj:
                child_rss_list.append(float(obj["child_peak_rss_mib"]))
            if "python_peak_rss_mib" in obj:
                child_rss_list.append(float(obj["python_peak_rss_mib"]))
            for v in obj.values():
                scan_rss(v)
        elif isinstance(obj, list):
            for x in obj:
                scan_rss(x)

    scan_rss(master)
    peak_rss_mib = max([self_rss] + child_rss_list)
    mem_end_kb = read_mem_available_kb()
    master["host_guardrails"]["final_mem_available_kb"] = mem_end_kb
    master["host_guardrails"]["max_observed_rss_mib"] = round(peak_rss_mib, 2)
    master["host_guardrails"]["this_invocation_wall_sec"] = round(time.perf_counter() - t_start, 2)
    master["host_guardrails"]["this_invocation_cpp_runs"] = TELEMETRY_RUNS

    OUT_JSON.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    export_flat_csv(master, OUT_CSV)
    print(
        f"\n=== SAVED {OUT_JSON} & {OUT_CSV} | Max Observed RSS = {peak_rss_mib:.1f} MiB | "
        f"MemAvail end = {mem_end_kb/1048576:.2f} GiB ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
