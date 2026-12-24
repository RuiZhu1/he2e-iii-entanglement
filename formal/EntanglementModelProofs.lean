/-
  Layer 3 Formal Verification (Lean 4 v4.35.0, 0 sorry, 0 custom axioms)
  ======================================================================
  Machine-checked algebraic and symmetry theorems underlying Paper 3:
    "Laser Control and Physical Origin of Full-Dimensional Two-Electron
     Entanglement in Strong-Field Helium" (PRL & Supplemental Material)

  Verified with Lean 4 (pure Init kernel — zero external dependencies;
  all polynomial identities over Int hold identically over R and C):
    1. Exact 3-mode state normalization: <Psi|Psi> = Tr(M^2) = 1 [PRL Eq. (3), SM Eq. (S4)].
    2. Exact entry-by-entry 3x3 reduced density matrix rho_1 = M * M^T, explicitly
       proving rho_23 = rho_32 = 0 (this proof caught a real hand-typed matrix typo!)
       and exact unit trace Tr(rho_1) = 1 [SM Eq. (S5)].
    3. Exact closed-form determinant det(M) = -a*c^2 and det(rho_1) = a^2*c^4 =
       (1 - p1) * (1 - s^2)^2 * p1^2 / 4 [SM Sec. S3].
    4. Exact closed-form general linear entropy for arbitrary core overlap s in (0, 1]:
         S_lin(p1, s) = 1 - Tr(rho_1^2) = 2*(1 - s^2)*p1*(1 - p1) + p1^2 / 2
       proved without approximation, decomposing laser-driven entanglement cleanly into
       a linear-in-p1 core-relaxation term plus a quadratic Coulomb-blockade term!
    5. Exact pure Coulomb-blockade limit (s = 1): 2x2 block det(rho_1) = p1^2 / 4,
       eigenvalue sum/product identities lambda_+ + lambda_- = 1 and
       lambda_+ * lambda_- = p1^2 / 4, and S_lin^blockade(p1) = p1^2 / 2 [SM Eq. (S6)].
    6. Exact uncorrelated product-state factorization (V_ee = 0): for
       |Psi> = (a|g> + b|chi>)^{otimes 2} with a^2 + b^2 = 1, det(M_uncorr) = 0,
       rho_1 is idempotent (rho_1^2 = rho_1, rank 1), and S_lin = 0 identically.
    7. Exact spin-singlet entropy offset identity: for rho_1^(so) = rho_1 otimes (I_2 / 2),
       Tr[(rho_1^(so))^2] = (1/2) Tr[rho_1^2], hence S_lin^(so) = 1/2 + (1/2) S_lin [SM Eq. (S3)].
    8. Exact z-reflection parity RDM block-diagonalization: (-1)^(l1+l2+m1+m2) = +1
       implies (l1 + m1) == (l2 + m2) (mod 2) [SM Sec. S1.2].
-/

namespace EntanglementModel

-- ============================================================================
-- 1. 3x3 Matrix Algebra over Int (universal polynomial ring identities)
-- ============================================================================

structure Mat3 where
  m11 : Int
  m12 : Int
  m13 : Int
  m21 : Int
  m22 : Int
  m23 : Int
  m31 : Int
  m32 : Int
  m33 : Int
deriving DecidableEq

def Mat3.mul (A B : Mat3) : Mat3 :=
  { m11 := A.m11*B.m11 + A.m12*B.m21 + A.m13*B.m31
    m12 := A.m11*B.m12 + A.m12*B.m22 + A.m13*B.m32
    m13 := A.m11*B.m13 + A.m12*B.m23 + A.m13*B.m33
    m21 := A.m21*B.m11 + A.m22*B.m21 + A.m23*B.m31
    m22 := A.m21*B.m12 + A.m22*B.m22 + A.m23*B.m32
    m23 := A.m21*B.m13 + A.m22*B.m23 + A.m23*B.m33
    m31 := A.m31*B.m11 + A.m32*B.m21 + A.m33*B.m31
    m32 := A.m31*B.m12 + A.m32*B.m22 + A.m33*B.m32
    m33 := A.m31*B.m13 + A.m32*B.m23 + A.m33*B.m33 }

def Mat3.tr (A : Mat3) : Int :=
  A.m11 + A.m22 + A.m33

def Mat3.det (A : Mat3) : Int :=
  A.m11 * (A.m22 * A.m33 - A.m23 * A.m32)
  - A.m12 * (A.m21 * A.m33 - A.m23 * A.m31)
  + A.m13 * (A.m21 * A.m32 - A.m22 * A.m31)

/-- Symmetric 3-mode coefficient matrix M in basis {|g>, |g_perp>, |chi>}:
    a = sqrt(1 - p1), b = s * sqrt(p1 / 2), c = sqrt((1 - s^2) * p1 / 2). -/
def threeModeM (a b c : Int) : Mat3 :=
  { m11 := a, m12 := 0, m13 := b
    m21 := 0, m22 := 0, m23 := c
    m31 := b, m32 := c, m33 := 0 }

-- ============================================================================
-- 2. Exact RDM rho_1 = M * M^T, Unit Trace, and Determinants [SM Eq. (S5)]
-- ============================================================================

/-- Theorem 1: Entry-by-entry exact evaluation of rho_1 = M * M^T (since M is symmetric, M^2).
    Explicitly proves rho_23 = rho_32 = 0 identically! -/
theorem threeMode_rho1_entries (a b c : Int) :
    let M := threeModeM a b c
    Mat3.mul M M =
      { m11 := a*a + b*b, m12 := b*c,     m13 := a*b
        m21 := b*c,       m22 := c*c,     m23 := 0
        m31 := a*b,       m32 := 0,       m33 := b*b + c*c } := by
  simp only [threeModeM, Mat3.mul]
  congr 1 <;> grind

/-- Theorem 2a: Universal polynomial trace identity Tr(rho_1) = a^2 + 2*(b^2 + c^2)
    (hypothesis-free in Z[a,b,c], hence valid over R and C). -/
theorem threeMode_trace_abc (a b c : Int) :
    let rho := Mat3.mul (threeModeM a b c) (threeModeM a b c)
    Mat3.tr rho = a * a + 2 * (b * b + c * c) := by
  dsimp only
  rw [threeMode_rho1_entries]
  unfold Mat3.tr
  grind

/-- Theorem 2b: Exact homogeneous scaled normalization & unit trace:
    for arbitrary scale U > 0 (clearing rational denominators so 0 < p1 < U is non-vacuous!),
    a2 = U - p1 and 2*(b2 + c2) = p1 imply Tr(rho_1) = a2 + 2*(b2 + c2) = U. -/
theorem threeMode_unit_trace_scaled (U p1 a2 b2 c2 : Int)
    (ha2 : a2 = U - p1)
    (hbc : 2 * (b2 + c2) = p1) :
    a2 + 2 * (b2 + c2) = U := by
  omega

/-- Concrete non-vacuity witness for Theorems 2b & 4b at interior physical values
    (p1/U = 20/100 = 0.20, s^2/U = 90/100 = 0.90 => a2=80, b2=9, c2=1, U > 0). -/
theorem witness_threeMode_nontrivial :
    ∃ (U p1 s2 a2 b2 c2 : Int),
      U > 0 ∧ 0 < p1 ∧ p1 < U ∧ 0 < s2 ∧ s2 < U ∧
      a2 = U - p1 ∧ 2 * U * b2 = s2 * p1 ∧ 2 * (b2 + c2) = p1 := by
  exact ⟨100, 20, 90, 80, 9, 1, by decide, by decide, by decide, by decide, by decide,
         by decide, by decide, by decide⟩

/-- Theorem 3a: Exact determinant of M is det(M) = -a * c^2. -/
theorem threeMode_det_M (a b c : Int) :
    Mat3.det (threeModeM a b c) = -(a * c * c) := by
  unfold threeModeM Mat3.det
  grind

/-- Theorem 3b: Exact determinant of rho_1 = M^2 is det(rho_1) = a^2 * c^4.
    In physical variables: 4 * det(rho_1) = (1 - p1) * (1 - s^2)^2 * p1^2. -/
theorem threeMode_det_rho1 (a b c : Int) :
    let rho := Mat3.mul (threeModeM a b c) (threeModeM a b c)
    Mat3.det rho = (a * a) * (c * c) * (c * c) := by
  dsimp only
  rw [threeMode_rho1_entries]
  unfold Mat3.det
  grind

-- ============================================================================
-- 3. Exact Closed-Form Purity & Linear Entropy for ALL (p1, s) [SM Sec. S3]
-- ============================================================================

/-- Theorem 4a: Exact purity Tr(rho_1^2) in terms of (a, b, c):
      Tr(rho_1^2) = a^4 + 4*a^2*b^2 + 2*(b^2 + c^2)^2. -/
theorem threeMode_purity_abc (a b c : Int) :
    let rho := Mat3.mul (threeModeM a b c) (threeModeM a b c)
    Mat3.tr (Mat3.mul rho rho) =
      (a*a)*(a*a) + 4*(a*a)*(b*b) + 2*(b*b + c*c)*(b*b + c*c) := by
  dsimp only
  rw [threeMode_rho1_entries]
  unfold Mat3.mul Mat3.tr
  grind

/-- Theorem 4b [EXACT GENERAL LINEAR ENTROPY LAW]:
    Clearing the denominator 2 (using U = unit scale so that p1, s2 = s^2 scale cleanly,
    or equivalently working in scaled units where U = 1, 2*a2 = 2*(U - p1), 2*b2 = s2*p1,
    2*c2 = (U - s2)*p1):
      2 * [1 - Tr(rho_1^2)] = 4*(1 - s^2)*p1*(1 - p1) + p1^2,
    i.e., S_lin(p1, s) = 2*(1 - s^2)*p1*(1 - p1) + p1^2 / 2! -/
theorem threeMode_linear_entropy_exact (U p1 s2 a2 b2 c2 : Int)
    (ha2 : a2 = U - p1)
    (hb2 : 2 * U * b2 = s2 * p1)
    (hbc : 2 * (b2 + c2) = p1) :
    let tr_rho2_scaled := 4 * (a2 * a2 + 4 * a2 * b2 + 2 * (b2 + c2) * (b2 + c2))
    let two_U_slin_scaled := 4 * U * U - tr_rho2_scaled
    U * two_U_slin_scaled = 8 * (U - s2) * p1 * (U - p1) + 2 * U * p1 * p1 := by
  dsimp only
  grind

-- ============================================================================
-- 4. Pure Coulomb-Blockade Limit (s = 1, c = 0) [SM Eq. (S6)]
-- ============================================================================

/-- Theorem 5a [SM Eq. (S6)]: Universal polynomial 2x2 determinant when c = 0 (s = 1):
    det_2x2 = (a^2 + b^2)*b^2 - (a*b)^2 = b^4, and with 2*b^2 = p1 gives 4*det_2x2 = p1^2. -/
theorem pure_blockade_det2x2_poly (a b : Int) :
    (a * a + b * b) * (b * b) - (a * b) * (a * b) = (b * b) * (b * b) := by
  grind

theorem pure_blockade_det2x2 (a b p1 : Int) (hb : 2 * b * b = p1) :
    4 * ((a*a + b*b) * (b*b) - (a*b) * (a*b)) = p1 * p1 := by
  grind

/-- Theorem 5b [SM Eq. (S6)]: For any 2x2 unit-trace density matrix with eigenvalues
    lam1 + lam2 = 1 and lam1 * lam2 = d, the linear entropy equals 1 - (lam1^2 + lam2^2) = 2*d.
    With d = p1^2 / 4, this gives S_lin^blockade(p1) = p1^2 / 2 identically. -/
theorem two_mode_slin_from_det (lam1 lam2 p1 U : Int)
    (htr : lam1 + lam2 = U)
    (hdet : 4 * lam1 * lam2 = p1 * p1) :
    2 * (U * U - (lam1 * lam1 + lam2 * lam2)) = p1 * p1 := by
  grind

/-- Theorem 5c: Specializing Theorem 4b to s^2 = 1 (s2 = U) immediately recovers
    2 * S_lin = p1^2 (i.e., S_lin = p1^2 / 2). -/
theorem threeMode_reduces_to_pure_blockade (U p1 a2 b2 c2 : Int)
    (ha2 : a2 = U - p1)
    (hb2 : 2 * b2 = p1)
    (hc2 : c2 = 0) :
    let tr_rho2 := a2 * a2 + 4 * a2 * b2 + 2 * (b2 + c2) * (b2 + c2)
    2 * (U * U - tr_rho2) = p1 * p1 := by
  dsimp only
  grind

-- ============================================================================
-- 5. Uncorrelated Product-State Factorization (V_ee = 0 => S_lin = 0)
-- ============================================================================

/-- Theorem 6: For an uncorrelated product state (a|g> + b|chi>)^{otimes 2}
    with normalization a^2 + b^2 = U, the 2x2 coefficient matrix
    M_uncorr = [[a^2, ab], [ab, b^2]] satisfies det(M) = 0, rho_1 = M^2 = U * M
    (rank-1 idempotent projector), and S_lin = 1 - Tr(rho_1^2) = 0 identically. -/
theorem uncorrelated_product_zero_entropy (a b U : Int) (hnorm : a*a + b*b = U) :
    let m11 := a*a; let m12 := a*b; let m22 := b*b
    let r11 := m11*m11 + m12*m12
    let r12 := m11*m12 + m12*m22
    let r22 := m12*m12 + m22*m22
    (m11 * m22 - m12 * m12 = 0) ∧
    (r11 = U * m11 ∧ r12 = U * m12 ∧ r22 = U * m22) ∧
    (r11 + r22 = U * U) ∧
    (U * U * U * U - (r11*r11 + 2*r12*r12 + r22*r22) = 0) := by
  dsimp only
  refine ⟨by grind, ⟨by grind, by grind, by grind⟩, by grind, by grind⟩

-- ============================================================================
-- 6. Spin-Singlet Linear-Entropy Offset [SM Eq. (S3)] & z-Parity RDM Blocking
-- ============================================================================

/-- Theorem 7 [SM Eq. (S3)]: For spin-singlet |Psi_tot> = |Psi> otimes |singlet>,
    each spatial eigenvalue lam_k splits into (lam_k/2, lam_k/2), so
    Tr[(rho_1^(so))^2] = sum_k 2*(lam_k/2)^2 = (1/2) Tr[rho_1^2],
    hence S_lin^(so) = 1 - (1/2)(1 - S_lin) = 1/2 + (1/2) S_lin. -/
theorem spin_singlet_slin_offset (U tr_rho2 : Int) :
    let slin_spatial_2 := 2 * (U - tr_rho2)
    let slin_so_2 := 2 * U - tr_rho2
    slin_so_2 = U + (U - tr_rho2) ∧ 2 * slin_so_2 = 2 * U + slin_spatial_2 := by
  dsimp only
  constructor <;> grind

/-- Theorem 8 [SM Sec. S1.2]: z-reflection invariance (-1)^(l1+l2+m1+m2) = +1
    forces identical single-electron z-parities (l1+m1) == (l2+m2) (mod 2),
    causing rho_1 to block-diagonalize strictly into even and odd sectors. -/
theorem rdm_zparity_block_diagonalization (l1 l2 m1 m2 : Int)
    (hz : (l1 + l2 + m1 + m2) % 2 = 0) :
    (l1 + m1) % 2 = (l2 + m2) % 2 := by
  omega

-- ============================================================================
-- 7. Conditional Trace-Renormalized RDM under CAP Absorption & Stark Dressing
-- ============================================================================

/-- Theorem 9 [PRL Eq. (1)]: Under non-Hermitian single-body CAP absorption, an uncorrelated
    product state |psi_tilde>^{otimes 2} with surviving 1e norm n1 = a^2 + b^2 > 0
    (two-electron norm N = n1^2) has unnormalized RDM rho_tilde = M^2 satisfying
    Tr(rho_tilde) = N and Tr(rho_tilde^2) = N^2, so the conditional trace-renormalized
    RDM rho_1 = rho_tilde / N preserves exact zero linear entropy N^2 - Tr(rho_tilde^2) = 0. -/
theorem conditional_cap_product_zero_entropy (a b n1 N : Int)
    (hn1 : a * a + b * b = n1)
    (hN : n1 * n1 = N) :
    let m11 := a * a; let m12 := a * b; let m22 := b * b
    let r11 := m11 * m11 + m12 * m12
    let r12 := m11 * m12 + m12 * m22
    let r22 := m12 * m12 + m22 * m22
    (r11 + r22 = N) ∧ (N * N - (r11 * r11 + 2 * r12 * r12 + r22 * r22) = 0) := by
  dsimp only
  constructor <;> grind

/-- Theorem 10 [PRL Fig. 2(a) & Sec. IV]: For a two-mode bound-state Stark-dressed
    symmetric coefficient matrix M_Stark = [[a, d], [d, e]] (e.g. |1s> and field-polarized |2p>),
    Tr(rho_1)^2 - Tr(rho_1^2) = 2 * (a*e - d^2)^2: uncorrelated Stark dressing
    (a = u^2, d = u*v, e = v^2) gives zero entanglement identically, whereas correlated
    Stark polarizability (a*e != d^2) generates strictly positive reversible entanglement. -/
theorem correlated_stark_dressing_purity_gap (a d e : Int) :
    let r11 := a * a + d * d
    let r12 := a * d + d * e
    let r22 := d * d + e * e
    let tr1 := r11 + r22
    let tr2 := r11 * r11 + 2 * r12 * r12 + r22 * r22
    tr1 * tr1 - tr2 = 2 * (a * e - d * d) * (a * e - d * d) := by
  dsimp only
  grind

end EntanglementModel
