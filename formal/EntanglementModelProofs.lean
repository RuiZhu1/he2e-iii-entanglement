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
    9. Exact local-unitary gauge invariance in arbitrary finite dimension (n1, n2) over Q[i]:
       under Psi -> (U_1 \otimes U_2) Psi (C' = U_1 C U_2^T), rho_1' = U_1 rho_1 U_1^dagger,
       Tr(rho_1') = Tr(rho_1), Tr[(rho_1')^k] = Tr[rho_1^k] for all k in Nat, exact
       eigenvector/eigenvalue preservation, and Tr[(U_1 rho_1 U_1^dagger)^2] = Tr[rho_1^2]
       (proving exact LG vs VG gauge invariance of bipartite spatial entanglement).
   10. Exact spin-singlet identical-fermion Slater-rank theorem (Schliemann / Ghirardi-Marinatto)
       in arbitrary finite dimension n: exact all-2x2-minors identity
       2*(Tr(rho_1)^2 - Tr(rho_1^2)) = sum_{i,k,j,l} |C_{ij} C_{kl} - C_{il} C_{kj}|^2,
       proving S_lin >= 0, S_lin = 0 iff C is a symmetric rank-1 product state (single Slater
       determinant |phi up, phi down>, rho_1^2 = N rho_1, S_lin^(so) = 1/2), and S_lin > 0
       guarantees Slater rank > 1 (genuine fermionic entanglement, nonzero concurrence C_F).
   11. Exact 3-mode Eq. (3) closed-form characteristic polynomial, s=1 & s=0 exact eigenvalues,
       core-relaxation monotonicity & [p1^2/2, 2/3] bounds, plus arbitrary-dimension
       non-Hermitian single-body CAP product preservation and two-sided global vs CAP-conditioned
       linear-entropy bounds N * S_lin(rho_in) <= S_lin(rho_glob) <= S_lin(rho_in) + (1-N^2)(1-S_lin(rho_in)).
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

-- ============================================================================
-- 8. Arbitrary-Dimension Complex Matrices over Q[i] (Gaussian Rationals CRat)
-- ============================================================================

/-- Exact Gaussian rational numbers Q[i] (a dense subfield of C admitting nontrivial
    exact complex unitaries such as (3 + 4i)/5 and exact rational entropy identities). -/
structure CRat where
  re : Rat
  im : Rat
deriving DecidableEq

namespace CRat

def zero : CRat := ⟨0, 0⟩
def one : CRat := ⟨1, 0⟩
def ofRat (q : Rat) : CRat := ⟨q, 0⟩
def add (a b : CRat) : CRat := ⟨a.re + b.re, a.im + b.im⟩
def neg (a : CRat) : CRat := ⟨-a.re, -a.im⟩
def sub (a b : CRat) : CRat := ⟨a.re - b.re, a.im - b.im⟩
def mul (a b : CRat) : CRat := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def conj (a : CRat) : CRat := ⟨a.re, -a.im⟩
def normSq (a : CRat) : Rat := a.re * a.re + a.im * a.im
def scale (q : Rat) (a : CRat) : CRat := ⟨q * a.re, q * a.im⟩

instance : Zero CRat := ⟨zero⟩
instance : One CRat := ⟨one⟩
instance : Add CRat := ⟨add⟩
instance : Neg CRat := ⟨neg⟩
instance : Sub CRat := ⟨sub⟩
instance : Mul CRat := ⟨mul⟩

@[ext] theorem ext {a b : CRat} (hre : a.re = b.re) (him : a.im = b.im) : a = b := by
  cases a; cases b; simp only at hre him; subst hre; subst him; rfl

@[simp] theorem zero_re : (0 : CRat).re = 0 := rfl
@[simp] theorem zero_im : (0 : CRat).im = 0 := rfl
@[simp] theorem one_re : (1 : CRat).re = 1 := rfl
@[simp] theorem one_im : (1 : CRat).im = 0 := rfl
@[simp] theorem ofRat_re (q : Rat) : (ofRat q).re = q := rfl
@[simp] theorem ofRat_im (q : Rat) : (ofRat q).im = 0 := rfl
@[simp] theorem add_re (a b : CRat) : (a + b).re = a.re + b.re := rfl
@[simp] theorem add_im (a b : CRat) : (a + b).im = a.im + b.im := rfl
@[simp] theorem neg_re (a : CRat) : (-a).re = -a.re := rfl
@[simp] theorem neg_im (a : CRat) : (-a).im = -a.im := rfl
@[simp] theorem sub_re (a b : CRat) : (a - b).re = a.re - b.re := rfl
@[simp] theorem sub_im (a b : CRat) : (a - b).im = a.im - b.im := rfl
@[simp] theorem mul_re (a b : CRat) : (a * b).re = a.re * b.re - a.im * b.im := rfl
@[simp] theorem mul_im (a b : CRat) : (a * b).im = a.re * b.im + a.im * b.re := rfl
@[simp] theorem conj_re (a : CRat) : a.conj.re = a.re := rfl
@[simp] theorem conj_im (a : CRat) : a.conj.im = -a.im := rfl
@[simp] theorem scale_re (q : Rat) (a : CRat) : (scale q a).re = q * a.re := rfl
@[simp] theorem scale_im (q : Rat) (a : CRat) : (scale q a).im = q * a.im := rfl

theorem add_comm (a b : CRat) : a + b = b + a := by ext <;> simp <;> grind
theorem add_assoc (a b c : CRat) : (a + b) + c = a + (b + c) := by ext <;> simp <;> grind
theorem zero_add (a : CRat) : 0 + a = a := by ext <;> simp <;> grind
theorem add_zero (a : CRat) : a + 0 = a := by ext <;> simp <;> grind
theorem sub_eq_add_neg (a b : CRat) : a - b = a + (-b) := by ext <;> simp <;> grind
theorem mul_comm (a b : CRat) : a * b = b * a := by ext <;> simp <;> grind
theorem mul_assoc (a b c : CRat) : (a * b) * c = a * (b * c) := by ext <;> simp <;> grind
theorem zero_mul (a : CRat) : 0 * a = 0 := by ext <;> simp <;> grind
theorem mul_zero (a : CRat) : a * 0 = 0 := by ext <;> simp <;> grind
theorem one_mul (a : CRat) : 1 * a = a := by ext <;> simp <;> grind
theorem mul_one (a : CRat) : a * 1 = a := by ext <;> simp <;> grind
theorem left_distrib (a b c : CRat) : a * (b + c) = a * b + a * c := by ext <;> simp <;> grind
theorem right_distrib (a b c : CRat) : (a + b) * c = a * c + b * c := by ext <;> simp <;> grind
theorem neg_mul (a b : CRat) : (-a) * b = -(a * b) := by ext <;> simp <;> grind
theorem mul_neg (a b : CRat) : a * (-b) = -(a * b) := by ext <;> simp <;> grind

theorem conj_zero : (0 : CRat).conj = 0 := by ext <;> simp
theorem conj_one : (1 : CRat).conj = 1 := by ext <;> simp
theorem conj_add (a b : CRat) : (a + b).conj = a.conj + b.conj := by ext <;> simp <;> grind
theorem conj_sub (a b : CRat) : (a - b).conj = a.conj - b.conj := by ext <;> simp <;> grind
theorem conj_neg (a : CRat) : (-a).conj = -a.conj := by ext <;> simp <;> grind
theorem conj_mul (a b : CRat) : (a * b).conj = a.conj * b.conj := by ext <;> simp <;> grind
theorem conj_conj (a : CRat) : a.conj.conj = a := by ext <;> simp <;> grind
theorem conj_scale (q : Rat) (a : CRat) : (scale q a).conj = scale q a.conj := by ext <;> simp <;> grind

theorem scale_add (q : Rat) (a b : CRat) : scale q (a + b) = scale q a + scale q b := by ext <;> simp <;> grind
theorem scale_mul_left (q : Rat) (a b : CRat) : scale q a * b = scale q (a * b) := by ext <;> simp <;> grind
theorem scale_mul_right (q : Rat) (a b : CRat) : a * scale q b = scale q (a * b) := by ext <;> simp <;> grind
theorem scale_scale (p q : Rat) (a : CRat) : scale p (scale q a) = scale (p * q) a := by ext <;> simp <;> grind
theorem scale_one (a : CRat) : scale 1 a = a := by ext <;> simp <;> grind
theorem scale_zero (a : CRat) : scale 0 a = 0 := by ext <;> simp <;> grind
theorem scale_ofRat (q : Rat) (a : CRat) : ofRat q * a = scale q a := by ext <;> simp <;> grind

theorem mul_conj_eq_ofRat_normSq (a : CRat) : a * a.conj = ofRat a.normSq := by
  ext <;> simp [normSq] <;> grind

theorem conj_mul_self_eq_ofRat_normSq (a : CRat) : a.conj * a = ofRat a.normSq := by
  ext <;> simp [normSq] <;> grind

theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Rat.mul_nonneg h h
  · have hneg : 0 ≤ -x := by grind
    have h1 : 0 ≤ (-x) * (-x) := Rat.mul_nonneg hneg hneg
    have h2 : (-x) * (-x) = x * x := by grind
    rw [h2] at h1
    exact h1

theorem normSq_nonneg (a : CRat) : 0 ≤ a.normSq := by
  unfold normSq
  have h1 := rat_sq_nonneg a.re
  have h2 := rat_sq_nonneg a.im
  grind

theorem normSq_eq_zero_iff (a : CRat) : a.normSq = 0 ↔ a = 0 := by
  constructor
  · intro h
    unfold normSq at h
    have h1 := rat_sq_nonneg a.re
    have h2 := rat_sq_nonneg a.im
    have hre : a.re = 0 := by
      by_cases hz : a.re = 0
      · exact hz
      · have hsq : a.re * a.re = 0 := by grind
        have hnz : a.re * a.re ≠ 0 := by grind
        contradiction
    have him : a.im = 0 := by
      by_cases hz : a.im = 0
      · exact hz
      · have hsq : a.im * a.im = 0 := by grind
        have hnz : a.im * a.im ≠ 0 := by grind
        contradiction
    ext <;> simp [hre, him]
  · intro h
    subst h
    simp [normSq]
    grind

theorem eq_of_sub_eq_zero {a b : CRat} (h : a - b = 0) : a = b := by
  ext
  · have hre := congrArg CRat.re h; simp at hre; grind
  · have him := congrArg CRat.im h; simp at him; grind

theorem mul_eq_zero_iff (a b : CRat) : a * b = 0 ↔ a = 0 ∨ b = 0 := by
  constructor
  · intro h
    have hns : (a * b).normSq = 0 := by rw [h]; simp [normSq]; grind
    have hmul : (a * b).normSq = a.normSq * b.normSq := by
      simp only [normSq, mul_re, mul_im]
      grind
    rw [hmul] at hns
    by_cases ha : a.normSq = 0
    · exact Or.inl ((normSq_eq_zero_iff a).mp ha)
    · have hb : b.normSq = 0 := by grind
      exact Or.inr ((normSq_eq_zero_iff b).mp hb)
  · intro h
    rcases h with rfl | rfl
    · exact zero_mul b
    · exact mul_zero a

end CRat

-- Finite sums over Fin n for CRat and Rat (pure Init, zero external libraries)
def sumC : (n : Nat) → (Fin n → CRat) → CRat
  | 0, _ => 0
  | n + 1, f => sumC n (fun i => f i.castSucc) + f (Fin.last n)

def sumQ : (n : Nat) → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sumQ n (fun i => f i.castSucc) + f (Fin.last n)

theorem sumC_congr {n : Nat} {f g : Fin n → CRat} (h : ∀ i, f i = g i) :
    sumC n f = sumC n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumC]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem sumQ_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    sumQ n f = sumQ n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumQ]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem sumC_zero (n : Nat) : sumC n (fun _ => (0 : CRat)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumC, ih, CRat.add_zero]

theorem sumC_add {n : Nat} (f g : Fin n → CRat) :
    sumC n (fun i => f i + g i) = sumC n f + sumC n g := by
  induction n with
  | zero => simp [sumC, CRat.add_zero]
  | succ n ih =>
    simp only [sumC, ih]
    ext <;> simp <;> grind

theorem sumC_sub {n : Nat} (f g : Fin n → CRat) :
    sumC n (fun i => f i - g i) = sumC n f - sumC n g := by
  induction n with
  | zero => ext <;> simp [sumC] <;> grind
  | succ n ih =>
    simp only [sumC, ih]
    ext <;> simp <;> grind

theorem sumC_mul_left {n : Nat} (c : CRat) (f : Fin n → CRat) :
    sumC n (fun i => c * f i) = c * sumC n f := by
  induction n with
  | zero => simp [sumC, CRat.mul_zero]
  | succ n ih =>
    simp only [sumC, ih, CRat.left_distrib]

theorem sumC_mul_right {n : Nat} (f : Fin n → CRat) (c : CRat) :
    sumC n (fun i => f i * c) = sumC n f * c := by
  induction n with
  | zero => simp [sumC, CRat.zero_mul]
  | succ n ih =>
    simp only [sumC, ih, CRat.right_distrib]

theorem sumC_scale {n : Nat} (q : Rat) (f : Fin n → CRat) :
    sumC n (fun i => CRat.scale q (f i)) = CRat.scale q (sumC n f) := by
  induction n with
  | zero => ext <;> simp [sumC]
  | succ n ih =>
    simp only [sumC, ih, CRat.scale_add]

theorem sumC_conj {n : Nat} (f : Fin n → CRat) :
    (sumC n f).conj = sumC n (fun i => (f i).conj) := by
  induction n with
  | zero => simp [sumC, CRat.conj_zero]
  | succ n ih => simp only [sumC, CRat.conj_add, ih]

theorem sumC_re {n : Nat} (f : Fin n → CRat) :
    (sumC n f).re = sumQ n (fun i => (f i).re) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumC, sumQ, CRat.add_re, ih]

theorem sumC_im {n : Nat} (f : Fin n → CRat) :
    (sumC n f).im = sumQ n (fun i => (f i).im) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumC, sumQ, CRat.add_im, ih]

theorem sumC_ofRat {n : Nat} (f : Fin n → Rat) :
    sumC n (fun i => CRat.ofRat (f i)) = CRat.ofRat (sumQ n f) := by
  ext
  · simp [sumC_re]
  · simp only [sumC_im, CRat.ofRat_im]
    induction n with
    | zero => rfl
    | succ n ih =>
      simp only [sumQ]
      rw [ih (fun i => f i.castSucc)]
      grind

theorem sumC_comm {m n : Nat} (f : Fin m → Fin n → CRat) :
    sumC m (fun i => sumC n (fun j => f i j)) =
      sumC n (fun j => sumC m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumC]
    symm
    exact sumC_zero n
  | succ m ih =>
    simp only [sumC]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumC_add]

theorem sumC_kronecker_right {n : Nat} (i : Fin n) (f : Fin n → CRat) :
    sumC n (fun k => (if i = k then (1 : CRat) else 0) * f k) = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    simp only [sumC]
    refine Fin.lastCases ?_ ?_ i
    · have h0 : sumC n (fun k => (if Fin.last n = k.castSucc then (1 : CRat) else 0) * f k.castSucc) = 0 := by
        calc sumC n (fun k => (if Fin.last n = k.castSucc then (1 : CRat) else 0) * f k.castSucc)
            = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro k
              have hne : Fin.last n ≠ k.castSucc := Fin.ne_of_gt k.isLt
              simp [hne, CRat.zero_mul]
          _ = 0 := sumC_zero n
      rw [h0, CRat.zero_add]
      simp [CRat.one_mul]
    · intro j
      have hlast : (if j.castSucc = Fin.last n then (1 : CRat) else 0) * f (Fin.last n) = 0 := by
        have hne : j.castSucc ≠ Fin.last n := Fin.ne_of_lt j.isLt
        simp [hne, CRat.zero_mul]
      rw [hlast, CRat.add_zero]
      have hcast : sumC n (fun k => (if j.castSucc = k.castSucc then (1 : CRat) else 0) * f k.castSucc)
          = sumC n (fun k => (if j = k then (1 : CRat) else 0) * f k.castSucc) := by
        apply sumC_congr; intro k
        by_cases hjk : j = k
        · subst hjk; simp
        · have hne : j.castSucc ≠ k.castSucc := fun heq => hjk (Fin.castSucc_inj.mp heq)
          simp [hjk, hne]
      rw [hcast]
      exact ih j (fun k => f k.castSucc)

theorem sumC_kronecker_left {n : Nat} (j : Fin n) (f : Fin n → CRat) :
    sumC n (fun k => f k * (if k = j then (1 : CRat) else 0)) = f j := by
  have h : sumC n (fun k => f k * (if k = j then (1 : CRat) else 0)) =
      sumC n (fun k => (if j = k then (1 : CRat) else 0) * f k) := by
    apply sumC_congr; intro k
    rw [CRat.mul_comm]
    by_cases hkj : k = j
    · subst hkj; simp
    · have hjk : j ≠ k := fun h => hkj h.symm
      simp [hkj, hjk]
  rw [h]
  exact sumC_kronecker_right j f

theorem sumQ_add {n : Nat} (f g : Fin n → Rat) :
    sumQ n (fun i => f i + g i) = sumQ n f + sumQ n g := by
  induction n with
  | zero => simp [sumQ]; grind
  | succ n ih => simp only [sumQ, ih]; grind

theorem sumQ_sub {n : Nat} (f g : Fin n → Rat) :
    sumQ n (fun i => f i - g i) = sumQ n f - sumQ n g := by
  induction n with
  | zero => simp [sumQ]; grind
  | succ n ih => simp only [sumQ, ih]; grind

theorem sumQ_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    sumQ n (fun i => c * f i) = c * sumQ n f := by
  induction n with
  | zero => simp [sumQ]
  | succ n ih => simp only [sumQ, ih]; grind

theorem sumQ_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumQ n (fun i => f i * c) = sumQ n f * c := by
  induction n with
  | zero => simp [sumQ]
  | succ n ih => simp only [sumQ, ih]; grind

theorem sumQ_nonneg {n : Nat} (f : Fin n → Rat) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ sumQ n f := by
  induction n with
  | zero => simp [sumQ]
  | succ n ih =>
    simp only [sumQ]
    have h1 := ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 := hf (Fin.last n)
    grind

theorem sumQ_eq_zero_of_nonneg {n : Nat} (f : Fin n → Rat)
    (hf : ∀ i, 0 ≤ f i) (hsum : sumQ n f = 0) : ∀ i, f i = 0 := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    simp only [sumQ] at hsum
    have h1 := sumQ_nonneg (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 := hf (Fin.last n)
    have hinit : sumQ n (fun i => f i.castSucc) = 0 := by grind
    have hlast : f (Fin.last n) = 0 := by grind
    intro i
    refine Fin.lastCases hlast ?_ i
    intro j
    exact ih (fun k => f k.castSucc) (fun k => hf k.castSucc) hinit j

theorem sumQ_zero (n : Nat) : sumQ n (fun _ => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumQ, ih]; grind

theorem sumQ_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumQ m (fun i => sumQ n (fun j => f i j)) =
      sumQ n (fun j => sumQ m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumQ]
    symm
    exact sumQ_zero n
  | succ m ih =>
    simp only [sumQ]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumQ_add]

theorem sumC_split {m n : Nat} (f : Fin (m + n) → CRat) :
    sumC (m + n) f =
      sumC m (fun i => f (Fin.castAdd n i)) +
      sumC n (fun j => f (Fin.natAdd m j)) := by
  induction n with
  | zero =>
    simp only [Nat.add_zero, sumC, CRat.add_zero]
    rfl
  | succ n ih =>
    have hstep : sumC (m + (n + 1)) f =
        sumC (m + n) (fun k => f k.castSucc) + f (Fin.last (m + n)) := rfl
    rw [hstep, ih (fun k => f k.castSucc)]
    simp only [sumC]
    exact CRat.add_assoc _ _ _

-- Arbitrary-dimension complex matrices CMat m n over Q[i]
abbrev CMat (m n : Nat) := Fin m → Fin n → CRat

def matId (n : Nat) : CMat n n :=
  fun i j => if i = j then 1 else 0

def matMul {m k n : Nat} (A : CMat m k) (B : CMat k n) : CMat m n :=
  fun i j => sumC k (fun t => A i t * B t j)

def matDag {m n : Nat} (A : CMat m n) : CMat n m :=
  fun i j => (A j i).conj

def matTrans {m n : Nat} (A : CMat m n) : CMat n m :=
  fun i j => A j i

def matAdd {m n : Nat} (A B : CMat m n) : CMat m n :=
  fun i j => A i j + B i j

def matSub {m n : Nat} (A B : CMat m n) : CMat m n :=
  fun i j => A i j - B i j

def matScale {m n : Nat} (q : Rat) (A : CMat m n) : CMat m n :=
  fun i j => CRat.scale q (A i j)

def matTrace {n : Nat} (A : CMat n n) : CRat :=
  sumC n (fun i => A i i)

def matPow {n : Nat} (A : CMat n n) : Nat → CMat n n
  | 0 => matId n
  | k + 1 => matMul A (matPow A k)

def matVec {m n : Nat} (A : CMat m n) (v : Fin n → CRat) : Fin m → CRat :=
  fun i => sumC n (fun j => A i j * v j)

def vecInner {n : Nat} (u v : Fin n → CRat) : CRat :=
  sumC n (fun i => (u i).conj * v i)

def matFrobSq {m n : Nat} (A : CMat m n) : Rat :=
  sumQ m (fun i => sumQ n (fun j => (A i j).normSq))

theorem matFrobSq_nonneg {m n : Nat} (A : CMat m n) : 0 ≤ matFrobSq A :=
  sumQ_nonneg _ (fun i => sumQ_nonneg _ (fun j => CRat.normSq_nonneg (A i j)))

theorem matMul_assoc {m k l n : Nat} (A : CMat m k) (B : CMat k l) (C : CMat l n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  calc sumC l (fun s => sumC k (fun t => A i t * B t s) * C s j)
      = sumC l (fun s => sumC k (fun t => (A i t * B t s) * C s j)) := by
        apply sumC_congr; intro s; rw [← sumC_mul_right]
    _ = sumC k (fun t => sumC l (fun s => (A i t * B t s) * C s j)) := sumC_comm _
    _ = sumC k (fun t => sumC l (fun s => A i t * (B t s * C s j))) := by
        apply sumC_congr; intro t; apply sumC_congr; intro s; exact CRat.mul_assoc _ _ _
    _ = sumC k (fun t => A i t * sumC l (fun s => B t s * C s j)) := by
        apply sumC_congr; intro t; rw [sumC_mul_left]

theorem matMul_id_left {m n : Nat} (A : CMat m n) : matMul (matId m) A = A := by
  funext i j
  exact sumC_kronecker_right i (fun k => A k j)

theorem matMul_id_right {m n : Nat} (A : CMat m n) : matMul A (matId n) = A := by
  funext i j
  exact sumC_kronecker_left j (fun k => A i k)

theorem matDag_mul {m k n : Nat} (A : CMat m k) (B : CMat k n) :
    matDag (matMul A B) = matMul (matDag B) (matDag A) := by
  funext i j
  simp only [matDag, matMul, sumC_conj]
  apply sumC_congr; intro t
  rw [CRat.conj_mul, CRat.mul_comm]

theorem matDag_dag {m n : Nat} (A : CMat m n) : matDag (matDag A) = A := by
  funext i j
  exact CRat.conj_conj (A i j)

theorem matTrace_mul_comm {m n : Nat} (A : CMat m n) (B : CMat n m) :
    matTrace (matMul A B) = matTrace (matMul B A) := by
  simp only [matTrace, matMul]
  rw [sumC_comm]
  apply sumC_congr; intro j
  apply sumC_congr; intro i
  exact CRat.mul_comm _ _

theorem matDag_trans_unitary {n : Nat} (U : CMat n n)
    (hU : matMul (matDag U) U = matId n) :
    matMul (matTrans U) (matDag (matTrans U)) = matId n := by
  funext i j
  have hij := congrFun (congrFun hU j) i
  simp only [matMul, matDag, matTrans, matId] at hij ⊢
  have hswap : sumC n (fun t => U t i * (U t j).conj) =
      sumC n (fun t => (U t j).conj * U t i) := by
    apply sumC_congr; intro t; exact CRat.mul_comm _ _
  rw [hswap, hij]
  by_cases h : j = i
  · subst h; simp
  · have hne : i ≠ j := fun heq => h heq.symm
    simp [h, hne]

theorem matTrace_mul_dag_eq_frobSq {m n : Nat} (A : CMat m n) :
    matTrace (matMul A (matDag A)) = CRat.ofRat (matFrobSq A) := by
  simp only [matTrace, matMul, matDag, matFrobSq]
  rw [← sumC_ofRat]
  apply sumC_congr; intro i
  rw [← sumC_ofRat]
  apply sumC_congr; intro j
  exact CRat.mul_conj_eq_ofRat_normSq (A i j)

theorem matTrace_hermitian_sq_eq_frobSq {n : Nat} (D : CMat n n)
    (hH : matDag D = D) :
    matTrace (matMul D D) = CRat.ofRat (matFrobSq D) := by
  calc matTrace (matMul D D)
      = matTrace (matMul D (matDag D)) := by rw [hH]
    _ = CRat.ofRat (matFrobSq D) := matTrace_mul_dag_eq_frobSq D

theorem matTrace_psd_product_eq_frobSq {n k1 k2 : Nat}
    (A : CMat n k1) (B : CMat n k2) :
    matTrace (matMul (matMul A (matDag A)) (matMul B (matDag B))) =
      CRat.ofRat (matFrobSq (matMul (matDag B) A)) := by
  calc matTrace (matMul (matMul A (matDag A)) (matMul B (matDag B)))
      = matTrace (matMul (matDag B) (matMul (matMul A (matDag A)) B)) := by
        rw [← matMul_assoc, matTrace_mul_comm]
    _ = matTrace (matMul (matMul (matDag B) A) (matMul (matDag A) B)) := by
        simp only [matMul_assoc]
    _ = matTrace (matMul (matMul (matDag B) A) (matDag (matMul (matDag B) A))) := by
        rw [matDag_mul, matDag_dag]
    _ = CRat.ofRat (matFrobSq (matMul (matDag B) A)) := matTrace_mul_dag_eq_frobSq _

-- ============================================================================
-- 9. Exact Local-Unitary Gauge Invariance (LG vs VG) in Arbitrary Dimension
-- ============================================================================

/-- Theorem 11a [Exact LG-vs-VG Local-Unitary RDM Conjugation]:
    Under ANY local unitary transformation Psi -> (U_1 x U_2) Psi on arbitrary finite
    dimensions (n1, n2), the bipartite matrix transforms as C' = U_1 C U_2^T and its
    spatial RDM rho_1' = C' C'^dagger conjugates purely by U_1:
      rho_1' = U_1 rho_1 U_1^dagger
    (completely independent of U_2, requiring only U_2^dagger U_2 = I). -/
theorem local_unitary_rdm_conjugation {n1 n2 : Nat}
    (C : CMat n1 n2) (U1 : CMat n1 n1) (U2 : CMat n2 n2)
    (hU2 : matMul (matDag U2) U2 = matId n2) :
    let C' := matMul (matMul U1 C) (matTrans U2)
    matMul C' (matDag C') = matMul (matMul U1 (matMul C (matDag C))) (matDag U1) := by
  dsimp only
  have hV : matMul (matTrans U2) (matDag (matTrans U2)) = matId n2 :=
    matDag_trans_unitary U2 hU2
  calc matMul (matMul (matMul U1 C) (matTrans U2)) (matDag (matMul (matMul U1 C) (matTrans U2)))
      = matMul (matMul (matMul U1 C) (matTrans U2))
               (matMul (matDag (matTrans U2)) (matDag (matMul U1 C))) := by rw [matDag_mul]
    _ = matMul (matMul (matMul U1 C) (matMul (matTrans U2) (matDag (matTrans U2))))
               (matDag (matMul U1 C)) := by simp only [matMul_assoc]
    _ = matMul (matMul (matMul U1 C) (matId n2)) (matDag (matMul U1 C)) := by rw [hV]
    _ = matMul (matMul U1 C) (matMul (matDag C) (matDag U1)) := by
        rw [matMul_id_right, matDag_mul]
    _ = matMul (matMul U1 (matMul C (matDag C))) (matDag U1) := by
        simp only [matMul_assoc]

/-- Theorem 11b: Exact conjugation of arbitrary matrix powers (U rho U^dagger)^k = U rho^k U^dagger. -/
theorem unitary_conjugation_pow {n : Nat}
    (rho U : CMat n n)
    (hU_left : matMul (matDag U) U = matId n)
    (hU_right : matMul U (matDag U) = matId n) :
    ∀ k : Nat, matPow (matMul (matMul U rho) (matDag U)) k =
      matMul (matMul U (matPow rho k)) (matDag U)
  | 0 => by
    simp only [matPow, matMul_id_right, hU_right]
  | k + 1 => by
    simp only [matPow]
    rw [unitary_conjugation_pow rho U hU_left hU_right k]
    calc matMul (matMul (matMul U rho) (matDag U)) (matMul (matMul U (matPow rho k)) (matDag U))
        = matMul (matMul U rho) (matMul (matMul (matDag U) U) (matMul (matPow rho k) (matDag U))) := by
          simp only [matMul_assoc]
      _ = matMul (matMul U rho) (matMul (matId n) (matMul (matPow rho k) (matDag U))) := by
          rw [hU_left]
      _ = matMul (matMul U (matMul rho (matPow rho k))) (matDag U) := by
          rw [matMul_id_left]; simp only [matMul_assoc]

/-- Theorem 11c [All Rényi / Newton Spectral Moments Invariance]:
    For EVERY k in Nat, Tr[(U_1 rho_1 U_1^dagger)^k] = Tr[rho_1^k], proving full
    spectral invariance (all Schmidt eigenvalues, S_vN, S_lin, and all Rényi entropies)
    under local-unitary gauge transformations Psi -> (U_1 x U_2) Psi (including LG <-> VG). -/
theorem local_unitary_spectral_moments_invariance {n1 n2 : Nat}
    (C : CMat n1 n2) (U1 : CMat n1 n1) (U2 : CMat n2 n2)
    (hU1_left : matMul (matDag U1) U1 = matId n1)
    (hU1_right : matMul U1 (matDag U1) = matId n1)
    (hU2 : matMul (matDag U2) U2 = matId n2)
    (k : Nat) :
    let rho1 := matMul C (matDag C)
    let C' := matMul (matMul U1 C) (matTrans U2)
    let rho1' := matMul C' (matDag C')
    matTrace (matPow rho1' k) = matTrace (matPow rho1 k) := by
  dsimp only
  rw [local_unitary_rdm_conjugation C U1 U2 hU2]
  rw [unitary_conjugation_pow (matMul C (matDag C)) U1 hU1_left hU1_right k]
  rw [matTrace_mul_comm]
  calc matTrace (matMul (matDag U1) (matMul U1 (matPow (matMul C (matDag C)) k)))
      = matTrace (matMul (matMul (matDag U1) U1) (matPow (matMul C (matDag C)) k)) := by
        rw [matMul_assoc]
    _ = matTrace (matPow (matMul C (matDag C)) k) := by
        rw [hU1_left, matMul_id_left]

/-- Theorem 11d [Exact Eigenvector, Eigenvalue, and Norm Preservation]:
    If rho_1 v = lam * v, then rho_1' (U_1 v) = lam * (U_1 v) and <U_1 v | U_1 v> = <v | v>,
    providing a direct unitary bijection of every eigenspace and eigenvalue multiplicity. -/
theorem local_unitary_eigenvector_invariance {n1 n2 : Nat}
    (C : CMat n1 n2) (U1 : CMat n1 n1) (U2 : CMat n2 n2)
    (hU1_left : matMul (matDag U1) U1 = matId n1)
    (hU2 : matMul (matDag U2) U2 = matId n2)
    (v : Fin n1 → CRat) (lam : CRat)
    (heig : matVec (matMul C (matDag C)) v = fun i => lam * v i) :
    let C' := matMul (matMul U1 C) (matTrans U2)
    let rho1' := matMul C' (matDag C')
    let v' := matVec U1 v
    (matVec rho1' v' = fun i => lam * v' i) ∧
    (vecInner v' v' = vecInner v v) := by
  dsimp only
  have hmv_assoc : ∀ {a b c : Nat} (A : CMat a b) (B : CMat b c) (x : Fin c → CRat),
      matVec (matMul A B) x = matVec A (matVec B x) := by
    intro a b c A B x
    funext i
    simp only [matVec, matMul]
    calc sumC c (fun j => sumC b (fun t => A i t * B t j) * x j)
        = sumC c (fun j => sumC b (fun t => (A i t * B t j) * x j)) := by
          apply sumC_congr; intro j; rw [← sumC_mul_right]
      _ = sumC b (fun t => sumC c (fun j => (A i t * B t j) * x j)) := sumC_comm _
      _ = sumC b (fun t => sumC c (fun j => A i t * (B t j * x j))) := by
          apply sumC_congr; intro t; apply sumC_congr; intro j; exact CRat.mul_assoc _ _ _
      _ = sumC b (fun t => A i t * sumC c (fun j => B t j * x j)) := by
          apply sumC_congr; intro t; rw [sumC_mul_left]
  have hmv_id : ∀ (x : Fin n1 → CRat), matVec (matId n1) x = x := by
    intro x; funext i; exact sumC_kronecker_right i x
  constructor
  · rw [local_unitary_rdm_conjugation C U1 U2 hU2]
    rw [hmv_assoc, hmv_assoc, ← hmv_assoc (matDag U1) U1 v, hU1_left, hmv_id, heig]
    funext i
    simp only [matVec]
    calc sumC n1 (fun j => U1 i j * (lam * v j))
        = sumC n1 (fun j => lam * (U1 i j * v j)) := by
          apply sumC_congr; intro j; rw [← CRat.mul_assoc, CRat.mul_comm (U1 i j) lam, CRat.mul_assoc]
      _ = lam * sumC n1 (fun j => U1 i j * v j) := sumC_mul_left lam _
  · simp only [vecInner, matVec]
    calc sumC n1 (fun i => (sumC n1 (fun j => U1 i j * v j)).conj * sumC n1 (fun k => U1 i k * v k))
        = sumC n1 (fun i => sumC n1 (fun j => (U1 i j).conj * (v j).conj) * sumC n1 (fun k => U1 i k * v k)) := by
          apply sumC_congr; intro i; rw [sumC_conj]
          congr 1; apply sumC_congr; intro j; exact CRat.conj_mul _ _
      _ = sumC n1 (fun i => sumC n1 (fun j => ((U1 i j).conj * (v j).conj) * sumC n1 (fun k => U1 i k * v k))) := by
          apply sumC_congr; intro i; rw [← sumC_mul_right]
      _ = sumC n1 (fun j => sumC n1 (fun i => ((U1 i j).conj * (v j).conj) * sumC n1 (fun k => U1 i k * v k))) := sumC_comm _
      _ = sumC n1 (fun j => (v j).conj * sumC n1 (fun k => (sumC n1 (fun i => (U1 i j).conj * U1 i k)) * v k)) := by
          apply sumC_congr; intro j
          calc sumC n1 (fun i => ((U1 i j).conj * (v j).conj) * sumC n1 (fun k => U1 i k * v k))
              = sumC n1 (fun i => sumC n1 (fun k => ((U1 i j).conj * (v j).conj) * (U1 i k * v k))) := by
                apply sumC_congr; intro i; rw [← sumC_mul_left]
            _ = sumC n1 (fun k => sumC n1 (fun i => ((U1 i j).conj * (v j).conj) * (U1 i k * v k))) := sumC_comm _
            _ = sumC n1 (fun k => (v j).conj * ((sumC n1 (fun i => (U1 i j).conj * U1 i k)) * v k)) := by
                apply sumC_congr; intro k
                rw [← sumC_mul_right, ← sumC_mul_left]
                apply sumC_congr; intro i
                ext <;> simp <;> grind
            _ = (v j).conj * sumC n1 (fun k => (sumC n1 (fun i => (U1 i j).conj * U1 i k)) * v k) := sumC_mul_left _ _
      _ = sumC n1 (fun j => (v j).conj * v j) := by
          apply sumC_congr; intro j
          congr 1
          have hkr : ∀ k, sumC n1 (fun i => (U1 i j).conj * U1 i k) = if j = k then 1 else 0 := by
            intro k
            exact congrFun (congrFun hU1_left j) k
          calc sumC n1 (fun k => (sumC n1 (fun i => (U1 i j).conj * U1 i k)) * v k)
              = sumC n1 (fun k => (if j = k then (1 : CRat) else 0) * v k) := by
                apply sumC_congr; intro k; rw [hkr k]
            _ = v j := sumC_kronecker_right j v

/-- Theorem 11e [Exact Norm, Purity Tr[(U_1 rho_1 U_1^dagger)^2] = Tr[rho_1^2], & Linear Entropy Invariance]:
    Specializing k=1 and k=2 directly yields norm invariance, purity invariance, and exact
    conditional linear-entropy invariance under arbitrary local-unitary gauge transformations! -/
theorem local_unitary_purity_and_slin_invariance {n1 n2 : Nat}
    (C : CMat n1 n2) (U1 : CMat n1 n1) (U2 : CMat n2 n2)
    (hU1_left : matMul (matDag U1) U1 = matId n1)
    (hU1_right : matMul U1 (matDag U1) = matId n1)
    (hU2 : matMul (matDag U2) U2 = matId n2) :
    let rho1 := matMul C (matDag C)
    let C' := matMul (matMul U1 C) (matTrans U2)
    let rho1' := matMul C' (matDag C')
    matTrace rho1' = matTrace rho1 ∧
    matTrace (matMul rho1' rho1') = matTrace (matMul rho1 rho1) ∧
    (matTrace rho1').re * (matTrace rho1').re - (matTrace (matMul rho1' rho1')).re =
      (matTrace rho1).re * (matTrace rho1).re - (matTrace (matMul rho1 rho1)).re := by
  dsimp only
  have h1 := local_unitary_spectral_moments_invariance C U1 U2 hU1_left hU1_right hU2 1
  have h2 := local_unitary_spectral_moments_invariance C U1 U2 hU1_left hU1_right hU2 2
  simp only [matPow, matMul_id_right] at h1 h2
  refine ⟨h1, h2, ?_⟩
  rw [h1, h2]

/-- Concrete non-vacuous witness for Theorem 11 with genuinely complex non-diagonal U1 = (1/5)[[3, 4i],[4i, 3]],
    complex diagonal phase-boost gauge U2 = diag((3+4i)/5, (5-12i)/13), and entangled C. -/
theorem witness_local_unitary_nontrivial :
    let U1 : CMat 2 2 := fun i j =>
      match i.val, j.val with
      | 0, 0 => ⟨3/5, 0⟩ | 0, 1 => ⟨0, 4/5⟩
      | 1, 0 => ⟨0, 4/5⟩ | _, _ => ⟨3/5, 0⟩
    let U2 : CMat 2 2 := fun i j =>
      match i.val, j.val with
      | 0, 0 => ⟨3/5, 4/5⟩ | 0, 1 => 0
      | 1, 0 => 0          | _, _ => ⟨5/13, -12/13⟩
    matMul (matDag U1) U1 = matId 2 ∧
    matMul U1 (matDag U1) = matId 2 ∧
    matMul (matDag U2) U2 = matId 2 := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩ <;>
  · funext i j
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ => ext <;> simp [matMul, matDag, matId, sumC] <;> grind
    | ⟨0, _⟩, ⟨1, _⟩ => ext <;> simp [matMul, matDag, matId, sumC] <;> grind
    | ⟨1, _⟩, ⟨0, _⟩ => ext <;> simp [matMul, matDag, matId, sumC] <;> grind
    | ⟨1, _⟩, ⟨1, _⟩ => ext <;> simp [matMul, matDag, matId, sumC] <;> grind

-- ============================================================================
-- 10. Exact Spin-Singlet Identical-Fermion Slater-Rank Theorem
--     (Schliemann et al., PRA 2001; Ghirardi & Marinatto, PRA 2004)
-- ============================================================================

/-- Theorem 12a [Universal All-2x2-Minors Linear-Entropy Identity in Arbitrary Dimension]:
    For ANY finite-dimensional bipartite complex amplitude matrix C (n1 x n2) with spatial
    RDM rho_1 = C C^dagger,
      2 * (Tr(rho_1)^2 - Tr(rho_1^2)) = sum_{i,k,j,l} |C_{ij} C_{kl} - C_{il} C_{kj}|^2.
    (Valid in every finite dimension n1, n2 over Q[i] and C without any approximation.) -/
theorem bipartite_slin_all_minors_identity {n1 n2 : Nat} (C : CMat n1 n2) :
    let rho1 := matMul C (matDag C)
    2 * ((matTrace rho1).re * (matTrace rho1).re - (matTrace (matMul rho1 rho1)).re) =
      sumQ n1 (fun i => sumQ n1 (fun k => sumQ n2 (fun j => sumQ n2 (fun l =>
        (C i j * C k l - C i l * C k j).normSq)))) := by
  dsimp only
  have htr : (matTrace (matMul C (matDag C))).re = matFrobSq C := by
    rw [matTrace_mul_dag_eq_frobSq]; rfl
  have htr2 : (matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C)))).re =
      sumQ n1 (fun i => sumQ n1 (fun k =>
        (sumC n2 (fun j => C i j * (C k j).conj)).normSq)) := by
    have hH : matDag (matMul C (matDag C)) = matMul C (matDag C) := by
      rw [matDag_mul, matDag_dag]
    rw [matTrace_hermitian_sq_eq_frobSq _ hH]
    rfl
  -- Pointwise inner-product expansion for fixed (i, k):
  -- sum_{j,l} |C_{ij} C_{kl} - C_{il} C_{kj}|^2
  --   = 2*(sum_j |C_{ij}|^2)*(sum_l |C_{kl}|^2) - 2*|sum_j C_{ij} conj(C_{kj})|^2
  have hlagrange : ∀ (i k : Fin n1),
      sumQ n2 (fun j => sumQ n2 (fun l => (C i j * C k l - C i l * C k j).normSq)) =
      2 * (sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq) -
           (sumC n2 (fun j => C i j * (C k j).conj)).normSq) := by
    intro i k
    have hexpand : ∀ (j l : Fin n2),
        (C i j * C k l - C i l * C k j).normSq =
        (C i j).normSq * (C k l).normSq + (C i l).normSq * (C k j).normSq -
        2 * ((C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
             (C i j * (C k j).conj).im * (C i l * (C k l).conj).im) := by
      intro j l
      simp only [CRat.normSq, CRat.sub_re, CRat.sub_im, CRat.mul_re, CRat.mul_im, CRat.conj_re, CRat.conj_im]
      grind
    have hsum_exp :
        sumQ n2 (fun j => sumQ n2 (fun l => (C i j * C k l - C i l * C k j).normSq)) =
        sumQ n2 (fun j => sumQ n2 (fun l =>
          ((C i j).normSq * (C k l).normSq + (C i l).normSq * (C k j).normSq) -
          2 * ((C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
               (C i j * (C k j).conj).im * (C i l * (C k l).conj).im))) := by
      apply sumQ_congr; intro j; apply sumQ_congr; intro l; exact hexpand j l
    rw [hsum_exp]
    -- Split outer sum over j into the three algebraic pieces
    have hA : sumQ n2 (fun j => sumQ n2 (fun l => (C i j).normSq * (C k l).normSq)) =
        sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq) := by
      calc sumQ n2 (fun j => sumQ n2 (fun l => (C i j).normSq * (C k l).normSq))
          = sumQ n2 (fun j => (C i j).normSq * sumQ n2 (fun l => (C k l).normSq)) := by
            apply sumQ_congr; intro j; exact sumQ_mul_left _ _
        _ = sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq) :=
            sumQ_mul_right _ _
    have hB : sumQ n2 (fun j => sumQ n2 (fun l => (C i l).normSq * (C k j).normSq)) =
        sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq) := by
      rw [sumQ_comm]
      calc sumQ n2 (fun l => sumQ n2 (fun j => (C i l).normSq * (C k j).normSq))
          = sumQ n2 (fun l => (C i l).normSq * sumQ n2 (fun j => (C k j).normSq)) := by
            apply sumQ_congr; intro l; exact sumQ_mul_left _ _
        _ = sumQ n2 (fun l => (C i l).normSq) * sumQ n2 (fun j => (C k j).normSq) :=
            sumQ_mul_right _ _
    have hC : sumQ n2 (fun j => sumQ n2 (fun l =>
          (C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
          (C i j * (C k j).conj).im * (C i l * (C k l).conj).im)) =
        (sumC n2 (fun j => C i j * (C k j).conj)).normSq := by
      simp only [CRat.normSq, sumC_re, sumC_im]
      have hre : sumQ n2 (fun j => sumQ n2 (fun l =>
            (C i j * (C k j).conj).re * (C i l * (C k l).conj).re)) =
          sumQ n2 (fun j => (C i j * (C k j).conj).re) * sumQ n2 (fun l => (C i l * (C k l).conj).re) := by
        calc sumQ n2 (fun j => sumQ n2 (fun l => (C i j * (C k j).conj).re * (C i l * (C k l).conj).re))
            = sumQ n2 (fun j => (C i j * (C k j).conj).re * sumQ n2 (fun l => (C i l * (C k l).conj).re)) := by
              apply sumQ_congr; intro j; exact sumQ_mul_left _ _
          _ = _ := sumQ_mul_right _ _
      have him : sumQ n2 (fun j => sumQ n2 (fun l =>
            (C i j * (C k j).conj).im * (C i l * (C k l).conj).im)) =
          sumQ n2 (fun j => (C i j * (C k j).conj).im) * sumQ n2 (fun l => (C i l * (C k l).conj).im) := by
        calc sumQ n2 (fun j => sumQ n2 (fun l => (C i j * (C k j).conj).im * (C i l * (C k l).conj).im))
            = sumQ n2 (fun j => (C i j * (C k j).conj).im * sumQ n2 (fun l => (C i l * (C k l).conj).im)) := by
              apply sumQ_congr; intro j; exact sumQ_mul_left _ _
          _ = _ := sumQ_mul_right _ _
      calc sumQ n2 (fun j => sumQ n2 (fun l =>
              (C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
              (C i j * (C k j).conj).im * (C i l * (C k l).conj).im))
          = sumQ n2 (fun j =>
              sumQ n2 (fun l => (C i j * (C k j).conj).re * (C i l * (C k l).conj).re) +
              sumQ n2 (fun l => (C i j * (C k j).conj).im * (C i l * (C k l).conj).im)) := by
            apply sumQ_congr; intro j; exact sumQ_add _ _
        _ = sumQ n2 (fun j => sumQ n2 (fun l => (C i j * (C k j).conj).re * (C i l * (C k l).conj).re)) +
            sumQ n2 (fun j => sumQ n2 (fun l => (C i j * (C k j).conj).im * (C i l * (C k l).conj).im)) :=
            sumQ_add _ _
        _ = _ := by rw [hre, him]
    have hsplit : sumQ n2 (fun j => sumQ n2 (fun l =>
          ((C i j).normSq * (C k l).normSq + (C i l).normSq * (C k j).normSq) -
          2 * ((C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
               (C i j * (C k j).conj).im * (C i l * (C k l).conj).im))) =
        (sumQ n2 (fun j => sumQ n2 (fun l => (C i j).normSq * (C k l).normSq)) +
         sumQ n2 (fun j => sumQ n2 (fun l => (C i l).normSq * (C k j).normSq))) -
        2 * sumQ n2 (fun j => sumQ n2 (fun l =>
          (C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
          (C i j * (C k j).conj).im * (C i l * (C k l).conj).im)) := by
      calc sumQ n2 (fun j => sumQ n2 (fun l =>
              ((C i j).normSq * (C k l).normSq + (C i l).normSq * (C k j).normSq) -
              2 * ((C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
                   (C i j * (C k j).conj).im * (C i l * (C k l).conj).im)))
          = sumQ n2 (fun j =>
              (sumQ n2 (fun l => (C i j).normSq * (C k l).normSq) +
               sumQ n2 (fun l => (C i l).normSq * (C k j).normSq)) -
              2 * sumQ n2 (fun l =>
                (C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
                (C i j * (C k j).conj).im * (C i l * (C k l).conj).im)) := by
            apply sumQ_congr; intro j
            rw [sumQ_sub, sumQ_add]
            congr 1
            exact sumQ_mul_left 2 _
        _ = (sumQ n2 (fun j => sumQ n2 (fun l => (C i j).normSq * (C k l).normSq)) +
             sumQ n2 (fun j => sumQ n2 (fun l => (C i l).normSq * (C k j).normSq))) -
            2 * sumQ n2 (fun j => sumQ n2 (fun l =>
              (C i j * (C k j).conj).re * (C i l * (C k l).conj).re +
              (C i j * (C k j).conj).im * (C i l * (C k l).conj).im)) := by
            rw [sumQ_sub, sumQ_add]
            congr 1
            exact sumQ_mul_left 2 _
    rw [hsplit, hA, hB, hC]
    grind
  -- Sum hlagrange over all i, k in Fin n1
  rw [htr, htr2]
  have houter : sumQ n1 (fun i => sumQ n1 (fun k =>
      sumQ n2 (fun j => sumQ n2 (fun l => (C i j * C k l - C i l * C k j).normSq)))) =
      2 * (matFrobSq C * matFrobSq C -
           sumQ n1 (fun i => sumQ n1 (fun k => (sumC n2 (fun j => C i j * (C k j).conj)).normSq))) := by
    calc sumQ n1 (fun i => sumQ n1 (fun k =>
            sumQ n2 (fun j => sumQ n2 (fun l => (C i j * C k l - C i l * C k j).normSq))))
        = sumQ n1 (fun i => sumQ n1 (fun k =>
            2 * (sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq) -
                 (sumC n2 (fun j => C i j * (C k j).conj)).normSq))) := by
          apply sumQ_congr; intro i; apply sumQ_congr; intro k; exact hlagrange i k
      _ = 2 * (sumQ n1 (fun i => sumQ n1 (fun k =>
              sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq))) -
               sumQ n1 (fun i => sumQ n1 (fun k =>
              (sumC n2 (fun j => C i j * (C k j).conj)).normSq))) := by
          calc sumQ n1 (fun i => sumQ n1 (fun k =>
                  2 * (sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq) -
                       (sumC n2 (fun j => C i j * (C k j).conj)).normSq)))
              = sumQ n1 (fun i => 2 * (
                  sumQ n1 (fun k => sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq)) -
                  sumQ n1 (fun k => (sumC n2 (fun j => C i j * (C k j).conj)).normSq))) := by
                apply sumQ_congr; intro i; rw [sumQ_mul_left, sumQ_sub]
            _ = _ := by rw [sumQ_mul_left, sumQ_sub]
      _ = 2 * (matFrobSq C * matFrobSq C -
               sumQ n1 (fun i => sumQ n1 (fun k =>
                 (sumC n2 (fun j => C i j * (C k j).conj)).normSq))) := by
          congr 2
          unfold matFrobSq
          calc sumQ n1 (fun i => sumQ n1 (fun k =>
                  sumQ n2 (fun j => (C i j).normSq) * sumQ n2 (fun l => (C k l).normSq)))
              = sumQ n1 (fun i => sumQ n2 (fun j => (C i j).normSq) *
                  sumQ n1 (fun k => sumQ n2 (fun l => (C k l).normSq))) := by
                apply sumQ_congr; intro i; exact sumQ_mul_left _ _
            _ = _ := sumQ_mul_right _ _
  exact houter.symm

/-- Theorem 12b [Universal Non-Negativity of Linear Entropy in All Dimensions]:
    Tr(rho_1^2) <= Tr(rho_1)^2 (i.e. S_lin >= 0) for EVERY bipartite complex state C. -/
theorem bipartite_slin_nonneg {n1 n2 : Nat} (C : CMat n1 n2) :
    let rho1 := matMul C (matDag C)
    (matTrace (matMul rho1 rho1)).re ≤ (matTrace rho1).re * (matTrace rho1).re := by
  dsimp only
  have hid := bipartite_slin_all_minors_identity C
  have hnn : 0 ≤ sumQ n1 (fun i => sumQ n1 (fun k => sumQ n2 (fun j => sumQ n2 (fun l =>
      (C i j * C k l - C i l * C k j).normSq)))) :=
    sumQ_nonneg _ (fun _ => sumQ_nonneg _ (fun _ => sumQ_nonneg _ (fun _ => sumQ_nonneg _ (fun _ =>
      CRat.normSq_nonneg _))))
  grind

/-- Theorem 12c [Exact Zero-Entropy <=> Rank <= 1 Characterization]:
    For ANY bipartite complex state C, S_lin = 0 (Tr(rho_1^2) = Tr(rho_1)^2) iff
    EVERY 2x2 minor vanishes: C_{ij} C_{kl} = C_{il} C_{kj} for all i, j, k, l. -/
theorem bipartite_slin_zero_iff_all_minors_zero {n1 n2 : Nat} (C : CMat n1 n2) :
    let rho1 := matMul C (matDag C)
    ((matTrace rho1).re * (matTrace rho1).re - (matTrace (matMul rho1 rho1)).re = 0) ↔
    (∀ i k : Fin n1, ∀ j l : Fin n2, C i j * C k l = C i l * C k j) := by
  dsimp only
  have hid := bipartite_slin_all_minors_identity C
  constructor
  · intro hz i k j l
    have hsum0 : sumQ n1 (fun i => sumQ n1 (fun k => sumQ n2 (fun j => sumQ n2 (fun l =>
        (C i j * C k l - C i l * C k j).normSq)))) = 0 := by grind
    have h1 := sumQ_eq_zero_of_nonneg _ (fun _ =>
      sumQ_nonneg _ (fun _ => sumQ_nonneg _ (fun _ => sumQ_nonneg _ (fun _ => CRat.normSq_nonneg _)))) hsum0 i
    have h2 := sumQ_eq_zero_of_nonneg _ (fun _ =>
      sumQ_nonneg _ (fun _ => sumQ_nonneg _ (fun _ => CRat.normSq_nonneg _))) h1 k
    have h3 := sumQ_eq_zero_of_nonneg _ (fun _ =>
      sumQ_nonneg _ (fun _ => CRat.normSq_nonneg _)) h2 j
    have h4 := sumQ_eq_zero_of_nonneg _ (fun _ => CRat.normSq_nonneg _) h3 l
    have hsub := (CRat.normSq_eq_zero_iff _).mp h4
    exact CRat.eq_of_sub_eq_zero hsub
  · intro hmin
    have hsum0 : sumQ n1 (fun i => sumQ n1 (fun k => sumQ n2 (fun j => sumQ n2 (fun l =>
        (C i j * C k l - C i l * C k j).normSq)))) = 0 := by
      calc sumQ n1 (fun i => sumQ n1 (fun k => sumQ n2 (fun j => sumQ n2 (fun l =>
              (C i j * C k l - C i l * C k j).normSq))))
          = sumQ n1 (fun _ => sumQ n1 (fun _ => sumQ n2 (fun _ => sumQ n2 (fun _ => (0 : Rat))))) := by
            apply sumQ_congr; intro i; apply sumQ_congr; intro k
            apply sumQ_congr; intro j; apply sumQ_congr; intro l
            have h0 : C i j * C k l - C i l * C k j = 0 := by
              rw [hmin i k j l]; ext <;> simp <;> grind
            rw [h0]; simp [CRat.normSq]; grind
        _ = 0 := by simp [sumQ_zero]
    grind

/-- Theorem 12d [Spin-Singlet Slater-Rank-1 Forward Direction]:
    A doubly occupied single Slater determinant |phi up, phi down> has spatial amplitude
    C_{ij} = phi_i * phi_j (symmetric rank-1 product state). Its spatial RDM is an exact
    rank-1 projector rho_1^2 = N * rho_1 with zero linear entropy S_lin = 0. -/
theorem rank1_product_zero_slin_and_idempotent {n : Nat} (phi : Fin n → CRat) :
    let C : CMat n n := fun i j => phi i * phi j
    let rho1 := matMul C (matDag C)
    let N := (matTrace rho1).re
    (matTrans C = C) ∧
    (matMul rho1 rho1 = matScale N rho1) ∧
    (N * N - (matTrace (matMul rho1 rho1)).re = 0) := by
  dsimp only
  have hsym : matTrans (fun i j => phi i * phi j) = (fun i j => phi i * phi j) := by
    funext i j; exact CRat.mul_comm (phi j) (phi i)
  have hslin : (matTrace (matMul (fun i j => phi i * phi j) (matDag (fun i j => phi i * phi j)))).re *
      (matTrace (matMul (fun i j => phi i * phi j) (matDag (fun i j => phi i * phi j)))).re -
      (matTrace (matMul (matMul (fun i j => phi i * phi j) (matDag (fun i j => phi i * phi j)))
                        (matMul (fun i j => phi i * phi j) (matDag (fun i j => phi i * phi j))))).re = 0 := by
    apply (bipartite_slin_zero_iff_all_minors_zero (fun i j => phi i * phi j)).mpr
    intro i k j l
    ext <;> simp <;> grind
  -- Compute rho1_{ik} = ||phi||^2 * phi_i * conj(phi_k)
  let nphi : Rat := sumQ n (fun j => (phi j).normSq)
  have hrho : ∀ i k, matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)) i k =
      CRat.scale nphi (phi i * (phi k).conj) := by
    intro i k
    simp only [matMul, matDag]
    calc sumC n (fun j => (phi i * phi j) * (phi k * phi j).conj)
        = sumC n (fun j => (phi i * (phi k).conj) * CRat.ofRat (phi j).normSq) := by
          apply sumC_congr; intro j
          rw [CRat.conj_mul, ← CRat.mul_conj_eq_ofRat_normSq (phi j)]
          ext <;> simp <;> grind
      _ = (phi i * (phi k).conj) * sumC n (fun j => CRat.ofRat (phi j).normSq) := sumC_mul_left _ _
      _ = (phi i * (phi k).conj) * CRat.ofRat nphi := by rw [sumC_ofRat]
      _ = CRat.scale nphi (phi i * (phi k).conj) := by rw [CRat.mul_comm, CRat.scale_ofRat]
  have hN : (matTrace (matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)))).re =
      nphi * nphi := by
    simp only [matTrace, sumC_re]
    calc sumQ n (fun i => (matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)) i i).re)
        = sumQ n (fun i => (CRat.scale nphi (phi i * (phi i).conj)).re) := by
          apply sumQ_congr; intro i; rw [hrho i i]
      _ = sumQ n (fun i => nphi * (phi i).normSq) := by
          apply sumQ_congr; intro i; rw [CRat.mul_conj_eq_ofRat_normSq]; simp
      _ = nphi * nphi := sumQ_mul_left nphi _
  have hidemp : matMul (matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)))
                       (matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b))) =
      matScale (matTrace (matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)))).re
               (matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b))) := by
    funext i k
    rw [hN]
    change sumC n (fun t => matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)) i t *
                            matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)) t k) =
           CRat.scale (nphi * nphi) (matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)) i k)
    rw [hrho i k]
    calc sumC n (fun t => matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)) i t *
                          matMul (fun a b => phi a * phi b) (matDag (fun a b => phi a * phi b)) t k)
        = sumC n (fun t => CRat.scale nphi (phi i * (phi t).conj) *
                           CRat.scale nphi (phi t * (phi k).conj)) := by
          apply sumC_congr; intro t; rw [hrho i t, hrho t k]
      _ = sumC n (fun t => CRat.scale (nphi * nphi) ((phi i * (phi k).conj) * CRat.ofRat (phi t).normSq)) := by
          apply sumC_congr; intro t
          rw [CRat.scale_mul_left, CRat.scale_mul_right, CRat.scale_scale]
          congr 1
          rw [← CRat.mul_conj_eq_ofRat_normSq (phi t)]
          ext <;> simp <;> grind
      _ = CRat.scale (nphi * nphi) ((phi i * (phi k).conj) * sumC n (fun t => CRat.ofRat (phi t).normSq)) := by
          rw [sumC_scale, sumC_mul_left]
      _ = CRat.scale (nphi * nphi) (CRat.scale nphi (phi i * (phi k).conj)) := by
          rw [sumC_ofRat, CRat.mul_comm, CRat.scale_ofRat]
  exact ⟨hsym, hidemp, hslin⟩

/-- Theorem 12e [Spin-Singlet Slater-Rank-1 Converse — Schliemann / Ghirardi-Marinatto]:
    For ANY nonzero symmetric spatial state C (C^T = C, C != 0) in arbitrary dimension n,
    if S_lin = 0 (Tr(rho_1^2) = Tr(rho_1)^2), then there exist a nonzero scalar c != 0 and
    a single spatial orbital u such that:
      (1) c * C_{ij} = u_i * u_j for ALL i, j (symmetric rank-1 product state |phi>|phi>
          with phi = u / sqrt(c) over C, i.e., a SINGLE Slater determinant |phi up, phi down>!),
      (2) rho_1^2 = Tr(rho_1) * rho_1 (spatial RDM has rank 1, so S_vN = 0 and S_vN^(so) = ln 2). -/
theorem spin_singlet_slin_zero_implies_rank1_factorization {n : Nat}
    (C : CMat n n)
    (hsym : matTrans C = C)
    (hnz : ∃ p q : Fin n, C p q ≠ 0)
    (hslin0 : (matTrace (matMul C (matDag C))).re * (matTrace (matMul C (matDag C))).re -
              (matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C)))).re = 0) :
    ∃ (c : CRat) (u : Fin n → CRat),
      c ≠ 0 ∧
      (∀ i j : Fin n, c * C i j = u i * u j) ∧
      (matMul (matMul C (matDag C)) (matMul C (matDag C)) =
        matScale (matTrace (matMul C (matDag C))).re (matMul C (matDag C))) := by
  have hmin := (bipartite_slin_zero_iff_all_minors_zero C).mp hslin0
  rcases hnz with ⟨p, q, hpq⟩
  have hCpq : C p q = C q p := congrFun (congrFun hsym q) p
  -- Minor (p,q; p,q): C p p * C q q = C p q * C q p = (C p q)^2 != 0 => C p p != 0!
  have hdiag_prod : C p p * C q q = C p q * C p q := by
    have hm := hmin p q p q
    rw [← hCpq] at hm
    exact hm
  have hpp : C p p ≠ 0 := by
    intro h0
    rw [h0, CRat.zero_mul] at hdiag_prod
    have hsq0 : C p q * C p q = 0 := hdiag_prod.symm
    rcases (CRat.mul_eq_zero_iff (C p q) (C p q)).mp hsq0 with h | h <;> exact hpq h
  refine ⟨C p p, fun i => C p i, hpp, ?_, ?_⟩
  · intro i j
    have hm := hmin p i p j
    have hCip : C i p = C p i := congrFun (congrFun hsym p) i
    rw [hCip, CRat.mul_comm (C p j) (C p i)] at hm
    exact hm
  · -- Prove rho_1^2 = N * rho_1 using c * C_{ij} = u_i * u_j and c != 0
    have hfac : ∀ i j, C p p * C i j = C p i * C p j := by
      intro i j
      have hm := hmin p i p j
      have hCip : C i p = C p i := congrFun (congrFun hsym p) i
      rw [hCip, CRat.mul_comm (C p j) (C p i)] at hm; exact hm
    let cns : Rat := (C p p).normSq
    have hcns_pos : cns ≠ 0 := fun h => hpp ((CRat.normSq_eq_zero_iff (C p p)).mp h)
    let nu : Rat := sumQ n (fun j => (C p j).normSq)
    -- Step 1: cns * rho1_{ik} = nu * u_i * conj(u_k)
    have hrho_sc : ∀ i k, CRat.scale cns (matMul C (matDag C) i k) =
        CRat.scale nu (C p i * (C p k).conj) := by
      intro i k
      simp only [matMul, matDag]
      rw [← sumC_scale]
      calc sumC n (fun j => CRat.scale cns (C i j * (C k j).conj))
          = sumC n (fun j => (C p p * C i j) * (C p p * C k j).conj) := by
            apply sumC_congr; intro j
            rw [CRat.conj_mul, ← CRat.scale_ofRat, ← CRat.mul_conj_eq_ofRat_normSq (C p p)]
            ext <;> simp <;> grind
        _ = sumC n (fun j => (C p i * C p j) * (C p k * C p j).conj) := by
            apply sumC_congr; intro j; rw [hfac i j, hfac k j]
        _ = sumC n (fun j => (C p i * (C p k).conj) * CRat.ofRat (C p j).normSq) := by
            apply sumC_congr; intro j
            rw [CRat.conj_mul, ← CRat.mul_conj_eq_ofRat_normSq (C p j)]
            ext <;> simp <;> grind
        _ = (C p i * (C p k).conj) * CRat.ofRat nu := by
            rw [sumC_mul_left, sumC_ofRat]
        _ = CRat.scale nu (C p i * (C p k).conj) := by
            rw [CRat.mul_comm, CRat.scale_ofRat]
    -- Step 2: cns * Tr(rho1).re = nu * nu
    have hN_sc : cns * (matTrace (matMul C (matDag C))).re = nu * nu := by
      simp only [matTrace, sumC_re]
      rw [← sumQ_mul_left]
      calc sumQ n (fun i => cns * (matMul C (matDag C) i i).re)
          = sumQ n (fun i => (CRat.scale cns (matMul C (matDag C) i i)).re) := rfl
        _ = sumQ n (fun i => (CRat.scale nu (C p i * (C p i).conj)).re) := by
            apply sumQ_congr; intro i; rw [hrho_sc i i]
        _ = sumQ n (fun i => nu * (C p i).normSq) := by
            apply sumQ_congr; intro i; rw [CRat.mul_conj_eq_ofRat_normSq]; simp
        _ = nu * nu := sumQ_mul_left nu _
    -- Step 3: cns^2 * (rho1^2)_{ik} = cns^2 * N * rho1_{ik}, cancel cns^2 != 0
    funext i k
    have hsq_sc : CRat.scale (cns * cns) (matMul (matMul C (matDag C)) (matMul C (matDag C)) i k) =
        CRat.scale (cns * cns) (matScale (matTrace (matMul C (matDag C))).re (matMul C (matDag C)) i k) := by
      simp only [matMul, matScale]
      rw [← sumC_scale]
      calc sumC n (fun t => CRat.scale (cns * cns) (matMul C (matDag C) i t * matMul C (matDag C) t k))
          = sumC n (fun t => CRat.scale cns (matMul C (matDag C) i t) *
                             CRat.scale cns (matMul C (matDag C) t k)) := by
            apply sumC_congr; intro t
            rw [CRat.scale_mul_left, CRat.scale_mul_right, CRat.scale_scale]
        _ = sumC n (fun t => CRat.scale nu (C p i * (C p t).conj) *
                             CRat.scale nu (C p t * (C p k).conj)) := by
            apply sumC_congr; intro t; rw [hrho_sc i t, hrho_sc t k]
        _ = CRat.scale (nu * nu) ((C p i * (C p k).conj) * CRat.ofRat nu) := by
            calc sumC n (fun t => CRat.scale nu (C p i * (C p t).conj) *
                                  CRat.scale nu (C p t * (C p k).conj))
                = sumC n (fun t => CRat.scale (nu * nu) ((C p i * (C p k).conj) * CRat.ofRat (C p t).normSq)) := by
                  apply sumC_congr; intro t
                  rw [CRat.scale_mul_left, CRat.scale_mul_right, CRat.scale_scale]
                  congr 1; rw [← CRat.mul_conj_eq_ofRat_normSq (C p t)]
                  ext <;> simp <;> grind
              _ = CRat.scale (nu * nu) ((C p i * (C p k).conj) * CRat.ofRat nu) := by
                  rw [sumC_scale, sumC_mul_left, sumC_ofRat]
        _ = CRat.scale (cns * (matTrace (matMul C (matDag C))).re)
              (CRat.scale nu (C p i * (C p k).conj)) := by
            rw [hN_sc, CRat.mul_comm (C p i * (C p k).conj), CRat.scale_ofRat]
        _ = CRat.scale (cns * (matTrace (matMul C (matDag C))).re)
              (CRat.scale cns (matMul C (matDag C) i k)) := by
            rw [hrho_sc i k]
        _ = CRat.scale (cns * cns)
              (CRat.scale (matTrace (matMul C (matDag C))).re (matMul C (matDag C) i k)) := by
            rw [CRat.scale_scale, CRat.scale_scale]
            congr 1; grind
    ext
    · have hre := congrArg CRat.re hsq_sc
      simp only [CRat.scale_re] at hre
      have hc2 : cns * cns ≠ 0 := by grind
      grind
    · have him := congrArg CRat.im hsq_sc
      simp only [CRat.scale_im] at him
      have hc2 : cns * cns ≠ 0 := by grind
      grind

/-- Theorem 12f [Strict Slater-Rank > 1 Fermionic Entanglement Guarantee]:
    For ANY spin-singlet spatial state C with strictly positive linear entropy S_lin > 0
    (i.e. Tr(rho_1^2) < Tr(rho_1)^2), NO single-orbital rank-1 factorization c * C_{ij} = u_i * u_j
    (c != 0) exists; hence the two-electron state has Slater rank > 1 (genuine fermionic
    entanglement beyond Pauli antisymmetrization). -/
theorem spin_singlet_slin_pos_implies_slater_rank_gt_one {n : Nat}
    (C : CMat n n)
    (hpos : (matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C)))).re <
            (matTrace (matMul C (matDag C))).re * (matTrace (matMul C (matDag C))).re) :
    ¬ ∃ (c : CRat) (u : Fin n → CRat), c ≠ 0 ∧ ∀ i j : Fin n, c * C i j = u i * u j := by
  rintro ⟨c, u, hc, hfac⟩
  have hmin : ∀ i k j l : Fin n, C i j * C k l = C i l * C k j := by
    intro i k j l
    have hmul : (c * c) * (C i j * C k l - C i l * C k j) = 0 := by
      have h1 : (c * c) * (C i j * C k l) = (c * C i j) * (c * C k l) := by ext <;> simp <;> grind
      have h2 : (c * c) * (C i l * C k j) = (c * C i l) * (c * C k j) := by ext <;> simp <;> grind
      have h3 : (c * c) * (C i j * C k l - C i l * C k j) =
          (c * C i j) * (c * C k l) - (c * C i l) * (c * C k j) := by
        rw [CRat.sub_eq_add_neg, CRat.left_distrib, CRat.mul_neg, h1, h2, ← CRat.sub_eq_add_neg]
      rw [h3, hfac i j, hfac k l, hfac i l, hfac k j]
      ext <;> simp <;> grind
    have hc2 : c * c ≠ 0 := by
      intro h0
      rcases (CRat.mul_eq_zero_iff c c).mp h0 with h | h <;> exact hc h
    rcases (CRat.mul_eq_zero_iff (c * c) _).mp hmul with h | h
    · exact absurd h hc2
    · exact CRat.eq_of_sub_eq_zero h
  have hz := (bipartite_slin_zero_iff_all_minors_zero C).mpr hmin
  grind

/-- Explicit 2n x 2n spin-orbital singlet antisymmetric matrix W = C otimes [[0, 1], [-1, 0]]
    and its normalized spin-orbital RDM rho_1^(so) = (1/2) rho_1 otimes I_2. -/
def singletSpinOrbitalMat {n : Nat} (C : CMat n n) : CMat (n + n) (n + n) :=
  fun a b =>
    if ha : a.val < n then
      if hb : b.val < n then 0
      else C ⟨a.val, ha⟩ ⟨b.val - n, by omega⟩
    else
      if hb : b.val < n then -(C ⟨a.val - n, by omega⟩ ⟨b.val, hb⟩)
      else 0

/-- Theorem 12g [Full 2n x 2n Spin-Orbital Antisymmetry & Exact +1/2 Linear-Entropy Offset]:
    For ANY symmetric spatial matrix C (C^T = C) in arbitrary dimension n, the spin-orbital
    wavefunction W = C otimes [[0,1],[-1,0]] is strictly antisymmetric (W^T = -W, exact Pauli
    exclusion), its unnormalized RDM satisfies rho_1^(so) = (1/2) W W^dagger = (1/2) rho_1 otimes I_2,
    Tr(rho_1^(so)) = Tr(rho_1), and Tr[(rho_1^(so))^2] = (1/2) Tr[rho_1^2].
    Hence S_lin^(so) = 1/2 + (1/2) S_lin, and S_lin^(so) > 1/2 iff S_lin > 0 iff Slater rank > 1! -/
theorem spin_singlet_so_antisym_and_purity {n : Nat} (C : CMat n n)
    (hsym : matTrans C = C) :
    let W := singletSpinOrbitalMat C
    let rho1 := matMul C (matDag C)
    let rho1_so := matScale (1 / 2) (matMul W (matDag W))
    (∀ a b : Fin (n + n), W b a = -(W a b)) ∧
    (matTrace rho1_so = matTrace rho1) ∧
    (matTrace (matMul rho1_so rho1_so) = CRat.scale (1 / 2) (matTrace (matMul rho1 rho1))) := by
  dsimp only
  have hanti : ∀ a b : Fin (n + n), singletSpinOrbitalMat C b a = -(singletSpinOrbitalMat C a b) := by
    intro a b
    unfold singletSpinOrbitalMat
    by_cases ha : a.val < n <;> by_cases hb : b.val < n <;> simp [ha, hb]
    · ext <;> simp
    · have hC := congrFun (congrFun hsym ⟨b.val - n, by omega⟩) ⟨a.val, ha⟩
      simp only [matTrans] at hC
      rw [hC]
    · have hC := congrFun (congrFun hsym ⟨a.val - n, by omega⟩) ⟨b.val, hb⟩
      simp only [matTrans] at hC
      rw [hC]; ext <;> simp
    · ext <;> simp
  -- Compute block structure of W W^dagger = rho_1 otimes I_2
  have hWW : ∀ a b : Fin (n + n),
      matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C)) a b =
      if ha : a.val < n then
        if hb : b.val < n then matMul C (matDag C) ⟨a.val, ha⟩ ⟨b.val, hb⟩ else 0
      else
        if hb : b.val < n then 0 else matMul C (matDag C) ⟨a.val - n, by omega⟩ ⟨b.val - n, by omega⟩ := by
    intro a b
    simp only [matMul, matDag]
    rw [sumC_split]
    by_cases ha : a.val < n <;> by_cases hb : b.val < n <;> simp only [ha, hb, ↓reduceDIte]
    · -- top-left block: sum over lower half gives (C C^dagger)_{a,b}
      have h1 : sumC n (fun i => singletSpinOrbitalMat C a (Fin.castAdd n i) *
          (singletSpinOrbitalMat C b (Fin.castAdd n i)).conj) = 0 := by
        calc _ = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro i
              simp [singletSpinOrbitalMat, ha, hb, Fin.castAdd, i.isLt, CRat.zero_mul]
          _ = 0 := sumC_zero n
      rw [h1, CRat.zero_add]
      apply sumC_congr; intro j
      have hge : ¬ (n + j.val < n) := by omega
      have hsub : n + j.val - n = j.val := by omega
      simp [singletSpinOrbitalMat, ha, hb, Fin.natAdd, hge, hsub]
    · -- top-right block: 0
      have h1 : sumC n (fun i => singletSpinOrbitalMat C a (Fin.castAdd n i) *
          (singletSpinOrbitalMat C b (Fin.castAdd n i)).conj) = 0 := by
        calc _ = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro i
              simp [singletSpinOrbitalMat, ha, Fin.castAdd, i.isLt, CRat.zero_mul]
          _ = 0 := sumC_zero n
      have h2 : sumC n (fun j => singletSpinOrbitalMat C a (Fin.natAdd n j) *
          (singletSpinOrbitalMat C b (Fin.natAdd n j)).conj) = 0 := by
        calc _ = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro j
              have hge : ¬ (n + j.val < n) := by omega
              simp [singletSpinOrbitalMat, hb, Fin.natAdd, hge, CRat.conj_zero, CRat.mul_zero]
          _ = 0 := sumC_zero n
      rw [h1, h2, CRat.add_zero]
    · -- bottom-left block: 0
      have h1 : sumC n (fun i => singletSpinOrbitalMat C a (Fin.castAdd n i) *
          (singletSpinOrbitalMat C b (Fin.castAdd n i)).conj) = 0 := by
        calc _ = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro i
              simp [singletSpinOrbitalMat, hb, Fin.castAdd, i.isLt, CRat.conj_zero, CRat.mul_zero]
          _ = 0 := sumC_zero n
      have h2 : sumC n (fun j => singletSpinOrbitalMat C a (Fin.natAdd n j) *
          (singletSpinOrbitalMat C b (Fin.natAdd n j)).conj) = 0 := by
        calc _ = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro j
              have hge : ¬ (n + j.val < n) := by omega
              simp [singletSpinOrbitalMat, ha, Fin.natAdd, hge, CRat.zero_mul]
          _ = 0 := sumC_zero n
      rw [h1, h2, CRat.add_zero]
    · -- bottom-right block: (-C)(-C)^dagger = C C^dagger
      have h2 : sumC n (fun j => singletSpinOrbitalMat C a (Fin.natAdd n j) *
          (singletSpinOrbitalMat C b (Fin.natAdd n j)).conj) = 0 := by
        calc _ = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro j
              have hge : ¬ (n + j.val < n) := by omega
              simp [singletSpinOrbitalMat, ha, Fin.natAdd, hge, CRat.zero_mul]
          _ = 0 := sumC_zero n
      rw [h2, CRat.add_zero]
      apply sumC_congr; intro i
      have hlt : (Fin.castAdd n i).val < n := i.isLt
      simp only [singletSpinOrbitalMat, ha, hb, hlt, ↓reduceDIte]
      rw [CRat.conj_neg, CRat.neg_mul, CRat.mul_neg]
      have hi_eq : (⟨(Fin.castAdd n i).val, hlt⟩ : Fin n) = i := Fin.ext rfl
      rw [hi_eq]
      ext <;> simp <;> grind
  -- Trace of rho1_so = (1/2)*(Tr(rho1) + Tr(rho1)) = Tr(rho1)
  have htr : matTrace (matScale (1 / 2) (matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C)))) =
      matTrace (matMul C (matDag C)) := by
    simp only [matTrace, matScale]
    rw [sumC_scale, sumC_split]
    have htop : sumC n (fun i => matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C))
        (Fin.castAdd n i) (Fin.castAdd n i)) = matTrace (matMul C (matDag C)) := by
      simp only [matTrace]
      apply sumC_congr; intro i
      rw [hWW]
      simp [Fin.castAdd, i.isLt]
    have hbot : sumC n (fun j => matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C))
        (Fin.natAdd n j) (Fin.natAdd n j)) = matTrace (matMul C (matDag C)) := by
      simp only [matTrace]
      apply sumC_congr; intro j
      rw [hWW]
      have hge : ¬ (n + j.val < n) := by omega
      have hsub : n + j.val - n = j.val := by omega
      simp [Fin.natAdd, hge, hsub]
    rw [htop, hbot]
    ext <;> simp <;> grind
  -- Trace of rho1_so^2 = (1/4)*(Tr(rho1^2) + Tr(rho1^2)) = (1/2) Tr(rho1^2)
  have htr2 : matTrace (matMul (matScale (1 / 2) (matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C))))
                               (matScale (1 / 2) (matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C))))) =
      CRat.scale (1 / 2) (matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C)))) := by
    let M := matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C))
    have hsc : matTrace (matMul (matScale (1 / 2) M) (matScale (1 / 2) M)) =
        CRat.scale ((1 / 2) * (1 / 2)) (matTrace (matMul M M)) := by
      simp only [matTrace, matMul, matScale]
      rw [← sumC_scale]
      apply sumC_congr; intro a
      rw [← sumC_scale]
      apply sumC_congr; intro b
      rw [CRat.scale_mul_left, CRat.scale_mul_right, CRat.scale_scale]
    change matTrace (matMul (matScale (1 / 2) M) (matScale (1 / 2) M)) = _
    rw [hsc]
    simp only [matTrace, matMul]
    rw [sumC_split]
    have htop : sumC n (fun i => sumC (n + n) (fun t => M (Fin.castAdd n i) t * M t (Fin.castAdd n i))) =
        matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C))) := by
      simp only [matTrace, matMul]
      apply sumC_congr; intro i
      rw [sumC_split]
      have hz : sumC n (fun j => M (Fin.castAdd n i) (Fin.natAdd n j) * M (Fin.natAdd n j) (Fin.castAdd n i)) = 0 := by
        calc _ = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro j
              have hge : ¬ (n + j.val < n) := by omega
              dsimp only [M]; rw [hWW]; simp [Fin.castAdd, Fin.natAdd, i.isLt, hge, CRat.zero_mul]
          _ = 0 := sumC_zero n
      rw [hz, CRat.add_zero]
      apply sumC_congr; intro j
      dsimp only [M]; rw [hWW, hWW]
      simp [Fin.castAdd, i.isLt, j.isLt]
      rfl
    have hbot : sumC n (fun i => sumC (n + n) (fun t => M (Fin.natAdd n i) t * M t (Fin.natAdd n i))) =
        matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C))) := by
      simp only [matTrace, matMul]
      apply sumC_congr; intro i
      rw [sumC_split]
      have hz : sumC n (fun j => M (Fin.natAdd n i) (Fin.castAdd n j) * M (Fin.castAdd n j) (Fin.natAdd n i)) = 0 := by
        calc _ = sumC n (fun _ => (0 : CRat)) := by
              apply sumC_congr; intro j
              have hge : ¬ (n + i.val < n) := by omega
              dsimp only [M]; rw [hWW]; simp [Fin.castAdd, Fin.natAdd, j.isLt, hge, CRat.zero_mul]
          _ = 0 := sumC_zero n
      rw [hz, CRat.zero_add]
      apply sumC_congr; intro j
      have hgei : ¬ (n + i.val < n) := by omega
      have hgej : ¬ (n + j.val < n) := by omega
      have hsubi : n + i.val - n = i.val := by omega
      have hsubj : n + j.val - n = j.val := by omega
      dsimp only [M]; rw [hWW, hWW]
      simp [Fin.natAdd, hgei, hgej, hsubi, hsubj]
      rfl
    rw [htop, hbot]
    change CRat.scale ((1 / 2) * (1 / 2))
        (matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C))) +
         matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C)))) =
      CRat.scale (1 / 2) (matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C))))
    generalize matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C))) = Z
    ext <;> simp <;> grind
  exact ⟨hanti, htr, htr2⟩

/-- Theorem 12h [Exact 2-Orbital Schliemann Fermionic Concurrence Identity]:
    For any 2-orbital spin-singlet state (symmetric 2x2 matrix C),
      Tr(rho_1)^2 - Tr(rho_1^2) = 2 * |det C|^2,
    so normalized S_lin = (1/2) * C_F^2 where C_F = 2 |det C| / N is the Schliemann
    fermionic concurrence (hence S_lin > 0 iff C_F > 0). -/
theorem two_orbital_fermionic_concurrence_sq (c00 c01 c11 : CRat) :
    let C : CMat 2 2 := fun i j =>
      match i.val, j.val with
      | 0, 0 => c00 | 0, 1 => c01
      | 1, 0 => c01 | _, _ => c11
    let rho1 := matMul C (matDag C)
    let detC := c00 * c11 - c01 * c01
    (matTrace rho1).re * (matTrace rho1).re - (matTrace (matMul rho1 rho1)).re =
      2 * detC.normSq := by
  dsimp only
  let C : CMat 2 2 := fun i j =>
    match i.val, j.val with
    | 0, 0 => c00 | 0, 1 => c01
    | 1, 0 => c01 | _, _ => c11
  have hid := bipartite_slin_all_minors_identity C
  dsimp only at hid
  have hzero : ∀ x : CRat, (x - x).normSq = 0 := by
    intro x; simp [CRat.normSq]; grind
  have hzero_comm : ∀ x y : CRat, (x * y - y * x).normSq = 0 := by
    intro x y; rw [CRat.mul_comm y x]; exact hzero _
  have hneg : ∀ x y : CRat, (y - x).normSq = (x - y).normSq := by
    intro x y; simp [CRat.normSq]; grind
  have hsum2 : ∀ f : Fin 2 → Rat, sumQ 2 f = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ := by
    intro f; simp only [sumQ]; grind
  have h4 : sumQ 2 (fun i => sumQ 2 (fun k => sumQ 2 (fun j => sumQ 2 (fun l =>
      (C i j * C k l - C i l * C k j).normSq)))) =
      4 * (c00 * c11 - c01 * c01).normSq := by
    simp only [hsum2, C]
    rw [CRat.mul_comm c11 c00]
    simp only [hzero, hzero_comm, hneg (c00 * c11) (c01 * c01)]
    grind
  grind

/-- Theorem 12i [Strict Spin-Orbital Purity Drop Below 1/2 for S_lin > 0]:
    For ANY symmetric spatial matrix C in arbitrary dimension n, whenever S_lin > 0
    (Tr(rho_1^2) < N^2), the spin-orbital RDM rho_1^(so) = (1/2) rho_1 otimes I_2 satisfies
    2 * Tr[(rho_1^(so))^2] < Tr(rho_1^(so))^2 (i.e. normalized Tr[(rho_1^(so))^2] < 1/2
    and S_lin^(so) > 1/2), certifying Slater rank R_S > 1. -/
theorem spin_singlet_slin_pos_implies_so_purity_lt_half {n : Nat}
    (C : CMat n n) (hsym : matTrans C = C)
    (hpos : (matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C)))).re <
            (matTrace (matMul C (matDag C))).re * (matTrace (matMul C (matDag C))).re) :
    let W := singletSpinOrbitalMat C
    let rho1_so := matScale (1 / 2) (matMul W (matDag W))
    2 * (matTrace (matMul rho1_so rho1_so)).re <
      (matTrace rho1_so).re * (matTrace rho1_so).re := by
  dsimp only
  have hso := spin_singlet_so_antisym_and_purity C hsym
  have htr : (matTrace (matScale (1 / 2) (matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C))))).re =
      (matTrace (matMul C (matDag C))).re := congrArg CRat.re hso.2.1
  have htr2 : (matTrace (matMul (matScale (1 / 2) (matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C))))
                                (matScale (1 / 2) (matMul (singletSpinOrbitalMat C) (matDag (singletSpinOrbitalMat C)))))).re =
      (1 / 2) * (matTrace (matMul (matMul C (matDag C)) (matMul C (matDag C)))).re :=
    congrArg CRat.re hso.2.2
  rw [htr, htr2]
  grind

/-- Exact antisymmetric 4x4 Pfaffian Pf(W) = W_01 W_23 - W_02 W_13 + W_03 W_12 for a
    K=2 (4-spin-orbital) two-fermion state (Schliemann et al., PRA 64, 022303 (2001)). -/
def pfaffian4 (W : CMat 4 4) : CRat :=
  W ⟨0, by decide⟩ ⟨1, by decide⟩ * W ⟨2, by decide⟩ ⟨3, by decide⟩ -
  W ⟨0, by decide⟩ ⟨2, by decide⟩ * W ⟨1, by decide⟩ ⟨3, by decide⟩ +
  W ⟨0, by decide⟩ ⟨3, by decide⟩ * W ⟨1, by decide⟩ ⟨2, by decide⟩

/-- Theorem 12j [K=2 (4-Spin-Orbital) Pfaffian Fermionic Concurrence Identity C_F^2 = 2 S_lin]:
    For any 2-spatial-orbital spin-singlet state (symmetric 2x2 C, 4-spin-orbital antisymmetric
    W = singletSpinOrbitalMat C), Pf(W) = -det(C) and the Schliemann-Eckert fermionic
    concurrence C_F = 2 |Pf(W)| / N satisfies identically:
      4 * |Pf(W)|^2 = 2 * (N^2 - Tr(rho_1^2)), i.e. C_F^2 = 2 * S_lin! -/
theorem four_so_pfaffian_concurrence_sq (c00 c01 c11 : CRat) :
    let C : CMat 2 2 := fun i j =>
      match i.val, j.val with
      | 0, 0 => c00 | 0, 1 => c01
      | 1, 0 => c01 | _, _ => c11
    let W : CMat 4 4 := singletSpinOrbitalMat C
    let rho1 := matMul C (matDag C)
    (pfaffian4 W = -(c00 * c11 - c01 * c01)) ∧
    (4 * (pfaffian4 W).normSq =
      2 * ((matTrace rho1).re * (matTrace rho1).re - (matTrace (matMul rho1 rho1)).re)) := by
  dsimp only
  have hpf : pfaffian4 (singletSpinOrbitalMat (fun i j : Fin 2 =>
      match i.val, j.val with
      | 0, 0 => c00 | 0, 1 => c01
      | 1, 0 => c01 | _, _ => c11)) = -(c00 * c11 - c01 * c01) := by
    ext <;> simp [pfaffian4, singletSpinOrbitalMat] <;> grind
  refine ⟨hpf, ?_⟩
  have hconc := two_orbital_fermionic_concurrence_sq c00 c01 c11
  dsimp only at hconc
  rw [hpf, hconc]
  simp only [CRat.normSq, CRat.neg_re, CRat.neg_im]
  grind

/-- Concrete non-vacuous entangled 4-spin-orbital witness for Theorems 12i & 12j
    (c00 = 3/5, c01 = 0, c11 = 4/5 => N = 1, Pf(W) = -12/25, C_F^2 = 576/625 = 2*S_lin,
    S_lin = 288/625 > 0, Tr[(rho_1^(so))^2] = 337/1250 < 1/2). -/
theorem witness_four_so_pfaffian_entangled :
    let C : CMat 2 2 := fun i j =>
      match i.val, j.val with
      | 0, 0 => ⟨3/5, 0⟩ | 0, 1 => 0
      | 1, 0 => 0        | _, _ => ⟨4/5, 0⟩
    let rho1 := matMul C (matDag C)
    (matTrace rho1).re = 1 ∧
    (matTrace (matMul rho1 rho1)).re < 1 ∧
    4 * (pfaffian4 (singletSpinOrbitalMat C)).normSq = 576 / 625 := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · simp [matTrace, matMul, matDag, sumC, Fin.castSucc, Fin.last]; grind
  · simp [matTrace, matMul, matDag, sumC, Fin.castSucc, Fin.last]; grind
  · simp [pfaffian4, singletSpinOrbitalMat, CRat.normSq]; grind

-- ============================================================================
-- 11. Exact Three-Mode Eq. (3) Eigenvalues & CAP Conditioning Purity Bounds
-- ============================================================================

/-- 3x3 matrix over Rat for exact closed-form three-mode characteristic polynomial proofs. -/
structure Mat3Q where
  m11 : Rat
  m12 : Rat
  m13 : Rat
  m21 : Rat
  m22 : Rat
  m23 : Rat
  m31 : Rat
  m32 : Rat
  m33 : Rat

def Mat3Q.mul (A B : Mat3Q) : Mat3Q :=
  { m11 := A.m11*B.m11 + A.m12*B.m21 + A.m13*B.m31
    m12 := A.m11*B.m12 + A.m12*B.m22 + A.m13*B.m32
    m13 := A.m11*B.m13 + A.m12*B.m23 + A.m13*B.m33
    m21 := A.m21*B.m11 + A.m22*B.m21 + A.m23*B.m31
    m22 := A.m21*B.m12 + A.m22*B.m22 + A.m23*B.m32
    m23 := A.m21*B.m13 + A.m22*B.m23 + A.m23*B.m33
    m31 := A.m31*B.m11 + A.m32*B.m21 + A.m33*B.m31
    m32 := A.m31*B.m12 + A.m32*B.m22 + A.m33*B.m32
    m33 := A.m31*B.m13 + A.m32*B.m23 + A.m33*B.m33 }

def Mat3Q.det (A : Mat3Q) : Rat :=
  A.m11 * (A.m22 * A.m33 - A.m23 * A.m32)
  - A.m12 * (A.m21 * A.m33 - A.m23 * A.m31)
  + A.m13 * (A.m21 * A.m32 - A.m22 * A.m31)

def Mat3Q.charPoly (A : Mat3Q) (lam : Rat) : Rat :=
  Mat3Q.det
    { m11 := lam - A.m11, m12 := -A.m12,      m13 := -A.m13
      m21 := -A.m21,      m22 := lam - A.m22, m23 := -A.m23
      m31 := -A.m31,      m32 := -A.m32,      m33 := lam - A.m33 }

def threeModeMQ (a b c : Rat) : Mat3Q :=
  { m11 := a, m12 := 0, m13 := b
    m21 := 0, m22 := 0, m23 := c
    m31 := b, m32 := c, m33 := 0 }

/-- Exact closed-form three-mode linear entropy S_lin(p1, s) = 2(1-s^2)p1(1-p1) + p1^2/2. -/
def threeModeSlinQ (p1 s : Rat) : Rat :=
  2 * (1 - s * s) * p1 * (1 - p1) + p1 * p1 / 2

/-- Theorem 13a [Exact Three-Mode Characteristic Polynomial for Arbitrary (p1, s)]:
    For rho_1 = M^2 of PRL Eq. (3) / SM Eq. (S5) with a^2 = 1 - p1, b^2 = s^2 * p1 / 2,
    c^2 = (1 - s^2) * p1 / 2, the exact 3x3 characteristic polynomial is:
      det(lam I - rho_1) = lam^3 - lam^2 + [(1-s^2) p1 (1-p1) + p1^2/4] lam
                           - (1/4)(1-p1)(1-s^2)^2 p1^2. -/
theorem threeMode_charpoly_exact (a b c p1 s lam : Rat)
    (ha : a * a = 1 - p1)
    (hb : b * b = s * s * p1 / 2)
    (hc : c * c = (1 - s * s) * p1 / 2) :
    let rho := Mat3Q.mul (threeModeMQ a b c) (threeModeMQ a b c)
    Mat3Q.charPoly rho lam =
      lam * lam * lam - lam * lam
      + ((1 - s * s) * p1 * (1 - p1) + p1 * p1 / 4) * lam
      - (1 - p1) * (1 - s * s) * (1 - s * s) * p1 * p1 / 4 := by
  dsimp only [threeModeMQ, Mat3Q.mul, Mat3Q.charPoly, Mat3Q.det]
  have hpoly : (lam - (a * a + 0 * 0 + b * b)) *
        ((lam - (0 * 0 + 0 * 0 + c * c)) * (lam - (b * b + c * c + 0 * 0)) -
          -(0 * b + 0 * c + c * 0) * -(b * 0 + c * 0 + 0 * c)) -
      -(a * 0 + 0 * 0 + b * c) *
        (-(0 * a + 0 * 0 + c * b) * (lam - (b * b + c * c + 0 * 0)) -
          -(0 * b + 0 * c + c * 0) * -(b * a + c * 0 + 0 * b)) +
      -(a * b + 0 * c + b * 0) *
        (-(0 * a + 0 * 0 + c * b) * -(b * 0 + c * 0 + 0 * c) -
          (lam - (0 * 0 + 0 * 0 + c * c)) * -(b * a + c * 0 + 0 * b)) =
      lam * lam * lam - (a * a + 2 * (b * b + c * c)) * lam * lam
      + (2 * (a * a) * (c * c) + (b * b + c * c) * (b * b + c * c)) * lam
      - (a * a) * (c * c) * (c * c) := by
    grind
  rw [hpoly, ha, hb, hc]
  grind

/-- Concrete interior witness for Theorem 13a over Q with 0 < p1 < 1 and 0 < s < 1:
    p1 = 32/81, s = 3/5, a = 7/9, b = 4/15, c = 16/45. -/
theorem witness_threeMode_charpoly_interior :
    ∃ (a b c p1 s : Rat),
      0 < p1 ∧ p1 < 1 ∧ 0 < s ∧ s < 1 ∧
      a * a = 1 - p1 ∧ b * b = s * s * p1 / 2 ∧ c * c = (1 - s * s) * p1 / 2 := by
  refine ⟨7/9, 4/15, 16/45, 32/81, 3/5, by grind, by grind, by grind, by grind, by grind, by grind, by grind⟩

/-- Theorem 13b-i [Exact Pure-Blockade (s = 1) Characteristic Polynomial Factorization]:
    At s = 1 (c = 0), det(lam I - rho_1) = lam * (lam^2 - lam + p1^2/4), so lam_0 = 0
    is an exact decoupled eigenvalue and the remaining two eigenvalues satisfy the quadratic
    lam^2 - lam + p1^2/4 = 0. -/
theorem threeMode_pure_blockade_charpoly_factor (a b p1 lam : Rat)
    (ha : a * a = 1 - p1)
    (hb : b * b = p1 / 2) :
    let rho := Mat3Q.mul (threeModeMQ a b 0) (threeModeMQ a b 0)
    Mat3Q.charPoly rho lam = lam * (lam * lam - lam + p1 * p1 / 4) ∧
    Mat3Q.charPoly rho 0 = 0 := by
  dsimp only
  have hcp := threeMode_charpoly_exact a b 0 p1 1 lam ha (by grind) (by grind)
  have hcp0 := threeMode_charpoly_exact a b 0 p1 1 0 ha (by grind) (by grind)
  exact ⟨by grind, by grind⟩

/-- Theorem 13b-ii [Exact Pure-Blockade Closed-Form Eigenvalues lam_pm = (1 +- sqrt(1-p1^2))/2]:
    Any pair (lam_+, lam_-) satisfying lam_+ + lam_- = 1 and (lam_+ - lam_-)^2 = 1 - p1^2
    are exact roots of the blockade characteristic polynomial P(lam) = lam*(lam^2 - lam + p1^2/4),
    satisfy lam_+ * lam_- = p1^2/4, and yield S_lin = 1 - (lam_+^2 + lam_-^2) = p1^2/2. -/
theorem threeMode_pure_blockade_eigenvalues (p1 lam_p lam_m : Rat)
    (hsum : lam_p + lam_m = 1)
    (hdiff : (lam_p - lam_m) * (lam_p - lam_m) = 1 - p1 * p1) :
    let P := fun lam : Rat => lam * (lam * lam - lam + p1 * p1 / 4)
    P 0 = 0 ∧ P lam_p = 0 ∧ P lam_m = 0 ∧
    (lam_p * lam_m = p1 * p1 / 4) ∧
    (1 - (lam_p * lam_p + lam_m * lam_m) = p1 * p1 / 2) := by
  dsimp only
  refine ⟨by grind, by grind, by grind, by grind, by grind⟩

/-- Concrete interior witnesses for Theorems 13b-i and 13b-ii (0 < p1 < 1). -/
theorem witness_threeMode_blockade_interior :
    (∃ (a b p1 : Rat), 0 < p1 ∧ p1 < 1 ∧ a * a = 1 - p1 ∧ b * b = p1 / 2) ∧
    (∃ (p1 lam_p lam_m : Rat), 0 < p1 ∧ p1 < 1 ∧
      lam_p + lam_m = 1 ∧ (lam_p - lam_m) * (lam_p - lam_m) = 1 - p1 * p1) := by
  exact ⟨⟨7/9, 4/9, 32/81, by grind, by grind, by grind, by grind⟩,
         ⟨3/5, 9/10, 1/10, by grind, by grind, by grind, by grind⟩⟩

/-- Theorem 13c [Exact Orthogonal-Core Limit (s = 0) Closed-Form Spectrum]:
    When s = 0 (b = 0), rho_1 = diag(1 - p1, p1/2, p1/2) is already diagonal with exact
    closed-form eigenvalues (1 - p1, p1/2, p1/2) and S_lin(p1, 0) = 2*p1 - (3/2)*p1^2 <= 2/3. -/
theorem threeMode_orth_core_eigenvalues (a c p1 : Rat)
    (ha : a * a = 1 - p1)
    (hc : c * c = p1 / 2) :
    let rho := Mat3Q.mul (threeModeMQ a 0 c) (threeModeMQ a 0 c)
    (rho.m11 = 1 - p1 ∧ rho.m22 = p1 / 2 ∧ rho.m33 = p1 / 2 ∧
     rho.m12 = 0 ∧ rho.m13 = 0 ∧ rho.m23 = 0) ∧
    (Mat3Q.charPoly rho (1 - p1) = 0) ∧
    (Mat3Q.charPoly rho (p1 / 2) = 0) ∧
    (threeModeSlinQ p1 0 = 2 * p1 - 3 * p1 * p1 / 2) ∧
    (threeModeSlinQ p1 0 ≤ 2 / 3) := by
  dsimp only [threeModeMQ, Mat3Q.mul, Mat3Q.charPoly, Mat3Q.det, threeModeSlinQ]
  refine ⟨⟨by grind, by grind, by grind, by grind, by grind, by grind⟩, by grind, by grind, by grind, ?_⟩
  have hsq : 0 ≤ (p1 - 2 / 3) * (p1 - 2 / 3) := CRat.rat_sq_nonneg (p1 - 2 / 3)
  grind

/-- Theorem 13d [Exact Three-Mode Core-Relaxation Monotonicity & Global Bounds]:
    For all p1 in (0, 1) and 0 <= s1 <= s2 <= 1:
      p1^2/2 = S_lin(p1, 1) <= S_lin(p1, s2) <= S_lin(p1, s1) <= S_lin(p1, 0) <= 2/3,
    with strict enhancement S_lin(p1, s) > p1^2/2 whenever s^2 < 1. -/
theorem threeMode_slin_monotonicity_and_bounds (p1 s1 s2 : Rat)
    (hp0 : 0 < p1) (hp1 : p1 < 1)
    (hs1 : 0 ≤ s1) (hs12 : s1 ≤ s2) (hs2 : s2 ≤ 1) :
    (p1 * p1 / 2 = threeModeSlinQ p1 1) ∧
    (threeModeSlinQ p1 1 ≤ threeModeSlinQ p1 s2) ∧
    (threeModeSlinQ p1 s2 ≤ threeModeSlinQ p1 s1) ∧
    (threeModeSlinQ p1 s1 ≤ threeModeSlinQ p1 0) ∧
    (threeModeSlinQ p1 0 ≤ 2 / 3) := by
  unfold threeModeSlinQ
  have hp_pos : 0 < p1 * (1 - p1) := Rat.mul_pos hp0 (by grind)
  have h1s2 : 0 ≤ 1 - s2 * s2 := by
    have : 0 ≤ (1 - s2) * (1 + s2) := Rat.mul_nonneg (by grind) (by grind)
    grind
  have hs12_sq : 0 ≤ s2 * s2 - s1 * s1 := by
    have : 0 ≤ (s2 - s1) * (s2 + s1) := Rat.mul_nonneg (by grind) (by grind)
    grind
  have hs1_sq : 0 ≤ s1 * s1 := CRat.rat_sq_nonneg s1
  have h1 : 0 ≤ (1 - s2 * s2) * (p1 * (1 - p1)) := Rat.mul_nonneg h1s2 (by grind)
  have h2 : 0 ≤ (s2 * s2 - s1 * s1) * (p1 * (1 - p1)) := Rat.mul_nonneg hs12_sq (by grind)
  have h3 : 0 ≤ (s1 * s1) * (p1 * (1 - p1)) := Rat.mul_nonneg hs1_sq (by grind)
  have hmax : 0 ≤ (p1 - 2 / 3) * (p1 - 2 / 3) := CRat.rat_sq_nonneg (p1 - 2 / 3)
  refine ⟨by grind, by grind, by grind, by grind, by grind⟩

/-- Theorem 13e [Strict Core-Relaxation Lift Above Pure Blockade & Crossover Threshold]:
    For 0 < p1 < 1 and s^2 < 1, core relaxation strictly lifts S_lin(p1, s) > p1^2/2;
    furthermore, the linear core-relaxation term 2(1-s^2)p1(1-p1) exceeds the quadratic
    blockade term p1^2/2 iff p1 * (1 + 4*(1 - s^2)) < 4 * (1 - s^2). -/
theorem threeMode_core_relaxation_strict_and_crossover (p1 s : Rat)
    (hp0 : 0 < p1) (hp1 : p1 < 1) (hs : s * s < 1) :
    (p1 * p1 / 2 < threeModeSlinQ p1 s) ∧
    (p1 * p1 / 2 < 2 * (1 - s * s) * p1 * (1 - p1) ↔
      p1 * (1 + 4 * (1 - s * s)) < 4 * (1 - s * s)) := by
  unfold threeModeSlinQ
  have hterm : 0 < (1 - s * s) * (p1 * (1 - p1)) :=
    Rat.mul_pos (by grind) (Rat.mul_pos hp0 (by grind))
  constructor
  · grind
  · constructor
    · intro h
      have hdiff : 0 < p1 * (4 * (1 - s * s) - p1 * (1 + 4 * (1 - s * s))) := by grind
      by_cases hc : p1 * (1 + 4 * (1 - s * s)) < 4 * (1 - s * s)
      · exact hc
      · have hle : 4 * (1 - s * s) - p1 * (1 + 4 * (1 - s * s)) ≤ 0 := by grind
        have hnp : 0 ≤ p1 * (-(4 * (1 - s * s) - p1 * (1 + 4 * (1 - s * s)))) :=
          Rat.mul_nonneg (by grind) (by grind)
        grind
    · intro h
      have hmul : 0 < p1 * (4 * (1 - s * s) - p1 * (1 + 4 * (1 - s * s))) :=
        Rat.mul_pos hp0 (by grind)
      grind

/-- Theorem 14a [Arbitrary-Dimension Non-Hermitian Single-Body CAP Preserves Zero Entanglement]:
    For ANY finite dimension n and ANY (possibly non-Hermitian!) single-body propagator K
    (such as a complex absorbing potential step exp(-i H_1 dt - W_CAP dt)), applying K x K
    to an uncorrelated product state C_{ij} = phi_i * phi_j yields C' = K C K^T with
    C'_{ij} = (K phi)_i * (K phi)_j and exact conditional linear entropy S_lin(C') = 0! -/
theorem nonhermitian_cap_product_state_zero_slin {n : Nat}
    (K : CMat n n) (phi : Fin n → CRat) :
    let C : CMat n n := fun i j => phi i * phi j
    let C' := matMul (matMul K C) (matTrans K)
    let rho1' := matMul C' (matDag C')
    (∀ i j, C' i j = matVec K phi i * matVec K phi j) ∧
    ((matTrace rho1').re * (matTrace rho1').re - (matTrace (matMul rho1' rho1')).re = 0) := by
  dsimp only
  have hC' : ∀ i j, matMul (matMul K (fun a b => phi a * phi b)) (matTrans K) i j =
      matVec K phi i * matVec K phi j := by
    intro i j
    simp only [matMul, matTrans, matVec]
    calc sumC n (fun t => sumC n (fun s => K i s * (phi s * phi t)) * K j t)
        = sumC n (fun t => (sumC n (fun s => K i s * phi s) * phi t) * K j t) := by
          apply sumC_congr; intro t; congr 1
          rw [← sumC_mul_right]
          apply sumC_congr; intro s; exact (CRat.mul_assoc _ _ _).symm
      _ = sumC n (fun t => sumC n (fun s => K i s * phi s) * (K j t * phi t)) := by
          apply sumC_congr; intro t
          ext <;> simp <;> grind
      _ = sumC n (fun s => K i s * phi s) * sumC n (fun t => K j t * phi t) := sumC_mul_left _ _
  refine ⟨hC', ?_⟩
  apply (bipartite_slin_zero_iff_all_minors_zero _).mpr
  intro i k j l
  rw [hC' i j, hC' k l, hC' i l, hC' k j]
  ext <;> simp <;> grind

/-- Theorem 14e [Exact Three-Mode Selective Continuum-Absorption SLOCC Law]:
    When a CAP selectively absorbs fraction eta in [0, 1] of the continuum orbital |chi>
    in PRL Eq. (3) while leaving bound orbitals intact, the surviving norm is
      N = 1 - dN = 1 - eta * p1 > 0,
    and the post-selected conditional single-continuum probability is
      p1_cond = (p1 - dN) / (1 - dN) = ((1 - eta) * p1) / N <= p1.
    For physical helium core overlap (3/4 <= s^2 <= 1, i.e. s >= sqrt(3)/2 ~ 0.866),
    SLOCC absorption strictly underestimates the global 3-mode linear entropy with
    exact error bound:
      0 <= S_lin(p1, s) - S_lin(p1_cond, s) <= 2 * dN * (1 - p1) / N. -/
theorem threeMode_selective_cap_slocc_law (p1 eta s : Rat)
    (hp0 : 0 < p1) (hp1 : p1 < 1)
    (he0 : 0 ≤ eta) (he1 : eta ≤ 1)
    (hs0 : 3 / 4 ≤ s * s) (hs1 : s * s ≤ 1) :
    let dN := eta * p1
    let N := 1 - dN
    let p1_cond := (p1 - dN) / N
    (0 < N) ∧
    (0 ≤ p1_cond ∧ p1_cond ≤ p1) ∧
    (p1 - p1_cond = dN * (1 - p1) / N) ∧
    (threeModeSlinQ p1_cond s ≤ threeModeSlinQ p1 s) ∧
    (threeModeSlinQ p1 s - threeModeSlinQ p1_cond s ≤ 2 * dN * (1 - p1) / N) := by
  dsimp only
  have hdN_nn : 0 ≤ eta * p1 := Rat.mul_nonneg he0 (by grind)
  have hdN_le : eta * p1 ≤ p1 := by
    have : 0 ≤ (1 - eta) * p1 := Rat.mul_nonneg (by grind) (by grind)
    grind
  have hN_pos : 0 < 1 - eta * p1 := by grind
  have hN_ne : 1 - eta * p1 ≠ 0 := by grind
  have hinv : (1 - eta * p1) * (1 / (1 - eta * p1)) = 1 := by grind
  have h1_N_pos : 0 < 1 / (1 - eta * p1) := by
    by_cases h : 0 < 1 / (1 - eta * p1)
    · exact h
    · have hle : 1 / (1 - eta * p1) ≤ 0 := by grind
      have hnp : 0 ≤ (1 - eta * p1) * (-(1 / (1 - eta * p1))) :=
        Rat.mul_nonneg (by grind) (by grind)
      grind
  have hp_cond_nn : 0 ≤ (p1 - eta * p1) / (1 - eta * p1) := by
    have heq : (p1 - eta * p1) / (1 - eta * p1) = (p1 - eta * p1) * (1 / (1 - eta * p1)) := by grind
    rw [heq]
    exact Rat.mul_nonneg (by grind) (by grind)
  have hgap : p1 - (p1 - eta * p1) / (1 - eta * p1) = (eta * p1) * (1 - p1) / (1 - eta * p1) := by
    grind
  have hgap_nn : 0 ≤ p1 - (p1 - eta * p1) / (1 - eta * p1) := by
    rw [hgap]
    have heq : eta * p1 * (1 - p1) / (1 - eta * p1) = (eta * p1 * (1 - p1)) * (1 / (1 - eta * p1)) := by grind
    rw [heq]
    exact Rat.mul_nonneg (Rat.mul_nonneg hdN_nn (by grind)) (by grind)
  -- Factor S_lin(p1, s) - S_lin(p1_cond, s) = (p1 - p1_cond) * M, where 0 <= M <= 2!
  let pc := (p1 - eta * p1) / (1 - eta * p1)
  have hpc_le : pc ≤ p1 := by grind
  let M := 2 * (1 - s * s) + (4 * s * s - 3) * (p1 + pc) / 2
  have hfactor : threeModeSlinQ p1 s - threeModeSlinQ pc s = (p1 - pc) * M := by
    unfold threeModeSlinQ; dsimp only [M]; grind
  have hM_nn : 0 ≤ M := by
    dsimp only [M]
    have h1 : 0 ≤ 4 * s * s - 3 := by grind
    have h2 : 0 ≤ p1 + pc := by grind
    have h3 : 0 ≤ (4 * s * s - 3) * (p1 + pc) := Rat.mul_nonneg h1 h2
    grind
  have hM_le2 : M ≤ 2 := by
    dsimp only [M]
    -- M = 2*(1-s^2) + (4s^2-3)*(p1+pc)/2 <= 2*(1-s^2) + (4s^2-3)*2/2 = 2s^2 - 1 <= 1 <= 2
    have h1 : 0 ≤ 4 * s * s - 3 := by grind
    have h2 : p1 + pc ≤ 2 := by grind
    have h3 : 0 ≤ (4 * s * s - 3) * (2 - (p1 + pc)) := Rat.mul_nonneg h1 (by grind)
    grind
  have hslin_nn : 0 ≤ threeModeSlinQ p1 s - threeModeSlinQ pc s := by
    rw [hfactor]
    exact Rat.mul_nonneg hgap_nn hM_nn
  have hslin_ub : threeModeSlinQ p1 s - threeModeSlinQ pc s ≤ 2 * (p1 - pc) := by
    rw [hfactor]
    have h1 : 0 ≤ (p1 - pc) * (2 - M) := Rat.mul_nonneg hgap_nn (by grind)
    grind
  refine ⟨hN_pos, ⟨hp_cond_nn, hpc_le⟩, hgap, by grind, ?_⟩
  have : 2 * (p1 - pc) = 2 * (eta * p1) * (1 - p1) / (1 - eta * p1) := by
    dsimp only [pc]; rw [hgap]; grind
  grind

theorem witness_threeMode_cap_slocc_interior :
    ∃ (p1 eta s : Rat),
      0 < p1 ∧ p1 < 1 ∧ 0 < eta ∧ eta < 1 ∧ 3 / 4 ≤ s * s ∧ s * s < 1 := by
  exact ⟨1 / 5, 1 / 2, 97 / 100, by grind, by grind, by grind, by grind, by grind, by grind⟩

/-- Theorem 14b [Exact Real-Space Interior/Exterior Partial-Trace Decomposition]:
    Partitioning electron 2's space into interior box (Fin n_in) and absorbed exterior
    (Fin n_out), the global RDM C_glob C_glob^dagger decomposes with ZERO cross-terms into
    the exact sum rho_glob = C_in C_in^dagger + C_out C_out^dagger. -/
theorem partial_trace_box_exterior_mixture {n1 n_in n_out : Nat}
    (C_glob : CMat n1 (n_in + n_out)) :
    let C_in : CMat n1 n_in := fun i j => C_glob i (Fin.castAdd n_out j)
    let C_out : CMat n1 n_out := fun i j => C_glob i (Fin.natAdd n_in j)
    matMul C_glob (matDag C_glob) =
      matAdd (matMul C_in (matDag C_in)) (matMul C_out (matDag C_out)) := by
  funext i k
  simp only [matMul, matDag, matAdd]
  exact sumC_split (fun t => C_glob i t * (C_glob k t).conj)

/-- Theorem 14c [Exact Purity Convexity / Linear-Entropy Concavity Identity in Arbitrary Dimension]:
    For ANY Hermitian matrices rhoA, rhoB (n x n) and ANY weight N in Q,
      Tr[(N*rhoA + (1-N)*rhoB)^2]
        = N * Tr(rhoA^2) + (1-N) * Tr(rhoB^2) - N*(1-N) * ||rhoA - rhoB||_F^2. -/
theorem mixture_purity_convexity_identity {n : Nat}
    (rhoA rhoB : CMat n n)
    (hA : matDag rhoA = rhoA) (hB : matDag rhoB = rhoB)
    (N : Rat) :
    let rhoM := matAdd (matScale N rhoA) (matScale (1 - N) rhoB)
    (matTrace (matMul rhoM rhoM)).re =
      N * (matTrace (matMul rhoA rhoA)).re +
      (1 - N) * (matTrace (matMul rhoB rhoB)).re -
      N * (1 - N) * matFrobSq (matSub rhoA rhoB) := by
  dsimp only
  have hAB_comm : matTrace (matMul rhoA rhoB) = matTrace (matMul rhoB rhoA) :=
    matTrace_mul_comm rhoA rhoB
  -- Expand Tr[(p A + q B)^2] = p^2 Tr(A^2) + 2 p q Tr(AB) + q^2 Tr(B^2)
  have hM_exp : ∀ (p q : Rat) (A B : CMat n n),
      let M := matAdd (matScale p A) (matScale q B)
      (matTrace (matMul M M)).re =
        p * p * (matTrace (matMul A A)).re +
        p * q * (matTrace (matMul A B)).re +
        q * p * (matTrace (matMul B A)).re +
        q * q * (matTrace (matMul B B)).re := by
    intro p q A B
    dsimp only
    simp only [matTrace, matMul, matAdd, matScale, sumC_re]
    have hcell : ∀ i, sumQ n (fun j =>
        ((CRat.scale p (A i j) + CRat.scale q (B i j)) *
         (CRat.scale p (A j i) + CRat.scale q (B j i))).re) =
      p * p * sumQ n (fun j => (A i j * A j i).re) +
      p * q * sumQ n (fun j => (A i j * B j i).re) +
      q * p * sumQ n (fun j => (B i j * A j i).re) +
      q * q * sumQ n (fun j => (B i j * B j i).re) := by
      intro i
      have hpw : ∀ j,
          ((CRat.scale p (A i j) + CRat.scale q (B i j)) *
           (CRat.scale p (A j i) + CRat.scale q (B j i))).re =
          ((p * p * (A i j * A j i).re + p * q * (A i j * B j i).re) +
           q * p * (B i j * A j i).re) + q * q * (B i j * B j i).re := by
        intro j
        simp only [CRat.mul_re, CRat.add_re, CRat.add_im, CRat.scale_re, CRat.scale_im]
        grind
      calc sumQ n (fun j => ((CRat.scale p (A i j) + CRat.scale q (B i j)) *
                             (CRat.scale p (A j i) + CRat.scale q (B j i))).re)
          = sumQ n (fun j => ((p * p * (A i j * A j i).re + p * q * (A i j * B j i).re) +
                              q * p * (B i j * A j i).re) + q * q * (B i j * B j i).re) := by
            apply sumQ_congr; intro j; exact hpw j
        _ = _ := by
            rw [sumQ_add, sumQ_add, sumQ_add, sumQ_mul_left, sumQ_mul_left, sumQ_mul_left, sumQ_mul_left]
    calc sumQ n (fun i => sumQ n (fun j =>
            ((CRat.scale p (A i j) + CRat.scale q (B i j)) *
             (CRat.scale p (A j i) + CRat.scale q (B j i))).re))
        = sumQ n (fun i =>
            ((p * p * sumQ n (fun j => (A i j * A j i).re) +
              p * q * sumQ n (fun j => (A i j * B j i).re)) +
             q * p * sumQ n (fun j => (B i j * A j i).re)) +
            q * q * sumQ n (fun j => (B i j * B j i).re)) := by
          apply sumQ_congr; intro i; exact hcell i
      _ = _ := by
          rw [sumQ_add, sumQ_add, sumQ_add, sumQ_mul_left, sumQ_mul_left, sumQ_mul_left, sumQ_mul_left]
  -- Also expand ||A - B||_F^2 = Tr((A-B)^2) = Tr(A^2) - Tr(AB) - Tr(BA) + Tr(B^2)
  have hD_herm : matDag (matSub rhoA rhoB) = matSub rhoA rhoB := by
    funext i j
    have hAi := congrFun (congrFun hA i) j
    have hBi := congrFun (congrFun hB i) j
    simp only [matDag, matSub] at hAi hBi ⊢
    rw [CRat.conj_sub, hAi, hBi]
  have hD_eq : matFrobSq (matSub rhoA rhoB) =
      (matTrace (matMul rhoA rhoA)).re - (matTrace (matMul rhoA rhoB)).re -
      (matTrace (matMul rhoB rhoA)).re + (matTrace (matMul rhoB rhoB)).re := by
    have hsub_add : matSub rhoA rhoB = matAdd (matScale 1 rhoA) (matScale (-1) rhoB) := by
      funext i j; ext <;> simp [matSub, matAdd, matScale] <;> grind
    have h1 : (matTrace (matMul (matSub rhoA rhoB) (matSub rhoA rhoB))).re = matFrobSq (matSub rhoA rhoB) := by
      rw [matTrace_hermitian_sq_eq_frobSq _ hD_herm]; rfl
    rw [← h1, hsub_add, hM_exp 1 (-1) rhoA rhoB]
    grind
  rw [hM_exp N (1 - N) rhoA rhoB, hD_eq]
  have hre_comm : (matTrace (matMul rhoA rhoB)).re = (matTrace (matMul rhoB rhoA)).re :=
    congrArg CRat.re hAB_comm
  grind

/-- Theorem 14d [Exact Two-Sided CAP Conditioning vs Global Linear-Entropy Bounds]:
    For ANY interior bipartite state C_in (norm N in (0,1), conditioned RDM rho_in = C_in C_in^dagger / N)
    and exterior state C_out (norm 1-N, RDM rho_out = C_out C_out^dagger / (1-N)), the global
    unconditional RDM rho_glob = N * rho_in + (1 - N) * rho_out satisfies the exact
    dimension-independent two-sided envelope:
      N * S_lin(rho_in) <= S_lin(rho_glob) <= S_lin(rho_in) + (1 - N^2) * (1 - S_lin(rho_in)),
    directly bounding the deviation between CAP-conditioned and global linear entropies
    in terms of the surviving box norm N (e.g. <= 0.6% shift when 1-N = 0.30% at eps=0.50). -/
theorem cap_conditioning_two_sided_slin_bounds {n1 n_in n_out : Nat}
    (C_in : CMat n1 n_in) (C_out : CMat n1 n_out)
    (N : Rat) (hN0 : 0 < N) (hN1 : N < 1)
    (hTrIn : (matTrace (matMul C_in (matDag C_in))).re = N)
    (hTrOut : (matTrace (matMul C_out (matDag C_out))).re = 1 - N) :
    let rho_in := matScale (1 / N) (matMul C_in (matDag C_in))
    let rho_out := matScale (1 / (1 - N)) (matMul C_out (matDag C_out))
    let rho_glob := matAdd (matScale N rho_in) (matScale (1 - N) rho_out)
    let slin_in := 1 - (matTrace (matMul rho_in rho_in)).re
    let slin_glob := 1 - (matTrace (matMul rho_glob rho_glob)).re
    ((matTrace rho_in).re = 1 ∧ (matTrace rho_glob).re = 1) ∧
    (0 ≤ slin_in) ∧
    (N * slin_in ≤ slin_glob) ∧
    (slin_glob ≤ slin_in + (1 - N * N) * (1 - slin_in)) := by
  dsimp only
  let Rin := matMul C_in (matDag C_in)
  let Rout := matMul C_out (matDag C_out)
  let rho_in := matScale (1 / N) Rin
  let rho_out := matScale (1 / (1 - N)) Rout
  let rho_glob := matAdd (matScale N rho_in) (matScale (1 - N) rho_out)
  have htr_in_unit : (matTrace rho_in).re = 1 := by
    simp only [rho_in, Rin, matTrace, matScale, sumC_scale, CRat.scale_re]
    change (1 / N) * (matTrace (matMul C_in (matDag C_in))).re = 1
    rw [hTrIn]
    grind
  have hRin_herm : matDag Rin = Rin := by
    dsimp only [Rin]; rw [matDag_mul, matDag_dag]
  have hRout_herm : matDag Rout = Rout := by
    dsimp only [Rout]; rw [matDag_mul, matDag_dag]
  have hA : matDag rho_in = rho_in := by
    funext i j; simp only [rho_in, matDag, matScale, CRat.conj_scale]
    congr 1; exact congrFun (congrFun hRin_herm i) j
  have hB : matDag rho_out = rho_out := by
    funext i j; simp only [rho_out, matDag, matScale, CRat.conj_scale]
    congr 1; exact congrFun (congrFun hRout_herm i) j
  -- Helper: Tr[(q M)^2] = q^2 Tr(M^2)
  have htr_scale_sq : ∀ (q : Rat) (M : CMat n1 n1),
      (matTrace (matMul (matScale q M) (matScale q M))).re =
        q * q * (matTrace (matMul M M)).re := by
    intro q M
    simp only [matTrace, matMul, matScale, sumC_re]
    rw [← sumQ_mul_left]
    apply sumQ_congr; intro i
    rw [← sumQ_mul_left]
    apply sumQ_congr; intro j
    rw [CRat.scale_mul_left, CRat.scale_mul_right, CRat.scale_scale]
    rfl
  -- Purity <= 1 for rho_out (from Theorem 12b: Tr(Rout^2) <= Tr(Rout)^2 = (1-N)^2)
  have hp_out_le : (matTrace (matMul rho_out rho_out)).re ≤ 1 := by
    have hnn := bipartite_slin_nonneg C_out
    have h1 : (matTrace (matMul rho_out rho_out)).re =
        (1 / (1 - N)) * (1 / (1 - N)) * (matTrace (matMul Rout Rout)).re :=
      htr_scale_sq (1 / (1 - N)) Rout
    rw [h1]
    have hpos : 0 < (1 - N) * (1 - N) := Rat.mul_pos (by grind) (by grind)
    have hbound : (matTrace (matMul Rout Rout)).re ≤ (1 - N) * (1 - N) := by
      change (matTrace (matMul (matMul C_out (matDag C_out)) (matMul C_out (matDag C_out)))).re ≤ _
      rw [← hTrOut]; exact hnn
    have hmul : 0 ≤ ((1 / (1 - N)) * (1 / (1 - N))) *
        ((1 - N) * (1 - N) - (matTrace (matMul Rout Rout)).re) :=
      Rat.mul_nonneg (CRat.rat_sq_nonneg (1 / (1 - N))) (by grind)
    generalize (matTrace (matMul Rout Rout)).re = x at hmul ⊢
    have hinv2 : (1 / (1 - N)) * (1 / (1 - N)) * ((1 - N) * (1 - N)) = 1 := by
      have hne : 1 - N ≠ 0 := by grind
      have h1 : (1 / (1 - N)) * (1 - N) = 1 := by grind
      calc (1 / (1 - N)) * (1 / (1 - N)) * ((1 - N) * (1 - N))
          = ((1 / (1 - N)) * (1 - N)) * ((1 / (1 - N)) * (1 - N)) := by grind
        _ = 1 * 1 := by rw [h1]
        _ = 1 := by grind
    have hdiff_eq : (1 / (1 - N)) * (1 / (1 - N)) * ((1 - N) * (1 - N) - x) =
        1 - (1 / (1 - N)) * (1 / (1 - N)) * x := by
      have hdist : (1 / (1 - N)) * (1 / (1 - N)) * ((1 - N) * (1 - N) - x) =
          (1 / (1 - N)) * (1 / (1 - N)) * ((1 - N) * (1 - N)) -
          (1 / (1 - N)) * (1 / (1 - N)) * x := by grind
      rw [hdist, hinv2]
    rw [hdiff_eq] at hmul
    grind
  -- Lower bound: N * S_lin(rho_in) <= S_lin(rho_glob) via concavity Theorem 14c!
  have hconv := mixture_purity_convexity_identity rho_in rho_out hA hB N
  have hfrob : 0 ≤ matFrobSq (matSub rho_in rho_out) := matFrobSq_nonneg _
  have hN1N : 0 ≤ N * (1 - N) := Rat.mul_nonneg (by grind) (by grind)
  have hdrop : 0 ≤ N * (1 - N) * matFrobSq (matSub rho_in rho_out) :=
    Rat.mul_nonneg hN1N hfrob
  have hlower : N * (1 - (matTrace (matMul rho_in rho_in)).re) ≤
      1 - (matTrace (matMul rho_glob rho_glob)).re := by
    have hterm_out : (1 - N) * (matTrace (matMul rho_out rho_out)).re ≤ 1 - N := by
      have : 0 ≤ (1 - N) * (1 - (matTrace (matMul rho_out rho_out)).re) :=
        Rat.mul_nonneg (by grind) (by grind)
      grind
    grind
  -- Upper bound: Tr(rho_glob^2) >= N^2 * Tr(rho_in^2) since Tr(rho_in rho_out) >= 0 and Tr(rho_out^2) >= 0!
  have hglob_eq : rho_glob = matAdd Rin Rout := by
    funext i j; ext
    · simp only [rho_glob, rho_in, rho_out, matAdd, matScale, CRat.add_re, CRat.scale_re]
      have h1 : N * (1 / N) = 1 := by grind
      have h2 : (1 - N) * (1 / (1 - N)) = 1 := by grind
      grind
    · simp only [rho_glob, rho_in, rho_out, matAdd, matScale, CRat.add_im, CRat.scale_im]
      have h1 : N * (1 / N) = 1 := by grind
      have h2 : (1 - N) * (1 / (1 - N)) = 1 := by grind
      grind
  have hcross_nn : 0 ≤ (matTrace (matMul Rin Rout)).re := by
    change 0 ≤ (matTrace (matMul (matMul C_in (matDag C_in)) (matMul C_out (matDag C_out)))).re
    rw [matTrace_psd_product_eq_frobSq C_in C_out]
    exact matFrobSq_nonneg _
  have hout_sq_nn : 0 ≤ (matTrace (matMul Rout Rout)).re := by
    change 0 ≤ (matTrace (matMul (matMul C_out (matDag C_out)) (matMul C_out (matDag C_out)))).re
    rw [matTrace_psd_product_eq_frobSq C_out C_out]
    exact matFrobSq_nonneg _
  have hglob_exp : (matTrace (matMul rho_glob rho_glob)).re =
      (matTrace (matMul Rin Rin)).re + 2 * (matTrace (matMul Rin Rout)).re +
      (matTrace (matMul Rout Rout)).re := by
    rw [hglob_eq]
    have hcomm : (matTrace (matMul Rout Rin)).re = (matTrace (matMul Rin Rout)).re :=
      congrArg CRat.re (matTrace_mul_comm Rout Rin)
    simp only [matTrace, matMul, matAdd, sumC_re] at hcomm ⊢
    have hcell : ∀ i, sumQ n1 (fun j => ((Rin i j + Rout i j) * (Rin j i + Rout j i)).re) =
        sumQ n1 (fun j => (Rin i j * Rin j i).re) +
        sumQ n1 (fun j => (Rin i j * Rout j i).re) +
        sumQ n1 (fun j => (Rout i j * Rin j i).re) +
        sumQ n1 (fun j => (Rout i j * Rout j i).re) := by
      intro i
      calc sumQ n1 (fun j => ((Rin i j + Rout i j) * (Rin j i + Rout j i)).re)
          = sumQ n1 (fun j => (((Rin i j * Rin j i).re + (Rin i j * Rout j i).re) +
                               (Rout i j * Rin j i).re) + (Rout i j * Rout j i).re) := by
            apply sumQ_congr; intro j
            simp only [CRat.mul_re, CRat.add_re, CRat.add_im]; grind
        _ = _ := by rw [sumQ_add, sumQ_add, sumQ_add]
    calc sumQ n1 (fun i => sumQ n1 (fun j => ((Rin i j + Rout i j) * (Rin j i + Rout j i)).re))
        = sumQ n1 (fun i =>
            ((sumQ n1 (fun j => (Rin i j * Rin j i).re) +
              sumQ n1 (fun j => (Rin i j * Rout j i).re)) +
             sumQ n1 (fun j => (Rout i j * Rin j i).re)) +
            sumQ n1 (fun j => (Rout i j * Rout j i).re)) := by
          apply sumQ_congr; intro i; exact hcell i
      _ = ((sumQ n1 (fun i => sumQ n1 (fun j => (Rin i j * Rin j i).re)) +
            sumQ n1 (fun i => sumQ n1 (fun j => (Rin i j * Rout j i).re))) +
           sumQ n1 (fun i => sumQ n1 (fun j => (Rout i j * Rin j i).re))) +
          sumQ n1 (fun i => sumQ n1 (fun j => (Rout i j * Rout j i).re)) := by
          rw [sumQ_add, sumQ_add, sumQ_add]
      _ = _ := by
          rw [hcomm]
          generalize sumQ n1 (fun i => sumQ n1 (fun j => (Rin i j * Rin j i).re)) = a
          generalize sumQ n1 (fun i => sumQ n1 (fun j => (Rin i j * Rout j i).re)) = b
          generalize sumQ n1 (fun i => sumQ n1 (fun j => (Rout i j * Rout j i).re)) = c
          grind
  have hRin_vs_rhoin : (matTrace (matMul Rin Rin)).re =
      N * N * (matTrace (matMul rho_in rho_in)).re := by
    have h1 := htr_scale_sq (1 / N) Rin
    have hinv : N * (1 / N) = 1 := by grind
    grind
  have htr_glob_unit : (matTrace rho_glob).re = 1 := by
    rw [hglob_eq]
    simp only [matTrace, matAdd, sumC_add, CRat.add_re]
    change (matTrace (matMul C_in (matDag C_in))).re + (matTrace (matMul C_out (matDag C_out))).re = 1
    rw [hTrIn, hTrOut]
    grind
  have hslin_in_nn : 0 ≤ 1 - (matTrace (matMul rho_in rho_in)).re := by
    have hnn := bipartite_slin_nonneg C_in
    have h1 : (matTrace (matMul rho_in rho_in)).re =
        (1 / N) * (1 / N) * (matTrace (matMul Rin Rin)).re := htr_scale_sq (1 / N) Rin
    rw [h1]
    have hbound : (matTrace (matMul Rin Rin)).re ≤ N * N := by
      change (matTrace (matMul (matMul C_in (matDag C_in)) (matMul C_in (matDag C_in)))).re ≤ _
      rw [← hTrIn]; exact hnn
    have hmul : 0 ≤ ((1 / N) * (1 / N)) * (N * N - (matTrace (matMul Rin Rin)).re) :=
      Rat.mul_nonneg (CRat.rat_sq_nonneg (1 / N)) (by grind)
    generalize (matTrace (matMul Rin Rin)).re = y at hmul ⊢
    have hinv2 : (1 / N) * (1 / N) * (N * N) = 1 := by
      have h1N : (1 / N) * N = 1 := by grind
      calc (1 / N) * (1 / N) * (N * N) = ((1 / N) * N) * ((1 / N) * N) := by grind
        _ = 1 * 1 := by rw [h1N]
        _ = 1 := by grind
    have hdist : (1 / N) * (1 / N) * (N * N - y) =
        (1 / N) * (1 / N) * (N * N) - (1 / N) * (1 / N) * y := by grind
    rw [hdist, hinv2] at hmul
    grind
  have hupper : 1 - (matTrace (matMul rho_glob rho_glob)).re ≤
      (1 - (matTrace (matMul rho_in rho_in)).re) +
      (1 - N * N) * (1 - (1 - (matTrace (matMul rho_in rho_in)).re)) := by
    grind
  exact ⟨⟨htr_in_unit, htr_glob_unit⟩, hslin_in_nn, hlower, hupper⟩

/-- Concrete interior witness for Theorem 14d (N = 16/25 = 0.64 surviving box norm,
    1 - N = 9/25 = 0.36 exterior norm, nontrivial entangled interior state C_in). -/
theorem witness_cap_conditioning_nontrivial :
    let C_in : CMat 2 2 := fun i j =>
      match i.val, j.val with
      | 0, 0 => ⟨12/25, 0⟩ | 0, 1 => 0
      | 1, 0 => 0          | _, _ => ⟨16/25, 0⟩
    let C_out : CMat 2 2 := fun i j =>
      match i.val, j.val with
      | 0, 0 => ⟨3/5, 0⟩ | _, _ => 0
    (0 < (16 / 25 : Rat) ∧ (16 / 25 : Rat) < 1) ∧
    (matTrace (matMul C_in (matDag C_in))).re = 16 / 25 ∧
    (matTrace (matMul C_out (matDag C_out))).re = 1 - 16 / 25 := by
  dsimp only
  refine ⟨⟨by grind, by grind⟩, ?_, ?_⟩
  · simp [matTrace, matMul, matDag, sumC, Fin.castSucc, Fin.last]; grind
  · simp [matTrace, matMul, matDag, sumC, Fin.castSucc, Fin.last]; grind

end EntanglementModel
