import DisCoLean.ZW.Diagram
import Mathlib.Algebra.Ring.Defs

/-!
# The rules of the ZW calculus

The axioms of `ZW_R`, Definitions 5.3 to 5.9 of arXiv:1709.08086, each under
the name the thesis gives it, on top of those of a PROP: the diagrams are the
arrows of a strict monoidal category, with a symmetry natural in every
diagram.

Two of them differ in form from the figures of the thesis. `rei1`, equation
(5.3), stands for the axioms `frm` and `frm'` of Definition 5.3, which the
thesis says it can replace, under the name of the list at the end of
Section 5.2. And `m` is the mirror image of the transpose drawn in
Definition 5.4, see `Diagram.m`.

The axioms with no label are data, `Axiom`, with the two sides of each as
diagrams over any ring: their soundness over the integers is a computation,
which every ring inherits.
-/

namespace DisCoLean.ZW

universe u

open Diagram

/-- The axioms of the ZW calculus that carry no label, from `n` wires to `m`:
the involution of the swap, then those of Definitions 5.3 to 5.8. -/
inductive Axiom : ℕ → ℕ → Type
  /-- The swap is an involution, an axiom of PROPs. -/
  | swapSwap : Axiom 2 2
  /-- The left snake equation `adj_L` of the self-duality. -/
  | adj : Axiom 1 1
  /-- The right snake equation `adj_R` of the self-duality. With `adj` (`adj_L`)
  these are the two axioms of the PRO `SDual` of self-dualities,
  arXiv:1709.08086 Definition 4.29, which `CSDual` and so `ZW_wire`
  (Definition 5.3) contain: both are axioms of the thesis's calculus. The rule
  figure at the end of Section 5.2 lists only `adj_L`, the other being implied
  by `contains CSDual`. -/
  | adjR : Axiom 1 1
  /-- The cup is symmetric, `com^co`. -/
  | comCo : Axiom 0 2
  /-- The cap is symmetric, `com`. -/
  | com : Axiom 2 0
  /-- The second Reidemeister move of the crossing, `rei^x_2`. -/
  | rei2 : Axiom 2 2
  /-- The third Reidemeister move of the crossing, `rei^x_3`. -/
  | rei3 : Axiom 3 3
  /-- The two curls of the crossing are equal, `rei^x_1`, equation (5.3). -/
  | rei1 : Axiom 1 1
  /-- A wire slides through a cup, `nat^η_x`. -/
  | natEtaX : Axiom 1 3
  /-- A wire slides through a cap, `nat^ε_x`. -/
  | natEpsX : Axiom 3 1
  /-- `w₃` is symmetric in its first two legs, `sym_{3,L}`. -/
  | sym3L : Axiom 0 3
  /-- `w₃` is symmetric in its last two legs, `sym_{3,R}`. -/
  | sym3R : Axiom 0 3
  /-- `w₂` is symmetric, `sym_2`. -/
  | sym2 : Axiom 0 2
  /-- The left counit law of `w`, `un^co_{w,L}`. -/
  | unCoWL : Axiom 1 1
  /-- The right counit law of `w`, `un^co_{w,R}`. -/
  | unCoWR : Axiom 1 1
  /-- `w` is coassociative and cocommutative, `nat^w_w`. -/
  | natWW : Axiom 1 4
  /-- `w` slides through a crossing, `nat^w_x`. -/
  | natWX : Axiom 2 3
  /-- `w` is cocommutative for the crossing, `com^co_w`. -/
  | comCoW : Axiom 1 2
  /-- `m` and `w` form a bialgebra for the crossing, `nat^m_w`. -/
  | natMW : Axiom 2 2
  /-- `w` copies the unit of `m`, `nat^{mη}_w`. -/
  | natMEtaW : Axiom 0 2
  /-- The counit of `w` deletes the unit of `m`, `nat^{mη}_{εw}`. -/
  | natMEtaEpsW : Axiom 0 0
  /-- The curl is the antipode, `hopf`. -/
  | hopf : Axiom 1 1
  /-- The negation is an involution, `inv`. -/
  | inv : Axiom 1 1
  /-- The negation slides through a crossing up to a curl, `ant^n_x`. -/
  | antNX : Axiom 2 2
  /-- `z₃` is symmetric in its first two legs, `sym_{z,L}`. -/
  | symZL : Axiom 0 3
  /-- `z₃` is symmetric in its last two legs, `sym_{z,R}`. -/
  | symZR : Axiom 0 3
  /-- The right counit law of `c`, `un^co_{z,R}`. -/
  | unCoZR : Axiom 1 1
  /-- `c` is coassociative and cocommutative, `nat^z_z`. -/
  | natZZ : Axiom 1 4
  /-- The curl is a comodule homomorphism for `c`, `ph`. -/
  | ph : Axiom 1 2
  /-- The negation is a comonoid homomorphism for `c`, `nat^n_c`. -/
  | natNC : Axiom 1 2
  /-- `m` and `c` form a bialgebra, `nat^m_c`. -/
  | natMC : Axiom 2 2
  /-- A copy then a multiplication is zero on `|1⟩`, `loop`. -/
  | loop : Axiom 1 1
  /-- A crossing between two copies of the legs of a `w` is a swap, `unx`. -/
  | unx : Axiom 1 4
  deriving DecidableEq, Repr

/-- The left-hand side of an axiom, over any `R`. -/
def Axiom.lhs (R : Type u) : {n m : ℕ} → Axiom n m → Diagram R n m
  | _, _, .swapSwap => swap ⨾ swap
  | _, _, .adj => (id 1 ⊗ cup) ⨾ (cap ⊗ id 1)
  | _, _, .adjR => (cup ⊗ id 1) ⨾ (id 1 ⊗ cap)
  | _, _, .comCo => cup ⨾ swap
  | _, _, .com => swap ⨾ cap
  | _, _, .rei2 => cross ⨾ cross
  | _, _, .rei3 => (cross ⊗ id 1) ⨾ (id 1 ⊗ cross) ⨾ (cross ⊗ id 1)
  | _, _, .rei1 => curl
  | _, _, .natEtaX => (cup ⊗ id 1) ⨾ (id 1 ⊗ cross) ⨾ (cross ⊗ id 1)
  | _, _, .natEpsX => (id 1 ⊗ cross) ⨾ (cross ⊗ id 1) ⨾ (id 1 ⊗ cap)
  | _, _, .sym3L => w3 ⨾ (swap ⊗ id 1)
  | _, _, .sym3R => w3 ⨾ (id 1 ⊗ swap)
  | _, _, .sym2 => w2 ⨾ swap
  | _, _, .unCoWL => w ⨾ (discardW ⊗ id 1)
  | _, _, .unCoWR => w ⨾ (id 1 ⊗ discardW)
  | _, _, .natWW => w ⨾ (w ⊗ w) ⨾ (id 1 ⊗ swap ⊗ id 1)
  | _, _, .natWX => (w ⊗ id 1) ⨾ (id 1 ⊗ cross) ⨾ (cross ⊗ id 1)
  | _, _, .comCoW => w ⨾ cross
  | _, _, .natMW => (w ⊗ w) ⨾ (id 1 ⊗ cross ⊗ id 1) ⨾ (m ⊗ m)
  | _, _, .natMEtaW => unitW ⊗ unitW
  | _, _, .natMEtaEpsW => id 0
  | _, _, .hopf => w ⨾ (id 1 ⊗ curl) ⨾ m
  | _, _, .inv => not ⨾ not
  | _, _, .antNX => (not ⊗ id 1) ⨾ cross
  | _, _, .symZL => z3 ⨾ (swap ⊗ id 1)
  | _, _, .symZR => z3 ⨾ (id 1 ⊗ swap)
  | _, _, .unCoZR => c ⨾ (id 1 ⊗ discardZ)
  | _, _, .natZZ => c ⨾ (c ⊗ c) ⨾ (id 1 ⊗ swap ⊗ id 1)
  | _, _, .ph => c ⨾ (curl ⊗ id 1)
  | _, _, .natNC => c ⨾ (not ⊗ not)
  | _, _, .natMC => (c ⊗ c) ⨾ (id 1 ⊗ swap ⊗ id 1) ⨾ (m ⊗ m)
  | _, _, .loop => c ⨾ m
  | _, _, .unx => w ⨾ (c ⊗ c) ⨾ (id 1 ⊗ cross ⊗ id 1)

/-- The right-hand side of an axiom, over any `R`. -/
def Axiom.rhs (R : Type u) : {n m : ℕ} → Axiom n m → Diagram R n m
  | _, _, .swapSwap => id 2
  | _, _, .adj => id 1
  | _, _, .adjR => id 1
  | _, _, .comCo => cup
  | _, _, .com => cap
  | _, _, .rei2 => id 2
  | _, _, .rei3 => (id 1 ⊗ cross) ⨾ (cross ⊗ id 1) ⨾ (id 1 ⊗ cross)
  | _, _, .rei1 => curlRight
  | _, _, .natEtaX => id 1 ⊗ cup
  | _, _, .natEpsX => cap ⊗ id 1
  | _, _, .sym3L => w3
  | _, _, .sym3R => w3
  | _, _, .sym2 => w2
  | _, _, .unCoWL => id 1
  | _, _, .unCoWR => id 1
  | _, _, .natWW => w ⨾ (w ⊗ w)
  | _, _, .natWX => cross ⨾ (id 1 ⊗ w)
  | _, _, .comCoW => w
  | _, _, .natMW => m ⨾ w
  | _, _, .natMEtaW => unitW ⨾ w
  | _, _, .natMEtaEpsW => unitW ⨾ discardW
  | _, _, .hopf => discardW ⨾ unitW
  | _, _, .inv => id 1
  | _, _, .antNX => cross ⨾ (curl ⊗ not)
  | _, _, .symZL => z3
  | _, _, .symZR => z3
  | _, _, .unCoZR => id 1
  | _, _, .natZZ => c ⨾ (c ⊗ c)
  | _, _, .ph => curl ⨾ c
  | _, _, .natNC => not ⨾ c
  | _, _, .natMC => m ⨾ c
  | _, _, .loop => discardW ⨾ unitW
  | _, _, .unx => w ⨾ (c ⊗ c) ⨾ (id 1 ⊗ swap ⊗ id 1)

variable {R : Type u} [CommRing R]

/-- The rules of the ZW calculus over `R`: the axioms of a PROP, the axioms
with no label, and those of the labels, Definition 5.9. -/
inductive Rule : {n m : ℕ} → Diagram R n m → Diagram R n m → Prop
  /-- The identity is a left unit of the composition. -/
  | id_comp {n m : ℕ} (a : Diagram R n m) : Rule (id n ⨾ a) a
  /-- The identity is a right unit of the composition. -/
  | comp_id {n m : ℕ} (a : Diagram R n m) : Rule (a ⨾ id m) a
  /-- The composition is associative. -/
  | comp_assoc {n m k l : ℕ} (a : Diagram R n m) (b : Diagram R m k) (c : Diagram R k l) :
      Rule (a ⨾ b ⨾ c) (a ⨾ (b ⨾ c))
  /-- The interchange law: the tensor is a functor. -/
  | tensor_comp {n m k n' m' k' N M K : ℕ} (a : Diagram R n m) (b : Diagram R n' m')
      (c : Diagram R m k) (d : Diagram R m' k') (hn : N = n + n') (hm : M = m + m')
      (hk : K = k + k') :
      Rule (tensor a b hn hm ⨾ tensor c d hm hk) (tensor (a ⨾ c) (b ⨾ d) hn hk)
  /-- The tensor of two identities is the identity. -/
  | tensor_id {n n' N : ℕ} (h : N = n + n') : Rule (tensor (id n) (id n') h h) (id N)
  /-- No wire is a right unit of the tensor. -/
  | tensor_unit {n m : ℕ} (a : Diagram R n m) : Rule (a ⊗ id 0) a
  /-- No wire is a left unit of the tensor. -/
  | unit_tensor {n m : ℕ} (a : Diagram R n m) (hn : n = 0 + n) (hm : m = 0 + m) :
      Rule (tensor (id 0) a hn hm) a
  /-- The tensor is associative. -/
  | tensor_assoc {n₁ m₁ n₂ m₂ n₃ m₃ n₁₂ m₁₂ n₂₃ m₂₃ N M : ℕ} (a : Diagram R n₁ m₁)
      (b : Diagram R n₂ m₂) (c : Diagram R n₃ m₃) (hn₁₂ : n₁₂ = n₁ + n₂) (hm₁₂ : m₁₂ = m₁ + m₂)
      (hn : N = n₁₂ + n₃) (hm : M = m₁₂ + m₃) (hn₂₃ : n₂₃ = n₂ + n₃) (hm₂₃ : m₂₃ = m₂ + m₃)
      (hn' : N = n₁ + n₂₃) (hm' : M = m₁ + m₂₃) :
      Rule (tensor (tensor a b hn₁₂ hm₁₂) c hn hm) (tensor a (tensor b c hn₂₃ hm₂₃) hn' hm')
  /-- The symmetry is natural: a diagram slides through a wire. -/
  | swap_natural {n m : ℕ} (a : Diagram R n m) :
      Rule ((a ⊗ id 1) ⨾ swaps m) (swaps n ⨾ tensor (id 1) a rfl rfl)
  /-- An axiom with no label. -/
  | ax {n m : ℕ} (v : Axiom n m) : Rule (v.lhs R) (v.rhs R)
  /-- The wire labelled `1` is the identity, `rng_1`. -/
  | rng1 : Rule (label 1) (id 1)
  /-- The wire labelled `-1` is the curl, `rng_{-1}`. -/
  | rngNeg : Rule (label (-1)) curl
  /-- Composition multiplies the labels, `rng_×`. -/
  | rngMul (r s : R) : Rule (label r ⨾ label s) (label (r * s))
  /-- Convolution by `w` and `m` adds the labels, `rng_+`. -/
  | rngAdd (r s : R) : Rule (w ⨾ (label r ⊗ label s) ⨾ m) (label (r + s))
  /-- A label is a comonoid homomorphism for `w`, `nat^r_c`. -/
  | natRC (r : R) : Rule (w ⨾ (label r ⊗ label r)) (label r ⨾ w)
  /-- The counit of `w` deletes a label, `nat^r_{εc}`. -/
  | natREps (r : R) : Rule discardW (label r ⨾ discardW)
  /-- A label is a comodule homomorphism for `c`, `ph^r`. -/
  | phR (r : R) : Rule (c ⨾ (label r ⊗ id 1)) (label r ⨾ c)

/-- Two diagrams are equal in the ZW calculus: the congruence the rules
generate. -/
inductive Eqv : {n m : ℕ} → Diagram R n m → Diagram R n m → Prop
  | rule {n m : ℕ} {a b : Diagram R n m} : Rule a b → Eqv a b
  | refl {n m : ℕ} (a : Diagram R n m) : Eqv a a
  | symm {n m : ℕ} {a b : Diagram R n m} : Eqv a b → Eqv b a
  | trans {n m : ℕ} {a b c : Diagram R n m} : Eqv a b → Eqv b c → Eqv a c
  | comp {n m k : ℕ} {a a' : Diagram R n m} {b b' : Diagram R m k} :
      Eqv a a' → Eqv b b' → Eqv (a ⨾ b) (a' ⨾ b')
  | tensor {n m n' m' N M : ℕ} {a a' : Diagram R n m} {b b' : Diagram R n' m'}
      (hn : N = n + n') (hm : M = m + m') :
      Eqv a a' → Eqv b b' → Eqv (tensor a b hn hm) (tensor a' b' hn hm)

/-- Equality in the ZW calculus. -/
scoped infix:50 " ≈ " => Eqv

end DisCoLean.ZW
