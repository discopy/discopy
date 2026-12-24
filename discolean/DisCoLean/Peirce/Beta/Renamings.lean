import DisCoLean.Peirce.Beta.Negation

/-!
# Renamings of the variables of a context

A context of `N` wires has `N` variables, its projections `proj N i`. A
function `f : Fin n → Fin N` picks `n` of them, and `ren f : Diagram S N n` is
the map that reads them: the tuple of the projections `proj N (f i)`. These
are the maps the Henkin witnesses of a theory will be: a witness is a
variable of a larger context, and no constant is added to the signature.

`tuple n t` is the tuple of `n` maps to one wire, a pair for each, and its
`i`-th projection is `t i`, `tuple_proj`. So two renamings compose as their
functions do, the other way round, `ren_comp`, by `IsMap.ext`: an equation between maps is checked
one projection at a time. The projections of a product are renamings,
`fst_eqv_ren` and `snd_eqv_ren`, and so are a pair of renamings, `pair_ren`,
the identity, `ren_id`, and the copy, `copies_eqv_ren`, each along the
function of `Fin` it is named after.
-/

namespace DisCoLean.Peirce.Beta

open Diagram

variable {S : Signature}

namespace Diagram

/-- The tuple of `n` relations from a context to one wire. -/
def tuple {N : ℕ} : (n : ℕ) → (Fin n → Diagram S N 1) → Diagram S N n
  | 0, _ => discards .white N
  | n + 1, t => pair (tuple n fun i => t i.castSucc) (t (Fin.last n))

/-- The renaming along a function of variables: the tuple of the variables
of a context that the function picks. -/
def ren {N n : ℕ} (f : Fin n → Fin N) : Diagram S N n := tuple n fun i => proj N (f i)

end Diagram

/-! ## Tuples -/

/-- A tuple of maps is a map. -/
theorem IsMap.tuple {N} : ∀ {n} {t : Fin n → Diagram S N 1}, (∀ i, IsMap (t i)) →
    IsMap (Diagram.tuple n t)
  | 0, _, _ => IsMap.discards N
  | _ + 1, _, ht => (IsMap.tuple fun i => ht i.castSucc).pair (ht _)

/-- The `i`-th projection of a tuple of maps is the `i`-th of them. -/
theorem tuple_proj {N} : ∀ {n} {t : Fin n → Diagram S N 1}, (∀ i, IsMap (t i)) →
    ∀ i, tuple n t ⨾ proj n i ≋ t i
  | 0, _, _, i => i.elim0
  | n + 1, t, ht, i => by
    have hi : IsMap (tuple n fun i => t i.castSucc) := IsMap.tuple fun i => ht i.castSucc
    induction i using Fin.lastCases with
    | last => rw [proj_last]; exact pair_last hi (ht _)
    | cast j =>
      rw [proj_castSucc]
      exact (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
        (Eqv.comp .white (pair_init _ (ht _)) (.refl _)).trans
          (tuple_proj (fun i => ht i.castSucc) j)

/-- A map is the tuple of its projections. -/
theorem IsMap.eqv_tuple {N n} {h : Diagram S N n} (hh : IsMap h) :
    h ≋ Diagram.tuple n fun i => h ⨾ Diagram.proj n i :=
  hh.ext (IsMap.tuple fun i => hh.comp (IsMap.proj n i)) fun i =>
    (tuple_proj (fun i => hh.comp (IsMap.proj n i)) i).symm

/-! ## Renamings -/

/-- A renaming is a map. -/
theorem IsMap.ren {N n} (f : Fin n → Fin N) : IsMap (Diagram.ren f : Diagram S N n) :=
  IsMap.tuple fun i => IsMap.proj N (f i)

/-- The `i`-th variable of a renaming is the variable the function picks. -/
theorem ren_proj {N n} (f : Fin n → Fin N) (i : Fin n) :
    (ren f ⨾ proj n i : Diagram S N 1) ≋ proj N (f i) :=
  tuple_proj (fun i => IsMap.proj N (f i)) i

/-- A map with the variables of a renaming is the renaming. -/
theorem IsMap.eqv_ren {N n} {h : Diagram S N n} (hh : IsMap h) (f : Fin n → Fin N)
    (hp : ∀ i, h ⨾ Diagram.proj n i ≋ Diagram.proj N (f i)) : h ≋ Diagram.ren f :=
  hh.ext (IsMap.ren f) fun i => (hp i).trans (ren_proj f i).symm

/-- Renamings compose as their functions do, the other way round. -/
theorem ren_comp {M N n} (g : Fin N → Fin M) (f : Fin n → Fin N) :
    (ren g ⨾ ren f : Diagram S M n) ≋ ren (g ∘ f) :=
  ((IsMap.ren g).comp (IsMap.ren f)).eqv_ren _ fun i =>
    (Eqv.of_equation (.comp_assoc ..)).trans <|
      (Eqv.comp .white (.refl _) (ren_proj f i)).trans (ren_proj g (f i))

/-- The renaming along the identity is the identity. -/
theorem ren_id (n : ℕ) : (ren id : Diagram S n n) ≋ ids .white n :=
  ((IsMap.ids n).eqv_ren id fun _ => Eqv.of_equation (.id_left _)).symm

/-- The first `n` of `n + m` wires are a renaming. -/
theorem fst_eqv_ren (n : ℕ) : ∀ m : ℕ, (fst n m : Diagram S (n + m) n) ≋ ren (Fin.castAdd m)
  | 0 => (fst_zero n).trans (ren_id n).symm
  | m + 1 => (IsMap.fst n (m + 1)).eqv_ren _ fun i => by
    have h : (fst n m ⨾ proj n i : Diagram S (n + m) 1) ≋ proj (n + m) (Fin.castAdd m i) :=
      (Eqv.comp .white (fst_eqv_ren n m) (.refl _)).trans (ren_proj _ i)
    have h' := (Eqv.comp .white (fst_succ n m) (.refl (proj n i))).trans <|
      (Eqv.of_equation (.comp_assoc ..)).trans (Eqv.comp .white (.refl (init (n + m))) h)
    rwa [← proj_castSucc] at h'

/-- The last `m` of `n + m` wires are a renaming. -/
theorem snd_eqv_ren (n : ℕ) : ∀ m : ℕ, (snd n m : Diagram S (n + m) m) ≋ ren (Fin.natAdd n)
  | 0 => (IsMap.snd n 0).eqv_discards
  | m + 1 => (IsMap.snd n (m + 1)).eqv_ren _ fun i => by
    induction i using Fin.lastCases with
    | last =>
      have e : (proj (n + (m + 1)) (Fin.natAdd n (Fin.last m)) : Diagram S _ 1) = last (n + m) :=
        proj_last (n + m)
      rw [proj_last, e]
      exact snd_last n m
    | cast j =>
      have h : (snd n m ⨾ proj m j : Diagram S (n + m) 1) ≋ proj (n + m) (Fin.natAdd n j) :=
        (Eqv.comp .white (snd_eqv_ren n m) (.refl _)).trans (ren_proj _ j)
      have h' := (Eqv.of_equation (.comp_assoc ..)).symm.trans <|
        (Eqv.comp .white (snd_init n m) (.refl (proj m j))).trans <|
          (Eqv.of_equation (.comp_assoc ..)).trans (Eqv.comp .white (.refl (init (n + m))) h)
      have e : (proj (n + (m + 1)) (Fin.natAdd n j.castSucc) : Diagram S _ 1)
          = init (n + m) ⨾ proj (n + m) (Fin.natAdd n j) := proj_castSucc (n + m) (Fin.natAdd n j)
      rw [proj_castSucc, e]
      exact h'

/-- A pair of renamings is the renaming along the two functions appended. -/
theorem pair_ren {N n m} (f : Fin n → Fin N) (g : Fin m → Fin N) :
    (pair (ren f) (ren g) : Diagram S N (n + m)) ≋ ren (Fin.append f g) := by
  refine ((IsMap.ren f).pair (IsMap.ren g)).ext_add (IsMap.ren _) ?_ ?_
  · refine (pair_fst _ (IsMap.ren g)).trans ?_
    have h := (Eqv.comp .white (.refl (ren (Fin.append f g))) (fst_eqv_ren n m)).trans
      (ren_comp (S := S) (Fin.append f g) (Fin.castAdd m))
    have e : Fin.append f g ∘ Fin.castAdd m = f := funext fun i => Fin.append_left f g i
    rw [e] at h
    exact h.symm
  · refine (pair_snd (IsMap.ren f) _).trans ?_
    have h := (Eqv.comp .white (.refl (ren (Fin.append f g))) (snd_eqv_ren n m)).trans
      (ren_comp (S := S) (Fin.append f g) (Fin.natAdd n))
    have e : Fin.append f g ∘ Fin.natAdd n = g := funext fun i => Fin.append_right f g i
    rw [e] at h
    exact h.symm

/-- The copy of `n` wires is the renaming that picks each variable twice. -/
theorem copies_eqv_ren (n : ℕ) :
    (copies .white n : Diagram S n (n + n)) ≋ ren (Fin.append id id) :=
  (Eqv.of_equation (.id_right _)).symm.trans <|
    (Eqv.comp .white (.refl _) (ids_tensor n n)).trans <|
      (Eqv.pair (ren_id n).symm (ren_id n).symm).trans (pair_ren id id)

end DisCoLean.Peirce.Beta
