import Mathlib

/-!
# Erdős Problem #1191: Sidon bridge and placement lemma.

The statements were fixed before the proofs were written and are copied verbatim; only each
proof placeholder was replaced by a proof. Helper lemmas were added between the statements.

* `sidonZ_diffDistinct`: a Sidon set of integers has distinct differences.
  If `a - b = c - d` with `a ≠ b`, then `a + d = c + b`; Sidon gives `a = c ∧ d = b` or
  `a = b ∧ d = c`, and the second case is excluded.
* `two_piece_window_sidon`: the two-piece window inequality of `TwoPiece.lean` with the
  hypothesis "Sidon" in place of "distinct differences". The lemma `two_piece_window` and its
  helpers are copied below unchanged (under the namespace `Erdos1191B`), so this file needs
  only `import Mathlib`.
* `placement` (Proposition 2.1 of the accompanying note, (b) ⇒ (a), finite core):
  if `S ⊆ [0, X]` and `T ⊆ [0, B]` are Sidon,
  `D(S) ∩ D(T) = ∅` (as nonzero differences), and `M > 2X`, `M > X + B`, then `S ∪ (T + M)` is
  Sidon. The pair sums of `S ∪ (T + M)` with `k` elements from `T + M` lie in `[0, 2X]` (`k = 0`),
  `[M, M + X + B]` (`k = 1`) or `[2M, 2M + 2B]` (`k = 2`); these ranges are disjoint, so both
  sides of `a + b = c + d` have the same `k`. For `k = 0, 2` use Sidon of `S`, `T`. For `k = 1`,
  `s + t = s' + t'` with `s ≠ s'` would give `s - s' = t' - t`, a common nonzero difference.

At the end, an extra section compares `SidonN`/`SidonZ` with a verbatim copy of `IsSidon` from
formal-conjectures (`sidonN_iff_isSidonFC`, `sidonZ_iff_isSidonFC`).
-/

namespace Erdos1191B

def DiffDistinct (U : Finset ℤ) : Prop :=
  ∀ a ∈ U, ∀ b ∈ U, ∀ c ∈ U, ∀ d ∈ U, a ≠ b → a - b = c - d → a = c ∧ b = d

def SidonZ (A : Finset ℤ) : Prop :=
  ∀ a ∈ A, ∀ b ∈ A, ∀ c ∈ A, ∀ d ∈ A, a + b = c + d → (a = c ∧ b = d) ∨ (a = d ∧ b = c)

def SidonN (A : Finset ℕ) : Prop :=
  ∀ a ∈ A, ∀ b ∈ A, ∀ c ∈ A, ∀ d ∈ A, a + b = c + d → (a = c ∧ b = d) ∨ (a = d ∧ b = c)

/-! ## Copy of the proof of `two_piece_window` (from `TwoPiece.lean`, unchanged) -/

section TwoPieceCopy

section Helpers

open scoped Pointwise

/-- The offset set `I = {0, …, h-1}` has `h` elements. -/
lemma card_offsets (h : ℕ) : (Finset.Ico (0:ℤ) (h:ℤ)).card = h := by
  simp

/-- If `A ⊆ [a, a + L)` then `A + I ⊆ [a, a + L + h - 1)`, so `|A + I| ≤ L + h - 1`. -/
lemma card_add_offsets_le (A : Finset ℤ) (a : ℤ) (L h : ℕ) (hL : 0 < L) (hh : 0 < h)
    (hA : ∀ x ∈ A, a ≤ x ∧ x < a + L) :
    (A + Finset.Ico (0:ℤ) (h:ℤ)).card + 1 ≤ L + h := by
  have hsub : A + Finset.Ico (0:ℤ) (h:ℤ) ⊆ Finset.Ico a (a + L + h - 1) := by
    intro z hz
    rw [Finset.mem_add] at hz
    obtain ⟨x, hx, y, hy, rfl⟩ := hz
    rw [Finset.mem_Ico] at hy ⊢
    have := hA x hx
    omega
  have := Finset.card_le_card hsub
  rw [Int.card_Ico] at this
  omega

/-- Window Cauchy-Schwarz: `(|A| h)² ≤ (L + h - 1) E(A, I)`, written without
subtraction as `(|A| h)² + E ≤ (L + h) E`. -/
lemma cs_window (A : Finset ℤ) (a : ℤ) (L h : ℕ) (hL : 0 < L) (hh : 0 < h)
    (hA : ∀ x ∈ A, a ≤ x ∧ x < a + L) :
    (A.card * h) ^ 2 + Finset.addEnergy A (Finset.Ico (0:ℤ) (h:ℤ))
      ≤ (L + h) * Finset.addEnergy A (Finset.Ico (0:ℤ) (h:ℤ)) := by
  have h1 := Finset.le_card_add_mul_addEnergy A (Finset.Ico (0:ℤ) (h:ℤ))
  have h2 := card_add_offsets_le A a L h hL hh hA
  rw [card_offsets] at h1
  generalize Finset.addEnergy A (Finset.Ico (0:ℤ) (h:ℤ)) = E at h1 ⊢
  generalize (A + Finset.Ico (0:ℤ) (h:ℤ)).card = c at h1 h2
  calc (A.card * h) ^ 2 + E = A.card ^ 2 * h ^ 2 + E := by ring
    _ ≤ c * E + E := Nat.add_le_add_right h1 _
    _ = (c + 1) * E := by ring
    _ ≤ (L + h) * E := Nat.mul_le_mul_right _ h2

end Helpers

/-- Off-diagonal energy quadruples `((a₁, a₂), (b₁, b₂))` with `a₁, a₂ ∈ A`, `b₁, b₂ ∈ I`,
`a₁ + b₁ = a₂ + b₂` and `a₁ ≠ a₂`. -/
def offQuad (A : Finset ℤ) (h : ℕ) : Finset ((ℤ × ℤ) × (ℤ × ℤ)) :=
  ((A ×ˢ A) ×ˢ (Finset.Ico (0:ℤ) (h:ℤ) ×ˢ Finset.Ico (0:ℤ) (h:ℤ))).filter
    (fun x => x.1.1 + x.2.1 = x.1.2 + x.2.2 ∧ x.1.1 ≠ x.1.2)

/-- The diagonal quadruples (`a₁ = a₂`, hence `b₁ = b₂`) number at most `|A| h`. -/
lemma energy_split (A : Finset ℤ) (h : ℕ) :
    Finset.addEnergy A (Finset.Ico (0:ℤ) (h:ℤ)) ≤ A.card * h + (offQuad A h).card := by
  unfold Finset.addEnergy
  rw [← Finset.card_filter_add_card_filter_not (p := fun x : (ℤ × ℤ) × (ℤ × ℤ) => x.1.1 = x.1.2)]
  apply Nat.add_le_add
  · have hc : A.card * h = (A ×ˢ Finset.Ico (0:ℤ) (h:ℤ)).card := by
      rw [Finset.card_product, card_offsets]
    rw [hc]
    apply Finset.card_le_card_of_injOn (fun x => (x.1.1, x.2.1))
    · intro x hx
      simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_product] at hx
      simp only [Finset.mem_coe, Finset.mem_product]
      exact ⟨hx.1.1.1.1, hx.1.1.2.1⟩
    · intro x hx y hy hxy
      simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_product] at hx hy
      simp only [Prod.mk.injEq] at hxy
      obtain ⟨⟨⟨⟨_, _⟩, _, _⟩, hx1⟩, hx2⟩ := hx
      obtain ⟨⟨⟨⟨_, _⟩, _, _⟩, hy1⟩, hy2⟩ := hy
      ext <;> omega
  · apply le_of_eq
    unfold offQuad
    rw [Finset.filter_filter]

lemma offQuad_union_sub (S T : Finset ℤ) (h : ℕ) :
    offQuad S h ∪ offQuad T h ⊆ offQuad (S ∪ T) h := by
  intro x hx
  simp only [offQuad, Finset.mem_union, Finset.mem_filter, Finset.mem_product] at hx ⊢
  tauto

lemma offQuad_disjoint (S T : Finset ℤ) (h : ℕ) (hST : Disjoint S T) :
    Disjoint (offQuad S h) (offQuad T h) := by
  rw [Finset.disjoint_left]
  intro x hxS hxT
  simp only [offQuad, Finset.mem_filter, Finset.mem_product] at hxS hxT
  exact Finset.disjoint_left.mp hST hxS.1.1.1 hxT.1.1.1

/-- Distinct differences: `(a₁, a₂, b₁, b₂) ↦ (b₁, b₂)` is injective on
`offQuad U h` and lands in the off-diagonal of `I × I`. -/
lemma offQuad_card_le (U : Finset ℤ) (h : ℕ) (hU : DiffDistinct U) :
    (offQuad U h).card ≤ (Finset.Ico (0:ℤ) (h:ℤ)).offDiag.card := by
  apply Finset.card_le_card_of_injOn (fun x => x.2)
  · intro x hx
    simp only [offQuad, Finset.mem_coe, Finset.mem_filter, Finset.mem_product] at hx
    simp only [Finset.mem_coe, Finset.mem_offDiag]
    obtain ⟨⟨⟨_, _⟩, h3, h4⟩, h5, h6⟩ := hx
    refine ⟨h3, h4, ?_⟩
    intro heq
    apply h6
    omega
  · intro x hx y hy hxy
    simp only [offQuad, Finset.mem_coe, Finset.mem_filter, Finset.mem_product] at hx hy
    obtain ⟨⟨⟨hx1, hx2⟩, _, _⟩, hx5, hx6⟩ := hx
    obtain ⟨⟨⟨hy1, hy2⟩, _, _⟩, hy5, hy6⟩ := hy
    have hb : x.2 = y.2 := hxy
    have hd : x.1.1 - x.1.2 = y.1.1 - y.1.2 := by
      have e1 : x.2.1 = y.2.1 := by rw [hb]
      have e2 : x.2.2 = y.2.2 := by rw [hb]
      omega
    obtain ⟨hc1, hc2⟩ := hU _ hx1 _ hx2 _ hy1 _ hy2 hx6 hd
    exact Prod.ext (Prod.ext hc1 hc2) hb

/-- `E(S, I) + E(T, I) ≤ (|S| + |T|) h + h (h - 1)`, written without subtraction. -/
lemma energy_pair (S T : Finset ℤ) (h : ℕ) (hST : Disjoint S T) (hU : DiffDistinct (S ∪ T)) :
    Finset.addEnergy S (Finset.Ico (0:ℤ) (h:ℤ)) + Finset.addEnergy T (Finset.Ico (0:ℤ) (h:ℤ)) + h
      ≤ (S.card + T.card) * h + h * h := by
  have e1 := energy_split S h
  have e2 := energy_split T h
  have hq : (offQuad S h).card + (offQuad T h).card ≤ (Finset.Ico (0:ℤ) (h:ℤ)).offDiag.card := by
    rw [← Finset.card_union_of_disjoint (offQuad_disjoint S T h hST)]
    exact (Finset.card_le_card (offQuad_union_sub S T h)).trans (offQuad_card_le _ h hU)
  rw [Finset.offDiag_card, card_offsets] at hq
  have hhh : h ≤ h * h := Nat.le_mul_self h
  have : (S.card + T.card) * h = S.card * h + T.card * h := by ring
  omega

/-- Two-piece window inequality; copy of `Erdos1191.two_piece_window`. -/
theorem two_piece_window (S T : Finset ℤ) (a₁ a₂ : ℤ) (L₁ L₂ h : ℕ)
    (hL₁ : 0 < L₁) (hL₂ : 0 < L₂) (hh : 0 < h)
    (hS : ∀ x ∈ S, a₁ ≤ x ∧ x < a₁ + L₁)
    (hT : ∀ x ∈ T, a₂ ≤ x ∧ x < a₂ + L₂)
    (hST : Disjoint S T) (hU : DiffDistinct (S ∪ T)) :
    (S.card : ℝ) ^ 2 * (h : ℝ) ^ 2 / ((L₁ : ℝ) + h - 1)
      + (T.card : ℝ) ^ 2 * (h : ℝ) ^ 2 / ((L₂ : ℝ) + h - 1)
      ≤ (h : ℝ) * ((h : ℝ) - 1) + ((S.card : ℝ) + T.card) * h := by
  have c1 := cs_window S a₁ L₁ h hL₁ hh hS
  have c2 := cs_window T a₂ L₂ h hL₂ hh hT
  have ep := energy_pair S T h hST hU
  generalize Finset.addEnergy S (Finset.Ico (0:ℤ) (h:ℤ)) = e₁ at c1 ep
  generalize Finset.addEnergy T (Finset.Ico (0:ℤ) (h:ℤ)) = e₂ at c2 ep
  have r1 : (S.card : ℝ) ^ 2 * (h : ℝ) ^ 2 + e₁ ≤ ((L₁ : ℝ) + h) * e₁ := by
    rw [← mul_pow]; exact_mod_cast c1
  have r2 : (T.card : ℝ) ^ 2 * (h : ℝ) ^ 2 + e₂ ≤ ((L₂ : ℝ) + h) * e₂ := by
    rw [← mul_pow]; exact_mod_cast c2
  have rp : (e₁ : ℝ) + e₂ + h ≤ ((S.card : ℝ) + T.card) * h + h * h := by
    exact_mod_cast ep
  have hL₁' : (1:ℝ) ≤ L₁ := by exact_mod_cast hL₁
  have hL₂' : (1:ℝ) ≤ L₂ := by exact_mod_cast hL₂
  have hh' : (1:ℝ) ≤ h := by exact_mod_cast hh
  have d1 : (S.card : ℝ) ^ 2 * (h : ℝ) ^ 2 / ((L₁ : ℝ) + h - 1) ≤ e₁ := by
    rw [div_le_iff₀ (by linarith)]
    linarith
  have d2 : (T.card : ℝ) ^ 2 * (h : ℝ) ^ 2 / ((L₂ : ℝ) + h - 1) ≤ e₂ := by
    rw [div_le_iff₀ (by linarith)]
    linarith
  linarith

end TwoPieceCopy

/-! ## The three main statements -/

theorem sidonZ_diffDistinct (U : Finset ℤ) (hU : SidonZ U) : DiffDistinct U := by
  intro a ha b hb c hc d hd hab hdiff
  have hsum : a + d = c + b := by omega
  rcases hU a ha d hd c hc b hb hsum with ⟨h1, h2⟩ | ⟨h1, _⟩
  · exact ⟨h1, h2.symm⟩
  · exact absurd h1 hab

theorem two_piece_window_sidon (S T : Finset ℤ) (a₁ a₂ : ℤ) (L₁ L₂ h : ℕ)
    (hL₁ : 0 < L₁) (hL₂ : 0 < L₂) (hh : 0 < h)
    (hS : ∀ x ∈ S, a₁ ≤ x ∧ x < a₁ + L₁)
    (hT : ∀ x ∈ T, a₂ ≤ x ∧ x < a₂ + L₂)
    (hST : Disjoint S T) (hU : SidonZ (S ∪ T)) :
    (S.card : ℝ) ^ 2 * (h : ℝ) ^ 2 / ((L₁ : ℝ) + h - 1)
      + (T.card : ℝ) ^ 2 * (h : ℝ) ^ 2 / ((L₂ : ℝ) + h - 1)
      ≤ (h : ℝ) * ((h : ℝ) - 1) + ((S.card : ℝ) + T.card) * h := by
  exact two_piece_window S T a₁ a₂ L₁ L₂ h hL₁ hL₂ hh hS hT hST (sidonZ_diffDistinct _ hU)

section PlacementHelpers

/-- Mixed case of the placement lemma: if `s + t = s' + t'` with `s, s' ∈ S`, `t, t' ∈ T` and
the nonzero differences of `S` and `T` are disjoint, then `s = s'` and `t = t'`. -/
lemma placement_mixed (S T : Finset ℕ)
    (hD : ∀ a ∈ S, ∀ b ∈ S, ∀ c ∈ T, ∀ d ∈ T, a ≠ b → (a : ℤ) - b ≠ (c : ℤ) - d)
    (s : ℕ) (hs : s ∈ S) (s' : ℕ) (hs' : s' ∈ S) (t : ℕ) (ht : t ∈ T) (t' : ℕ) (ht' : t' ∈ T)
    (h : s + t = s' + t') : s = s' ∧ t = t' := by
  by_cases hss : s = s'
  · exact ⟨hss, by omega⟩
  · exact absurd (by omega) (hD s hs s' hs' t' ht' t ht hss)

/-- Every element of `S ∪ (T + M)` is either in `S` (and at most `X`) or of the form `t + M`
with `t ∈ T` (and `t ≤ B`). -/
lemma placement_cases (S T : Finset ℕ) (X B M : ℕ)
    (hSX : ∀ x ∈ S, x ≤ X) (hTB : ∀ x ∈ T, x ≤ B) (x : ℕ)
    (hx : x ∈ S ∪ T.image (· + M)) :
    (x ∈ S ∧ x ≤ X) ∨ ∃ t ∈ T, t ≤ B ∧ x = t + M := by
  rw [Finset.mem_union, Finset.mem_image] at hx
  rcases hx with hx | ⟨t, ht, rfl⟩
  · exact Or.inl ⟨hx, hSX x hx⟩
  · exact Or.inr ⟨t, ht, hTB t ht, rfl⟩

end PlacementHelpers

/-- Placement lemma (Proposition 2.1 of the accompanying note, (b) ⇒ (a), finite core). -/
theorem placement (S T : Finset ℕ) (X B M : ℕ)
    (hS : SidonN S) (hT : SidonN T)
    (hSX : ∀ x ∈ S, x ≤ X) (hTB : ∀ x ∈ T, x ≤ B)
    (hM1 : 2 * X < M) (hM2 : X + B < M)
    (hD : ∀ a ∈ S, ∀ b ∈ S, ∀ c ∈ T, ∀ d ∈ T, a ≠ b → (a : ℤ) - b ≠ (c : ℤ) - d) :
    SidonN (S ∪ T.image (· + M)) := by
  intro a₀ ha₀ b₀ hb₀ c₀ hc₀ d₀ hd₀ habcd
  -- Classify each of the four elements: in `S`, or `t + M` with `t ∈ T`.
  rcases placement_cases S T X B M hSX hTB a₀ ha₀ with ⟨ha, haX⟩ | ⟨a, ha, haB, rfl⟩ <;>
  rcases placement_cases S T X B M hSX hTB b₀ hb₀ with ⟨hb, hbX⟩ | ⟨b, hb, hbB, rfl⟩ <;>
  rcases placement_cases S T X B M hSX hTB c₀ hc₀ with ⟨hc, hcX⟩ | ⟨c, hc, hcB, rfl⟩ <;>
  rcases placement_cases S T X B M hSX hTB d₀ hd₀ with ⟨hd, hdX⟩ | ⟨d, hd, hdB, rfl⟩
  -- 16 cases. If the two sides have a different number of elements of `T + M`, the sum ranges
  -- `[0, 2X]`, `[M, M + X + B]`, `[2M, 2M + 2B]` separate them (`omega`, using `hM1`, `hM2`).
  -- Otherwise: all four in `S` (Sidon of `S`); all four in `T + M` (Sidon of `T`); or one
  -- element of `S` and one of `T + M` on each side (`placement_mixed`, using `hD`).
  all_goals first
    | omega
    | exact hS a₀ ha b₀ hb c₀ hc d₀ hd habcd
    | (have := hT a ha b hb c hc d hd (by omega); omega)
    | (have := placement_mixed S T hD a₀ ha c₀ hc b hb d hd (by omega); omega)
    | (have := placement_mixed S T hD a₀ ha d₀ hd b hb c hc (by omega); omega)
    | (have := placement_mixed S T hD b₀ hb c₀ hc a ha d hd (by omega); omega)
    | (have := placement_mixed S T hD b₀ hb d₀ hd a ha c hc (by omega); omega)

/-! ## Comparison with `IsSidon` of formal-conjectures (extra, not part of the main statements)

`IsSidonFC` is a verbatim copy (renamed) of `IsSidon` from google-deepmind/formal-conjectures,
file `FormalConjecturesForMathlib/Combinatorics/Basic.lean` (main as of 2026-12-28, last changed
in commit e67fd72; byte-identical to the copy at commit 5f2098d). The file was read as text only,
not imported or compiled.
Copyright 2025 The Formal Conjectures Authors. Licensed under the Apache License, Version 2.0. -/

section IsSidonComparison

/-- Copy of formal-conjectures' `IsSidon` (there: root namespace, `[AddCommMonoid α]`). -/
def IsSidonFC {α : Type*} [AddCommMonoid α] (A : Set α) : Prop :=
  ∀ i₁ ∈ A, ∀ j₁ ∈ A, ∀ i₂ ∈ A, ∀ j₂ ∈ A,
    i₁ + i₂ = j₁ + j₂ → (i₁ = j₁ ∧ i₂ = j₂) ∨ (i₁ = j₂ ∧ i₂ = j₁)

/-- `SidonN` on a finite set of naturals is `IsSidon` of its coercion to `Set ℕ`
(the two definitions differ only in the order of the quantifiers). -/
theorem sidonN_iff_isSidonFC (A : Finset ℕ) : SidonN A ↔ IsSidonFC (A : Set ℕ) := by
  constructor
  · intro h i₁ hi₁ j₁ hj₁ i₂ hi₂ j₂ hj₂ hsum
    exact h i₁ hi₁ i₂ hi₂ j₁ hj₁ j₂ hj₂ hsum
  · intro h a ha b hb c hc d hd hsum
    exact h a ha c hc b hb d hd hsum

/-- The same for `SidonZ` on finite sets of integers. -/
theorem sidonZ_iff_isSidonFC (A : Finset ℤ) : SidonZ A ↔ IsSidonFC (A : Set ℤ) := by
  constructor
  · intro h i₁ hi₁ j₁ hj₁ i₂ hi₂ j₂ hj₂ hsum
    exact h i₁ hi₁ i₂ hi₂ j₁ hj₁ j₂ hj₂ hsum
  · intro h a ha b hb c hc d hd hsum
    exact h a ha c hc b hb d hd hsum

/-- For an arbitrary (possibly infinite) `A : Set ℕ`: `IsSidon A` holds iff every finite subset
of `A` satisfies `SidonN` (a Sidon violation involves at most four elements). -/
theorem isSidonFC_iff_forall_finset (A : Set ℕ) :
    IsSidonFC A ↔ ∀ F : Finset ℕ, (F : Set ℕ) ⊆ A → SidonN F := by
  constructor
  · intro h F hF a ha b hb c hc d hd hsum
    exact h a (hF ha) c (hF hc) b (hF hb) d (hF hd) hsum
  · intro h i₁ hi₁ j₁ hj₁ i₂ hi₂ j₂ hj₂ hsum
    have hF : (({i₁, j₁, i₂, j₂} : Finset ℕ) : Set ℕ) ⊆ A := by
      intro x hx
      simp only [Finset.coe_insert, Finset.coe_singleton, Set.mem_insert_iff,
        Set.mem_singleton_iff] at hx
      rcases hx with rfl | rfl | rfl | rfl <;> assumption
    exact h _ hF i₁ (by simp) i₂ (by simp) j₁ (by simp) j₂ (by simp) hsum

end IsSidonComparison

end Erdos1191B

#print axioms Erdos1191B.sidonZ_diffDistinct
#print axioms Erdos1191B.two_piece_window_sidon
#print axioms Erdos1191B.placement
#print axioms Erdos1191B.sidonN_iff_isSidonFC
#print axioms Erdos1191B.sidonZ_iff_isSidonFC
#print axioms Erdos1191B.isSidonFC_iff_forall_finset
