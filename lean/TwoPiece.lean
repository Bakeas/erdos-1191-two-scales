import Mathlib

/-!
# Erdős Problem #1191: two-piece window inequality.

Informal statement. Let `S ⊆ [a₁, a₁ + L₁)` and `T ⊆ [a₂, a₂ + L₂)` be disjoint finite sets of
integers such that `U = S ∪ T` has distinct differences (every nonzero difference of `U` comes
from exactly one ordered pair). Then for every integer `h ≥ 1`
  |S|² h² / (L₁ + h - 1) + |T|² h² / (L₂ + h - 1) ≤ h (h - 1) + (|S| + |T|) h.

Source: the two-piece window bound behind Proposition 2.3 of the accompanying note (window count
of its Lemma 2.2, after Erdős-Turán and Lindström). The statement was fixed before the proof was
written and is copied verbatim below.

Proof idea (additive-energy form of the window argument). Put `I = {0, …, h-1}`.
* Cauchy-Schwarz (Mathlib `Finset.le_card_add_mul_addEnergy`):
  `|A|² |I|² ≤ |A + I| · E(A, I)`, and `A + I ⊆ [a, a + L + h - 1)`, so
  `(|A| h)² ≤ (L + h - 1) · E(A, I)`.  (`E(A, I)` is the sum of the squared window counts.)
* Split `E(A, I)` = #{(a₁, a₂, b₁, b₂) : a₁ + b₁ = a₂ + b₂} into `a₁ = a₂` (at most `|A| h`
  quadruples) and `a₁ ≠ a₂` (the set `offQuad A h`).
* `offQuad S h` and `offQuad T h` are disjoint and lie in `offQuad (S ∪ T) h`. On that set the map
  `(a₁, a₂, b₁, b₂) ↦ (b₁, b₂)` is injective (because `a₁ - a₂ = b₂ - b₁` is a nonzero difference
  of `S ∪ T`) and lands in the off-diagonal of `I × I`, which has `h² - h` elements.
* Hence `E(S, I) + E(T, I) ≤ (|S| + |T|) h + h (h - 1)`; divide and add.
-/

namespace Erdos1191

/-- Every nonzero difference of `U` comes from exactly one ordered pair. -/
def DiffDistinct (U : Finset ℤ) : Prop :=
  ∀ a ∈ U, ∀ b ∈ U, ∀ c ∈ U, ∀ d ∈ U, a ≠ b → a - b = c - d → a = c ∧ b = d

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

/-- Two-piece window inequality. -/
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

end Erdos1191

#print axioms Erdos1191.two_piece_window
