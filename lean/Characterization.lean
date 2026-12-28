import Mathlib

/-!
# Erdős Problem #1191: characterization of `S ∪ T` Sidon, and the CRT lift.

The statements were fixed before the proofs were written and are copied verbatim; only each
proof placeholder was replaced by a proof. Helper lemmas were added between the statements.

* `sidon_union_iff` (Lemma 4.1 of the accompanying note): if every element of `S` is smaller
  than every element of
  `T`, then `S ∪ T` is Sidon iff `S` and `T` are Sidon, no nonzero difference of `S` is a difference
  of `T`, and there are no relations `s + t₃ = t₁ + t₂` or `t + s₃ = s₁ + s₂`.
  (⇒) Each condition is an instance of the Sidon property of `S ∪ T`; the "trivial" solutions it
  allows would force an element of `S` to equal an element of `T`, against `hlt`.
  (⇐) Split each of the four elements of `a + b = c + d` into `S` or `T` (16 cases). Same number of
  `T`-elements on both sides: all in `S` or all in `T` (Sidon of `S` or of `T`), or one of each on
  each side (helper `mixed_eq`, by the difference condition). Two against zero: impossible by `hlt`.
  Three against one, or one against three: the last two conditions.
* `crt_lift_sidon` (Lemma 6.3 of the accompanying note): with `i = r % k ∈ [0, k-1]`,
  `j = r % M`, the image point is
  `qs * j + c + i`. A relation between two pair sums gives `qs (j₁ + j₂) + (i₁ + i₂) =
  qs (j₃ + j₄) + (i₃ + i₄)` with `0 ≤ iₗ + iₘ ≤ 2k - 2 < qs`, hence `i₁ + i₂ = i₃ + i₄` and
  `j₁ + j₂ = j₃ + j₄`. So `r₁ + r₂ ≡ r₃ + r₄` modulo `M` and modulo `k`, hence modulo `M k`
  (coprimality), and the hypothesis `hSid` applies.
-/

namespace Erdos1191C

def SidonZ (A : Finset ℤ) : Prop :=
  ∀ a ∈ A, ∀ b ∈ A, ∀ c ∈ A, ∀ d ∈ A, a + b = c + d → (a = c ∧ b = d) ∨ (a = d ∧ b = c)

section UnionHelpers

/-- Mixed case: if `s + t = s' + t'` with `s, s' ∈ S`, `t, t' ∈ T`, and no nonzero difference of `S`
is a difference of `T`, then `s = s'` and `t = t'`. -/
lemma mixed_eq (S T : Finset ℤ)
    (hD : ∀ a ∈ S, ∀ b ∈ S, ∀ c ∈ T, ∀ d ∈ T, a ≠ b → a - b ≠ c - d)
    (s : ℤ) (hs : s ∈ S) (s' : ℤ) (hs' : s' ∈ S) (t : ℤ) (ht : t ∈ T) (t' : ℤ) (ht' : t' ∈ T)
    (h : s + t = s' + t') : s = s' ∧ t = t' := by
  by_cases hss : s = s'
  · exact ⟨hss, by omega⟩
  · exact absurd (by omega) (hD s hs s' hs' t' ht' t ht hss)

end UnionHelpers

/-- Lemma 4.1 of the accompanying note: characterization of S ∪ T Sidon when S lies below T. -/
theorem sidon_union_iff (S T : Finset ℤ) (hlt : ∀ s ∈ S, ∀ t ∈ T, s < t) :
    SidonZ (S ∪ T) ↔
      SidonZ S ∧ SidonZ T ∧
      (∀ a ∈ S, ∀ b ∈ S, ∀ c ∈ T, ∀ d ∈ T, a ≠ b → a - b ≠ c - d) ∧
      (∀ s ∈ S, ∀ t₁ ∈ T, ∀ t₂ ∈ T, ∀ t₃ ∈ T, s + t₃ ≠ t₁ + t₂) ∧
      (∀ t ∈ T, ∀ s₁ ∈ S, ∀ s₂ ∈ S, ∀ s₃ ∈ S, t + s₃ ≠ s₁ + s₂) := by
  constructor
  · -- (⇒): every condition is an instance of the Sidon property of `S ∪ T`.
    intro hU
    have uS : ∀ x ∈ S, x ∈ S ∪ T := fun x hx => Finset.mem_union_left T hx
    have uT : ∀ x ∈ T, x ∈ S ∪ T := fun x hx => Finset.mem_union_right S hx
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro a ha b hb c hc d hd h
      exact hU a (uS a ha) b (uS b hb) c (uS c hc) d (uS d hd) h
    · intro a ha b hb c hc d hd h
      exact hU a (uT a ha) b (uT b hb) c (uT c hc) d (uT d hd) h
    · intro a ha b hb c hc d hd hab hdiff
      have hsum : a + d = c + b := by omega
      rcases hU a (uS a ha) d (uT d hd) c (uT c hc) b (uS b hb) hsum with ⟨h1, _⟩ | ⟨h1, _⟩
      · have := hlt a ha c hc
        omega
      · exact hab h1
    · intro s hs t₁ ht₁ t₂ ht₂ t₃ ht₃ h
      rcases hU s (uS s hs) t₃ (uT t₃ ht₃) t₁ (uT t₁ ht₁) t₂ (uT t₂ ht₂) h with
        ⟨h1, _⟩ | ⟨h1, _⟩
      · have := hlt s hs t₁ ht₁
        omega
      · have := hlt s hs t₂ ht₂
        omega
    · intro t ht s₁ hs₁ s₂ hs₂ s₃ hs₃ h
      rcases hU t (uT t ht) s₃ (uS s₃ hs₃) s₁ (uS s₁ hs₁) s₂ (uS s₂ hs₂) h with
        ⟨h1, _⟩ | ⟨h1, _⟩
      · have := hlt s₁ hs₁ t ht
        omega
      · have := hlt s₂ hs₂ t ht
        omega
  · -- (⇐): split each of the four elements into `S` or `T` (16 cases).
    rintro ⟨hS, hT, hD, h4, h5⟩ a ha b hb c hc d hd h
    rw [Finset.mem_union] at ha hb hc hd
    rcases ha with ha | ha <;> rcases hb with hb | hb <;>
    rcases hc with hc | hc <;> rcases hd with hd | hd
    -- Each of the 16 goals is closed by one of the alternatives below (Lean checks every goal).
    all_goals first
      -- all four in `S`, or all four in `T`
      | exact hS a ha b hb c hc d hd h
      | exact hT a ha b hb c hc d hd h
      -- two elements of `S` against two elements of `T`: impossible by `hlt`
      | (have := hlt a ha c hc; have := hlt b hb d hd; omega)
      | (have := hlt c hc a ha; have := hlt d hd b hb; omega)
      -- three elements of `S` and one of `T`: the last condition
      | exact absurd (by omega) (h5 d hd a ha b hb c hc)
      | exact absurd (by omega) (h5 c hc a ha b hb d hd)
      | exact absurd (by omega) (h5 b hb c hc d hd a ha)
      | exact absurd (by omega) (h5 a ha c hc d hd b hb)
      -- one element of `S` and three of `T`: the fourth condition
      | exact absurd (by omega) (h4 d hd a ha b hb c hc)
      | exact absurd (by omega) (h4 c hc a ha b hb d hd)
      | exact absurd (by omega) (h4 a ha c hc d hd b hb)
      | exact absurd (by omega) (h4 b hb c hc d hd a ha)
      -- one element of `S` and one of `T` on each side: the difference condition (`mixed_eq`)
      | (have := mixed_eq S T hD a ha c hc b hb d hd (by omega); omega)
      | (have := mixed_eq S T hD a ha d hd b hb c hc (by omega); omega)
      | (have := mixed_eq S T hD b hb c hc a ha d hd (by omega); omega)
      | (have := mixed_eq S T hD b hb d hd a ha c hc (by omega); omega)

section CRTHelpers

/-- If `q * D = y` with `|y| < q`, then `D = 0`. -/
lemma eq_zero_of_mul_eq_small (q D y : ℤ) (hq : 0 < q) (hy1 : -q < y) (hy2 : y < q)
    (h : q * D = y) : D = 0 := by
  rcases lt_trichotomy D 0 with hD | hD | hD
  · have hD' : D ≤ -1 := by omega
    have : q * D ≤ q * (-1) := mul_le_mul_of_nonneg_left hD' hq.le
    omega
  · exact hD
  · have hD' : 1 ≤ D := by omega
    have : q * 1 ≤ q * D := mul_le_mul_of_nonneg_left hD' hq.le
    omega

/-- Uniqueness of the base-`q` digits: if `q j + i = q j' + i'` with `0 ≤ i, i' < q`, then
`i = i'` and `j = j'`. -/
lemma digits_eq (q j i j' i' : ℤ) (hi0 : 0 ≤ i) (hi1 : i < q) (hi0' : 0 ≤ i') (hi1' : i' < q)
    (h : q * j + i = q * j' + i') : i = i' ∧ j = j' := by
  have hq : 0 < q := by omega
  have hmul : q * (j - j') = i' - i := by rw [mul_sub]; omega
  have hD := eq_zero_of_mul_eq_small q (j - j') (i' - i) hq (by omega) (by omega) hmul
  refine ⟨?_, by omega⟩
  rw [hD, mul_zero] at hmul
  omega

/-- Equal sums of residues give congruent sums. -/
lemma sum_emod_eq (n x₁ x₂ x₃ x₄ : ℤ) (h : x₁ % n + x₂ % n = x₃ % n + x₄ % n) :
    (x₁ + x₂) % n = (x₃ + x₄) % n := by
  rw [Int.add_emod x₁ x₂, Int.add_emod x₃ x₄, h]

end CRTHelpers

/-- Lemma 6.3 of the accompanying note: CRT lift of a Sidon set mod M*k. -/
theorem crt_lift_sidon (E : Finset ℤ) (M k : ℕ) (qs c : ℤ)
    (hM : 0 < M) (hk : 0 < k) (hcop : Nat.Coprime M k)
    (hSid : ∀ r₁ ∈ E, ∀ r₂ ∈ E, ∀ r₃ ∈ E, ∀ r₄ ∈ E,
      (r₁ + r₂) % ((M : ℤ) * k) = (r₃ + r₄) % ((M : ℤ) * k) →
      (r₁ = r₃ ∧ r₂ = r₄) ∨ (r₁ = r₄ ∧ r₂ = r₃))
    (hq : 2 * (k : ℤ) - 1 ≤ qs) :
    SidonZ (E.image (fun r => qs * (r % (M : ℤ)) + c + r % (k : ℤ))) := by
  -- The hypothesis `hM : 0 < M` is not needed by this proof (it only uses `k > 0` and
  -- `Nat.Coprime M k`). The next line mentions it, without using it, only so that the
  -- unused-variable linter does not warn about a hypothesis of the given statement.
  have _ := hM
  intro a ha b hb c' hc d hd h
  obtain ⟨r₁, hr₁, rfl⟩ := Finset.mem_image.mp ha
  obtain ⟨r₂, hr₂, rfl⟩ := Finset.mem_image.mp hb
  obtain ⟨r₃, hr₃, rfl⟩ := Finset.mem_image.mp hc
  obtain ⟨r₄, hr₄, rfl⟩ := Finset.mem_image.mp hd
  -- residues modulo `k` lie in `[0, k - 1]`
  have hkpos : (0 : ℤ) < k := by exact_mod_cast hk
  have lo : ∀ r : ℤ, 0 ≤ r % (k : ℤ) := fun r => Int.emod_nonneg r hkpos.ne'
  have hi : ∀ r : ℤ, r % (k : ℤ) < k := fun r => Int.emod_lt_of_pos r hkpos
  have l1 := lo r₁; have l2 := lo r₂; have l3 := lo r₃; have l4 := lo r₄
  have u1 := hi r₁; have u2 := hi r₂; have u3 := hi r₃; have u4 := hi r₄
  -- the relation, written in base `qs`
  have hrel : qs * (r₁ % (M : ℤ) + r₂ % (M : ℤ)) + (r₁ % (k : ℤ) + r₂ % (k : ℤ))
      = qs * (r₃ % (M : ℤ) + r₄ % (M : ℤ)) + (r₃ % (k : ℤ) + r₄ % (k : ℤ)) := by
    rw [mul_add, mul_add]; linarith
  obtain ⟨hik, hjM⟩ := digits_eq qs _ _ _ _ (by omega) (by omega) (by omega) (by omega) hrel
  -- congruent modulo `M` and modulo `k`, hence modulo `M * k`
  have hmodM : (r₁ + r₂) ≡ (r₃ + r₄) [ZMOD (M : ℤ)] := sum_emod_eq _ _ _ _ _ hjM
  have hmodk : (r₁ + r₂) ≡ (r₃ + r₄) [ZMOD (k : ℤ)] := sum_emod_eq _ _ _ _ _ hik
  have hcop' : ((M : ℤ)).natAbs.Coprime ((k : ℤ)).natAbs := by simpa using hcop
  have hmodMk : (r₁ + r₂) ≡ (r₃ + r₄) [ZMOD (M : ℤ) * k] :=
    (Int.modEq_and_modEq_iff_modEq_mul hcop').mp ⟨hmodM, hmodk⟩
  rcases hSid r₁ hr₁ r₂ hr₂ r₃ hr₃ r₄ hr₄ hmodMk with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · exact Or.inl ⟨rfl, rfl⟩
  · exact Or.inr ⟨rfl, rfl⟩

/-! ## Extras (not part of the main statements)

Lemma 6.3 of the accompanying note also says that the lift has `|E|` elements, that they lie in
`[c, q*(M - 1) + c + k - 1]`, and that each is `≡ c + i (mod q*)` with `i ∈ [0, k - 1]`.
The two theorems below check these side claims under the same hypotheses. -/

/-- Extra: the lift is injective on `E`, so the lifted set has exactly `|E|` elements. -/
theorem crt_lift_card (E : Finset ℤ) (M k : ℕ) (qs c : ℤ)
    (hk : 0 < k) (hcop : Nat.Coprime M k)
    (hSid : ∀ r₁ ∈ E, ∀ r₂ ∈ E, ∀ r₃ ∈ E, ∀ r₄ ∈ E,
      (r₁ + r₂) % ((M : ℤ) * k) = (r₃ + r₄) % ((M : ℤ) * k) →
      (r₁ = r₃ ∧ r₂ = r₄) ∨ (r₁ = r₄ ∧ r₂ = r₃))
    (hq : 2 * (k : ℤ) - 1 ≤ qs) :
    (E.image (fun r => qs * (r % (M : ℤ)) + c + r % (k : ℤ))).card = E.card := by
  apply Finset.card_image_of_injOn
  intro r hr r' hr' hrr
  beta_reduce at hrr
  have hkpos : (0 : ℤ) < k := by exact_mod_cast hk
  have l1 := Int.emod_nonneg r hkpos.ne'
  have l2 := Int.emod_nonneg r' hkpos.ne'
  have u1 := Int.emod_lt_of_pos r hkpos
  have u2 := Int.emod_lt_of_pos r' hkpos
  have hrel : qs * (r % (M : ℤ)) + r % (k : ℤ) = qs * (r' % (M : ℤ)) + r' % (k : ℤ) := by
    linarith
  obtain ⟨hik, hjM⟩ := digits_eq qs _ _ _ _ (by omega) (by omega) (by omega) (by omega) hrel
  have hcop' : ((M : ℤ)).natAbs.Coprime ((k : ℤ)).natAbs := by simpa using hcop
  have hmodMk : r ≡ r' [ZMOD (M : ℤ) * k] :=
    (Int.modEq_and_modEq_iff_modEq_mul hcop').mp ⟨hjM, hik⟩
  have h2 : (r + r) % ((M : ℤ) * k) = (r' + r) % ((M : ℤ) * k) := Int.ModEq.add_right r hmodMk
  rcases hSid r hr r hr r' hr' r hr h2 with ⟨h, _⟩ | ⟨_, h⟩ <;> exact h

/-- Extra: each lifted point lies in `[c, qs (M - 1) + c + k - 1]` and is `≡ c + (r mod k)`
modulo `qs`, with `0 ≤ r mod k ≤ k - 1`. -/
theorem crt_lift_point (M k : ℕ) (qs c r : ℤ) (hM : 0 < M) (hk : 0 < k)
    (hq : 2 * (k : ℤ) - 1 ≤ qs) :
    c ≤ qs * (r % (M : ℤ)) + c + r % (k : ℤ) ∧
    qs * (r % (M : ℤ)) + c + r % (k : ℤ) ≤ qs * ((M : ℤ) - 1) + c + k - 1 ∧
    0 ≤ r % (k : ℤ) ∧ r % (k : ℤ) ≤ k - 1 ∧
    qs * (r % (M : ℤ)) + c + r % (k : ℤ) ≡ c + r % (k : ℤ) [ZMOD qs] := by
  have hkpos : (0 : ℤ) < k := by exact_mod_cast hk
  have hMpos : (0 : ℤ) < M := by exact_mod_cast hM
  have hqs : 0 ≤ qs := by omega
  have l1 := Int.emod_nonneg r hkpos.ne'
  have u1 := Int.emod_lt_of_pos r hkpos
  have l2 := Int.emod_nonneg r hMpos.ne'
  have u2 := Int.emod_lt_of_pos r hMpos
  have m1 : 0 ≤ qs * (r % (M : ℤ)) := mul_nonneg hqs l2
  have m2 : qs * (r % (M : ℤ)) ≤ qs * ((M : ℤ) - 1) :=
    mul_le_mul_of_nonneg_left (by omega) hqs
  refine ⟨by omega, by omega, l1, by omega, ?_⟩
  rw [Int.modEq_iff_dvd]
  exact ⟨-(r % (M : ℤ)), by ring⟩

end Erdos1191C

#print axioms Erdos1191C.sidon_union_iff
#print axioms Erdos1191C.crt_lift_sidon
#print axioms Erdos1191C.crt_lift_card
#print axioms Erdos1191C.crt_lift_point
