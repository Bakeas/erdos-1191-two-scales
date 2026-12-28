# Lean files

Lean 4 proofs of some statements of the note. Each file imports all of Mathlib and is self-contained.

## Toolchain

- Lean toolchain: `leanprover/lean4:v4.37.0-rc2`
- Mathlib commit: `0c200c9b54fe785fbaeea52be8f47c60245788bc` (https://github.com/leanprover-community/mathlib4)

Both were read from the `lean-toolchain` and `lake-manifest.json` files of the Lean project in which the files were checked.
The files were checked there as `Problems/Erdos1191/<file>.lean`.

## How to check a file

In a Lean 4 project with this toolchain and Mathlib at this commit (with the Mathlib cache downloaded), copy a file into the
project and run, from the project root:

```
lake env lean <path-to-file>.lean
```

"Checked" means: no errors, no `sorry` warnings, and every `#print axioms` line at the end of the file lists only
`propext`, `Classical.choice` and `Quot.sound`. No file uses `sorry`, `admit`, new axioms or `native_decide`.

## Files

| file | main statements | `#print axioms` (as recorded when checked) |
|---|---|---|
| `TwoPiece.lean` | `Erdos1191.two_piece_window` (the two-piece window inequality for a set whose differences are distinct, split into two pieces) | `[propext, Classical.choice, Quot.sound]` |
| `Bridge.lean` | `Erdos1191B.sidonZ_diffDistinct` (a Sidon set of integers has distinct differences), `Erdos1191B.two_piece_window_sidon` (the two-piece window inequality with the hypothesis "Sidon"), `Erdos1191B.placement` (placement lemma, finite core: if `S ⊆ [0, X]` and `T ⊆ [0, B]` are Sidon with no common nonzero difference and `M > 2X`, `M > X + B`, then `S ∪ (T + M)` is Sidon); extra: `sidonN_iff_isSidonFC`, `sidonZ_iff_isSidonFC`, `isSidonFC_iff_forall_finset` (agreement with a copy of the `IsSidon` definition of the formal-conjectures repository) | `[propext, Classical.choice, Quot.sound]` for each |
| `Characterization.lean` | `Erdos1191C.sidon_union_iff` (if every element of `S` is below every element of `T`: `S ∪ T` is Sidon iff `S` and `T` are Sidon, no nonzero difference of `S` is a difference of `T`, `S ∩ (T + T - T) = ∅` and `T ∩ (S + S - S) = ∅`), `Erdos1191C.crt_lift_sidon` (CRT lift: if `E` is Sidon mod `Mk` with `gcd(M, k) = 1` and `qs ≥ 2k - 1`, then `{qs·(r mod M) + c + (r mod k) : r ∈ E}` is a Sidon set of integers); extra: `crt_lift_card` (the lift is injective on `E`), `crt_lift_point` (range and residue mod `qs` of each lifted point) | `[propext, Classical.choice, Quot.sound]` for each |

`Bridge.lean` contains an unchanged copy of the proof of `two_piece_window` from `TwoPiece.lean` (in its own namespace), so
that it compiles on its own.

`Bridge.lean` also contains a copy (renamed `IsSidonFC`) of the definition `IsSidon` of the formal-conjectures repository
(https://github.com/google-deepmind/formal-conjectures, file `FormalConjecturesForMathlib/Combinatorics/Basic.lean`, commit `e67fd72`;
Copyright 2025 The Formal Conjectures Authors, Apache License 2.0). See `../NOTICE`. The Lean files are licensed under the
Apache License 2.0 (`../LICENSE`). Since they were first checked, the files have changed only in comments (a copyright line in `Bridge.lean`,
and neutral wording of internal comments); each changed file was re-checked after that, with the axioms listed above.

## SHA-256

| file | SHA-256 |
|---|---|
| `TwoPiece.lean` | `0377c227194d73ced581eb9b37fec83311977fc8cd1dca55f4fd5d54bc5c310d` |
| `Bridge.lean` | `d47109e3c6a82b9d915eb18e94e5628f996d0b099a87386d82e75f14acd43984` |
| `Characterization.lean` | `937265e7e644562ac7c966b6735eb352a2a7c775f3485a1e94305581b59bb2fe` |

The exact correspondence between these Lean statements and the numbered statements of the note is given in the note's
"Use of AI" and "Data and code" sections.
