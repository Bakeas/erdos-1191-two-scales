"""M7 lead: an independent re-construction of the three splice instances of Theorem 2.9 (code/m3_checks.py Part C),
exported to data/m7_splice_instances.json so that code/m5_verify.py can check that each union is Sidon.

Independent of m3_checks: Singer and Bose sets come from code/m5_common.py (other implementations), and the
splice follows Lemma 2.8 of the paper (delete the smaller element of each W-pair whose difference lies in D(V)).
The Singer/Bose sets may differ from m3_checks' by an affine map, so the deletion counts may differ; the sizes
|V|, |W| and q1, q2 must agree with data/m3_checks.txt.  Exact integers.  Usage: python -X utf8 code/m7_lead_splice_export.py
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5_common as C  # noqa: E402


def floor_pow(X, num, den):
    Xb = round(X ** (num / den))
    while Xb ** den > X ** num:
        Xb -= 1
    while (Xb + 1) ** den <= X ** num:
        Xb += 1
    return Xb


def splice(X, num, den):
    Xb = floor_pow(X, num, den)
    q1 = max(q for q in range(2, math.isqrt(X) + 1) if C.is_prime(q) and q * q + q + 1 <= X)
    D1 = C.singer(q1)
    D1 = sorted(int(d) for d in (D1[1] if isinstance(D1, tuple) else D1))
    V = [d + 1 for d in D1]
    V2 = X + 1
    q2 = max(q for q in range(2, math.isqrt(Xb) + 1) if C.is_prime(q) and V2 + 2 * (q * q - 1) <= Xb + 1)
    B = C.bose(q2)
    B = sorted(int(b) for b in (B[1] if isinstance(B, tuple) else B))
    m = q2 * q2 - 1
    W1 = V2 + m
    assert W1 - V2 >= max(V2, m)
    W = sorted(W1 + b for b in B)
    DV = {V[i] - V[j] for i in range(len(V)) for j in range(i)}
    pos = {w: i for i, w in enumerate(W)}
    R = set()
    Wset = set(W)
    for d in DV:
        for w in W:
            if w + d in Wset:
                R.add(w)          # smaller element of the (unique) pair with difference d
    Wst = [w for w in W if w not in R]
    return {"name": "Thm 2.9 splice X=%d beta=%d/%d (q1=%d, q2=%d; |V|=%d, |W|=%d, deleted %d)" % (X, num, den, q1, q2, len(V), len(W), len(R)),
            "X": X, "Y": Xb, "S1": V, "T": Wst, "claims": {"S1_size": len(V), "T_size": len(Wst)}}, (q1, q2, len(V), len(W), len(R))


def main():
    recs = []
    for X, a, b in ((100, 5, 2), (64, 7, 3), (400, 9, 4)):
        r, info = splice(X, a, b)
        print(r["name"], "max T =", max(r["T"]), "<= Y =", r["Y"], max(r["T"]) <= r["Y"])
        recs.append(r)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "m7_splice_instances.json")
    with open(out, "w", encoding="utf8") as fh:
        json.dump(recs, fh)
    print("wrote", os.path.relpath(out))


if __name__ == "__main__":
    main()
