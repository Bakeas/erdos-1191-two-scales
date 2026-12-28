"""M5 standalone checker.  Standard library only; imports NOTHING from m5_common or any solver.

Exact integer arithmetic.  Functions:
  is_sidon(A)             True iff all positive differences are distinct AND all sums a + b (a <= b) are
                          distinct.  Both are checked separately; a disagreement raises (it would be a bug,
                          since the two conditions are equivalent).
  compatible(S1, T)       True iff S1 and T are disjoint and S1 u T is Sidon.
  G_bruteforce(T, X)      {v in [1, X] : T u {v} Sidon}, each v tested with is_sidon on the whole set
                          (definition; slow: O(X |T|^2); for small cases).
  G_incremental(T, X)     the same set via Fact 0 (T Sidon; v added keeps Sidon iff the new differences
                          |v - t| are pairwise distinct and avoid D(T)); faster, still independent of m5_common.

Command line (records in a JSON file: a list of objects, or one object):
  python -X utf8 code/m5_verify.py FILE.json
Each record may contain: "name", "X", "Y", "S1" (list), "T" (list), "G" (list), "claims" (dict).
Checks performed when the fields are present:
  S1 Sidon; T Sidon; S1 u T Sidon (compatible); S1 subset [1, X]; T subset (X, Y];
  "G": the given list equals G(T) on [1, X] (brute force if X*|T|^2 <= 2e8, else incremental);
  claims: "S1_size", "T_size", "tau" (as "num/den", share of T in (Y/2, Y]) are compared exactly.
Prints one line per record: PASS or FAIL with the failing checks, plus |S1|^2/X and |T|^2/Y as exact
fractions (d1^2 and d2^2 with d2 = |T|/sqrt Y) and float approximations.
Exit code 0 iff every record passes.
Self-test: python -X utf8 code/m5_verify.py --selftest
"""
import sys, json, random
from fractions import Fraction

def _diffs_distinct(A):
    seen = set()
    for i in range(len(A)):
        ai = A[i]
        for j in range(i):
            d = ai - A[j]
            if d in seen: return False
            seen.add(d)
    return True

def _sums_distinct(A):
    seen = set()
    for i in range(len(A)):
        ai = A[i]
        for j in range(i + 1):
            s = ai + A[j]
            if s in seen: return False
            seen.add(s)
    return True

def is_sidon(A):
    A = sorted(A)
    if len(set(A)) != len(A): return False
    a = _diffs_distinct(A)
    b = _sums_distinct(A)
    if a != b:
        raise AssertionError("difference test and sum test disagree: bug")
    return a

def compatible(S1, T):
    if set(S1) & set(T): return False
    return is_sidon(list(S1) + list(T))

def G_bruteforce(T, X):
    T = sorted(T)
    return [v for v in range(1, X + 1) if v not in T and is_sidon(T + [v])]

def G_incremental(T, X):
    T = sorted(T)
    if not is_sidon(T): raise ValueError("T is not Sidon")
    DT = set()
    for i in range(len(T)):
        for j in range(i):
            DT.add(T[i] - T[j])
    Ts = set(T)
    out = []
    for v in range(1, X + 1):
        if v in Ts: continue
        nd = [abs(v - t) for t in T]
        if len(set(nd)) != len(nd): continue
        if any(d in DT for d in nd): continue
        out.append(v)
    return out

def check_record(r):
    fails, info = [], []
    X, Y = r.get("X"), r.get("Y")
    S1, T = r.get("S1"), r.get("T")
    if S1 is not None:
        S1 = sorted(S1)
        if not is_sidon(S1): fails.append("S1 not Sidon")
        if X is not None and S1 and (S1[0] < 1 or S1[-1] > X): fails.append("S1 not in [1,X]")
    if T is not None:
        T = sorted(T)
        if not is_sidon(T): fails.append("T not Sidon")
        if X is not None and Y is not None and T and (T[0] <= X or T[-1] > Y): fails.append("T not in (X,Y]")
    if S1 is not None and T is not None:
        if not compatible(S1, T): fails.append("S1 u T not Sidon")
    if "G" in r and T is not None and X is not None:
        G = sorted(r["G"])
        if X * max(1, len(T)) ** 2 <= 2 * 10 ** 8:
            Gc = G_bruteforce(T, X); how = "bruteforce"
        else:
            Gc = G_incremental(T, X); how = "incremental"
        if G != Gc: fails.append("G mismatch (%s): given %d, computed %d" % (how, len(G), len(Gc)))
        else: info.append("G ok (%s, |G| = %d)" % (how, len(G)))
    cl = r.get("claims", {})
    if "S1_size" in cl and S1 is not None and cl["S1_size"] != len(S1): fails.append("S1_size claim")
    if "T_size" in cl and T is not None and cl["T_size"] != len(T): fails.append("T_size claim")
    if "tau" in cl and T is not None and Y is not None:
        tau = Fraction(sum(1 for t in T if 2 * t > Y), len(T)) if T else Fraction(0)
        if Fraction(cl["tau"]) != tau: fails.append("tau claim (true %s)" % tau)
    if X is not None and S1 is not None:
        f = Fraction(len(S1) ** 2, X); info.append("d1^2 = %s ~ %.4f" % (f, float(f)))
    if Y is not None and T is not None:
        f = Fraction(len(T) ** 2, Y); info.append("(|T|/sqrt Y)^2 = %s ~ %.4f" % (f, float(f)))
    return fails, info

def main(path):
    with open(path, encoding="utf8") as fh:
        data = json.load(fh)
    if isinstance(data, dict): data = [data]
    allok = True
    for k, r in enumerate(data):
        fails, info = check_record(r)
        name = r.get("name", "record %d" % k)
        if fails:
            allok = False
            print("FAIL", name, "|", "; ".join(fails), "|", "; ".join(info))
        else:
            print("PASS", name, "|", "; ".join(info))
    print("ALL PASS" if allok else "SOME FAILED")
    return 0 if allok else 1

def _selftest():
    rng = random.Random(7)
    # known sets
    assert is_sidon([1, 2, 4, 8, 13, 21, 31, 45, 66, 81, 97])
    assert not is_sidon([1, 2, 3])          # 1 + 3 = 2 + 2
    assert not is_sidon([1, 6, 2, 5])       # 1 + 6 = 2 + 5 (the C1 example)
    assert is_sidon([1, 6]) and is_sidon([2, 5])
    assert not compatible([1, 6], [2, 5])
    # G: brute force = incremental
    for _ in range(300):
        X = rng.randint(2, 30)
        T = []
        for _ in range(rng.randint(0, 8)):
            x = rng.randint(X + 1, X + 200)
            if x not in T and is_sidon(T + [x]): T.append(x)
        assert G_bruteforce(T, X) == G_incremental(T, X), (T, X)
    print("m5_verify self-test ok")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        _selftest(); sys.exit(0)
    if len(sys.argv) != 2:
        print(__doc__); sys.exit(2)
    sys.exit(main(sys.argv[1]))
