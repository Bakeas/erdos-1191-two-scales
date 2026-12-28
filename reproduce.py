#!/usr/bin/env python3
"""reproduce.py - reproduction driver for the note on two dense scales of Sidon sets (Erdos problem #1191).

Run every command from the repository root (the folder that contains this file):

  python -X utf8 reproduce.py verify [--jobs N] [FILE ...]
        Re-runs the standalone checker code/m5_verify.py on every JSON set in data/ (or on the given files) and
        reports PASS/FAIL counts per file.  Standard library only.  Expected runtime: about 6-7 minutes of wall
        time with --jobs 8 (measured 374 s; the largest census file alone takes about 6 minutes; about 24 minutes of
        CPU time in total).
  python -X utf8 reproduce.py quick
        Regenerates (into out/quick/) and compares with data/, exactly:
          - code/m3_checks.py (Parts A-D; Part C = the instances of the splice construction, Theorem 4.1);
          - the two periodic-placement instances (code/m6_A_scratch.py part a1; Theorem A1.3), plus the relative
            Schur weights W^_{K,q} recomputed by an independent implementation in this file;
          - the Singer-route cells for the parameters 101, 199, 307, 401, 503 (moduli m < 2.6*10^5) of all
            three families (Singer, Bose, Ruzsa) and all eight theta, with both window implementations and the
            random null (code/m6_singer_route.py);
          - the third window-maximum implementation (code/m6_lead_window_check.py).
        Needs numpy.  Expected runtime: about 70 s (measured).
  python -X utf8 reproduce.py full [--reducecheck]
        Regenerates (into out/full/) the whole Singer-route grid: 30 moduli x 8 theta = 240 cells with both
        implementations and the null, the null replicates (same R as stored), the tables, the 72 two-scale
        sets of N24 s7 (then m5_verify on them); with --reducecheck also the 6 checks against no reduction.
        Needs numpy.  Expected runtime: about 35 minutes (about 42 with --reducecheck) on a 2026 laptop.
  python -X utf8 reproduce.py keys [--md]
        Prints every key that check-numbers can use, with its value computed from the stored data (and from
        out/ when it exists).  --md writes NUMBERS_KEYS.md.  Standard library only.
  python -X utf8 reproduce.py check-numbers paper/numbers.json
        Compares every entry of the numbers file with the stored and, where available, regenerated values.
        Standard library only.
  python -X utf8 reproduce.py sums [--check]
        Writes (or checks) SHA256SUMS.txt: every file of the repository except SHA256SUMS.txt itself, out/,
        __pycache__/ and .git/.  Standard library only.

Exact arithmetic: all decisive comparisons use Python integers and Fractions.  Printed ratios such as
M/sqrt X are compared exactly via squares.  Floats occur only where the original scripts use them (printed
ratios, beta = log Y/log X, X = round(m^theta)).
"""
import sys, os, re, json, time, math, subprocess, io, contextlib, shutil
sys.dont_write_bytecode = True      # no __pycache__ in the repository (.pyc files embed absolute paths)
from fractions import Fraction
from decimal import Decimal

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
CODE = "code"
DATA = "data"
OUT = "out"
FAMILIES = ["singer", "bose", "ruzsa"]
THETAS = ["0.25", "0.30", "0.35", "0.40", "0.45", "0.50", "0.55", "0.60"]
PARAMS = [101, 199, 307, 401, 503, 701, 907, 1103, 1301, 1499]
QUICK_PARAMS = [101, 199, 307, 401, 503]
REDUCECHECKS = [("singer", 307), ("bose", 307), ("ruzsa", 307), ("singer", 503), ("bose", 503), ("ruzsa", 1499)]
PY = [sys.executable, "-B", "-X", "utf8"]


def say(*a):
    print(*a, flush=True)


def need_numpy():
    try:
        import numpy  # noqa: F401
    except ImportError:
        say("This subcommand needs numpy (tested with numpy 2.4.6, Python 3.14.6).")
        sys.exit(2)


def import_code(name):
    if os.path.abspath(CODE) not in sys.path:
        sys.path.insert(0, os.path.abspath(CODE))
    __import__(name)
    return sys.modules[name]


def read_lines(path):
    with open(path, encoding="utf8") as fh:
        return fh.read().splitlines()


# =====================================================================================================
# exact helpers for values
class Sqrt:
    """the nonnegative square root of a nonnegative Fraction (kept exact)"""
    def __init__(self, sq):
        self.sq = Fraction(sq)

    def __float__(self):
        return math.sqrt(self.sq)

    def __repr__(self):
        return "sqrt(%s) ~ %.6f" % (self.sq, float(self))


def fmt(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, Fraction):
        return str(v.numerator) if v.denominator == 1 else "%s ~ %.6f" % (v, float(v))
    if isinstance(v, Sqrt):
        return repr(v)
    if isinstance(v, float):
        return "%.6f (float)" % v
    return str(v)


def norm_num(s):
    s = s.strip()
    for t in ("{,}", "\\,", "\\!", "~", " ", ",", "$"):
        s = s.replace(t, "")
    return s


def decimals_of(s):
    return len(s.split(".")[1]) if "." in s else 0


def rounds_to(x, printed):
    """True iff the exact value x rounds to the printed decimal string (|x - v| <= half a unit in the last place)."""
    p = norm_num(printed)
    v = Fraction(Decimal(p))
    h = Fraction(1, 2 * 10 ** decimals_of(p))
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, Fraction)):
        return abs(Fraction(x) - v) <= h
    if isinstance(x, Sqrt):
        lo, hi = v - h, v + h
        if hi < 0:
            return False
        return (lo <= 0 or lo * lo <= x.sq) and x.sq <= hi * hi
    if isinstance(x, float):
        return abs(Fraction(x) - v) <= h + Fraction(1, 10 ** 12)
    try:
        return abs(Fraction(Decimal(str(x))) - v) <= h
    except Exception:
        return False


def value_matches(x, printed, typ):
    if typ == "int":
        try:
            want = int(norm_num(printed))
        except ValueError:
            return False
        if isinstance(x, bool):
            return False
        if isinstance(x, int):
            return x == want
        if isinstance(x, Fraction):
            return x == want
        if isinstance(x, str):
            return norm_num(x) == str(want)
        return False
    if typ == "decimal":
        if isinstance(x, str):
            try:
                x = Fraction(Decimal(norm_num(x)))
            except Exception:
                return False
        return rounds_to(x, printed)
    return str(x) == printed or fmt(x) == printed


NUM_RE = re.compile(r"(?<![\d.])(-?)(\d+(?:\.\d+)?)")


def line_numbers(line):
    out = []
    for m in NUM_RE.finditer(line):
        out.append(m.group(1) + m.group(2))
    return out


def line_matches(line, printed, typ):
    if typ == "text":
        return printed in line
    for tok in line_numbers(line):
        if typ == "int":
            if "." in tok:
                continue
            try:
                if int(tok) == int(norm_num(printed)):
                    return True
            except ValueError:
                return False
        else:
            if rounds_to(Fraction(Decimal(tok)), printed):
                return True
    return False


# =====================================================================================================
# keys: Theorem 4.1 instances (code/m3_checks.py Part C)
C1 = re.compile(r"X = (\d+), beta = (\d+)/(\d+), floor\(X\^beta\) = (\d+): q1 = (\d+) \(\|V\| = (\d+)\), "
                r"q2 = (\d+) \(\|W\| = (\d+), m = (\d+)\), deleted (\d+) \(<= C\(\|V\|,2\) = (\d+): (\w+)\)")
C2 = re.compile(r"union Sidon \(diff and sum\): (\w+); inside \[1, X\^beta\]: (\w+); S\[X\]\^2/X = ([\d.]+); "
                r"S\[X\^beta\]\^2/X\^beta >= ([\d.]+)")


def keys_thm41(path):
    K = {}
    if not os.path.exists(path):
        return K
    L = read_lines(path)
    for i, ln in enumerate(L):
        m = C1.search(ln)
        if not m:
            continue
        X, bn, bd, Xb, q1, V, q2, W, mm, dl, dlb, dok = m.groups()
        m2 = C2.search(L[i + 1])
        sid, inside, d1p, d2p = m2.groups()
        X, Xb, V, W, dl = int(X), int(Xb), int(V), int(W), int(dl)
        t = "thm41.X%d_b%s_%s." % (X, bn, bd)
        U = V + W - dl
        d1sq = Fraction(V * V, X)          # S[X] = |V| (V in [1, X], W above X)
        d2lo = Fraction(U * U, Xb + 1)
        K.update({t + "X": X, t + "beta": "%s/%s" % (bn, bd), t + "floor_Xbeta": Xb, t + "q1": int(q1), t + "V_size": V,
                  t + "q2": int(q2), t + "W_size": W, t + "m2": int(mm), t + "deleted": dl, t + "deleted_bound": int(dlb),
                  t + "deleted_le_bound": dok, t + "union_sidon": sid, t + "inside": inside, t + "S_X": V,
                  t + "U_size": U, t + "d1sq": d1sq, t + "d2sq_lower": d2lo})
        # consistency of the derived exact values with the printed 4-decimal values
        K[t + "consistent_with_print"] = str(rounds_to(d1sq, d1p) and rounds_to(d2lo, d2p))
    return K


# =====================================================================================================
# keys: periodic placement instances (Theorem A1.3); independent implementation of W^_{K,q}
def adm(K):
    """0-based admissible triples (i, j, k): k in {i + j, i + j + 1} (1-based: k in {i+j-1, i+j}), k < K"""
    return [(i, j, k) for i in range(K) for j in range(K) for k in (i + j, i + j + 1) if k < K]


def block_index(t, X, Y, K):
    """0-based index of the block (X + l L, X + (l+1) L], L = (Y - X)/K, that contains t in (X, Y] (exact)"""
    return -((-(t - X) * K) // (Y - X)) - 1


def w_hat(T, S1, X, Y, K, q):
    """W^_{K,q}(T; S1) = (K/2) q sum_{Adm_K} sum_{r1,r2,r3} p(i,r1) p(j,r2) p(k,r3) s(r1 + r2 - r3), exact;
    p = (block, residue) profile of T, s = residue profile of S1 (N17 s2).  Organised differently from
    code/m6_A_scratch.weights_exact: cyclic convolution of the two outer rows, then a dot product."""
    nT, nS = len(T), len(S1)
    cT = [[0] * q for _ in range(K)]
    for t in T:
        cT[block_index(t, X, Y, K)][t % q] += 1
    cS = [0] * q
    for v in S1:
        cS[v % q] += 1
    # G[k][v] = sum_{r3} cT[k][r3] * cS[(v - r3) mod q]  (weight of r1 + r2 = v landing on S1 via r3)
    G = [[sum(cT[k][r3] * cS[(v - r3) % q] for r3 in range(q)) for v in range(q)] for k in range(K)]
    num = 0
    for (i, j, k) in adm(K):
        conv = [0] * q
        for r1, a in enumerate(cT[i]):
            if a:
                for r2, b in enumerate(cT[j]):
                    if b:
                        conv[(r1 + r2) % q] += a * b
        num += sum(c * g for c, g in zip(conv, G[k]))
    P = [sum(row) for row in cT]
    WK = Fraction(K * sum(P[i] * P[j] * P[k] for (i, j, k) in adm(K)), 2 * nT ** 3)
    return Fraction(K * q * num, 2 * nT ** 3 * nS), WK, P


NAME_A = re.compile(r"k=(\d+) q\*=(\d+) q1=(\d+) q2=(\d+)")


def keys_a13(path, with_weights=True):
    K = {}
    if not os.path.exists(path):
        return K
    with open(path, encoding="utf8") as fh:
        recs = json.load(fh)
    for r in recs:
        k, qs, q1, q2 = map(int, NAME_A.search(r["name"]).groups())
        S1, T, X, Y = sorted(r["S1"]), sorted(r["T"]), r["X"], r["Y"]
        t = "a13.k%d." % k
        nS, nT = len(S1), len(T)
        K.update({t + "k": k, t + "qstar": qs, t + "q1": q1, t + "q2": q2, t + "m1": q1 * q1 + q1 + 1,
                  t + "m2": q2 * q2 + q2 + 1, t + "M1": (q1 * q1 + q1 + 1) // k, t + "M2": (q2 * q2 + q2 + 1) // k,
                  t + "X": X, t + "Y": Y, t + "S1_size": nS, t + "T_size": nT,
                  t + "deletions": q2 + 1 - nT, t + "DS1_size": nS * (nS - 1) // 2,
                  t + "d1sq": Fraction(nS * nS, X), t + "T2_over_Y": Fraction(nT * nT, Y),
                  t + "U2_over_Y": Fraction((nS + nT) ** 2, Y), t + "beta": math.log(Y) / math.log(X),
                  t + "S1_res_min": min(v % qs for v in S1), t + "S1_res_max": max(v % qs for v in S1),
                  t + "T_res_min": min(v % qs for v in T), t + "T_res_max": max(v % qs for v in T)})
        if not with_weights:
            continue
        for KK in (4, 8):
            ws = {}
            for q in list(range(1, 13)) + [qs]:
                W, WK, P = w_hat(T, S1, X, Y, KK, q)
                ws[q] = W
                K[t + "W.K%d.q%d" % (KK, q)] = W
            K[t + "W.K%d.min_q1_12" % KK] = min(ws[q] for q in range(1, 13))
            K[t + "W.K%d.max_q1_12" % KK] = max(ws[q] for q in range(1, 13))
            K[t + "W.K%d.qstar" % KK] = ws[qs]
            K[t + "WK_blocks.K%d" % KK] = WK
            KP = [Fraction(p * KK, nT) for p in P]
            K[t + "KP.K%d.min" % KK] = min(KP)
            K[t + "KP.K%d.max" % KK] = max(KP)
    return K


# =====================================================================================================
# keys: Singer route (data/m6_singer_route_results.jsonl, _nullrep.jsonl, _best.csv)
def load_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf8") as fh:
            for ln in fh:
                if ln.strip():
                    out.append(json.loads(ln))
    return out


def latest_results(path):
    recs = {}
    for r in load_jsonl(path):
        recs[(r["family"], r["param"], r["allunits"])] = r
    return recs


def keys_singer(results_path, nullrep_path, best_csv_path, prefix="sr."):
    K = {}
    recs = latest_results(results_path)
    reps = {(r["family"], r["param"]): r for r in load_jsonl(nullrep_path)}
    cells = []
    for (fam, prm, allu), r in sorted(recs.items()):
        if allu:
            K[prefix + "%s.%d.allunits.n_units" % (fam, prm)] = r["n_images"]
            K[prefix + "%s.%d.allunits.M_alg_list" % (fam, prm)] = " ".join(str(x[0]) for x in r["M_alg"])
            continue
        b = prefix + "%s.%d." % (fam, prm)
        m, k = r["m"], r["k"]
        K.update({b + "m": m, b + "k": k, b + "n_images": r["n_images"], b + "phi": r["phi"], b + "H_size": r["H_size"],
                  b + "multiplier": r["multiplier"]})
        Xmax = max(r["X"])
        for c, v in r["profile_alg"].items():
            if v[0] <= Xmax - 1:
                K[b + "G.%s.alg" % c] = v[0] + 1
        for c, v in r.get("profile_null", {}).items():
            if v <= Xmax - 1:
                K[b + "G.%s.null" % c] = v + 1
        rep = reps.get((fam, prm))
        for ti, th in enumerate(THETAS):
            t = b + "t%s." % th
            X = r["X"][ti]
            M = r["M_alg"][ti][0]
            K.update({t + "X": X, t + "M_alg": M, t + "ratio": Sqrt(Fraction(M * M, X)), t + "kX_over_m": Fraction(k * X, m),
                      t + "baseline": r["baseline"][ti], t + "baseline_allunits": r["baseline_allunits"][ti],
                      t + "best_u": r["M_alg"][ti][1], t + "best_start": r["M_alg"][ti][2],
                      t + "PS2_2M2_lt_X": str(2 * M * M < X)})
            if "M_alg_B" in r:
                K[t + "M_alg_B"] = r["M_alg_B"][ti][0]
            Mn = r["M_null"][ti] if "M_null" in r else None
            if Mn is not None:
                K[t + "M_null"] = Mn
                K[t + "excess"] = M - Mn
            cell = dict(fam=fam, prm=prm, th=th, M=M, Mn=Mn, X=X)
            if rep is not None:
                d = rep["null_dist"][ti]
                R = rep["R"]
                s = sorted(d)
                K.update({t + "null_R": R, t + "null_median": s[R // 2], t + "null_min": s[0], t + "null_max": s[-1],
                          t + "P_null_ge_alg": Fraction(sum(1 for v in d if v >= M), R),
                          t + "P_null_gt_alg": Fraction(sum(1 for v in d if v > M), R)})
                cell.update(rmed=s[R // 2], rmax=s[-1], pge=Fraction(sum(1 for v in d if v >= M), R))
            cells.append(cell)
    # summaries (over the cells present)
    s = prefix + "summary."
    wn = [c for c in cells if c["Mn"] is not None]
    K[s + "cells"] = len(cells)
    K[s + "cells_with_null"] = len(wn)
    K[s + "le_null_plus1"] = sum(1 for c in wn if c["M"] <= c["Mn"] + 1)
    K[s + "le_null"] = sum(1 for c in wn if c["M"] <= c["Mn"])
    K[s + "ge_null_plus2"] = sum(1 for c in wn if c["M"] >= c["Mn"] + 2)
    K[s + "ge_null_plus3"] = sum(1 for c in wn if c["M"] >= c["Mn"] + 3)
    K[s + "max_excess"] = max((c["M"] - c["Mn"] for c in wn), default=0)
    K[s + "PS2_fail_cells_all_moduli_theta_le_0.45"] = sum(1 for c in cells if c["th"] <= "0.45" and not (2 * c["M"] ** 2 < c["X"]))
    wr = [c for c in cells if "rmax" in c]
    if wr:
        K[s + "le_replicate_max"] = sum(1 for c in wr if c["M"] <= c["rmax"])
        K[s + "P_null_ge_alg_le_0.05"] = sum(1 for c in wr if c["pge"] <= Fraction(1, 20))
    for fam in FAMILIES:
        fw = [c for c in wn if c["fam"] == fam]
        for dlt in range(-5, 6):
            n = sum(1 for c in fw if c["M"] - c["Mn"] == dlt)
            if n:
                K[s + "hist.%s.%+d" % (fam, dlt)] = n
        fr = [c for c in wr if c["fam"] == fam]
        if fr:
            K[s + "vs_rep_median.%s.above" % fam] = sum(1 for c in fr if c["M"] > c["rmed"])
            K[s + "vs_rep_median.%s.equal" % fam] = sum(1 for c in fr if c["M"] == c["rmed"])
            K[s + "vs_rep_median.%s.below" % fam] = sum(1 for c in fr if c["M"] < c["rmed"])
    # two-scale sets (best.csv)
    if best_csv_path and os.path.exists(best_csv_path):
        L = read_lines(best_csv_path)
        hdr = L[0].split(",")
        for ln in L[1:]:
            if not ln.strip():
                continue
            row = dict(zip(hdr, ln.split(",")))
            t = "best.%s.%s.t%s." % (row["family"], row["param"], row["theta"])
            d1sq, d2sq = Fraction(row["d1_sq"]), Fraction(row["d2_sq"])
            K.update({t + "X": int(row["X"]), t + "m": int(row["m"]), t + "u": int(row["u"]), t + "t": int(row["t"]),
                      t + "S_X": int(row["S_X"]), t + "d1": Sqrt(d1sq), t + "d2": Sqrt(d2sq),
                      t + "min_d1_d2": Sqrt(min(d1sq, d2sq)), t + "beta": float(row["beta"]),
                      t + "G_equals_S1": row["G_equals_S1"], t + "G_size": int(row["G_size"])})
        K["best.summary.sets"] = len([x for x in L[1:] if x.strip()])
    return K


# =====================================================================================================
# keys: third implementation (m6_lead_window_check) and stored verify outputs
WC = re.compile(r"^(\w+)\s+(\d+) m=\s*(\d+) theta=([\d.]+) X=\s*(\d+) M_lead=\s*(\d+) M_S=\s*(\d+) (\w+)")


def keys_wc(path, prefix="wc."):
    K = {}
    if not os.path.exists(path):
        return K
    ok = tot = 0
    for ln in read_lines(path):
        m = WC.match(ln)
        if m:
            fam, prm, mm, th, X, Ml, Ms, st = m.groups()
            K[prefix + "%s.%s.t%s.M_lead" % (fam, prm, th)] = int(Ml)
            tot += 1
            ok += st == "OK"
    K[prefix + "summary.agree"] = ok
    K[prefix + "summary.total"] = tot
    return K


def count_verify(lines):
    p = sum(1 for x in lines if x.startswith("PASS "))
    f = sum(1 for x in lines if x.startswith("FAIL "))
    allp = any(x.strip() == "ALL PASS" for x in lines)
    return p, f, allp


def keys_verify_stored():
    K = {}
    for f, name in [("m6_singer_route_best_verify.txt", "m6_singer_route_best.json"),
                    ("m6_lead_verify_A.txt", "m6_A_instances.json"),
                    ("m5_reverse_refuting_verify_out.txt", "m5_reverse_refuting.json")]:
        p = os.path.join(DATA, f)
        if os.path.exists(p):
            P, F, allp = count_verify(read_lines(p))
            K["verify.%s.pass" % name] = P
            K["verify.%s.fail" % name] = F
            K["verify.%s.total" % name] = P + F
    return K


def keys_verify_regen():
    K = {}
    p = os.path.join(OUT, "verify", "summary.json")
    if not os.path.exists(p):
        return K
    with open(p, encoding="utf8") as fh:
        S = json.load(fh)
    tp = tf = 0
    for name, d in S["files"].items():
        K["verify.%s.pass" % name] = d["pass"]
        K["verify.%s.fail" % name] = d["fail"]
        K["verify.%s.total" % name] = d["pass"] + d["fail"]
        tp += d["pass"]
        tf += d["fail"]
    K["verify.summary.files"] = len(S["files"])
    K["verify.summary.records_pass"] = tp
    K["verify.summary.records_fail"] = tf
    return K


# =====================================================================================================
def regen_dir_for(basename):
    for d in ("full", "quick"):
        p = os.path.join(OUT, d, basename)
        if os.path.exists(p):
            return p
    return None


def all_keys(which):
    """which = 'stored' (from data/) or 'regen' (from out/full or out/quick)."""
    if which == "stored":
        K = {}
        K.update(keys_thm41(os.path.join(DATA, "m3_checks.txt")))
        K.update(keys_a13(os.path.join(DATA, "m6_A_instances.json")))
        K.update(keys_singer(os.path.join(DATA, "m6_singer_route_results.jsonl"),
                             os.path.join(DATA, "m6_singer_route_nullrep.jsonl"),
                             os.path.join(DATA, "m6_singer_route_best.csv")))
        K.update(keys_wc(os.path.join(DATA, "m6_lead_window_check.txt")))
        K.update(keys_verify_stored())
        return K
    K = {}
    p = regen_dir_for("m3_checks.txt")
    if p:
        K.update(keys_thm41(p))
    p = regen_dir_for("m6_A_instances.json")
    if p:
        K.update(keys_a13(p))
    for d in ("quick", "full"):          # full overrides quick
        rp = os.path.join(OUT, d, "m6_singer_route_results.jsonl")
        if os.path.exists(rp):
            KS = keys_singer(rp, os.path.join(OUT, d, "m6_singer_route_nullrep.jsonl"),
                             os.path.join(OUT, d, "m6_singer_route_best.csv"))
            if d == "quick":     # summaries over a partial grid are not comparable with the stored ones
                KS = {k: v for k, v in KS.items() if ".summary." not in k}
            K.update(KS)
    p = regen_dir_for("m6_lead_window_check.txt")
    if p:
        K.update(keys_wc(p))
    K.update(keys_verify_regen())
    return K


def same_value(a, b):
    if isinstance(a, Sqrt) and isinstance(b, Sqrt):
        return a.sq == b.sq
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-9
    return a == b


def cmd_keys(args):
    S = all_keys("stored")
    R = all_keys("regen")
    if "--md" in args:
        write_keys_md(S, R)
        say("wrote NUMBERS_KEYS.md (%d keys from stored data; %d also regenerated)" % (len(S), sum(1 for k in S if k in R)))
        return
    for k in sorted(S):
        extra = ""
        if k in R:
            extra = "   [regenerated: %s]" % ("same" if same_value(S[k], R[k]) else "DIFFERENT: " + fmt(R[k]))
        say("%-60s %s%s" % (k, fmt(S[k]), extra))
    for k in sorted(set(R) - set(S)):
        say("%-60s %s   [regenerated only]" % (k, fmt(R[k])))


def write_keys_md(S, R):
    out = ["# NUMBERS_KEYS - keys that `reproduce.py check-numbers` can compute",
           "",
           "Generated by `python -X utf8 reproduce.py keys --md` (do not edit by hand). Every value below is computed by",
           "reproduce.py from the files in data/ (\"stored\"); after `quick` or `full` the same keys are also computed from",
           "the regenerated files in out/ and both are compared. Exact values: integers, fractions (shown with a decimal",
           "approximation), sqrt(fraction) for ratios such as M/sqrt X (compared exactly via squares). A numbers.json entry",
           "uses a key as `\"source\": {\"key\": \"<key>\"}`; for type \"decimal\" the exact value must round to the printed value.",
           "",
           "Regenerated by `quick`: thm41.*, a13.*, wc.*, and sr.<family>.<param>.* for param in {101, 199, 307, 401, 503}.",
           "Regenerated by `full`: all sr.* (including the summaries and the null replicates) and best.*.",
           "Regenerated by `verify`: verify.* (stored values exist only for three files, from the M6 verification logs).",
           ""]
    groups = [
        ("thm41.", "Theorem 4.1 (splice construction, beta > 2): the three instances of code/m3_checks.py Part C "
                   "(data/m3_checks.txt). Key = thm41.X<X>_b<num>_<den>.<field>. S_X = |V| = S[X]; U_size = |V| + |W| - deleted "
                   "= |S|; d1sq = S[X]^2/X; d2sq_lower = |S|^2/(floor(X^beta) + 1) (the printed lower bound for S[X^beta]^2/X^beta)."),
        ("a13.", "Theorem A1.3 (periodic placement): the two instances of data/m6_A_instances.json (code/m6_A_scratch.py "
                 "part a1). Key = a13.k<k>.<field>. deletions = q2 + 1 - |T|; d1sq = |S1|^2/X; T2_over_Y = |T|^2/Y; "
                 "W.K<K>.q<q> = W^_{K,q}(T; S1) (exact, independent implementation in reproduce.py, checked against "
                 "m6_A_scratch.weights_exact by `quick`); min/max over q = 1..12; qstar = the period q* = 4k; "
                 "KP.K<K>.min/max = range of K*P_l (block profile); S1_res/T_res = residue range mod q*."),
        ("sr.summary.", "Singer route, summaries over all stored cells (N24 s3-s6). le_null_plus1 = #cells with M_alg <= M_null + 1; "
                        "le_replicate_max = #cells with M_alg <= max of the null replicates; vs_rep_median uses the "
                        "replicate median sorted(d)[R//2] (as in the script's log); hist = histogram of M_alg - M_null."),
        ("sr.", "Singer route, per cell (data/m6_singer_route_results.jsonl and _nullrep.jsonl). Key = "
                "sr.<family>.<param>.t<theta>.<field> (theta as 0.25 ... 0.60); per modulus sr.<family>.<param>.<field>; "
                "G.<c>.alg / G.<c>.null = shortest window length holding c elements (G_c + 1). ratio = M_alg/sqrt X (exact sqrt)."),
        ("best.", "Two-scale sets from the Singer route (data/m6_singer_route_best.csv, N24 s7). Key = best.<family>.<param>.t<theta>.<field>."),
        ("wc.", "Third implementation of M_alg (code/m6_lead_window_check.py; data/m6_lead_window_check.txt), parameters 101 and 199."),
        ("verify.", "m5_verify PASS/FAIL counts. Stored: from the verification logs in data/; regenerated: from `verify` (out/verify/summary.json)."),
    ]
    used = set()
    for pre, desc in groups:
        ks = sorted(k for k in S if k.startswith(pre) and k not in used)
        if pre == "sr.":
            ks = [k for k in ks if not k.startswith("sr.summary.")]
        out += ["## %s*" % pre, "", desc, ""]
        if pre == "sr.":
            out += write_sr_tables(S, ks)
        else:
            out += ["| key | value (stored) |", "|---|---|"]
            for k in ks:
                out.append("| `%s` | %s |" % (k, fmt(S[k])))
            ro = sorted(k for k in R if k.startswith(pre) and k not in S and (pre != "sr." or k.startswith("sr.summary.")))
            if ro and pre in ("verify.",):
                out += ["", "Regenerated only (no stored value; computed from out/ after the corresponding run):", "",
                        "| key | value (regenerated) |", "|---|---|"]
                for k in ro:
                    out.append("| `%s` | %s |" % (k, fmt(R[k])))
        out.append("")
        used.update(ks)
    with open("NUMBERS_KEYS.md", "w", encoding="utf8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


def write_sr_tables(S, ks):
    out = []
    per_mod = ["m", "k", "n_images", "phi", "H_size", "multiplier"]
    out += ["Per modulus (key sr.<family>.<param>.<column>):", "", "| family.param | " + " | ".join(per_mod) + " |",
            "|---|" + "---|" * len(per_mod)]
    for fam in FAMILIES:
        for prm in PARAMS:
            b = "sr.%s.%d." % (fam, prm)
            if b + "m" in S:
                out.append("| %s.%d | " % (fam, prm) + " | ".join(fmt(S.get(b + c, "")) for c in per_mod) + " |")
    cols = ["X", "M_alg", "ratio", "M_alg_B", "M_null", "excess", "baseline", "baseline_allunits", "kX_over_m",
            "null_R", "null_median", "null_min", "null_max", "P_null_ge_alg", "PS2_2M2_lt_X", "best_u", "best_start"]
    out += ["", "Per cell (key sr.<family>.<param>.t<theta>.<column>; ratio = M_alg/sqrt X exactly as sqrt(M^2/X), shown to 4 decimals; "
            "kX_over_m and P_null_ge_alg are exact fractions, shown to 4 decimals; P_null_gt_alg also exists):", "",
            "| family.param.theta | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]

    def short(v):
        if isinstance(v, Sqrt):
            return "%.4f" % float(v)
        if isinstance(v, Fraction) and v.denominator != 1:
            return "%.4f" % float(v)
        return fmt(v)
    for fam in FAMILIES:
        for prm in PARAMS:
            for th in THETAS:
                b = "sr.%s.%d.t%s." % (fam, prm, th)
                if b + "X" in S:
                    out.append("| %s.%d.t%s | " % (fam, prm, th) + " | ".join(short(S[b + c]) if b + c in S else "" for c in cols) + " |")
    out += ["", "Shortest window holding c elements (key sr.<family>.<param>.G.<c>.alg / .null; entries only up to the largest X):", ""]
    for fam in FAMILIES:
        for prm in PARAMS:
            b = "sr.%s.%d.G." % (fam, prm)
            cs = sorted({int(k[len(b):].split(".")[0]) for k in S if k.startswith(b)})
            if cs:
                out.append("- %s.%d: " % (fam, prm) + "; ".join("c=%d: %s/%s" % (c, S.get(b + "%d.alg" % c, "-"), S.get(b + "%d.null" % c, "-")) for c in cs))
    out += ["", "Reduction checks (all units u <= m/2): " + "; ".join("`%s` = %s" % (k, fmt(S[k])) for k in ks if ".allunits." in k)]
    return out


# =====================================================================================================
# check-numbers
def find_line(path, entry_src):
    L = read_lines(path)
    anchor = entry_src.get("anchor")
    ln = entry_src.get("line")
    if ln is not None:
        if not (1 <= ln <= len(L)):
            return None, "line %d out of range (file has %d lines)" % (ln, len(L))
        s = L[ln - 1]
        if anchor is not None and anchor not in s:
            return None, "anchor %r not on line %d" % (anchor, ln)
        return s, None
    if anchor is None:
        return None, "source has neither line nor anchor"
    for s in L:
        if anchor in s:
            return s, None
    return None, "anchor %r not found" % anchor


def cmd_check_numbers(args):
    if not args:
        say("usage: reproduce.py check-numbers paper/numbers.json")
        sys.exit(2)
    with open(args[0], encoding="utf8") as fh:
        J = json.load(fh)
    entries = J["numbers"] if isinstance(J, dict) else J
    S = R = None
    counts = {"OK": 0, "MISMATCH": 0, "NOT-REPRODUCED": 0, "ERROR": 0}
    regen_counts = {"regenerated and equal": 0, "stored only": 0}
    rows = []
    seen = set()
    for e in entries:
        eid, val, typ, src = e.get("id"), str(e.get("value")), e.get("type"), e.get("source", {})
        where = e.get("where", "")
        if eid in seen:
            rows.append(("ERROR", eid, "duplicate id"))
            counts["ERROR"] += 1
            continue
        seen.add(eid)
        if typ not in ("int", "decimal", "text"):
            rows.append(("ERROR", eid, "unknown type %r" % typ))
            counts["ERROR"] += 1
            continue
        if "none" in src:
            rows.append(("NOT-REPRODUCED", eid, "source none: %s" % src["none"]))
            counts["NOT-REPRODUCED"] += 1
            continue
        if "key" in src:
            if S is None:
                S, R = all_keys("stored"), all_keys("regen")
            k = src["key"]
            if k not in S and k not in R:
                if k in ("verify.summary.files", "verify.summary.records_pass", "verify.summary.records_fail") and not os.path.exists(os.path.join(OUT, "verify", "summary.json")):
                    rows.append(("NOT-REPRODUCED", eid, "key %r exists only after `python -X utf8 reproduce.py verify` (out/verify/summary.json)" % k))
                    counts["NOT-REPRODUCED"] += 1
                    continue
                rows.append(("ERROR", eid, "unknown key %r (see NUMBERS_KEYS.md)" % k))
                counts["ERROR"] += 1
                continue
            msgs, bad = [], False
            if k in S:
                if value_matches(S[k], val, typ):
                    msgs.append("stored %s" % fmt(S[k]))
                else:
                    bad = True
                    msgs.append("stored %s != printed %s" % (fmt(S[k]), val))
            if k in R:
                if value_matches(R[k], val, typ):
                    msgs.append("regenerated %s" % fmt(R[k]))
                    regen_counts["regenerated and equal"] += 0 if bad else 1
                else:
                    bad = True
                    msgs.append("REGENERATED %s != printed %s" % (fmt(R[k]), val))
            else:
                msgs.append("not regenerated")
                regen_counts["stored only"] += 0 if bad else 1
            st = "MISMATCH" if bad else "OK"
            counts[st] += 1
            rows.append((st, eid, "key %s: %s [%s]" % (k, "; ".join(msgs), where)))
            continue
        if "file" in src:
            f = src["file"].replace("\\", "/")
            if not os.path.exists(f):
                rows.append(("NOT-REPRODUCED", eid, "file %s is not in the repository" % f))
                counts["NOT-REPRODUCED"] += 1
                continue
            line, err = find_line(f, src)
            if err:
                rows.append(("ERROR", eid, "%s: %s" % (f, err)))
                counts["ERROR"] += 1
                continue
            msgs, bad = [], False
            if line_matches(line, val, typ):
                msgs.append("stored line matches")
            else:
                bad = True
                msgs.append("stored line does not contain %s %r: %r" % (typ, val, line[:160]))
            rp = regen_dir_for(os.path.basename(f)) if f.startswith("data/") else None
            if rp:
                RL = read_lines(rp)
                if line in RL:
                    msgs.append("regenerated file %s has the identical line" % rp.replace("\\", "/"))
                    regen_counts["regenerated and equal"] += 0 if bad else 1
                elif src.get("anchor") is not None:
                    rl = next((x for x in RL if src["anchor"] in x), None)
                    if rl is None:
                        msgs.append("regenerated file has no line with the anchor (not regenerated)")
                        regen_counts["stored only"] += 0 if bad else 1
                    elif line_matches(rl, val, typ):
                        msgs.append("regenerated line matches")
                        regen_counts["regenerated and equal"] += 0 if bad else 1
                    else:
                        bad = True
                        msgs.append("REGENERATED line does not match: %r" % rl[:160])
                else:
                    msgs.append("no identical line in the regenerated file (not regenerated)")
                    regen_counts["stored only"] += 0 if bad else 1
            else:
                msgs.append("not regenerated")
                regen_counts["stored only"] += 0 if bad else 1
            st = "MISMATCH" if bad else "OK"
            counts[st] += 1
            rows.append((st, eid, "%s: %s [%s]" % (f, "; ".join(msgs), where)))
            continue
        rows.append(("ERROR", eid, "source must have key, file or none"))
        counts["ERROR"] += 1
    order = {"MISMATCH": 0, "ERROR": 1, "NOT-REPRODUCED": 2, "OK": 3}
    for st, eid, msg in sorted(rows, key=lambda r: order[r[0]]):
        say("%-15s %-34s %s" % (st, eid, msg))
    say("")
    say("SUMMARY: %d entries: OK %d, MISMATCH %d, NOT-REPRODUCED %d, ERROR %d" % (
        len(rows), counts["OK"], counts["MISMATCH"], counts["NOT-REPRODUCED"], counts["ERROR"]))
    say("         of the OK entries: regenerated and equal %d, stored only %d" % (
        regen_counts["regenerated and equal"], regen_counts["stored only"]))
    return 0 if counts["MISMATCH"] == 0 and counts["ERROR"] == 0 else 1


# =====================================================================================================
# verify
def cmd_verify(args):
    jobs = 8
    files = []
    i = 0
    while i < len(args):
        if args[i] == "--jobs":
            jobs = int(args[i + 1])
            i += 2
        else:
            files.append(args[i])
            i += 1
    if not files:
        files = sorted(os.path.join(DATA, f) for f in os.listdir(DATA) if f.endswith(".json"))
    files.sort(key=lambda p: -os.path.getsize(p))
    os.makedirs(os.path.join(OUT, "verify"), exist_ok=True)
    say("verify: %d JSON sets, %d parallel jobs; checker code/m5_verify.py (standard library)." % (len(files), jobs))
    say("expected runtime: about 6-7 minutes of wall time with 8 jobs (one census set alone takes about 6 minutes).")
    t0 = time.time()
    st = subprocess.run(PY + [os.path.join(CODE, "m5_verify.py"), "--selftest"], capture_output=True, text=True, encoding="utf8")
    say("self-test: " + st.stdout.strip() + (" (exit %d)" % st.returncode))
    from concurrent.futures import ThreadPoolExecutor

    def run1(p):
        t = time.time()
        r = subprocess.run(PY + [os.path.join(CODE, "m5_verify.py"), p], capture_output=True, text=True, encoding="utf8")
        name = os.path.basename(p)
        with open(os.path.join(OUT, "verify", name + ".txt"), "w", encoding="utf8") as fh:
            fh.write(r.stdout)
            if r.stderr:
                fh.write("\nSTDERR:\n" + r.stderr)
        P, F, allp = count_verify(r.stdout.splitlines())
        d = dict(pass_=P, fail=F, all_pass=allp, exit=r.returncode, seconds=round(time.time() - t, 1))
        say("  %-40s PASS %4d  FAIL %d  %s  exit %d  %.1f s" % (name, P, F, "ALL PASS" if allp else "NOT ALL PASS", r.returncode, d["seconds"]))
        return name, d
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        res = list(ex.map(run1, files))
    summ = {"files": {n: {"pass": d["pass_"], "fail": d["fail"], "all_pass": d["all_pass"], "exit": d["exit"],
                          "seconds": d["seconds"]} for n, d in sorted(res)},
            "selftest_exit": st.returncode, "wall_seconds": round(time.time() - t0, 1), "jobs": jobs,
            "python": sys.version.split()[0]}
    with open(os.path.join(OUT, "verify", "summary.json"), "w", encoding="utf8") as fh:
        json.dump(summ, fh, indent=1)
    tp = sum(d["pass_"] for _, d in res)
    tf = sum(d["fail"] for _, d in res)
    ok = all(d["all_pass"] and d["exit"] == 0 for _, d in res) and st.returncode == 0
    say("verify: %d files, %d records PASS, %d FAIL; %s; wall %.0f s" % (len(res), tp, tf, "ALL FILES PASS" if ok else "SOME FAILED",
                                                                         time.time() - t0))
    return 0 if ok else 1


# =====================================================================================================
# quick / full
RES_FIELDS = ["m", "k", "fourier_const", "multiplier", "multiplier_shift", "H_size", "phi", "n_images", "allunits", "thetas",
              "X", "profile_alg", "M_alg", "M_alg_B", "A_equals_B", "null_seed", "n_null", "profile_null", "M_null",
              "baseline", "baseline_allunits"]
REP_FIELDS = ["m", "k", "n_images", "R", "seeds", "thetas", "X", "M_alg", "null_dist", "frac_null_ge_alg", "frac_null_gt_alg"]


class Report:
    def __init__(self, path):
        self.path = path
        self.lines = []
        self.mism = 0
        self.checks = 0

    def ok(self, cond, msg):
        self.checks += 1
        if not cond:
            self.mism += 1
        self.add(("OK        " if cond else "MISMATCH  ") + msg)
        return cond

    def add(self, msg):
        self.lines.append(msg)
        say(msg)

    def save(self):
        with open(self.path, "w", encoding="utf8") as fh:
            fh.write("\n".join(self.lines) + "\n")


def run_m3(od, rep):
    t = time.time()
    r = subprocess.run(PY + [os.path.join(CODE, "m3_checks.py")], capture_output=True, text=True, encoding="utf8")
    with open(os.path.join(od, "m3_checks.txt"), "w", encoding="utf8") as fh:
        fh.write(r.stdout)
    new = [x for x in r.stdout.splitlines() if not x.startswith("runtime")]
    old = [x for x in read_lines(os.path.join(DATA, "m3_checks.txt")) if not x.startswith("runtime")]
    diff = [(i + 1, a, b) for i, (a, b) in enumerate(zip(old, new)) if a != b]
    rep.ok(r.returncode == 0 and len(old) == len(new) and not diff,
           "m3_checks.py (Parts A-D): %d lines compared with data/m3_checks.txt (runtime line excluded), %d differ; %.1f s" % (
               len(old), len(diff) + abs(len(old) - len(new)), time.time() - t))
    for i, a, b in diff[:20]:
        rep.add("          line %d stored:      %s" % (i, a))
        rep.add("          line %d regenerated: %s" % (i, b))
    KS, KR = keys_thm41(os.path.join(DATA, "m3_checks.txt")), keys_thm41(os.path.join(od, "m3_checks.txt"))
    rep.ok(KS == KR and len(KS) > 0, "Theorem 4.1 instances: %d keys (q1, q2, |V|, |W|, deletions, S[X], |S|, d1^2, d2^2 bound) equal" % len(KS))
    rep.ok(all(KS[k] == "True" for k in KS if k.endswith("consistent_with_print") or k.endswith("union_sidon") or k.endswith("inside")
               or k.endswith("deleted_le_bound")), "Theorem 4.1 instances: union Sidon, inside [1, X^beta], deletions <= C(|V|,2), exact values consistent with the printed ones")


def run_a1(od, rep):
    t = time.time()
    mA = import_code("m6_A_scratch")
    mA.OUT_JSON = os.path.join(od, "m6_A_instances.json")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mA.part_a1()
    with open(os.path.join(od, "m6_A_a1_stdout.txt"), "w", encoding="utf8") as fh:
        fh.write(buf.getvalue())
    a = open(os.path.join(DATA, "m6_A_instances.json"), "rb").read()
    b = open(mA.OUT_JSON, "rb").read()
    rep.ok(a == b, "A1.3 instances: regenerated m6_A_instances.json is byte-identical to data/ (%d bytes); part a1 %.1f s" % (len(a), time.time() - t))
    # independent W^ vs the original weights_exact, all q <= 12 and q*, K = 4, 8
    recs = json.load(open(mA.OUT_JSON, encoding="utf8"))
    nchk = nbad = 0
    for r in recs:
        k, qs, q1, q2 = map(int, NAME_A.search(r["name"]).groups())
        S1, T, X, Y = sorted(r["S1"]), sorted(r["T"]), r["X"], r["Y"]
        for KK in (4, 8):
            for q in list(range(1, 13)) + [qs]:
                W1, WK1, P1 = w_hat(T, S1, X, Y, KK, q)
                W2, WK2, smin, P2 = mA.weights_exact(T, S1, X, Y, KK, q)
                nchk += 1
                nbad += not (W1 == W2 and WK1 == WK2 and P1 == P2)
    rep.ok(nbad == 0, "A1.3 weights: independent W^_{K,q} (reproduce.py) = m6_A_scratch.weights_exact in %d of %d cases (K = 4, 8; q = 1..12, q*), exact Fractions" % (nchk - nbad, nchk))
    r = subprocess.run(PY + [os.path.join(CODE, "m5_verify.py"), mA.OUT_JSON], capture_output=True, text=True, encoding="utf8")
    with open(os.path.join(od, "m6_A_instances_verify.txt"), "w", encoding="utf8") as fh:
        fh.write(r.stdout)
    P, F, allp = count_verify(r.stdout.splitlines())
    rep.ok(allp and r.returncode == 0, "A1.3 instances: m5_verify on the regenerated file: %d PASS, %d FAIL" % (P, F))


def compare_results(od, rep, params, with_allunits=False):
    S = latest_results(os.path.join(DATA, "m6_singer_route_results.jsonl"))
    Rr = latest_results(os.path.join(od, "m6_singer_route_results.jsonl"))
    n = bad = 0
    for key in sorted(Rr):
        if key[2] and not with_allunits:
            continue
        if key not in S:
            rep.ok(False, "results: regenerated record %s has no stored record" % (key,))
            continue
        a, b = S[key], Rr[key]
        diffs = [f for f in RES_FIELDS if a.get(f) != b.get(f)]
        n += 1
        if diffs:
            bad += 1
            rep.add("MISMATCH  results %s: fields %s differ" % (key, diffs))
            for f in diffs[:4]:
                rep.add("          stored %s = %s" % (f, json.dumps(a.get(f))[:300]))
                rep.add("          regen  %s = %s" % (f, json.dumps(b.get(f))[:300]))
    want = [(f, p, False) for f in FAMILIES for p in params]
    missing = [k for k in want if k not in Rr]
    rep.ok(bad == 0 and not missing and n > 0, "Singer route: %d (family, modulus) records regenerated; all %d fields equal to the stored record "
           "(M_alg with argbest (u, start), impl B, M_null, G_c profiles, baselines) in %d; missing %s" % (n, len(RES_FIELDS), n - bad, missing))
    # CSV rows
    sc = {tuple(l.split(",")[:3:2]) + (l.split(",")[5],): l for l in read_lines(os.path.join(DATA, "m6_singer_route.csv"))[1:] if l}
    rc = read_lines(os.path.join(od, "m6_singer_route.csv"))
    rows = [l for l in rc[1:] if l]
    eq = 0
    for l in rows:
        k = tuple(l.split(",")[:3:2]) + (l.split(",")[5],)
        if sc.get(k) == l:
            eq += 1
        else:
            rep.add("MISMATCH  csv row %s: stored %r regenerated %r" % (k, sc.get(k), l))
    rep.ok(eq == len(rows) and len(rows) == 8 * len(want), "Singer route: %d of %d regenerated CSV rows identical to data/m6_singer_route.csv "
           "(X, kX/m, M_alg, M_alg/sqrt X, M_null, baselines, impl B, argbest, PS3)" % (eq, len(rows)))


def run_singer(od, rep, params, nullreps=False, best=False, reducecheck=False):
    sr = import_code("m6_singer_route")
    sr.DATA = od
    sr.RESULTS = os.path.join(od, "m6_singer_route_results.jsonl")
    sr.LOG = os.path.join(od, "m6_singer_route_log.txt")
    for p in (sr.RESULTS, sr.LOG, os.path.join(od, "m6_singer_route_nullrep.jsonl")):
        if os.path.exists(p):
            os.remove(p)
    t = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sr.selftest()
    rep.ok("random rows ok" in buf.getvalue(), "m6_singer_route selftest (impl A = impl B = brute force on small moduli and random rows): %.1f s" % (time.time() - t))
    t = time.time()
    for fam in FAMILIES:
        for prm in params:
            sr.run_modulus(fam, prm, implB=True)
    rep.add("          Singer-route runs (impl A, impl B, null) for %s: %.1f s" % (params, time.time() - t))
    if nullreps:
        t = time.time()
        stored = {(r["family"], r["param"]): r["R"] for r in load_jsonl(os.path.join(DATA, "m6_singer_route_nullrep.jsonl"))}
        for fam in FAMILIES:
            for prm in params:
                if (fam, prm) in stored:
                    sr.nullrep(fam, prm, stored[(fam, prm)])
        rep.add("          null replicates: %.1f s" % (time.time() - t))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sr.tables()
    with open(os.path.join(od, "m6_singer_route_verdicts.txt"), "w", encoding="utf8") as fh:
        fh.write(buf.getvalue())
    compare_results(od, rep, params)
    if nullreps:
        S = {(r["family"], r["param"]): r for r in load_jsonl(os.path.join(DATA, "m6_singer_route_nullrep.jsonl"))}
        Rr = {(r["family"], r["param"]): r for r in load_jsonl(os.path.join(od, "m6_singer_route_nullrep.jsonl"))}
        bad = [k for k in Rr if any(S[k].get(f) != Rr[k].get(f) for f in REP_FIELDS)]
        rep.ok(not bad and len(Rr) == len(S), "null replicates: %d records regenerated, %d with a difference %s" % (len(Rr), len(bad), bad))
        for f in ("m6_singer_route.csv", "m6_singer_route_tables.md"):
            a = open(os.path.join(DATA, f), "rb").read()
            b = open(os.path.join(od, f), "rb").read()
            rep.ok(a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n"), "%s: regenerated file byte-identical to data/ (CRLF read as LF)" % f)
    if best:
        t = time.time()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sr.best()
        for f in ("m6_singer_route_best.json", "m6_singer_route_best.csv"):
            a = open(os.path.join(DATA, f), "rb").read()
            b = open(os.path.join(od, f), "rb").read()
            rep.ok(a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n"), "%s: regenerated file byte-identical to data/ (CRLF read as LF; %.1f s)" % (f, time.time() - t))
        t = time.time()
        r = subprocess.run(PY + [os.path.join(CODE, "m5_verify.py"), os.path.join(od, "m6_singer_route_best.json")],
                           capture_output=True, text=True, encoding="utf8")
        with open(os.path.join(od, "m6_singer_route_best_verify.txt"), "w", encoding="utf8") as fh:
            fh.write(r.stdout)
        P, F, allp = count_verify(r.stdout.splitlines())
        rep.ok(allp and r.returncode == 0, "m5_verify on the regenerated 72 two-scale sets: %d PASS, %d FAIL (%.1f s)" % (P, F, time.time() - t))
    if reducecheck:
        t = time.time()
        for fam, prm in REDUCECHECKS:
            sr.run_modulus(fam, prm, implB=True, nonull=True, allunits=True)
        S = latest_results(os.path.join(DATA, "m6_singer_route_results.jsonl"))
        Rr = latest_results(sr.RESULTS)
        for fam, prm in REDUCECHECKS:
            a, b, red = S.get((fam, prm, True)), Rr.get((fam, prm, True)), Rr.get((fam, prm, False))
            same_red = [x[0] for x in b["M_alg"]] == [x[0] for x in red["M_alg"]]
            same_st = all(a.get(f) == b.get(f) for f in ("n_images", "M_alg", "M_alg_B", "profile_alg", "X"))
            rep.ok(same_red and same_st, "reducecheck %s %d: all units u <= m/2 (%d) gives the reduced M_alg: %s; equal to the stored allunits record: %s" % (
                fam, prm, b["n_images"], same_red, same_st))
        rep.add("          reduction checks: %.1f s" % (time.time() - t))


def run_wc(od, rep):
    t = time.time()
    r = subprocess.run(PY + [os.path.join(CODE, "m6_lead_window_check.py")], capture_output=True, text=True, encoding="utf8")
    with open(os.path.join(od, "m6_lead_window_check.txt"), "w", encoding="utf8") as fh:
        fh.write(r.stdout)
    strip = lambda L: [re.sub(r"runtime [\d.]+ s", "runtime", x) for x in L]
    a = strip(read_lines(os.path.join(DATA, "m6_lead_window_check.txt")))
    b = strip(r.stdout.splitlines())
    rep.ok(a == b and r.returncode == 0, "third implementation (m6_lead_window_check.py, all units u <= m/2, two-pointer): output identical to "
           "data/m6_lead_window_check.txt except the runtime (%d lines; %s); %.1f s" % (len(b), b[-1] if b else "", time.time() - t))


def env_line():
    try:
        import numpy
        nv = numpy.__version__
    except ImportError:
        nv = "absent"
    import platform
    return "Python %s, numpy %s, %s" % (sys.version.split()[0], nv, platform.platform(terse=True))


def cmd_quick(args):
    need_numpy()
    od = os.path.join(OUT, "quick")
    if os.path.exists(od):
        shutil.rmtree(od)
    os.makedirs(od)
    rep = Report(os.path.join(od, "quick_report.txt"))
    t0 = time.time()
    rep.add("quick: %s; started %s" % (env_line(), time.strftime("%Y-%m-%d %H:%M:%S")))
    run_m3(od, rep)
    run_a1(od, rep)
    run_singer(od, rep, QUICK_PARAMS)
    run_wc(od, rep)
    rep.add("quick: %d checks, %d mismatches; wall %.0f s" % (rep.checks, rep.mism, time.time() - t0))
    rep.save()
    return 0 if rep.mism == 0 else 1


def cmd_full(args):
    need_numpy()
    od = os.path.join(OUT, "full")
    if os.path.exists(od):
        shutil.rmtree(od)
    os.makedirs(od)
    rep = Report(os.path.join(od, "full_report.txt"))
    t0 = time.time()
    rep.add("full: %s; started %s; expected about 35 minutes (about 42 with --reducecheck)" % (env_line(), time.strftime("%Y-%m-%d %H:%M:%S")))
    run_singer(od, rep, PARAMS, nullreps=True, best=True, reducecheck="--reducecheck" in args)
    rep.add("full: %d checks, %d mismatches; wall %.0f s" % (rep.checks, rep.mism, time.time() - t0))
    rep.save()
    return 0 if rep.mism == 0 else 1


def repo_files():
    out = []
    for d, dirs, files in os.walk("."):
        dirs[:] = sorted(x for x in dirs if x not in ("out", "__pycache__", ".git"))
        for f in sorted(files):
            p = os.path.relpath(os.path.join(d, f), ".").replace("\\", "/")
            if p != "SHA256SUMS.txt" and not p.endswith(".pyc"):
                out.append(p)
    return sorted(out)


def cmd_sums(args):
    """sums: write SHA256SUMS.txt (every file of the repository except itself, out/, __pycache__/ and .git/);
    sums --check: compare the files with SHA256SUMS.txt.  Standard library only."""
    import hashlib
    if "--check" in args:
        bad = 0
        listed = set()
        for ln in read_lines("SHA256SUMS.txt"):
            h, p = ln.split("  ", 1)
            listed.add(p)
            if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != h:
                bad += 1
                say("FAILED  " + p)
        extra = [p for p in repo_files() if p not in listed]
        for p in extra:
            say("NOT LISTED  " + p)
        say("sums --check: %d listed, %d failed, %d not listed" % (len(listed), bad, len(extra)))
        return 0 if bad == 0 and not extra else 1
    lines = ["%s  %s" % (hashlib.sha256(open(p, "rb").read()).hexdigest(), p) for p in repo_files()]
    with open("SHA256SUMS.txt", "w", encoding="utf8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    say("wrote SHA256SUMS.txt (%d files)" % len(lines))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    cmds = {"verify": cmd_verify, "quick": cmd_quick, "full": cmd_full, "keys": cmd_keys, "check-numbers": cmd_check_numbers,
            "sums": cmd_sums}
    if not a or a[0] not in cmds:
        say(__doc__)
        sys.exit(2)
    sys.exit(cmds[a[0]](a[1:]) or 0)
