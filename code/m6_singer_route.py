"""M6 subagent S: the Singer route.

Short-window maxima of the affine images u*D + t (mod m) of algebraic Sidon sets D (Singer, Bose, Ruzsa),
compared with uniformly random k-subsets of Z_m, and the two-scale lower bounds they give (brief S, N24).

Run with a Python 3 that has numpy:
  python -X utf8 code/m6_singer_route.py selftest
  ... multipliers                 exhaustive multiplier groups at small moduli (which u give a translate of D)
  ... run FAMILY P1,P2,... [--implB] [--nonull]
                                  impl A (c-span profile) on the inequivalent images, the random null, and
                                  optionally impl B (per-window searchsorted) on the same images
  ... reducecheck FAMILY P        impl A AND impl B on ALL units u <= m/2 (no reduction) vs the reduced run
  ... nullrep FAMILY P1,P2,... R  R independent replicates of the random null (calibration)
  ... tables                      data/m6_singer_route.csv, data/m6_singer_route_tables.md, PS1-PS3 verdicts
  ... best                        S2: best (u, t) per (family, theta) at the 3 largest moduli ->
                                  data/m6_singer_route_best.json (then: python -X utf8 code/m5_verify.py ...)
FAMILY in {singer, bose, ruzsa}.  Results are appended to data/m6_singer_route_results.jsonl (the tables use the
latest record per key).  Runtimes go to data/m6_singer_route_log.txt.

Definitions.  Family data (m, k, D):  Singer m = q^2+q+1, k = q+1 (perfect difference set);  Bose m = q^2-1,
k = q;  Ruzsa m = p(p-1), k = p-1 (Sidon mod m).  For a window length X (1 <= X < m), the window maximum of a
k-subset E of Z_m is max_a |E cap {a, a+1, ..., a+X-1} (mod m)|; M_alg(X) is the max over all units u and all
shifts t of the window maximum of uD + t, i.e. over all units u of the window maximum of uD.

Exact integer arithmetic throughout (numpy int64/int32 residues < 2^31, Python ints, Fractions).  Floats only
for printed ratios and for X = round(m^theta) (guarded against near-ties).

Reduction (exact, proved in N24 s2):  the window maximum of uD equals that of (-u)D (reflection) and of (uh)D for
every multiplier h of D (hD = D + s, a translate).  H = <-1, h0> with h0 = q (Singer, Bose; checked exactly for
every modulus that qD is a translate of D) or h0 = CRT(g mod p, 1 mod p-1) (Ruzsa; ditto).  The images are
enumerated over one representative per coset of H in Z_m^*.  'reducecheck' compares against all u <= m/2.

impl A (c-span profile).  For a sorted row r_0 < ... < r_{k-1} extended by r_i + m, span_c(i) = r_{i+c-1} - r_i.
The window of length X starting at r_i contains >= c elements iff span_c(i) <= X - 1, and a maximal window may be
taken to start at an element.  So with G_c := min over rows and i of span_c(i) (nondecreasing in c),
M(X) = max{c : G_c <= X - 1}.  One pass gives M for every X <= Xmax.
impl B (brief's method).  Rows sorted, extended by +m, offset into one flat sorted array; for each X the count of
the window starting at r_i is searchsorted(flat, r_i + X, 'left') - index(r_i).
"""
import sys, os, math, json, time
from fractions import Fraction
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5_common as mc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(DATA, "m6_singer_route_results.jsonl")
LOG = os.path.join(DATA, "m6_singer_route_log.txt")

THETAS = ["0.25", "0.30", "0.35", "0.40", "0.45", "0.50", "0.55", "0.60"]
PARAMS = [101, 199, 307, 401, 503, 701, 907, 1103, 1301, 1499]       # q (Singer, Bose) or p (Ruzsa); all prime
FAMILIES = ["singer", "bose", "ruzsa"]
SEED0 = 20261228

def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + "  " + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf8") as fh:
        fh.write(line + "\n")

# ------------------------------------------------------------------ family data and exact checks
def family_data(fam, prm):
    """(m, k, D sorted list, fourier_const).  The m5_common constructions verify exactly (check=True) that D is
    a perfect difference set (Singer) or Sidon mod m (Bose, Ruzsa).  fourier_const c: |D^(j)|^2 <= c for every
    j != 0 mod m (N24 s2; Singer c = q, Bose c = q, Ruzsa c = p), used in PS3."""
    assert mc.is_prime(prm), prm
    if fam == "singer":
        q = prm; m = q * q + q + 1; D = mc.singer(q, check=True); k = q + 1; c = q
    elif fam == "bose":
        q = prm; m = q * q - 1; D = mc.bose(q, check=True); k = q; c = q
    elif fam == "ruzsa":
        p = prm; m = p * (p - 1); D = mc.ruzsa(p, check=True); k = p - 1; c = p
    else:
        raise ValueError(fam)
    D = sorted(int(d) for d in D)
    assert len(D) == k and len(set(D)) == k and 0 <= D[0] and D[-1] < m
    return m, k, D, c

def difference_profile_check(fam, prm, m, D):
    """Exact: the multiplicity of every residue r as d - d' (d != d' in D).  Singer: every r != 0 exactly once.
    Bose: r != 0 once iff (q+1) does not divide r, else 0.  Ruzsa: once iff p does not divide r and (p-1) does
    not divide r, else 0.  (These patterns give the Fourier constants of family_data, N24 s2.)"""
    a = np.array(D, dtype=np.int64)
    diff = (a[:, None] - a[None, :]) % m
    iu = ~np.eye(len(a), dtype=bool)
    cnt = np.bincount(diff[iu], minlength=m)
    r = np.arange(m)
    if fam == "singer":
        want = (r != 0).astype(np.int64)
    elif fam == "bose":
        want = ((r != 0) & (r % (prm + 1) != 0)).astype(np.int64)
    else:
        want = ((r % prm != 0) & (r % (prm - 1) != 0)).astype(np.int64)
    return bool(np.array_equal(cnt, want))

def translate_shift(A, B, m):
    """s with sorted(A) == sorted((B + s) mod m), or None (exact)."""
    A = np.sort(np.array(A, dtype=np.int64) % m); B = np.array(B, dtype=np.int64)
    cand = (A[0] - B) % m
    for s in cand.tolist():
        if np.array_equal(np.sort((B + s) % m), A): return int(s)
    return None

def multiplier_generator(fam, prm, m):
    if fam in ("singer", "bose"): return prm
    p = prm; g = mc.primitive_root(p)
    h = g + p * ((1 - g) % (p - 1))           # h = g mod p, h = 1 mod p-1 (p = 1 mod p-1)
    assert h % p == g and h % (p - 1) == 1 and math.gcd(h, m) == 1
    return h

def group_H(fam, prm, m):
    """the subgroup H = <-1, h0> of Z_m^*, as a sorted list"""
    h0 = multiplier_generator(fam, prm, m)
    H = {1}; frontier = [1]
    while frontier:
        new = []
        for x in frontier:
            for g in (m - 1, h0):
                y = x * g % m
                if y not in H: H.add(y); new.append(y)
        frontier = new
    return sorted(H)

def units(m):
    u = np.arange(1, m, dtype=np.int64)
    return u[np.gcd(u, m) == 1]

def reps_generic(m, H):
    """one representative (the minimum) per coset uH of H in Z_m^*"""
    U = units(m)
    mn = U.copy()
    for h in H:
        np.minimum(mn, (U * h) % m, out=mn)
    R = U[U == mn]
    assert len(R) * len(H) == len(U), (len(R), len(H), len(U))
    return R

def reps_ruzsa(p):
    """closed form for Ruzsa: Z_m^* = Z_p^* x Z_{p-1}^* (CRT); H = <-1> x (Z_p^* x {1}); one representative
    u = (1 mod p, b mod p-1) for each pair {b, -b} of units mod p-1, b <= (p-1)/2."""
    m = p * (p - 1)
    out = []
    for b in range(1, (p - 1) // 2 + 1):
        if math.gcd(b, p - 1) == 1:
            u = 1 + p * ((b - 1) % (p - 1))
            assert u % p == 1 and u % (p - 1) == b % (p - 1)
            out.append(u)
    return np.array(sorted(out), dtype=np.int64)

def image_reps(fam, prm, m, H):
    if fam == "ruzsa":
        R = reps_ruzsa(prm)
        assert len(R) * len(H) == len(units(m))
        return R
    return reps_generic(m, H)

def thetas_X(m):
    out = []
    for th in THETAS:
        v = m ** float(th)
        X = int(round(v))
        assert abs(abs(v - math.floor(v)) - 0.5) > 1e-6, ("near tie", m, th)
        assert 1 <= X < m
        out.append(X)
    return out

# ------------------------------------------------------------------ row generators
def alg_chunks(D, m, us, rows):
    Da = np.array(D, dtype=np.int64)
    for s in range(0, len(us), rows):
        u = np.asarray(us[s:s + rows], dtype=np.int64)
        yield u, (u[:, None] * Da[None, :]) % m

def random_rows(rng, n, k, m):
    """n uniformly random k-subsets of Z_m (rejection: i.i.d. uniform k-tuples conditioned on distinctness)"""
    R = rng.integers(0, m, size=(n, k), dtype=np.int64)
    R.sort(axis=1)
    bad = (np.diff(R, axis=1) == 0).any(axis=1)
    while bad.any():
        idx = np.nonzero(bad)[0]
        Rn = rng.integers(0, m, size=(len(idx), k), dtype=np.int64)
        Rn.sort(axis=1)
        R[idx] = Rn
        bad[idx] = (np.diff(Rn, axis=1) == 0).any(axis=1)
    return R

def null_chunks(seed, n, k, m, rows):
    rng = np.random.default_rng(seed)
    for s in range(0, n, rows):
        w = min(rows, n - s)
        yield np.arange(s, s + w, dtype=np.int64), random_rows(rng, w, k, m)

def rows_per_chunk(k):
    return max(16, 3_000_000 // k)

# ------------------------------------------------------------------ impl A: c-span profile
def span_profile(chunks, k, m, Xmax):
    """best[c] = [G_c, label, start] for c = 2, 3, ...: G_c = min span_c over all rows; exact whenever
    G_c <= Xmax - 1 (rows are dropped once all their spans exceed Xmax - 1; spans grow with c).  If a value is
    > Xmax - 1 or c is missing, then the true G_c > Xmax - 1."""
    assert 2 * m < 2 ** 31
    best = {}
    for labels, R in chunks:
        R = np.sort(R, axis=1).astype(np.int32)
        ext = np.concatenate([R, R + np.int32(m)], axis=1)
        lab = np.asarray(labels)
        c = 2
        while ext.shape[0] > 0 and c <= k:          # a window of length X < m holds at most k elements
            sp = ext[:, c - 1:c - 1 + k] - ext[:, :k]
            rmin = sp.min(axis=1)
            j = int(np.argmin(rmin)); v = int(rmin[j])
            if c not in best or v < best[c][0]:
                i = int(np.argmin(sp[j]))
                assert int(sp[j, i]) == v
                best[c] = [v, int(lab[j]), int(ext[j, i])]
            keep = rmin <= Xmax - 1
            if not keep.all():
                ext = ext[keep]; lab = lab[keep]
            c += 1
    return best

def M_from_profile(best, X, Xmax):
    """M(X) = max{c : G_c <= X - 1} (G_1 = 0), for X <= Xmax; also returns the argbest (label, start)"""
    assert X <= Xmax
    M, arg = 1, None
    for c in sorted(best):
        if best[c][0] <= X - 1:
            assert c == M + 1, "profile not contiguous"
            M, arg = c, (best[c][1], best[c][2])
        else:
            break
    return M, arg

# ------------------------------------------------------------------ impl B: per-window searchsorted
def window_max_B(chunks, k, m, Xs):
    """for each X in Xs: [max window count, label, start] over all rows (window of X consecutive residues
    starting at an element r_i; count = #{elements in [r_i, r_i + X - 1]} in the cyclic extension)"""
    out = [[0, None, None] for _ in Xs]
    pos0 = None
    for labels, R in chunks:
        R = np.sort(np.asarray(R, dtype=np.int64), axis=1)
        n = R.shape[0]
        off = (np.arange(n, dtype=np.int64) * (2 * m))[:, None]
        flat = (np.concatenate([R, R + m], axis=1) + off).ravel()
        starts = (R + off).ravel()
        pos = (np.arange(n, dtype=np.int64)[:, None] * (2 * k) + np.arange(k, dtype=np.int64)[None, :]).ravel()
        for xi, X in enumerate(Xs):
            assert X < m
            cnt = np.searchsorted(flat, starts + X, side="left") - pos
            j = int(np.argmax(cnt)); v = int(cnt[j])
            if v > out[xi][0]:
                out[xi] = [v, int(labels[j // k]), int(R[j // k, j % k])]
    return out

# ------------------------------------------------------------------ brute force (self-test only)
def window_max_brute(rowset, m, X):
    ind = np.zeros(2 * m + 1, dtype=np.int64)
    for r in rowset: ind[r] += 1; ind[r + m] += 1
    cs = np.concatenate([[0], np.cumsum(ind)])
    return int(max(cs[a + X] - cs[a] for a in range(m)))

# ------------------------------------------------------------------ analytic baseline (exact)
def baseline_c(k, X, m, Nw):
    """smallest c >= 0 with Nw * P(Bin(k, X/m) >= c) <= 1, decided with exact integers:
    m^k P(Bin >= c) = m^k - sum_{j < c} C(k, j) X^j (m - X)^(k - j)."""
    mk = m ** k
    tail, c = mk, 0
    while Nw * tail > mk:
        tail -= math.comb(k, c) * X ** c * (m - X) ** (k - c)
        c += 1
    return c

# ------------------------------------------------------------------ main run
def run_modulus(fam, prm, implB=False, nonull=False, allunits=False):
    t0 = time.time()
    m, k, D, fc = family_data(fam, prm)
    assert difference_profile_check(fam, prm, m, D), ("difference profile", fam, prm)
    h0 = multiplier_generator(fam, prm, m)
    s = translate_shift([h0 * d % m for d in D], D, m)
    assert s is not None, ("multiplier check failed", fam, prm, h0)
    H = group_H(fam, prm, m)
    if allunits:
        U = units(m); us = U[U <= m // 2]
    else:
        us = image_reps(fam, prm, m, H)
    phi = int(len(units(m)))
    Xs = thetas_X(m); Xmax = max(Xs)
    t1 = time.time()
    rows = rows_per_chunk(k)
    best = span_profile(alg_chunks(D, m, us, rows), k, m, Xmax)
    t2 = time.time()
    rec = dict(family=fam, param=prm, m=m, k=k, fourier_const=fc, multiplier=h0, multiplier_shift=s,
               H_size=len(H), phi=phi, n_images=int(len(us)), allunits=allunits, thetas=THETAS, X=Xs,
               profile_alg={str(c): v for c, v in sorted(best.items())}, time_setup=round(t1 - t0, 2),
               time_A=round(t2 - t1, 2))
    MA = []
    for X in Xs:
        M, arg = M_from_profile(best, X, Xmax)
        MA.append([M, arg[0] if arg else None, arg[1] if arg else None])
    rec["M_alg"] = MA
    log("%s %d m=%d k=%d |H|=%d n_images=%d%s: impl A %.1fs  M_alg=%s" % (
        fam, prm, m, k, len(H), len(us), " (ALL units <= m/2)" if allunits else "", t2 - t1, [x[0] for x in MA]))
    if implB:
        t3 = time.time()
        B = window_max_B(alg_chunks(D, m, us, max(16, 1_000_000 // k)), k, m, Xs)
        t4 = time.time()
        rec["M_alg_B"] = B; rec["time_B"] = round(t4 - t3, 2)
        agree = all(B[i][0] == MA[i][0] for i in range(len(Xs)))
        rec["A_equals_B"] = agree
        log("   impl B %.1fs  M_alg_B=%s  A==B: %s" % (t4 - t3, [x[0] for x in B], agree))
        assert agree, "IMPL A AND IMPL B DISAGREE"
    if not nonull and not allunits:
        seed = [SEED0, FAMILIES.index(fam), prm]
        t5 = time.time()
        nb = span_profile(null_chunks(seed, len(us), k, m, rows), k, m, Xmax)
        t6 = time.time()
        rec["null_seed"] = seed; rec["n_null"] = int(len(us))
        rec["profile_null"] = {str(c): v[0] for c, v in sorted(nb.items())}
        rec["M_null"] = [M_from_profile(nb, X, Xmax)[0] for X in Xs]
        rec["time_null"] = round(t6 - t5, 2)
        log("   null (%d random %d-subsets, seed %s) %.1fs  M_null=%s" % (len(us), k, seed, t6 - t5, rec["M_null"]))
    rec["baseline"] = [baseline_c(k, X, m, len(us) * k) for X in Xs]
    rec["baseline_allunits"] = [baseline_c(k, X, m, (phi // 2) * k) for X in Xs]
    rec["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(RESULTS, "a", encoding="utf8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec

# ------------------------------------------------------------------ self-test
def selftest():
    t0 = time.time()
    rng = np.random.default_rng(1)
    small = {"singer": [2, 3, 5, 7, 11, 13], "bose": [3, 5, 7, 11, 13], "ruzsa": [5, 7, 11, 13]}
    for fam, ps in small.items():
        for prm in ps:
            m, k, D, fc = family_data(fam, prm)
            assert difference_profile_check(fam, prm, m, D), (fam, prm)
            h0 = multiplier_generator(fam, prm, m)
            assert translate_shift([h0 * d % m for d in D], D, m) is not None, (fam, prm)
            H = group_H(fam, prm, m)
            reps = image_reps(fam, prm, m, H)
            if fam == "ruzsa":
                # the closed-form reps must hit every coset exactly once
                cos = {min((int(u) * h) % m for h in H) for u in reps}
                assert len(cos) == len(reps) and len(reps) * len(H) == len(units(m))
            U = units(m); allu = U[U <= m // 2]
            Xs = list(range(1, m))
            Xmax = m - 1
            # brute force over ALL units u <= m/2 and all X
            brute = [0] * m
            for u in allu.tolist():
                E = sorted((u * d) % m for d in D)
                for X in Xs:
                    brute[X] = max(brute[X], window_max_brute(E, m, X))
            bestA = span_profile(alg_chunks(D, m, reps, 7), k, m, Xmax)
            for X in Xs:
                MA = M_from_profile(bestA, X, Xmax)[0]
                assert MA == brute[X], (fam, prm, X, MA, brute[X])
            Bv = window_max_B(alg_chunks(D, m, allu, 5), k, m, Xs)
            assert [b[0] for b in Bv] == brute[1:], (fam, prm)
            BvR = window_max_B(alg_chunks(D, m, reps, 5), k, m, Xs)
            assert [b[0] for b in BvR] == brute[1:], (fam, prm, "reduced")
    print("selftest: impl A (reduced) = impl B (all units, and reduced) = brute force (all units, all X) on small moduli")
    # random rows: impl A = impl B = brute
    for _ in range(60):
        m = int(rng.integers(20, 300)); k = int(rng.integers(3, min(25, m // 2)))
        R = random_rows(rng, 9, k, m)
        assert all(len(set(r)) == k for r in R.tolist())
        Xs = sorted(set(int(x) for x in rng.integers(1, m // 2, size=6)))
        Xmax = max(Xs)
        bA = span_profile([(np.arange(9), R)], k, m, Xmax)
        bB = window_max_B([(np.arange(9), R)], k, m, Xs)
        for i, X in enumerate(Xs):
            br = max(window_max_brute(r, m, X) for r in R.tolist())
            MA, arg = M_from_profile(bA, X, Xmax)
            assert MA == br == bB[i][0], (m, k, X, MA, br, bB[i][0])
            if arg is not None:   # the argbest window really holds MA elements
                row = R[arg[0]]; st = arg[1] % m
                assert sum(1 for r in row.tolist() if (r - st) % m < X) == MA
    print("selftest: random rows ok (impl A = impl B = brute force, argbest windows checked)")
    # baseline sanity: k = 1 -> P(Bin >= 1) = X/m
    assert baseline_c(1, 5, 10, 1) == 0 and baseline_c(1, 5, 10, 2) == 1 and baseline_c(1, 5, 10, 3) == 2
    assert baseline_c(2, 1, 4, 16) == 2 and baseline_c(2, 1, 4, 17) == 3     # P(>=2) = 1/16
    # uniformity of random_rows (tiny case): all C(6,3) = 20 subsets appear with similar frequency
    R = random_rows(np.random.default_rng(3), 20000, 3, 6)
    vals, cnts = np.unique(R @ np.array([36, 6, 1]), return_counts=True)
    assert len(vals) == 20 and cnts.min() > 800 and cnts.max() < 1200, cnts
    print("selftest: baseline and random_rows ok; %.1f s" % (time.time() - t0))

def multipliers():
    """exhaustive: all units u of Z_m with uD a translate of D (the multiplier group), small moduli"""
    out = []
    cases = {"singer": [5, 7, 11, 13, 31, 101], "bose": [5, 7, 11, 13, 31, 101], "ruzsa": [7, 11, 13, 31, 101]}
    for fam, ps in cases.items():
        for prm in ps:
            m, k, D, fc = family_data(fam, prm)
            Da = np.array(D, dtype=np.int64)
            U = units(m)
            mult = []
            for s0 in range(0, len(U), 64):
                u = U[s0:s0 + 64]
                img = (u[:, None] * Da[None, :]) % m                     # (n, k)
                diff = (img[:, :, None] - Da[None, None, :]) % m          # (n, k, k)
                for i in range(len(u)):
                    if np.bincount(diff[i].ravel(), minlength=m).max() == k: mult.append(int(u[i]))
            H = group_H(fam, prm, m)
            minus_is_mult = (m - 1) in mult
            msg = "%s %d: m=%d |Z_m^*|=%d |multiplier group|=%d; <h0> subset of it: %s; -1 multiplier: %s; |H|=%d" % (
                fam, prm, m, len(U), len(mult), all(h in mult for h in group_H_mult(fam, prm, m)), minus_is_mult, len(H))
            print(msg); out.append(msg)
    with open(os.path.join(DATA, "m6_singer_route_multipliers.txt"), "w", encoding="utf8") as fh:
        fh.write("M6 S: exhaustive multiplier groups (u with uD a translate of D), code/m6_singer_route.py multipliers\n")
        fh.write("\n".join(out) + "\n")

def group_H_mult(fam, prm, m):
    h0 = multiplier_generator(fam, prm, m)
    G = {1}; x = h0
    while x not in G:
        G.add(x); x = x * h0 % m
    return sorted(G)

# ------------------------------------------------------------------ tables and verdicts
def load_results():
    recs = {}
    if not os.path.exists(RESULTS): return recs
    with open(RESULTS, encoding="utf8") as fh:
        for line in fh:
            r = json.loads(line)
            key = (r["family"], r["param"], r["allunits"])
            recs[key] = r          # latest wins
    return recs

def ratio(M, X): return M / math.sqrt(X)

def tables():
    recs = load_results()
    lines_csv = ["family,param,m,k,n_images,theta,X,kX_over_m,M_alg,M_alg_over_sqrtX,M_null,baseline,baseline_allunits,"
                 "implB_checked,best_u,best_start,PS3_dev,PS3_bound_lower"]
    md = []
    cells = []
    for fam in FAMILIES:
        for ti, th in enumerate(THETAS):
            md.append("\n**%s, θ = %s**\n" % (fam.capitalize(), th))
            md.append("| param | m | X | kX/m | M_alg | M_alg/sqrt X | M_null | baseline |")
            md.append("|---|---|---|---|---|---|---|---|")
            for prm in PARAMS:
                r = recs.get((fam, prm, False))
                if r is None:
                    md.append("| %d | (skipped) | | | | | | |" % prm); continue
                m, k, X = r["m"], r["k"], r["X"][ti]
                M = r["M_alg"][ti][0]
                Mn = r["M_null"][ti] if "M_null" in r else None
                bl = r["baseline"][ti]
                dev = Fraction(M * m - k * X, m)
                # rational lower bound of sqrt(c)(1 + log m) + 1 (sqrt via isqrt, log via float minus 1e-9)
                c = r["fourier_const"]
                sq = Fraction(math.isqrt(c * 10 ** 12), 10 ** 6)
                lg = Fraction(math.log(m)) - Fraction(1, 10 ** 9)
                bound = sq * (1 + lg) + 1
                Bchk = "yes" if ("M_alg_B" in r and r["M_alg_B"][ti][0] == M) else ("MISMATCH" if "M_alg_B" in r else "no")
                cells.append(dict(fam=fam, prm=prm, th=th, m=m, k=k, X=X, M=M, Mn=Mn, dev=dev, bound=bound))
                lines_csv.append(",".join(str(x) for x in [fam, prm, m, k, r["n_images"], th, X, "%.4f" % (k * X / m), M,
                                 "%.4f" % ratio(M, X), Mn, bl, r["baseline_allunits"][ti], Bchk, r["M_alg"][ti][1],
                                 r["M_alg"][ti][2], "%.4f" % float(dev), "%.3f" % float(bound)]))
                md.append("| %d | %d | %d | %.3f | %d | %.3f | %s | %d |" % (prm, m, X, k * X / m, M, ratio(M, X), Mn, bl))
    with open(os.path.join(DATA, "m6_singer_route.csv"), "w", encoding="utf8") as fh:
        fh.write("\n".join(lines_csv) + "\n")
    # verdicts
    v = []
    withnull = [c for c in cells if c["Mn"] is not None]
    ok1 = [c for c in withnull if c["M"] <= c["Mn"] + 1]
    v.append("PS1: M_alg <= M_null + 1 in %d of %d cells (%.1f%%); needs >= 90%%: %s" % (
        len(ok1), len(withnull), 100 * len(ok1) / max(1, len(withnull)), "HELD" if len(ok1) * 10 >= 9 * len(withnull) else "FAILED"))
    le = [c for c in withnull if c["M"] <= c["Mn"]]
    v.append("     (M_alg <= M_null in %d of %d cells; M_alg >= M_null + 2 in %d cells: %s)" % (
        len(le), len(withnull), sum(1 for c in withnull if c["M"] >= c["Mn"] + 2),
        [(c["fam"], c["prm"], c["th"], c["M"], c["Mn"]) for c in withnull if c["M"] >= c["Mn"] + 2]))
    ps2 = True
    for fam in FAMILIES:
        fc = [c for c in cells if c["fam"] == fam]
        if not fc: continue
        top = max(c["prm"] for c in fc)
        for th in THETAS[:5]:
            c = [x for x in fc if x["prm"] == top and x["th"] == th][0]
            holds = 2 * c["M"] ** 2 < c["X"]          # M/sqrt X < 2^(-1/2), exact
            ps2 &= holds
            v.append("PS2 %s θ=%s largest param %d: M=%d X=%d M/sqrt X=%.4f < 0.7071: %s" % (
                fam, th, top, c["M"], c["X"], ratio(c["M"], c["X"]), holds))
    v.append("PS2 overall: %s" % ("HELD" if ps2 else "FAILED"))
    ps3c = [c for c in cells if float(c["th"]) >= 0.5]
    bad3 = [c for c in ps3c if not (abs(c["dev"]) <= c["bound"])]
    v.append("PS3: %d of %d cells with θ >= 0.5 satisfy |M_alg - kX/m| <= sqrt(c)(1 + log m) + 1: %s; max dev/bound = %.4f" % (
        len(ps3c) - len(bad3), len(ps3c), "HELD" if not bad3 else "FAILED", max(float(c["dev"] / c["bound"]) for c in ps3c) if ps3c else 0))
    allc = [c for c in cells if not (abs(c["dev"]) <= c["bound"])]
    v.append("     (the same bound over ALL θ: %d violations)" % len(allc))
    for fam in FAMILIES:
        hist = {}
        for c in withnull:
            if c["fam"] == fam: hist[c["M"] - c["Mn"]] = hist.get(c["M"] - c["Mn"], 0) + 1
        v.append("M_alg - M_null histogram, %s: %s" % (fam, dict(sorted(hist.items()))))
        for half, ths in (("θ < 1/2", THETAS[:5]), ("θ >= 1/2", THETAS[5:])):
            hh = {}
            for c in withnull:
                if c["fam"] == fam and c["th"] in ths: hh[c["M"] - c["Mn"]] = hh.get(c["M"] - c["Mn"], 0) + 1
            v.append("     %s: %s" % (half, dict(sorted(hh.items()))))
    # G_c profiles at the largest modulus of each family
    md.append("\n## Shortest window holding c elements (G_c + 1), largest modulus of each family\n")
    for fam in FAMILIES:
        prms = sorted(p for (f, p, a) in recs if f == fam and not a)
        if not prms: continue
        r = recs[(fam, prms[-1], False)]
        Xmax = max(r["X"])
        pa = {int(c): v_[0] for c, v_ in r["profile_alg"].items() if v_[0] <= Xmax - 1}
        pn = {int(c): v_ for c, v_ in r.get("profile_null", {}).items() if v_ <= Xmax - 1}
        md.append("\n**%s, parameter %d, m = %d** (window length = G_c + 1; entries only up to Xmax = %d)\n" % (
            fam.capitalize(), prms[-1], r["m"], Xmax))
        md.append("| c | alg: G_c + 1 | null: G_c + 1 | alg: c/sqrt(G_c + 1) |")
        md.append("|---|---|---|---|")
        for c in sorted(set(pa) | set(pn)):
            md.append("| %d | %s | %s | %s |" % (c, pa[c] + 1 if c in pa else "> %d" % Xmax, pn[c] + 1 if c in pn else "> %d" % Xmax,
                                                 "%.3f" % (c / math.sqrt(pa[c] + 1)) if c in pa else ""))
    # evidence against (CS_B)
    ev = []
    for fam in FAMILIES:
        for th in THETAS[:5]:
            fc = sorted([c for c in cells if c["fam"] == fam and c["th"] == th], key=lambda c: c["m"])
            if len(fc) >= 4:
                last4 = fc[-4:]
                nondec = all(Fraction(a["M"] ** 2, a["X"]) <= Fraction(b["M"] ** 2, b["X"]) for a, b in zip(last4, last4[1:]))
                big_last = 16 * last4[-1]["M"] ** 2 >= 9 * last4[-1]["X"]
                big_all = all(16 * c["M"] ** 2 >= 9 * c["X"] for c in last4)
                if nondec and big_last:
                    ev.append("EVIDENCE (trend): %s θ=%s ratios over 4 largest moduli %s (non-decreasing, last >= 0.75; all >= 0.75: %s)" % (
                        fam, th, ["%.3f" % ratio(c["M"], c["X"]) for c in last4], big_all))
            wn = [c for c in fc if c["Mn"] is not None]
            hi = [c for c in wn if c["M"] >= c["Mn"] + 3]
            if wn and 2 * len(hi) > len(wn):
                ev.append("EVIDENCE (excess): %s θ=%s M_alg >= M_null + 3 in %d of %d cells" % (fam, th, len(hi), len(wn)))
    v.append("Evidence against (CS_B): " + ("NONE FOUND" if not ev else "FOUND"))
    v.extend(ev)
    with open(os.path.join(DATA, "m6_singer_route_tables.md"), "w", encoding="utf8") as fh:
        fh.write("# M6 S tables (generated by code/m6_singer_route.py tables)\n")
        fh.write("\n".join(md) + "\n\n## Verdicts\n\n" + "\n".join("- " + x for x in v) + "\n")
    print("\n".join(v))

# ------------------------------------------------------------------ null replicates (calibration)
def nullrep(fam, prm, R):
    """R independent replicates of the null (each: n_images random k-subsets, seed [SEED0, fam, prm, 1000 + rep]);
    per theta the distribution of M_null and the rank of M_alg in it.  Appends to data/m6_singer_route_nullrep.jsonl."""
    recs = load_results()
    r = recs[(fam, prm, False)]
    m, k, X, n = r["m"], r["k"], r["X"], r["n_images"]
    Xmax = max(X)
    t0 = time.time()
    dist = [[] for _ in X]
    for rep in range(R):
        seed = [SEED0, FAMILIES.index(fam), prm, 1000 + rep]
        nb = span_profile(null_chunks(seed, n, k, m, rows_per_chunk(k)), k, m, Xmax)
        for i, x in enumerate(X): dist[i].append(M_from_profile(nb, x, Xmax)[0])
    out = dict(family=fam, param=prm, m=m, k=k, n_images=n, R=R, seeds="[%d, %d, %d, 1000 + rep]" % (SEED0, FAMILIES.index(fam), prm),
               thetas=THETAS, X=X, M_alg=[x[0] for x in r["M_alg"]], null_dist=dist,
               frac_null_ge_alg=[sum(1 for v in d if v >= r["M_alg"][i][0]) / R for i, d in enumerate(dist)],
               frac_null_gt_alg=[sum(1 for v in d if v > r["M_alg"][i][0]) / R for i, d in enumerate(dist)],
               time=round(time.time() - t0, 1))
    with open(os.path.join(DATA, "m6_singer_route_nullrep.jsonl"), "a", encoding="utf8") as fh:
        fh.write(json.dumps(out) + "\n")
    log("nullrep %s %d R=%d (%.1fs): M_alg=%s; P(M_null >= M_alg)=%s; median M_null=%s" % (
        fam, prm, R, time.time() - t0, out["M_alg"], ["%.2f" % v for v in out["frac_null_ge_alg"]],
        [sorted(d)[R // 2] for d in dist]))
    return out

# ------------------------------------------------------------------ S2: best sets
def best():
    recs = load_results()
    out, rows = [], ["family,param,m,k,theta,X,u,t,S_X,d1,d2,beta,min_d1_d2,d1_sq,d2_sq,G_equals_S1,G_size"]
    for fam in FAMILIES:
        prms = sorted(p for (f, p, a) in recs if f == fam and not a)
        for prm in prms[-3:]:
            r = recs[(fam, prm, False)]
            m, k, D, fc = family_data(fam, prm)
            for ti, th in enumerate(THETAS):
                X = r["X"][ti]; M, u, start = r["M_alg"][ti]
                t = (-start) % m                                        # window [start, start+X-1] -> [0, X-1]
                S = sorted(((u * d + t) % m) + 1 for d in D)
                S1 = [x for x in S if x <= X]; T = [x for x in S if x > X]
                assert len(S1) == M, (fam, prm, th, len(S1), M)
                assert mc.is_sidon_np(S)
                G = mc.G_of_T(T, X)
                geq = (G == S1)
                d1sq = Fraction(M * M, X); d2sq = Fraction(k * k, m)
                beta = math.log(m) / math.log(X)
                mn = min(d1sq, d2sq)
                rows.append(",".join(str(x) for x in [fam, prm, m, k, th, X, u, t, M, "%.4f" % math.sqrt(d1sq),
                            "%.4f" % math.sqrt(d2sq), "%.4f" % beta, "%.4f" % math.sqrt(mn), d1sq, d2sq, geq, len(G)]))
                out.append(dict(name="%s p=%d theta=%s u=%d t=%d" % (fam, prm, th, u, t), X=X, Y=m, S1=S1, T=T,
                                claims=dict(S1_size=M, T_size=k - M)))
    with open(os.path.join(DATA, "m6_singer_route_best.json"), "w", encoding="utf8") as fh:
        json.dump(out, fh)
    with open(os.path.join(DATA, "m6_singer_route_best.csv"), "w", encoding="utf8") as fh:
        fh.write("\n".join(rows) + "\n")
    print("\n".join(rows))

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit(2)
    if a[0] == "selftest": selftest()
    elif a[0] == "multipliers": multipliers()
    elif a[0] == "run":
        fam = a[1]; ps = [int(x) for x in a[2].split(",")]
        for prm in ps: run_modulus(fam, prm, implB="--implB" in a, nonull="--nonull" in a)
    elif a[0] == "reducecheck":
        fam = a[1]; prm = int(a[2])
        t0 = time.time()
        r_all = run_modulus(fam, prm, implB=True, nonull=True, allunits=True)
        r_red = load_results().get((fam, prm, False))
        if r_red is None: r_red = run_modulus(fam, prm, implB=True, nonull=True)
        same_M = [x[0] for x in r_all["M_alg"]] == [x[0] for x in r_red["M_alg"]]
        pa = {c: v[0] for c, v in r_all["profile_alg"].items()}
        pr = {c: v[0] for c, v in r_red["profile_alg"].items()}
        Xmax = max(r_all["X"])
        same_prof = all(pa.get(c) == pr.get(c) for c in set(pa) | set(pr) if min(pa.get(c, 10 ** 9), pr.get(c, 10 ** 9)) <= Xmax - 1)
        log("reducecheck %s %d: all units <= m/2 (%d) vs reduced (%d): same M_alg for all θ: %s; same G_c profile: %s (%.1fs)" % (
            fam, prm, r_all["n_images"], r_red["n_images"], same_M, same_prof, time.time() - t0))
        assert same_M and same_prof
    elif a[0] == "nullrep":
        fam = a[1]; R = int(a[3])
        for prm in [int(x) for x in a[2].split(",")]: nullrep(fam, prm, R)
    elif a[0] == "tables": tables()
    elif a[0] == "best": best()
    else: print(__doc__); sys.exit(2)
