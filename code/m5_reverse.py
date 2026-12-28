"""M5 subagent C: the reverse problem.

Given a Sidon S1 in [1, X] and a Sidon U in [1, Y] (Y = floor(X^beta)), compute
    alpha* = max |T| over T subset V := U cap (X, Y] with S1 u T Sidon
exactly with scipy.optimize.milp (HiGHS), time limit 120 s per instance (then [LB, UB]).

Run with a Python 3 that has numpy and scipy:
    python -X utf8 code/m5_reverse.py test          builder test (200 cases) + B&B vs MILP
    python -X utf8 code/m5_reverse.py run --beta B --X X1,X2,.. --out FILE.jsonl [--s1 i,ii,iii] [--nU 5] [--bose 1]
    python -X utf8 code/m5_reverse.py summarize FILE1.jsonl FILE2.jsonl ...

Constraint list (derived here; max S1 < min V, S1 Sidon, V Sidon).  S1 u T is Sidon iff no relation
a + b = c + d with {a, b} != {c, d} (multisets) inside S1 u T.  Let k(.) = number of elements of a
two-element multiset that lie in S1.  Sums with k = 2 are <= 2 max S1 < 2 min T, so k = 2 never equals
k = 0.  The possible cases:
  k = (2, 2): inside S1, impossible (S1 Sidon).     k = (0, 0): inside T, impossible (T subset V Sidon).
  k = (2, 1): s + s' = s'' + t  ->  UNARY: t not in S1 + S1 - S1.   (includes 2s = s'' + t and s + s' = 2s''
              ... the latter would need t = s'' in S1, impossible.)
  k = (1, 1): s + t = s' + t', s != s'  ->  PAIR: t' - t in D(S1).
  k = (1, 0): s + t = t' + t''.  If t' = t'': 2t' = s + t, PAIR (t' < t, 2t' - t in S1).
              If t' != t'' (and t not in {t', t''}, else s = other, impossible): TRIPLE {t, t', t''},
              at most two of them in T.
  k = (2, 0): impossible as above.
So: T subset allowed, no pair, no triple.  Triples that contain a pair are dropped (implied).
"""
import sys, os, math, random, time, json, argparse
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import m5_common as mc
import m5_verify as mv          # standard-library checker; used only for TESTS and final checks

# ------------------------------------------------------------------ exact helpers (own code)
def is_sidon_own(A):
    A = sorted(A)
    if len(set(A)) != len(A): return False
    seen = set()
    for i in range(len(A)):
        for j in range(i):
            d = A[i] - A[j]
            if d in seen: return False
            seen.add(d)
    return True

def tau_frac(T, Y):
    """exact share of T in (Y/2, Y] (t > Y/2 iff 2t > Y)"""
    return Fraction(sum(1 for t in T if 2 * t > Y), len(T)) if T else Fraction(0)

# ------------------------------------------------------------------ the constraint builder (own code)
def build_constraints(S1, V, check=True):
    """returns (allowed, pairs, triples) for T subset V; see module docstring for the derivation."""
    S1 = sorted(S1); V = sorted(V)
    if S1 and V: assert S1[-1] < V[0], "needs max S1 < min V"
    if check:
        assert is_sidon_own(S1), "S1 not Sidon"
        assert len(V) > 2000 or is_sidon_own(V), "V not Sidon"
    S1set = set(S1)
    # unary: t = a + b - c, c not in {a, b}
    bad = set()
    for a in S1:
        for b in S1:
            for c in S1:
                if c != a and c != b: bad.add(a + b - c)
    allowed = [v for v in V if v not in bad]
    al = set(allowed)
    DS1 = sorted({b - a for a in S1 for b in S1 if b > a})
    pairs = set()
    if allowed:
        top = allowed[-1]
        inA = np.zeros(top + 1, dtype=bool); inA[allowed] = True
        A = np.array(allowed, dtype=np.int64)
        for d in DS1:                                      # t' - t = d in D(S1)
            tt = A + d
            ok = tt <= top
            hit = A[ok][inA[tt[ok]]]
            for t in hit.tolist(): pairs.add((t, t + d))
        for s in S1:                                       # 2t = s + u, s < t < u
            uu = 2 * A - s
            ok = uu <= top
            hit = A[ok][inA[uu[ok]]]
            for t in hit.tolist():
                u = 2 * t - s
                if u != t: pairs.add((min(t, u), max(t, u)))
    # triples: s + z = x + y, x < y, z not in {x, y}
    sums = {}
    n = len(allowed)
    for i in range(n):
        x = allowed[i]
        for j in range(i + 1, n):
            sums.setdefault(x + allowed[j], []).append((x, allowed[j]))
    triples = set()
    for s in S1:
        for z in allowed:
            for (x, y) in sums.get(s + z, ()):
                if z != x and z != y:
                    tr = tuple(sorted((x, y, z)))
                    if (tr[0], tr[1]) in pairs or (tr[0], tr[2]) in pairs or (tr[1], tr[2]) in pairs: continue
                    triples.add(tr)
    return allowed, pairs, triples

def feasible(T, allowed, pairs, triples):
    Ts = set(T)
    if not Ts <= set(allowed): return False
    if any(a in Ts and b in Ts for (a, b) in pairs): return False
    if any(x in Ts and y in Ts and z in Ts for (x, y, z) in triples): return False
    return True

# ------------------------------------------------------------------ MILP
def solve_milp(allowed, pairs, triples, time_limit=120.0, extra=None):
    """max sum x_t, x binary, x_a + x_b <= 1 (pairs), x_a + x_b + x_c <= 2 (triples).
    extra: optional (weights w, min_total): maximize sum w_t x_t subject also to sum x_t >= min_total.
    Returns dict: T (sorted list), lb (exact |T|, T checked exactly), ub (floor of dual bound + 1e-6,
    i.e. from HiGHS in floating point), status, gap, nodes, time."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    t0 = time.time()
    n = len(allowed)
    idx = {v: i for i, v in enumerate(allowed)}
    if n == 0:
        return dict(T=[], lb=0, ub=0, status="optimal", gap=0.0, nodes=0, time=0.0)
    rows, cols, rhs = [], [], []
    r = 0
    for (a, b) in sorted(pairs):
        rows += [r, r]; cols += [idx[a], idx[b]]; rhs.append(1.0); r += 1
    for tr in sorted(triples):
        rows += [r, r, r]; cols += [idx[x] for x in tr]; rhs.append(2.0); r += 1
    if extra is not None:
        w, min_total = extra
        rows += [r] * n; cols += list(range(n)); r += 1
        c = -np.array([w[v] for v in allowed], dtype=float)
    else:
        c = -np.ones(n)
    if r == 0:
        T = sorted(allowed)
        return dict(T=T, lb=len(T), ub=len(T), status="optimal(no constraints)", gap=0.0, nodes=0, time=time.time() - t0)
    data = np.ones(len(rows))
    if extra is not None:
        A = coo_matrix((data, (rows, cols)), shape=(r, n)).tocsr()
        lo = np.full(r, -np.inf); hi = np.array(rhs + [np.inf]); lo[-1] = float(extra[1])
        cons = LinearConstraint(A, lo, hi)
    else:
        A = coo_matrix((data, (rows, cols)), shape=(r, n)).tocsr()
        cons = LinearConstraint(A, -np.inf, np.array(rhs))
    res = milp(c=c, constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1),
               options={"time_limit": float(time_limit), "disp": False, "mip_rel_gap": 1e-9})
    el = time.time() - t0
    if res.x is None:
        return dict(T=[], lb=0, ub=None, status="no solution: " + str(res.message), gap=None, nodes=None, time=el)
    T = sorted(allowed[i] for i in range(n) if res.x[i] > 0.5)
    assert feasible(T, allowed, pairs, triples), "MILP solution infeasible (rounding?)"
    db = getattr(res, "mip_dual_bound", None)
    if db is None or not np.isfinite(db):
        ub = n if extra is None else None
    else:
        ub = int(math.floor(-db + 1e-6))
    if extra is None:
        ub = max(ub, len(T))
    st = "optimal" if res.status == 0 else ("time limit" if res.status == 1 else "status %d" % res.status)
    return dict(T=T, lb=len(T) if extra is None else None, ub=ub, status=st,
                gap=(float(res.mip_gap) if getattr(res, "mip_gap", None) is not None else None),
                nodes=getattr(res, "mip_node_count", None), time=el)

# ------------------------------------------------------------------ independent exact branch and bound (small n)
def exact_bb(allowed, pairs, triples, node_limit=500_000):
    """exact max |T| by branch and bound on bitsets; bound = size + (greedy clique partition of the
    candidates in the pair graph).  Returns (best, T, complete?)."""
    n = len(allowed)
    idx = {v: i for i, v in enumerate(allowed)}
    nbr = [0] * n
    for (a, b) in pairs:
        i, j = idx[a], idx[b]; nbr[i] |= 1 << j; nbr[j] |= 1 << i
    tri = [[] for _ in range(n)]
    for tr in triples:
        i, j, k = (idx[x] for x in tr)
        tri[i].append((j, k)); tri[j].append((i, k)); tri[k].append((i, j))
    best = [0, 0]   # size, mask
    nodes = [0]
    def clique_bound(cand):
        cnt = 0
        rem = cand
        while rem:
            v = (rem & -rem).bit_length() - 1
            cl = rem & nbr[v]
            rem &= ~(1 << v)
            while cl:
                w = (cl & -cl).bit_length() - 1
                rem &= ~(1 << w)
                cl &= nbr[w]
                cl &= rem
            cnt += 1
        return cnt
    sys.setrecursionlimit(10000)
    def rec(chosen, cand, size):
        nodes[0] += 1
        if nodes[0] > node_limit: raise TimeoutError
        if size > best[0]: best[0] = size; best[1] = chosen
        if not cand: return
        if size + bin(cand).count("1") <= best[0]: return
        if size + clique_bound(cand) <= best[0]: return
        # branch on the candidate of largest pair degree inside cand
        v, bd = -1, -1
        c = cand
        while c:
            u = (c & -c).bit_length() - 1; c &= c - 1
            dg = bin(nbr[u] & cand).count("1") + len(tri[u])
            if dg > bd: bd, v = dg, u
        nc = cand & ~nbr[v] & ~(1 << v)
        ch = chosen | (1 << v)
        for (j, k) in tri[v]:
            if ch >> j & 1: nc &= ~(1 << k)
            elif ch >> k & 1: nc &= ~(1 << j)
        rec(ch, nc, size + 1)
        rec(chosen, cand & ~(1 << v), size)
    try:
        rec(0, (1 << n) - 1, 0)
        complete = True
    except TimeoutError:
        complete = False
    T = sorted(allowed[i] for i in range(n) if best[1] >> i & 1)
    return best[0], T, complete

# ------------------------------------------------------------------ tests
def builder_test(ncases=200, seed=20261227):
    rng = random.Random(seed)
    stats = dict(cases=0, subsets=0, rejected=0, unary=0, pair=0, triple=0, agree_rc=0)
    t0 = time.time()
    for case in range(ncases):
        X = rng.randint(5, 40)
        Y = rng.randint(X + 6, 8 * X)
        mode = case % 3
        if mode == 0:
            S1 = mc.random_greedy_sidon(1, X, rng, max_fail=60, max_size=rng.randint(1, 8))
        elif mode == 1:   # dense: Singer image inside [1, X]
            q = max(p for p in (2, 3, 5) if p * p + p + 1 <= X) if X >= 7 else None
            if q is None:
                S1 = mc.random_greedy_sidon(1, X, rng, max_fail=60)
            else:
                m = q * q + q + 1
                S1 = mc.image(mc.singer(q), m, mc.random_unit(m, rng), rng.randrange(m))
        else:
            S1 = mc.random_greedy_sidon(1, X, rng, max_fail=200)
        V = mc.random_greedy_sidon(X + 1, Y, rng, max_fail=60, max_size=rng.randint(2, 10))
        allowed, pairs, triples = build_constraints(S1, V)
        # categories for statistics
        bad = {a + b - c for a in S1 for b in S1 for c in S1 if c != a and c != b}
        rc = mc.reverse_constraints(S1, V)
        same_rc = (sorted(rc[0]) == sorted(allowed) and set(rc[1]) == set(pairs) and set(rc[2]) == set(triples))
        stats["agree_rc"] += same_rc
        for r in range(1 << len(V)):
            T = [V[i] for i in range(len(V)) if r >> i & 1]
            mine = feasible(T, allowed, pairs, triples)
            brute = mv.compatible(S1, T)
            if mine != brute:
                raise AssertionError(("builder disagrees with m5_verify", S1, V, T, mine, brute))
            stats["subsets"] += 1
            if not brute:
                stats["rejected"] += 1
                Ts = set(T)
                if Ts & bad: stats["unary"] += 1
                elif any(a in Ts and b in Ts for (a, b) in pairs): stats["pair"] += 1
                else: stats["triple"] += 1
        stats["cases"] += 1
    stats["time_s"] = round(time.time() - t0, 1)
    return stats

def bb_vs_milp_test(ncases=60, seed=7):
    """small instances (|V| <= 45): independent B&B optimum == MILP optimum."""
    rng = random.Random(seed)
    out = []
    for case in range(ncases):
        X = rng.choice([13, 20, 31, 40, 57])
        beta = rng.choice([1.5, 2, 2.5])
        Y = int(X ** beta)
        q = mc.prev_prime(int(math.isqrt(X)))
        while q * q + q + 1 > X: q = mc.prev_prime(q - 1)
        m = q * q + q + 1
        S1 = mc.image(mc.singer(q), m, mc.random_unit(m, rng), rng.randrange(m))
        qq = mc.next_prime(int(math.isqrt(Y)))
        while qq * qq + qq + 1 < Y: qq = mc.next_prime(qq + 1)
        mm = qq * qq + qq + 1
        U = mc.image(mc.singer(qq), mm, mc.random_unit(mm, rng), rng.randrange(mm))
        V = [u for u in U if X < u <= Y]
        if len(V) > 40: V = sorted(rng.sample(V, 40))
        al, pr, tr = build_constraints(S1, V)
        r = solve_milp(al, pr, tr, 60)
        b, T, comp = exact_bb(al, pr, tr)
        out.append((X, beta, len(V), len(al), len(pr), len(tr), r["lb"], r["ub"], r["status"], b, comp))
        if comp and r["status"] == "optimal":
            assert b == r["lb"], ("B&B and MILP disagree", out[-1])
        assert mv.compatible(S1, T) and mv.compatible(S1, r["T"])
    return out

# ------------------------------------------------------------------ instances
def Y_of(X, beta):
    """Y = floor(X^beta), exact for beta in {1.5, 2, 2.5, 3}"""
    if beta == 2: return X * X
    if beta == 3: return X ** 3
    if beta == 1.5: return math.isqrt(X ** 3)
    if beta == 2.5: return math.isqrt(X ** 5)
    raise ValueError(beta)

def S1_instance(kind, X, rng):
    if kind == "i":       # full Singer image, largest prime q with q^2 + q + 1 <= X
        q = mc.prev_prime(math.isqrt(X))
        while q * q + q + 1 > X: q = mc.prev_prime(q - 1)
        m = q * q + q + 1
        u, t = mc.random_unit(m, rng), rng.randrange(m)
        return mc.image(mc.singer(q), m, u, t), "Singer q=%d m=%d u=%d t=%d" % (q, m, u, t)
    if kind == "ii":      # T0(p) + 1, largest odd prime p with 2p^2 - p <= X
        p = None
        for cand in range(math.isqrt(X) + 2, 2, -1):
            if cand % 2 == 1 and mc.is_prime(cand) and 2 * cand * cand - cand <= X:
                p = cand; break
        if p is None: return None, "none"
        return [a + 1 for a in mc.erdos_turan(p)], "T0(%d)+1" % p
    if kind == "iii":
        return mc.random_greedy_sidon(1, X, rng, max_fail=200), "random greedy (max_fail 200)"
    raise ValueError(kind)

def singer_U(Y, rng):
    q = mc.next_prime(max(2, math.isqrt(Y) - 1))
    while q * q + q + 1 < Y: q = mc.next_prime(q + 1)
    m = q * q + q + 1
    u, t = mc.random_unit(m, rng), rng.randrange(m)
    U = [x for x in mc.image(mc.singer(q), m, u, t) if x <= Y]
    return U, "Singer q=%d m=%d (m/Y=%.3f) u=%d t=%d" % (q, m, m / Y, u, t), m

def bose_U(Y, rng):
    q = mc.next_prime(max(2, math.isqrt(Y)))
    while q * q - 1 < Y: q = mc.next_prime(q + 1)
    N = q * q - 1
    u, t = mc.random_unit(N, rng), rng.randrange(N)
    U = [x for x in mc.image(mc.bose(q), N, u, t) if x <= Y]
    return U, "Bose q=%d N=%d (N/Y=%.3f) u=%d t=%d" % (q, N, N / Y, u, t), N

def block_W(Y, rng):
    """baseline (c): Singer image of the largest modulus m' <= Y/2, shifted into (Y - m', Y] subset (Y/2, Y]"""
    q = mc.prev_prime(math.isqrt(Y // 2))
    while q * q + q + 1 > Y // 2: q = mc.prev_prime(q - 1)
    m = q * q + q + 1
    u, t = mc.random_unit(m, rng), rng.randrange(m)
    W = [x + (Y - m) for x in mc.image(mc.singer(q), m, u, t)]
    assert all(2 * w > Y and w <= Y for w in W)
    return W, "Singer q=%d m'=%d u=%d t=%d shifted by Y-m'" % (q, m, u, t)

def run_instance(name, X, beta, Y, S1, s1desc, s1kind, U, udesc, ukind, W, wdesc, tl, tlb):
    V = [u for u in U if X < u <= Y]
    rec = dict(name=name, X=X, beta=beta, Y=Y, s1kind=s1kind, s1desc=s1desc, S1=S1, ukind=ukind, udesc=udesc,
               U_size=len(U), V_size=len(V), Vlist=V)
    t0 = time.time()
    al, pr, tr = build_constraints(S1, V)
    rec.update(allowed=len(al), n_pairs=len(pr), n_triples=len(tr), build_s=round(time.time() - t0, 2))
    r = solve_milp(al, pr, tr, tl)
    rec.update(lb=r["lb"], ub=r["ub"], status=r["status"], gap=r["gap"], nodes=r["nodes"], milp_s=round(r["time"], 2), T=r["T"])
    tf = tau_frac(r["T"], Y)
    rec.update(tau="%d/%d" % (tf.numerator, tf.denominator), tau_f=float(tf))
    T = r["T"]
    rec.update(T_low=sum(1 for t in T if 2 * t <= Y), T_mid=sum(1 for t in T if Y < 2 * t <= Y + 2 * X),
               T_top=sum(1 for t in T if 2 * t > Y + 2 * X),
               V_low=sum(1 for t in V if 2 * t <= Y), V_top=sum(1 for t in V if 2 * t > Y + 2 * X))
    # baseline (b): exact max on V cap (Y/2 + X, Y]
    Vb = [v for v in V if 2 * v > Y + 2 * X]
    alb, prb, trb = build_constraints(S1, Vb, check=False)
    rb = solve_milp(alb, prb, trb, tlb)
    rec.update(b_size=len(Vb), b_lb=rb["lb"], b_ub=rb["ub"], b_status=rb["status"], b_T=rb["T"], b_triples=len(trb))
    # baseline (c): block W on (Y/2, Y]
    alc, prc, trc = build_constraints(S1, W)
    rcs = solve_milp(alc, prc, trc, tlb)
    rec.update(c_desc=wdesc, c_size=len(W), c_lb=rcs["lb"], c_ub=rcs["ub"], c_status=rcs["status"], c_T=rcs["T"], c_W=W,
               c_triples=len(trc))
    rec["total_s"] = round(time.time() - t0, 1)
    return rec

def run(beta, Xs, out, s1kinds, nU, nbose, tl, tlb, seed):
    for X in Xs:
        Y = Y_of(X, beta)
        rng = random.Random(seed * 1000003 + X * 31 + int(beta * 10))
        Us = []
        for k in range(nU):
            U, d, m = singer_U(Y, rng); Us.append(("singer", U, d))
        for k in range(nbose):
            U, d, m = bose_U(Y, rng); Us.append(("bose", U, d))
        for s1kind in s1kinds:
            S1, s1desc = S1_instance(s1kind, X, rng)
            if S1 is None: continue
            for j, (ukind, U, udesc) in enumerate(Us):
                W, wdesc = block_W(Y, rng)
                name = "b%s_X%d_S%s_U%s%d" % (beta, X, s1kind, ukind, j)
                rec = run_instance(name, X, beta, Y, S1, s1desc, s1kind, U, udesc, ukind, W, wdesc, tl, tlb)
                with open(out, "a", encoding="utf8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print("%-28s |S1|=%3d |V|=%4d al=%4d pr=%5d tr=%6d  a*=[%d,%s] %s tau=%.3f  b=%s c=%s  %.1fs" % (
                    name, len(S1), rec["V_size"], rec["allowed"], rec["n_pairs"], rec["n_triples"], rec["lb"], rec["ub"],
                    rec["status"], rec["tau_f"], rec["b_lb"], rec["c_lb"], rec["total_s"]), flush=True)

# ------------------------------------------------------------------ iterated local search (lower bounds)
def ils(allowed, pairs, triples, T0, seconds=20.0, seed=1):
    """iterated local search for a large feasible T, started from the feasible T0.  conf[v] = number of
    pair neighbours of v in T plus number of triples (v, a, b) with a, b in T; v can be added iff
    conf[v] == 0.  Moves: greedy fill; (1,2)-swaps; random perturbation (remove 1-3, refill), accepted
    if the size does not drop.  Returns the best T found (checked exactly by the caller)."""
    rng = random.Random(seed)
    nb = {v: [] for v in allowed}
    for (a, b) in pairs: nb[a].append(b); nb[b].append(a)
    tri = {v: [] for v in allowed}
    for (x, y, z) in triples:
        tri[x].append((y, z)); tri[y].append((x, z)); tri[z].append((x, y))
    inT = {v: False for v in allowed}
    conf = {v: 0 for v in allowed}
    T = set()
    def add(x):
        inT[x] = True; T.add(x)
        for u in nb[x]: conf[u] += 1
        for (a, b) in tri[x]:
            if inT[a]: conf[b] += 1
            if inT[b]: conf[a] += 1
    def rem(x):
        inT[x] = False; T.discard(x)
        for u in nb[x]: conf[u] -= 1
        for (a, b) in tri[x]:
            if inT[a]: conf[b] -= 1
            if inT[b]: conf[a] -= 1
    for x in T0: add(x)
    assert all(conf[x] == 0 for x in T), "T0 infeasible"
    def fill():
        free = [v for v in allowed if not inT[v] and conf[v] == 0]
        rng.shuffle(free)
        for v in free:
            if conf[v] == 0 and not inT[v]: add(v)
    fill()
    best = set(T)
    t_end = time.time() + seconds
    it = 0
    while time.time() < t_end:
        it += 1
        # (1,2)-swap attempts
        improved = False
        for x in rng.sample(sorted(T), min(len(T), 60)):
            rem(x)
            free = [v for v in allowed if not inT[v] and conf[v] == 0 and v != x]
            if len(free) >= 2:
                rng.shuffle(free); added = []
                for v in free:
                    if conf[v] == 0 and not inT[v]: add(v); added.append(v)
                if len(added) >= 2: improved = True; break
                for v in added: rem(v)
            add(x)
            if conf[x] != 0: raise AssertionError("ils bookkeeping")
        if not improved:
            # perturbation: force in a random outside vertex, remove its blockers, refill
            outs = [v for v in allowed if not inT[v]]
            if not outs: break
            v = rng.choice(outs)
            blockers = set(u for u in nb[v] if inT[u])
            for (a, b) in tri[v]:
                if inT[a] and inT[b]: blockers.add(rng.choice((a, b)))
            old = set(T)
            for u in blockers: rem(u)
            if conf[v] == 0: add(v)
            fill()
            if len(T) < len(old) - 1 or (len(T) < len(old) and rng.random() < 0.7):
                for u in list(T): rem(u)
                for u in old: add(u)
        if len(T) > len(best): best = set(T)
    return sorted(best), it

def ls_post(files, out, seconds=20.0, min_gap=1):
    """for every record whose alpha* is not proven (lb < ub): ILS from the MILP incumbent ('spread')
    and from the baseline-(b) solution ('top'); report both."""
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf8") as fh:
            done = {json.loads(l)["name"] for l in fh if l.strip()}
    for f in files:
        with open(f, encoding="utf8") as fh:
            recs = [json.loads(l) for l in fh if l.strip()]
        for r in recs:
            if r["ub"] - max(r["lb"], r["b_lb"]) < min_gap or r["name"] in done: continue
            V = r.get("Vlist") or V_from_desc(r)
            assert len(V) == r["V_size"]
            al, pr, tr = build_constraints(r["S1"], V)
            row = dict(name=r["name"], X=r["X"], Y=r["Y"], beta=r["beta"], s1kind=r["s1kind"], ub=r["ub"], lb=r["lb"], b_lb=r["b_lb"])
            for key, T0 in (("spread", r["T"]), ("top", r["b_T"])):
                T, it = ils(al, pr, tr, T0, seconds, seed=hash(r["name"]) % 1000 + len(key))
                assert feasible(T, al, pr, tr) and mv.compatible(r["S1"], T)
                tf = tau_frac(T, r["Y"])
                row[key + "_size"] = len(T); row[key + "_T"] = T; row[key + "_tau"] = float(tf); row[key + "_it"] = it
            with open(out, "a", encoding="utf8") as fh: fh.write(json.dumps(row) + "\n")
            print("%-28s MILP [%d,%d] b=%d | ILS from MILP T: %d (tau %.3f) | ILS from top T: %d (tau %.3f)" % (
                r["name"], r["lb"], r["ub"], r["b_lb"], row["spread_size"], row["spread_tau"], row["top_size"], row["top_tau"]), flush=True)

# ------------------------------------------------------------------ range of tau over the optimal T
def V_from_desc(r):
    """rebuild V = U cap (X, Y] from the record's U description (exact, deterministic)"""
    import re
    d = r["udesc"]
    q = int(re.search(r"q=(\d+)", d).group(1)); u = int(re.search(r" u=(\d+)", d).group(1)); t = int(re.search(r" t=(\d+)", d).group(1))
    if d.startswith("Singer"):
        m = q * q + q + 1; D = mc.singer(q)
    else:
        m = q * q - 1; D = mc.bose(q)
    return [x for x in mc.image(D, m, u, t) if r["X"] < x <= r["Y"]]

def tau_range(files, out, max_V=400, tl=60.0, kinds=None):
    """for every record with alpha* proven optimal and |V| <= max_V: among all T with |T| = alpha*,
    the max and the min number of elements in [1, Y/2] (two extra MILPs: maximize sum w x subject to
    sum x >= alpha*).  tau_min = 1 - maxlow/alpha*, tau_max = 1 - minlow/alpha*.  Each extremal T is
    checked exactly (feasible, size alpha*)."""
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf8") as fh:
            done = {json.loads(l)["name"] for l in fh if l.strip()}
    for f in files:
        with open(f, encoding="utf8") as fh:
            recs = [json.loads(l) for l in fh if l.strip()]
        for r in recs:
            if not r["status"].startswith("optimal") or r["V_size"] > max_V: continue
            if kinds and r["s1kind"] not in kinds: continue
            if r["name"] in done: continue
            X, Y = r["X"], r["Y"]
            res = {}
            V = r.get("Vlist") or V_from_desc(r)
            assert len(V) == r["V_size"] and set(r["T"]) <= set(V)
            al, pr, tr = build_constraints(r["S1"], V)
            a = r["lb"]
            for sign, key in ((1, "maxlow"), (-1, "minlow")):
                w = {v: (sign if 2 * v <= Y else 0) for v in al}
                rr = solve_milp(al, pr, tr, tl, extra=(w, a))
                T = rr["T"]
                if len(T) < a:          # no feasible point of size alpha* found within the limit
                    res[key] = None; res[key + "_status"] = "none found: " + rr["status"]; res[key + "_bound"] = None
                    res[key + "_T"] = []
                    continue
                assert feasible(T, al, pr, tr) and mv.compatible(r["S1"], T)
                low = sum(1 for t in T if 2 * t <= Y)
                res[key] = low; res[key + "_status"] = rr["status"]; res[key + "_bound"] = (rr["ub"] if sign == 1 else (-rr["ub"] if rr["ub"] is not None else None))
                res[key + "_T"] = T
            row = dict(name=r["name"], X=X, Y=Y, beta=r["beta"], s1kind=r["s1kind"], alpha=a, S1=r["S1"], **res)
            row["tau_min"] = 1 - res["maxlow"] / a if (a and res["maxlow"] is not None) else None
            row["tau_max"] = 1 - res["minlow"] / a if (a and res["minlow"] is not None) else None
            with open(out, "a", encoding="utf8") as fh: fh.write(json.dumps(row) + "\n")
            print("%-28s a*=%4d  low in optimal T: max %d (%s, bound %s), min %d (%s, bound %s)  tau in [%.3f, %.3f]" % (
                r["name"], a, res["maxlow"] if res["maxlow"] is not None else -1, res["maxlow_status"], res["maxlow_bound"],
                res["minlow"] if res["minlow"] is not None else -1, res["minlow_status"],
                res["minlow_bound"], row["tau_min"] if row["tau_min"] is not None else -1, row["tau_max"] if row["tau_max"] is not None else -1), flush=True)

# ------------------------------------------------------------------ summary
def aggregate(recs):
    """one line per (beta, S1 kind, X): means over the U instances.  Exact integer tests:
    'LB>1/sqrt2' counts instances with 2 LB^2 > Y;  'UB<1/sqrt2' counts instances with 2 UB^2 < Y."""
    from collections import defaultdict
    g = defaultdict(list)
    for r in recs: g[(r["beta"], r["s1kind"], r["X"])].append(r)
    out = ["AGGREGATE (means over the U instances of each (beta, S1 kind, X); sY = sqrt Y)",
           "%4s %3s %5s %8s %3s %5s %5s %6s %8s %8s %8s %7s %7s %6s %6s %6s %7s %6s %6s %5s %5s" % (
            "beta", "S1", "X", "Y", "nU", "|S1|", "d1", "|V|", "aLB/sY", "aUB/sY", "maxUB/sY", "aLB/|V|", "aUB/|V|",
            "tau", "taumin", "b/sY", "c/sY", "(a-c)", "#opt", "LB>", "UB<") + "   D2    D3  UB<c"]
    for key in sorted(g):
        rs = g[key]
        Y = rs[0]["Y"]; sY = math.sqrt(Y)
        mean = lambda f: sum(f(r) for r in rs) / len(rs)
        out.append("%4s %3s %5d %8d %3d %5.1f %5.2f %6.1f %8.3f %8.3f %8.3f %7.3f %7.3f %6.3f %6.3f %6.3f %7.3f %6.3f %3d/%-2d %5d %5d" % (
            key[0], key[1], key[2], Y, len(rs), mean(lambda r: len(r["S1"])), mean(lambda r: len(r["S1"])) / math.sqrt(key[2]),
            mean(lambda r: r["V_size"]), mean(lambda r: r["lb"]) / sY, mean(lambda r: r["ub"]) / sY,
            max(r["ub"] for r in rs) / sY,
            mean(lambda r: r["lb"] / max(1, r["V_size"])), mean(lambda r: r["ub"] / max(1, r["V_size"])),
            mean(lambda r: r["tau_f"]), min(r["tau_f"] for r in rs),
            mean(lambda r: r["b_lb"]) / sY, mean(lambda r: r["c_lb"]) / sY, mean(lambda r: r["lb"] - r["c_lb"]) / sY,
            sum(1 for r in rs if r["status"].startswith("optimal")), len(rs),
            sum(1 for r in rs if 2 * r["lb"] ** 2 > Y), sum(1 for r in rs if 2 * r["ub"] ** 2 < Y))
            + " %5.1f %5.1f %5d" % (mean(lambda r: 2 * r["n_pairs"] / max(1, r["allowed"])), mean(lambda r: 3 * r["n_triples"] / max(1, r["allowed"])),
                                   sum(1 for r in rs if r["ub"] < r["c_lb"])))
    return out

def summarize(files, table_out, verify_out, ls_files=()):
    recs = []
    for f in files:
        with open(f, encoding="utf8") as fh:
            for line in fh:
                if line.strip(): recs.append(json.loads(line))
    lsr = {}
    for f in ls_files:
        with open(f, encoding="utf8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line); lsr[row["name"]] = row
    # best known T per instance: MILP incumbent, baseline-(b) solution (a subset of V too), ILS results
    for r in recs:
        cands = [("milp", r["T"]), ("b", r["b_T"])]
        if r["name"] in lsr:
            cands += [("ils-spread", lsr[r["name"]]["spread_T"]), ("ils-top", lsr[r["name"]]["top_T"])]
        src, T = max(cands, key=lambda c: len(c[1]))
        r["milp_lb"] = r["lb"]; r["milp_tau_f"] = r["tau_f"]
        r["T"] = T; r["lb"] = len(T); r["best_src"] = src
        tf = tau_frac(T, r["Y"]); r["tau"] = "%d/%d" % (tf.numerator, tf.denominator); r["tau_f"] = float(tf)
        assert r["lb"] <= r["ub"], r["name"]
    recs.sort(key=lambda r: (r["beta"], r["s1kind"], r["X"], r["name"]))
    lines = []
    hdr = ("%-30s %6s %4s %9s %4s %4s %5s %8s %5s %5s %11s %6s %6s %6s %7s %5s %5s %5s" %
           ("name", "X", "beta", "Y", "S1", "|S1|", "d1", "U", "|U|", "|V|", "alpha*", "a*/sY", "a*/|V|", "tau",
            "status", "(a)", "(b)", "(c)") + "  src")
    lines.append(hdr)
    for r in recs:
        ab = "%d" % r["lb"] if r["lb"] == r["ub"] else "[%d,%d]" % (r["lb"], r["ub"])
        bb = "%d" % r["b_lb"] if r["b_lb"] == r["b_ub"] else "[%d,%d]" % (r["b_lb"], r["b_ub"])
        cc = "%d" % r["c_lb"] if r["c_lb"] == r["c_ub"] else "[%d,%d]" % (r["c_lb"], r["c_ub"])
        lines.append("%-30s %6d %4s %9d %4s %4d %5.2f %8s %5d %5d %11s %6.3f %6.3f %6.3f %7s %5d %5s %5s" % (
            r["name"], r["X"], r["beta"], r["Y"], r["s1kind"], len(r["S1"]), len(r["S1"]) / math.sqrt(r["X"]), r["ukind"],
            r["U_size"], r["V_size"], ab, r["lb"] / math.sqrt(r["Y"]), r["lb"] / max(1, r["V_size"]), r["tau_f"],
            "opt" if r["status"].startswith("optimal") else "TL", r["V_size"], bb, cc) + "  " + r["best_src"])
    lines.append("")
    lines += aggregate(recs)
    with open(table_out, "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")
    vrec = []
    for r in recs:
        tf = tau_frac(r["T"], r["Y"])
        vrec.append(dict(name=r["name"] + "_alpha", X=r["X"], Y=r["Y"], S1=r["S1"], T=r["T"],
                         claims=dict(S1_size=len(r["S1"]), T_size=r["lb"], tau="%d/%d" % (tf.numerator, tf.denominator))))
        vrec.append(dict(name=r["name"] + "_b", X=r["X"], Y=r["Y"], S1=r["S1"], T=r["b_T"], claims=dict(T_size=r["b_lb"])))
        vrec.append(dict(name=r["name"] + "_c", X=r["X"], Y=r["Y"], S1=r["S1"], T=r["c_T"], claims=dict(T_size=r["c_lb"])))
    with open(verify_out, "w", encoding="utf8") as fh:
        json.dump(vrec, fh)
    # instances above 2^(-1/2): exact test 2 LB^2 > Y
    above = [r for r in recs if 2 * r["lb"] ** 2 > r["Y"]]
    base = os.path.join(os.path.dirname(os.path.abspath(table_out)), "m5_reverse_refuting")
    with open(base + ".txt", "w", encoding="utf8") as fh:
        fh.write("Instances with alpha*/sqrt Y > 2^(-1/2) (exact test 2 |T|^2 > Y), all S1 kinds and U kinds.\n"
                 "These are single small-X instances; for each (beta, S1 kind, U kind) family the next X falls below\n"
                 "2^(-1/2) (see N19), so this is NOT a refuting family.  Re-verified by code/m5_verify.py on\n"
                 "data/m5_reverse_refuting.json.\n\n")
        for r in above:
            fh.write("%s  X=%d Y=%d |S1|=%d |T|=%d UB=%d 2|T|^2-Y=%d tau=%s status=%s\n  U: %s\n  S1=%s\n  T=%s\n\n" % (
                r["name"], r["X"], r["Y"], len(r["S1"]), r["lb"], r["ub"], 2 * r["lb"] ** 2 - r["Y"], r["tau"], r["status"],
                r["udesc"], r["S1"], r["T"]))
    with open(base + ".json", "w", encoding="utf8") as fh:
        json.dump([dict(name=r["name"], X=r["X"], Y=r["Y"], S1=r["S1"], T=r["T"],
                        claims=dict(S1_size=len(r["S1"]), T_size=r["lb"], tau=r["tau"])) for r in above], fh)
    print("\n".join(lines))
    print("instances with 2 LB^2 > Y:", [(r["name"], r["lb"], r["ub"]) for r in above])
    return recs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--beta", type=float)
    ap.add_argument("--X", type=str)
    ap.add_argument("--out", type=str)
    ap.add_argument("--s1", type=str, default="i,ii,iii")
    ap.add_argument("--nU", type=int, default=5)
    ap.add_argument("--bose", type=int, default=1)
    ap.add_argument("--tl", type=float, default=120.0)
    ap.add_argument("--tlb", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--table", type=str, default=None)
    ap.add_argument("--verify", type=str, default=None)
    ap.add_argument("--ls", type=str, default="")
    a = ap.parse_args()
    if a.cmd == "test":
        st = builder_test()
        print("builder test vs m5_verify:", st)
        res = bb_vs_milp_test()
        for row in res: print("B&B vs MILP", row)
        print("B&B complete & MILP optimal & equal:", sum(1 for r in res if r[10] and r[8] == "optimal" and r[9] == r[6]), "of", len(res))
    elif a.cmd == "run":
        beta = a.beta if a.beta not in (2.0, 3.0) else int(a.beta)
        run(beta, [int(x) for x in a.X.split(",")], a.out, a.s1.split(","), a.nU, a.bose, a.tl, a.tlb, a.seed)
    elif a.cmd == "ls":
        ls_post(a.files, a.out, seconds=a.tl)
    elif a.cmd == "taurange":
        tau_range(a.files, a.out, max_V=int(a.X or 400), tl=a.tl, kinds=a.s1.split(","))
    elif a.cmd == "summarize":
        summarize(a.files, a.table, a.verify, [x for x in a.ls.split(",") if x])
