"""M4 Step 4: the conflict-graph experiment (standard library only; exact integers).

Setting (N11 4.1(b), N13 3.5, N14 s2).  E = affine image u*D + t (mod m2) of a Singer set D at modulus
m2 = q2^2+q2+1 <= X^beta (or a Bose set at modulus q^2-1), read as integers in [1, m2].
S1 = subset of relative density d1 of an affine image of a Singer set at modulus m1 = X (X itself a
Singer modulus), read in [1, X].  Conflict graph G(S1, E): vertices E, edge {e, e+d} whenever e, e+d in E
and d in D(S1).  T = independent set of G  <=>  T subset of E with D(T) and D(S1) disjoint.
d2 = |T| / X^(beta/2).

alpha(G): exact reductions (degree 0, degree 1, degree-2 triangle, domination), then each connected
component is solved exactly by bitset branch and bound if it finishes in time; otherwise local search
(greedy min-degree + iterated (1,2)-swap local search) gives a LOWER bound and a vertex-partition bound
alpha(G) <= sum_i alpha(G[V_i]) (blocks solved exactly; cliques are the special case = clique cover
bound) gives an UPPER bound, together with alpha <= n - m/Delta.
Null model: the same graph after degree-preserving double-edge swaps (simple graph, same degree
sequence), solved by the same pipeline with the same budgets.

Every reported T is re-verified by a separate function (verify_T) that does not use the graph:
T subset of E, T Sidon (all positive differences distinct), S1 Sidon, D(S1) and D(T) disjoint.

Usage:  python -X utf8 code/m4_conflict.py small        (timing grid)
        python -X utf8 code/m4_conflict.py full         (grid of the report; see REPORT_M4 for runtime)
Output: data/m4_conflict.csv (full) or data/m4_conflict_small.csv, and a log on stdout.
"""
import sys, os, time, random, math, csv

# ------------------------------------------------------------------ number theory
def is_prime(n):
    if n < 2: return False
    if n % 2 == 0: return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0: return False
        f += 2
    return True

def prime_factors(n):
    out, f = set(), 2
    while f * f <= n:
        while n % f == 0:
            out.add(f); n //= f
        f += 1
    if n > 1: out.add(n)
    return out

def largest_prime_with(pred, start):
    q = start
    while q >= 2:
        if is_prime(q) and pred(q): return q
        q -= 1
    return None

# ------------------------------------------------------------------ Singer and Bose sets
def _mul3(p, r, b, c, q):
    """product of p, r (coefficient triples, degree < 3) modulo x^3 + b x + c over F_q"""
    a0, a1, a2 = p; b0, b1, b2 = r
    d0 = a0 * b0; d1 = a0 * b1 + a1 * b0; d2 = a0 * b2 + a1 * b1 + a2 * b0
    d3 = a1 * b2 + a2 * b1; d4 = a2 * b2
    # x^3 = -b x - c ; x^4 = -b x^2 - c x
    d2 -= b * d4; d1 -= c * d4
    d1 -= b * d3; d0 -= c * d3
    return (d0 % q, d1 % q, d2 % q)

def _pow3(p, e, b, c, q):
    r = (1, 0, 0)
    while e:
        if e & 1: r = _mul3(r, p, b, c, q)
        p = _mul3(p, p, b, c, q); e >>= 1
    return r

_singer_cache = {}
def singer(q):
    """Singer perfect difference set D subset [0, m), m = q^2+q+1, q prime: D = {i : theta^i in span(1, x)}
    in GF(q^3) = F_q[x]/(x^3 + b x + c), theta = x of order m in GF(q^3)*/F_q*."""
    if q in _singer_cache: return _singer_cache[q]
    m = q * q + q + 1
    pf = prime_factors(m)
    found = None
    for b in range(q):
        for c in range(1, q):
            if any((r * r * r + b * r + c) % q == 0 for r in range(q)): continue   # reducible
            ok = True
            for p in pf:
                z = _pow3((0, 1, 0), m // p, b, c, q)
                if z[1] == 0 and z[2] == 0: ok = False; break
            if ok: found = (b, c); break
        if found: break
    b, c = found
    D = []
    c0, c1, c2 = 1, 0, 0
    mc, mb = (-c) % q, (-b) % q
    for i in range(m):
        if c2 == 0: D.append(i)
        c0, c1, c2 = (mc * c2) % q, (c0 + mb * c2) % q, c1
    assert len(D) == q + 1, (q, len(D))
    _singer_cache[q] = D
    return D

_bose_cache = {}
def bose(q):
    """Bose set B subset [0, q^2-1), q elements, Sidon mod q^2-1: B = {i : theta^i - theta in F_q},
    theta = x primitive in GF(q^2) = F_q[x]/(x^2 + a x + b)."""
    if q in _bose_cache: return _bose_cache[q]
    N = q * q - 1
    pf = prime_factors(N)
    def mul(p, r, a, b):
        a0, a1 = p; b0, b1 = r
        d0 = a0 * b0; d1 = a0 * b1 + a1 * b0; d2 = a1 * b1
        return ((d0 - b * d2) % q, (d1 - a * d2) % q)
    def pw(p, e, a, b):
        r = (1, 0)
        while e:
            if e & 1: r = mul(r, p, a, b)
            p = mul(p, p, a, b); e >>= 1
        return r
    found = None
    for a in range(q):
        for b in range(1, q):
            if any((r * r + a * r + b) % q == 0 for r in range(q)): continue
            if all(pw((0, 1), N // p, a, b) != (1, 0) for p in pf): found = (a, b); break
        if found: break
    a, b = found
    B = []
    c0, c1 = 1, 0
    for i in range(N):
        if c1 == 1: B.append(i)
        c0, c1 = (-b * c1) % q, (c0 - a * c1) % q
    assert len(B) == q, (q, len(B))
    _bose_cache[q] = B
    return B

def check_mod_sidon(D, m, perfect):
    """exact: all differences x - y (x != y) distinct mod m; if perfect, they cover every nonzero residue"""
    seen = bytearray(m)
    for x in D:
        for y in D:
            if x != y:
                r = (x - y) % m
                if seen[r]: return False
                seen[r] = 1
    return (sum(seen) == m - 1) if perfect else True

def affine_image(D, m, u, t):
    return sorted(((u * d + t) % m) + 1 for d in D)

# ------------------------------------------------------------------ independent verification
def is_sidon_int(A):
    """exact: all positive differences of the integer set A are distinct (separate implementation)"""
    A = sorted(A)
    if len(A) < 2: return True
    seen = bytearray(A[-1] - A[0] + 1)
    for i in range(len(A)):
        ai = A[i]
        for j in range(i):
            d = ai - A[j]
            if seen[d]: return False
            seen[d] = 1
    return True

_E_sidon = {}
def verify_T(T, E, S1):
    """T subset E, T Sidon, S1 Sidon, D(S1) and D(T) disjoint.  Does not use the conflict graph.
    T Sidon: checked directly if |T| <= 1500, else as 'T subset of E and E Sidon' (E checked once, exactly)."""
    Es = set(E)
    if not all(t in Es for t in T): return False
    if len(T) <= 1500:
        if not is_sidon_int(T): return False
    else:
        key = tuple(E[:3]) + (len(E), E[-1])
        if key not in _E_sidon: _E_sidon[key] = is_sidon_int(E)
        if not _E_sidon[key]: return False
    if not is_sidon_int(S1): return False
    DS1 = set(abs(a - b) for a in S1 for b in S1 if a != b)
    mx = max(DS1) if DS1 else 0
    Ts = sorted(T)
    for i in range(len(Ts)):
        for j in range(i + 1, len(Ts)):
            d = Ts[j] - Ts[i]
            if d > mx: break
            if d in DS1: return False
    return True

# ------------------------------------------------------------------ conflict graph
def conflict_graph(E, S1):
    """E sorted list; returns adjacency lists on indices 0..n-1 and the edge count"""
    S1 = sorted(S1)
    mx = S1[-1] - S1[0]
    inD = bytearray(mx + 1)
    for i in range(len(S1)):
        for j in range(i):
            inD[S1[i] - S1[j]] = 1
    n = len(E)
    adj = [[] for _ in range(n)]
    m = 0
    for i in range(n):
        ei = E[i]; j = i + 1
        while j < n:
            d = E[j] - ei
            if d > mx: break
            if inD[d]:
                adj[i].append(j); adj[j].append(i); m += 1
            j += 1
    return adj, m

def rewire(adj, rng, swaps_per_edge=10):
    """degree-preserving double-edge swaps keeping the graph simple"""
    n = len(adj)
    nb = [set(a) for a in adj]
    edges = [(u, v) for u in range(n) for v in adj[u] if u < v]
    m = len(edges)
    if m < 2: return [list(s) for s in nb]
    for _ in range(swaps_per_edge * m):
        i = rng.randrange(m); j = rng.randrange(m)
        if i == j: continue
        a, b = edges[i]; c, d = edges[j]
        if rng.random() < 0.5: c, d = d, c
        if len({a, b, c, d}) < 4: continue
        if d in nb[a] or b in nb[c]: continue
        nb[a].discard(b); nb[b].discard(a); nb[c].discard(d); nb[d].discard(c)
        nb[a].add(d); nb[d].add(a); nb[c].add(b); nb[b].add(c)
        edges[i] = (a, d); edges[j] = (c, b)
    return [list(s) for s in nb]

# ------------------------------------------------------------------ exact reductions and components
def reduce_graph(adj):
    """exact MIS reductions on dict v -> set; returns list of vertices forced into an MIS; modifies adj"""
    forced = []
    def remove(x):
        for y in adj[x]: adj[y].discard(x)
        del adj[x]
    changed = True
    while changed:
        changed = False
        for v in list(adj):
            if v not in adj: continue
            d = len(adj[v])
            if d == 0:
                forced.append(v); del adj[v]; changed = True
            elif d == 1:
                (u,) = adj[v]; forced.append(v); remove(u); remove(v); changed = True
            elif d == 2:
                u, w = adj[v]
                if w in adj[u]:
                    forced.append(v); remove(u); remove(w); remove(v); changed = True
        if changed: continue
        for u in list(adj):            # domination: u ~ v and N[v] subset N[u]  =>  drop u
            if u not in adj: continue
            Nu = adj[u]
            for v in Nu:
                if len(adj[v]) <= len(Nu) and all((y == u or y in Nu) for y in adj[v]):
                    remove(u); changed = True; break
    return forced

def components(adj):
    seen, comps = set(), []
    for s in adj:
        if s in seen: continue
        comp, stack = [], [s]; seen.add(s)
        while stack:
            x = stack.pop(); comp.append(x)
            for y in adj[x]:
                if y not in seen: seen.add(y); stack.append(y)
        comps.append(comp)
    return comps

class Timeout(Exception): pass

def mis_bitset(nbr, k, deadline):
    """exact maximum independent set of a graph on 0..k-1 given neighbour bitmasks; raises Timeout"""
    best = [0, 0]
    counter = [0]
    def cover_bound(P):
        cnt = 0
        while P:
            v = (P & -P).bit_length() - 1
            cl = 1 << v; cand = P & nbr[v]
            while cand:
                w = (cand & -cand).bit_length() - 1
                cl |= 1 << w; cand &= nbr[w]
            P &= ~cl; cnt += 1
        return cnt
    def rec(P, size, cur):
        counter[0] += 1
        if counter[0] & 1023 == 0 and time.perf_counter() > deadline: raise Timeout
        # simple reductions inside the node
        while True:
            Q = P; moved = False
            while Q:
                v = (Q & -Q).bit_length() - 1; Q &= Q - 1
                if not (P >> v) & 1: continue
                dv = (nbr[v] & P).bit_count()
                if dv <= 1:
                    size += 1; cur |= 1 << v; P &= ~((1 << v) | nbr[v]); moved = True
            if not moved: break
        if P == 0:
            if size > best[0]: best[0], best[1] = size, cur
            return
        if size + cover_bound(P) <= best[0]: return
        Q, bv, bd = P, -1, -1
        while Q:
            v = (Q & -Q).bit_length() - 1; Q &= Q - 1
            dv = (nbr[v] & P).bit_count()
            if dv > bd: bd, bv = dv, v
        v = bv
        rec(P & ~((1 << v) | nbr[v]), size + 1, cur | (1 << v))
        rec(P & ~(1 << v), size, cur)
    rec((1 << k) - 1, 0, 0)
    return best[0], [i for i in range(k) if best[1] >> i & 1]

def ils(adjl, vertices, time_limit, rng):
    """lower bound: greedy min-degree, then iterated (1,2)-swap local search (ARW style).
    adjl: dict v -> list; returns a maximal independent set (list)."""
    V = list(vertices)
    if not V: return []
    vs = set(V)
    nb = {v: [w for w in adjl[v] if w in vs] for v in V}
    deg = {v: len(nb[v]) for v in V}
    # greedy min-degree
    alive = set(V); S = []
    import heapq
    h = [(deg[v], rng.random(), v) for v in V]; heapq.heapify(h)
    cd = dict(deg)
    while h:
        d, _, v = heapq.heappop(h)
        if v not in alive or d != cd[v]: continue
        S.append(v); alive.discard(v)
        for w in nb[v]:
            if w in alive:
                alive.discard(w)
                for x in nb[w]:
                    if x in alive: cd[x] -= 1; heapq.heappush(h, (cd[x], rng.random(), x))
    insol = {v: False for v in V}; tight = {v: 0 for v in V}
    for v in S:
        insol[v] = True
        for w in nb[v]: tight[w] += 1
    def add(v):
        insol[v] = True
        for w in nb[v]: tight[w] += 1
    def rem(v):
        insol[v] = False
        for w in nb[v]: tight[w] -= 1
    def fill(order):
        for v in order:
            if not insol[v] and tight[v] == 0: add(v)
    def local_search():
        improved = True
        while improved:
            improved = False
            sol = [v for v in V if insol[v]]
            rng.shuffle(sol)
            for x in sol:
                if not insol[x]: continue
                C = [v for v in nb[x] if not insol[v] and tight[v] == 1]
                if len(C) < 2: continue
                found = None
                for i in range(len(C)):
                    ci = C[i]; nci = set(nb[ci])
                    for j in range(i + 1, len(C)):
                        if C[j] not in nci: found = (ci, C[j]); break
                    if found: break
                if found:
                    rem(x); add(found[0]); add(found[1])
                    fill(nb[x])
                    improved = True
    local_search()
    cur = sum(insol.values()); best = cur; bestS = [v for v in V if insol[v]]
    t_end = time.perf_counter() + time_limit
    it = 0
    while time.perf_counter() < t_end:
        it += 1
        # perturbation: force a random non-solution vertex in
        cands = [v for v in V if not insol[v]]
        if not cands: break
        v = rng.choice(cands)
        for w in nb[v]:
            if insol[w]: rem(w)
        add(v)
        neigh = [y for w in nb[v] for y in nb[w]]
        rng.shuffle(neigh); fill(neigh)
        local_search()
        cur = sum(insol.values())
        if cur > best:
            best = cur; bestS = [x for x in V if insol[x]]
        elif cur < best - 1 or rng.random() < 0.02:
            for x in V:
                if insol[x]: rem(x)
            for x in bestS: add(x)
    return bestS

def partition_upper(adjs, vertices, block=18):
    """valid upper bound: alpha(G[U]) <= sum over a vertex partition of alpha(block); blocks grown greedily
    around high-degree vertices and solved exactly (k <= block, no timeout needed)."""
    rem_ = set(vertices); total = 0
    while rem_:
        v = max(rem_, key=lambda x: sum(1 for y in adjs[x] if y in rem_))
        blk = [v]; bs = {v}
        front = {y for y in adjs[v] if y in rem_}
        while len(blk) < block and front:
            w = max(front, key=lambda x: sum(1 for y in adjs[x] if y in bs))
            blk.append(w); bs.add(w); front.discard(w)
            front |= {y for y in adjs[w] if y in rem_ and y not in bs}
        idx = {x: i for i, x in enumerate(blk)}
        nbr = [0] * len(blk)
        for x in blk:
            for y in adjs[x]:
                if y in idx: nbr[idx[x]] |= 1 << idx[y]
        a, _ = mis_bitset(nbr, len(blk), float('inf'))
        total += a
        rem_ -= bs
    return total

def solve_alpha(adj_lists, exact_limit, ils_time, rng):
    """returns (lower, upper, exact_flag, T_indices)"""
    n = len(adj_lists)
    m = sum(len(a) for a in adj_lists) // 2
    Delta = max((len(a) for a in adj_lists), default=0)
    adj = {v: set(adj_lists[v]) for v in range(n)}
    forced = reduce_graph(adj)
    comps = components(adj)
    lower, upper, T = len(forced), len(forced), list(forced)
    exact = True
    deadline = time.perf_counter() + exact_limit
    big = []
    for comp in sorted(comps, key=len):
        k = len(comp)
        idx = {x: i for i, x in enumerate(comp)}
        nbr = [0] * k
        for x in comp:
            for y in adj[x]: nbr[idx[x]] |= 1 << idx[y]
        try:
            if k > 400: raise Timeout
            a, sol = mis_bitset(nbr, k, deadline)
            lower += a; upper += a; T += [comp[i] for i in sol]
        except Timeout:
            big.append(comp)
    if big:
        exact = False
        tot = sum(len(c) for c in big)
        for comp in big:
            sol = ils({v: list(adj[v]) for v in comp}, comp, ils_time * len(comp) / tot, rng)
            lower += len(sol); T += sol
            upper += partition_upper(adj, comp)
    trivial = n - (math.ceil(m / Delta) if Delta else 0)     # alpha <= n - m/Delta
    upper = min(upper, trivial)
    return lower, upper, exact, T

# ------------------------------------------------------------------ the experiment
def q_for_modulus_upto(limit):
    """largest prime q with q^2+q+1 <= limit"""
    q = int(math.isqrt(limit)) + 1
    while q * q + q + 1 > limit: q -= 1
    return largest_prime_with(lambda p: p * p + p + 1 <= limit, q)

def floor_pow(X, beta):
    """exact floor(X^beta) for integer X and rational beta = a/b: largest N with N^b <= X^a"""
    from fractions import Fraction
    fr = Fraction(beta).limit_denominator(100)
    a, b = fr.numerator, fr.denominator
    target = X ** a
    N = int(round(X ** float(fr)))
    while N ** b > target: N -= 1
    while (N + 1) ** b <= target: N += 1
    return N

def structured_subset(B, d1):
    """Beatty thinning of the sorted list B: keep index i iff floor((i+1) d1) > floor(i d1) (spread out)"""
    from fractions import Fraction
    f = Fraction(d1).limit_denominator(1000)
    return [B[i] for i in range(len(B)) if ((i + 1) * f).__floor__() > (i * f).__floor__()]

def coprime_units(m, rng, k):
    out = []
    while len(out) < k:
        u = rng.randrange(2, m)
        if math.gcd(u, m) == 1 and u not in out: out.append(u)
    return out

def run(grid, out_csv, exact_limit, ils_time, log=print):
    fields = ['beta', 'X', 'm1', 'q1', 'Etype', 'm2', 'q2', 'd1_target', 'S1size', 'd1', 'S1kind', 'seed', 'u', 't',
              'E', 'edges', 'avgdeg', 'alpha_lower', 'alpha_upper', 'exact', 'alpha_null', 'null_exact',
              'null_upper', 'ratio_alg_null', 'd2', 'alpha_over_E', 'null_over_E', 'verified', 'secs']
    rows = []
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
        for (beta, q1, d1s, nE, nS, etypes) in grid:
            X = q1 * q1 + q1 + 1
            D1 = singer(q1)
            Xb = floor_pow(X, beta)
            for etype in etypes:
                if etype == 'singer':
                    q2 = q_for_modulus_upto(Xb); m2 = q2 * q2 + q2 + 1; D2 = singer(q2)
                else:
                    q2 = largest_prime_with(lambda p: p * p - 1 <= Xb, int(math.isqrt(Xb + 1)) + 1)
                    m2 = q2 * q2 - 1; D2 = bose(q2)
                key = (etype, q2)
                if key not in checked:
                    t0 = time.perf_counter()
                    checked[key] = check_mod_sidon(D2, m2, perfect=(etype == 'singer'))
                    log(f'  check {etype} q={q2} m={m2}: {checked[key]} ({time.perf_counter() - t0:.1f}s)')
                if (('singer', q1)) not in checked:
                    checked[('singer', q1)] = check_mod_sidon(D1, X, True)
                assert checked[key] and checked[('singer', q1)]
                rngE = random.Random(1000003 * q1 + 7919 * q2 + int(beta * 100) + (0 if etype == 'singer' else 1))
                Eparams = [(u, rngE.randrange(m2)) for u in coprime_units(m2, rngE, nE)]
                for (u, t) in Eparams:
                    E = affine_image(D2, m2, u, t)
                    for d1 in d1s:
                        rngS = random.Random(31 * q1 + int(d1 * 1000) + 17 * u % 100003)
                        u1, t1 = coprime_units(X, rngS, 1)[0], rngS.randrange(X)
                        base = affine_image(D1, X, u1, t1)
                        size = max(2, round(d1 * len(base)))
                        kinds = [('random', s) for s in range(nS)] + [('beatty', -1)]
                        for kind, seed in kinds:
                            t0 = time.perf_counter()
                            if kind == 'random':
                                S1 = sorted(random.Random(seed * 7777 + q1 * 13 + int(d1 * 100)).sample(base, size))
                            else:
                                S1 = structured_subset(base, d1)
                            adj, medges = conflict_graph(E, S1)
                            n = len(E)
                            rng = random.Random(seed + 12345)
                            lo, up, ex, Tidx = solve_alpha(adj, exact_limit, ils_time, rng)
                            T = [E[i] for i in Tidx]
                            ok = (len(T) == lo) and verify_T(T, E, S1)
                            adjn = rewire(adj, random.Random(seed + 999))
                            lon, upn, exn, _ = solve_alpha(adjn, exact_limit, ils_time, random.Random(seed + 4242))
                            row = dict(beta=beta, X=X, m1=X, q1=q1, Etype=etype, m2=m2, q2=q2, d1_target=d1,
                                       S1size=len(S1), d1=round(len(S1) / math.sqrt(X), 4), S1kind=kind, seed=seed,
                                       u=u, t=t, E=n, edges=medges, avgdeg=round(2 * medges / n, 4),
                                       alpha_lower=lo, alpha_upper=up, exact=int(ex), alpha_null=lon,
                                       null_exact=int(exn), null_upper=upn,
                                       ratio_alg_null=round(lo / lon, 4) if lon else '',
                                       d2=round(lo / X ** (beta / 2), 4), alpha_over_E=round(lo / n, 4),
                                       null_over_E=round(lon / n, 4), verified=int(ok),
                                       secs=round(time.perf_counter() - t0, 2))
                            wr.writerow(row); fh.flush(); rows.append(row)
                            if beta == 1.5 and ok and (X not in best15 or row['d2'] > best15[X][0]):
                                best15[X] = (row['d2'], sorted(T), E, S1, row)
                            log(f"b={beta} X={X} {etype} m2={m2} d1={row['d1']} {kind}{seed} |E|={n} e={medges} "
                                f"deg={row['avgdeg']} a=[{lo},{up}]{'*' if ex else ''} null={lon}{'*' if exn else ''} "
                                f"d2={row['d2']} ok={ok} {row['secs']}s")
    return rows

checked = {}
best15 = {}

def dump_best15(path):
    if not best15: return
    X = max(best15)
    d2, T, E, S1, row = best15[X]
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(repr(dict(row=row, T=T, E=E, S1=S1)))

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'small'
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(os.path.dirname(here), 'data')
    t_start = time.perf_counter()
    D3 = (0.4, 0.55, 0.7)
    if mode == 'small':
        grid = [(beta, q1, D3, 1, 1, ('singer',)) for beta in (1.25, 1.5, 1.75, 2.0, 2.25) for q1 in (11, 23)]
        run(grid, os.path.join(data, 'm4_conflict_small.csv'), exact_limit=5, ils_time=0.5)
    else:
        Q = {1.25: (11, 17, 23, 31, 43, 59, 79, 101), 1.5: (11, 17, 23, 31, 43, 59, 79, 101),
             1.75: (11, 17, 23, 31, 43, 59, 79), 2.0: (11, 17, 23, 31, 43, 59), 2.25: (11, 17, 23, 31, 43)}
        grid = []
        for beta, qs in Q.items():
            for q1 in qs:
                et = ('singer', 'bose') if (q1 == 43 and beta < 2) else ('singer',)
                grid.append((beta, q1, D3, 2, 1, et))      # 2 images E, 1 random + 1 Beatty subset S1
        run(grid, os.path.join(data, 'm4_conflict.csv'), exact_limit=float(os.environ.get('M4_EXACT', 2)),
            ils_time=float(os.environ.get('M4_ILS', 0.75)))
        dump_best15(os.path.join(data, 'm4_bestT_beta1.5.txt'))
    print(f'total {time.perf_counter() - t_start:.1f}s')
