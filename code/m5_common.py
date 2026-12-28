"""M5 shared code: Sidon constructions (with self-tests), a fast G(T), and conflict-structure builders.

Run with a Python 3 that has numpy (see README.md, "Environment"):
    python -X utf8 code/m5_common.py          (self-tests, about 1 minute)
Everything is exact integer arithmetic (numpy int64 / bool arrays, Python ints, Fractions).
Every set that M5 reports as Sidon / compatible / optimal must ALSO be re-checked by code/m5_verify.py,
which shares no code with this file.

Contents
  primes:        is_prime, prev_prime, next_prime, prime_factors, primitive_root
  constructions: singer(q)            perfect difference set mod m = q^2+q+1 (q prime), via GF(q^3)
                 bose(q)              Sidon mod q^2-1, q elements, via GF(q^2)
                 ruzsa(p)             Sidon mod p(p-1), p-1 elements
                 erdos_turan(p)       T0(p) = {2pa + (a^2 mod p) : 0 <= a < p}, Sidon in Z
                 mian_chowla(N)       greedy prefix in [1, N]
                 random_greedy_sidon  random greedy Sidon set in [lo, hi]
                 image(D, m, u, t)    sorted ((u*d + t) mod m) + 1, read in [1, m]
                 random_unit(m, rng)
  checks:        mod_sidon(D, m, perfect)  exact, numpy
                 is_sidon_np(A)            exact (distinct positive differences), numpy
  G(T):          diff_mask(T), mu_of_T(T, X), G_of_T(T, X)
                 G(T) = {v in [1, X] : T u {v} Sidon}; for T Sidon with min T > X this is
                 {v : mu(v) = 0}, mu(v) = #{t in T : t - v in D(T)}  (see G_of_T docstring)
  profiles:      tau(T, Y), block_profile(T, X, Y, K), schur_weight(p, X, Y, K, mode)
  builders:      reverse_constraints(S1, V)   constraints on T subset V (V Sidon, min V > max S1)
                 s1_constraints(T, G)         constraints on S1 subset G (small G only)
                 DiffGrower                   incremental exact Sidon check of a growing/shrinking set
"""
import math, random, sys
from fractions import Fraction
import numpy as np

# ------------------------------------------------------------------ primes
def is_prime(n):
    if n < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0: return n == p
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):   # deterministic for n < 3.3e24
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1: break
        else:
            return False
    return True

def prev_prime(n):
    """largest prime <= n (None if n < 2)"""
    while n >= 2:
        if is_prime(n): return n
        n -= 1
    return None

def next_prime(n):
    """smallest prime >= n"""
    n = max(n, 2)
    while not is_prime(n): n += 1
    return n

def prime_factors(n):
    out, f = set(), 2
    while f * f <= n:
        while n % f == 0:
            out.add(f); n //= f
        f += 1 if f == 2 else 2
    if n > 1: out.add(n)
    return out

def primitive_root(p):
    pf = prime_factors(p - 1)
    for g in range(2, p):
        if all(pow(g, (p - 1) // r, p) != 1 for r in pf): return g
    if p == 2: return 1
    raise ValueError(p)

# ------------------------------------------------------------------ linear recurrences in chunks
def _orbit_select(M, v0, q, n, select, chunk=4096):
    """states v_i = M^i v0 (mod q), i = 0..n-1 (column vectors, numpy int64); return the sorted i with
    select(states) true.  Exact: all entries < q, products < 3 q^2 < 2^63."""
    M = np.array(M, dtype=np.int64) % q
    k = M.shape[0]
    B = min(chunk, n)
    V = np.zeros((k, B), dtype=np.int64)
    v = np.array(v0, dtype=np.int64) % q
    for i in range(B):
        V[:, i] = v
        v = (M @ v) % q
    # MB = M^B mod q
    MB = np.eye(k, dtype=np.int64); P = M.copy(); e = B
    while e:
        if e & 1: MB = (MB @ P) % q
        P = (P @ P) % q; e >>= 1
    out = []
    base = 0
    while base < n:
        w = min(B, n - base)
        idx = np.nonzero(select(V[:, :w]))[0]
        out.extend((idx + base).tolist())
        base += B
        V = (MB @ V) % q
    return out

# ------------------------------------------------------------------ Singer and Bose
def _mul3(p, r, b, c, q):
    a0, a1, a2 = p; b0, b1, b2 = r
    d0 = a0 * b0; d1 = a0 * b1 + a1 * b0; d2 = a0 * b2 + a1 * b1 + a2 * b0
    d3 = a1 * b2 + a2 * b1; d4 = a2 * b2
    d2 -= b * d4; d1 -= c * d4          # x^4 = -b x^2 - c x
    d1 -= b * d3; d0 -= c * d3          # x^3 = -b x - c
    return (d0 % q, d1 % q, d2 % q)

def _pow3(p, e, b, c, q):
    r = (1, 0, 0)
    while e:
        if e & 1: r = _mul3(r, p, b, c, q)
        p = _mul3(p, p, b, c, q); e >>= 1
    return r

_singer_cache = {}
def singer(q, check=True):
    """Singer perfect difference set D subset [0, m), m = q^2+q+1, q prime, |D| = q+1.
    GF(q^3) = F_q[x]/(x^3 + b x + c) with x of order m in GF(q^3)*/F_q*; D = {i : x^i in span(1, x)}
    (coefficient of x^2 is 0).  check=True verifies exactly that D is a perfect difference set mod m."""
    if q in _singer_cache: return _singer_cache[q]
    assert is_prime(q), q
    m = q * q + q + 1
    pf = prime_factors(m)
    found = None
    for b in range(q):
        for c in range(1, q):
            if any((r * r * r + b * r + c) % q == 0 for r in range(q)): continue   # has a root: reducible
            if all(not (z[1] == 0 and z[2] == 0) for z in (_pow3((0, 1, 0), m // p, b, c, q) for p in pf)):
                found = (b, c); break
        if found: break
    b, c = found
    # multiplication by x on (c0, c1, c2): (c0, c1, c2) -> (-c c2, c0 - b c2, c1)
    M = [[0, 0, (-c) % q], [1, 0, (-b) % q], [0, 1, 0]]
    D = _orbit_select(M, [1, 0, 0], q, m, lambda V: V[2] == 0)
    assert len(D) == q + 1, (q, len(D))
    if check: assert mod_sidon(D, m, perfect=True), ("Singer check failed", q)
    _singer_cache[q] = D
    return D

_bose_cache = {}
def bose(q, check=True):
    """Bose set B subset [0, q^2-1), q elements, Sidon mod q^2-1 (q prime):
    GF(q^2) = F_q[x]/(x^2 + a x + b), x primitive; B = {i : x^i - x in F_q} (coefficient of x is 1)."""
    if q in _bose_cache: return _bose_cache[q]
    assert is_prime(q), q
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
    # multiplication by x on (c0, c1): (c0, c1) -> (-b c1, c0 - a c1)
    M = [[0, (-b) % q], [1, (-a) % q]]
    B = _orbit_select(M, [1, 0], q, N, lambda V: V[1] == 1)
    assert len(B) == q, (q, len(B))
    if check: assert mod_sidon(B, N, perfect=False), ("Bose check failed", q)
    _bose_cache[q] = B
    return B

def ruzsa(p, check=True):
    """Ruzsa's set {(p*i + (p-1)*g^i) mod p(p-1) : i = 1..p-1}, g a primitive root mod p; Sidon mod p(p-1)."""
    assert is_prime(p) and p >= 3
    g = primitive_root(p); m = p * (p - 1)
    R = sorted(set((p * i + (p - 1) * pow(g, i, p)) % m for i in range(1, p)))
    assert len(R) == p - 1
    if check: assert mod_sidon(R, m, perfect=False), ("Ruzsa check failed", p)
    return R

def erdos_turan(p):
    """T0(p) = {2pa + (a^2 mod p) : 0 <= a < p}, p odd prime; Sidon in Z, inside [0, 2p^2 - p - 1]."""
    return [2 * p * a + (a * a) % p for a in range(p)]

def image(D, m, u, t):
    """affine image read in [1, m]: sorted ((u*d + t) mod m) + 1"""
    return sorted(((u * d + t) % m) + 1 for d in D)

def random_unit(m, rng):
    while True:
        u = rng.randrange(1, m)
        if math.gcd(u, m) == 1: return u

def mian_chowla(N):
    """Mian-Chowla sequence (greedy Sidon, a1 = 1) intersected with [1, N]"""
    A, D = [], set()
    for x in range(1, N + 1):
        nd = [x - a for a in A]
        if any(d in D for d in nd): continue
        A.append(x); D.update(nd)
    return A

def random_greedy_sidon(lo, hi, rng, max_fail=2000, max_size=None):
    """random greedy Sidon set in [lo, hi]: draw uniform candidates, keep a candidate iff the set stays
    Sidon; stop after max_fail consecutive rejections (or at max_size).  Returns a sorted list."""
    A, D, fail = [], set(), 0
    inA = set()
    while fail < max_fail and (max_size is None or len(A) < max_size):
        x = rng.randint(lo, hi)
        if x in inA: fail += 1; continue
        nd = [abs(x - a) for a in A]
        if len(set(nd)) != len(nd) or any(d in D for d in nd):
            fail += 1; continue
        A.append(x); inA.add(x); D.update(nd); fail = 0
    return sorted(A)

# ------------------------------------------------------------------ exact checks (numpy)
def mod_sidon(D, m, perfect):
    """exact: all differences x - y (x != y in D) are distinct mod m; if perfect, they cover every
    nonzero residue (then |D|(|D|-1) = m - 1)."""
    a = np.array(sorted(D), dtype=np.int64)
    n = len(a)
    cnt = np.zeros(m, dtype=np.int64)
    for i in range(n):
        r = (a[i] - a) % m
        r = np.delete(r, i)
        np.add.at(cnt, r, 1)
    if cnt.max(initial=0) > 1: return False
    if perfect: return int(cnt[1:].sum()) == m - 1 and cnt[0] == 0
    return cnt[0] == 0

def is_sidon_np(A):
    """exact: all positive differences of the integer set A are distinct (equivalent to Sidon, Fact 0)"""
    a = np.unique(np.array(A, dtype=np.int64))
    if len(a) != len(A): return False
    n = len(a)
    if n < 3: return True
    seen = np.zeros(int(a[-1] - a[0]) + 1, dtype=bool)
    for i in range(1, n):
        d = a[i] - a[:i]
        if seen[d].any(): return False
        seen[d] = True
    return True

# ------------------------------------------------------------------ G(T)
def diff_mask(T, size=None):
    """bool array M with M[d] = True iff d is a positive difference of T (T sorted, Sidon assumed for speed;
    for non-Sidon T the mask is still correct as a set)."""
    a = np.array(sorted(T), dtype=np.int64)
    L = int(a[-1] - a[0]) + 1 if len(a) else 1
    M = np.zeros(max(L, size or 0), dtype=bool)
    for i in range(1, len(a)):
        M[a[i] - a[:i]] = True
    return M

def mu_of_T(T, X, Dm=None):
    """mu(v) for v = 1..X (returned as int array of length X, index v-1): mu(v) = #{t in T : t - v in D(T)}.
    Requires min T > X (then t - v >= 1)."""
    a = np.array(sorted(T), dtype=np.int64)
    assert len(a) == 0 or a[0] > X, "mu_of_T needs min T > X"
    if Dm is None: Dm = diff_mask(a)
    mu = np.zeros(X, dtype=np.int64)
    L = len(Dm)
    for t in a.tolist():
        lo, hi = t - X, t - 1            # differences t - v for v = X .. 1
        if lo >= L: continue
        seg = Dm[lo:min(hi, L - 1) + 1]  # indices lo .. ; v = t - idx
        # idx = lo + j  <->  v = X - j
        mu[X - len(seg):X] += seg[::-1]  # v from X-len(seg)+1 .. X  <-> idx from lo+len(seg)-1 .. lo
    return mu

def G_of_T(T, X, Dm=None):
    """G(T) = {v in [1, X] : T u {v} Sidon}, for T Sidon with min T > X.
    Proof that this equals {v : mu(v) = 0}: v < min T, so the new positive differences are t - v (t in T),
    pairwise distinct; T u {v} is Sidon iff none of them is in D(T) (Fact 0), i.e. mu(v) = 0."""
    mu = mu_of_T(T, X, Dm)
    return (np.nonzero(mu == 0)[0] + 1).tolist()

# ------------------------------------------------------------------ profiles
def tau(T, Y):
    """share of T in (Y/2, Y]  (t > Y/2  <=>  2t > Y)"""
    if not T: return 0.0
    return sum(1 for t in T if 2 * t > Y) / len(T)

def block_of(t, X, Y, K):
    """index k in 1..K of the block (X + (k-1)L, X + kL], L = (Y - X)/K, containing t in (X, Y] (exact)"""
    return ((t - X) * K + (Y - X) - 1) // (Y - X)

def block_profile(T, X, Y, K=8):
    cnt = [0] * K
    for t in T:
        assert X < t <= Y, t
        cnt[block_of(t, X, Y, K) - 1] += 1
    n = len(T)
    return [c / n for c in cnt] if n else [0.0] * K

def schur_triples(X, Y, K=8, mode="abs"):
    """triples (i, j, k), 1-based, of blocks B_k = (X + (k-1)L, X + kL], L = (Y - X)/K (exact Fractions).
    mode 'abs': (B_i + B_j) meets B_k               (literal definition of brief B)
    mode 'cs' : (B_i + B_j - B_k) meets [1, X]       (cross-sum version: t1 + t2 - t3 in [1, X])
    Real-interval tests: (a, b] + (c, d] = (a + c, b + d]; (a+c, b+d] meets (e, f] iff a + c < f and e < b + d;
    B_i + B_j - B_k = (a_i + a_j - b_k, b_i + b_j - a_k) meets [1, X] iff a_i + a_j - b_k < X and b_i + b_j - a_k > 1."""
    L = Fraction(Y - X, K)
    a = [X + (k - 1) * L for k in range(1, K + 1)]
    b = [X + k * L for k in range(1, K + 1)]
    out = []
    for i in range(K):
        for j in range(K):
            for k in range(K):
                if mode == "abs":
                    ok = a[i] + a[j] < b[k] and a[k] < b[i] + b[j]
                elif mode == "cs":
                    ok = a[i] + a[j] - b[k] < X and b[i] + b[j] - a[k] > 1
                else:
                    raise ValueError(mode)
                if ok: out.append((i, j, k))
    return out

def schur_weight(p, X, Y, K=8, mode="abs", triples=None):
    if triples is None: triples = schur_triples(X, Y, K, mode)
    return sum(p[i] * p[j] * p[k] for (i, j, k) in triples)

# ------------------------------------------------------------------ conflict builders
def reverse_constraints(S1, V):
    """Constraints on T subset V such that S1 u T is Sidon, for S1 Sidon, V Sidon, max S1 < min V.
    Returns (allowed, pairs, triples):
      allowed : sorted list of v in V with v not in S1 + S1 - S1          (unary: T cap (S1+S1-S1) = empty)
      pairs   : set of (t, t') with t < t', both allowed, that cannot both be in T:
                t' - t in D(S1)                    (s + t' = s' + t)
                2t - t' in S1 or 2t' - t in S1     (2a = b + c with one element in S1)
      triples : set of sorted (t1, t2, t3), all allowed, pairwise distinct, not containing a pair above,
                with x + y - z in S1 for some labelling (s + z = x + y); at most two of them may be in T.
    Completeness: S1 u T Sidon iff T avoids every unary, pair and triple constraint (T subset V is Sidon
    because V is).  Every relation a + b = c + d (a <= b, c <= d, {a,b} != {c,d}) in S1 u T has, by
    max S1 < min T, the S1-count of {a,b} equal to that of {c,d} plus 0 except: (1,1): s + t = s' + t'
    -> t - t' in D(S1); (1,0): s + t = t' + t'' -> triple or (t' = t'') pair 2t' = s + t; (2,1): s + s' = s'' + t
    -> t in S1+S1-S1; (2,2) inside S1 impossible (S1 Sidon); (0,0) inside T impossible (V Sidon); (2,0) impossible
    as 2 max S1 < 2 min T.  (Self-tested against brute force below and, by agent C, against m5_verify.)"""
    S1 = sorted(S1); V = sorted(V)
    if S1 and V: assert S1[-1] < V[0]
    S1set = set(S1)
    bad = {a + b - c for a in S1 for b in S1 for c in S1}
    allowed = [v for v in V if v not in bad]
    al = set(allowed)
    DS1 = {b - a for i, a in enumerate(S1) for b in S1[i + 1:]}
    pairs = set()
    for t in allowed:
        for d in DS1:
            if t + d in al: pairs.add((t, t + d))
        for s in S1:
            u = 2 * t - s                   # 2t = s + u
            if u != t and u in al: pairs.add((min(t, u), max(t, u)))
    # triples: s + z = x + y, x < y, z not in {x, y}
    A = np.array(allowed, dtype=np.int64)
    n = len(A)
    triples = set()
    if n >= 3 and S1:
        iu, ju = np.triu_indices(n, 1)
        sums = A[iu] + A[ju]
        order = np.argsort(sums, kind="stable")
        sums = sums[order]; iu = iu[order]; ju = ju[order]
        S1a = np.array(S1, dtype=np.int64)
        Q = (S1a[:, None] + A[None, :]).ravel()          # s + z
        zidx = np.tile(np.arange(n), len(S1))
        pos = np.searchsorted(sums, Q)
        ok = pos < len(sums)
        pos2 = np.where(ok, pos, 0)
        hit = ok & (sums[pos2] == Q)
        for qi in np.nonzero(hit)[0].tolist():
            p0 = pos2[qi]
            # V Sidon => at most one unordered pair with this sum; but scan equal sums defensively
            while p0 < len(sums) and sums[p0] == Q[qi]:
                x, y, z = int(A[iu[p0]]), int(A[ju[p0]]), int(A[zidx[qi]])
                if z != x and z != y:
                    tr = tuple(sorted((x, y, z)))
                    triples.add(tr)
                p0 += 1
    # drop triples that contain a pair constraint (implied)
    triples = {tr for tr in triples
               if (tr[0], tr[1]) not in pairs and (tr[0], tr[2]) not in pairs and (tr[1], tr[2]) not in pairs}
    return allowed, pairs, triples

def s1_constraints(T, G, max_G=200):
    """Constraints on S1 subset G (G = G(T), T Sidon, max G < min T) such that S1 u T is Sidon.
    Returns (pairs, triples, quads) of sorted tuples of elements of G that may not all lie in S1:
      pairs  : v' - v in D(T)  (cross differences t - v = t' - v');  2v - v' in T or 2v' - v in T
      triples: x + y - z in T (z not in {x, y});  2x = y + z (Sidon inside S1)
      quads  : a + b = c + d with {a,b}, {c,d} disjoint (Sidon inside S1)
    Completeness (max S1 < min T): S1 u T Sidon iff S1 subset G and S1 Sidon and D(S1) cap D(T) = empty and
    T cap (S1 + S1 - S1) = empty (N13 s3.3 with the M5 hypothesis).  Only for small G (enumeration)."""
    G = sorted(G); T = sorted(T)
    assert len(G) <= max_G, "s1_constraints is for small G only"
    if G and T: assert G[-1] < T[0]
    Ts = set(T)
    Dm = diff_mask(T)
    pairs, triples, quads = set(), set(), set()
    n = len(G)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = G[i], G[j]
            if b - a < len(Dm) and Dm[b - a]: pairs.add((a, b))
            if 2 * a - b in Ts or 2 * b - a in Ts: pairs.add((a, b))
    Gs = set(G)
    for i in range(n):
        for j in range(i + 1, n):
            x, y = G[i], G[j]
            for z in G:
                if z != x and z != y and x + y - z in Ts:
                    triples.add(tuple(sorted((x, y, z))))
            if (x + y) % 2 == 0 and (x + y) // 2 in Gs:
                triples.add(tuple(sorted((x, y, (x + y) // 2))))
    sums = {}
    for i in range(n):
        for j in range(i + 1, n):
            sums.setdefault(G[i] + G[j], []).append((G[i], G[j]))
    for s, lst in sums.items():
        for k in range(len(lst)):
            for l in range(k + 1, len(lst)):
                quads.add(tuple(sorted(lst[k] + lst[l])))
    triples = {tr for tr in triples if not any(p in pairs for p in ((tr[0], tr[1]), (tr[0], tr[2]), (tr[1], tr[2])))}
    return pairs, triples, quads

class DiffGrower:
    """Exact incremental Sidon bookkeeping for a set kept Sidon at all times.
    mask[d] = True iff d is a positive difference of the current set.  can_add(x): the new differences
    |x - a| are pairwise distinct and not in the mask (Fact 0).  add / remove keep the mask exact because
    differences of a Sidon set come from unique pairs.  Values must lie in [0, size)."""
    def __init__(self, size, init=()):
        self.mask = np.zeros(size + 1, dtype=bool)
        self.cap = 1024
        self.arr = np.zeros(self.cap, dtype=np.int64)
        self.n = 0
        self.pos = {}
        for x in init:
            if not self.can_add(x): raise ValueError("initial set not Sidon at %d" % x)
            self.add(x)
    def members(self):
        return sorted(self.arr[:self.n].tolist())
    def __contains__(self, x): return x in self.pos
    def __len__(self): return self.n
    def _diffs(self, x):
        return np.abs(self.arr[:self.n] - x)
    def can_add(self, x):
        if x in self.pos: return False
        d = self._diffs(x)
        if self.mask[d].any(): return False
        return len(np.unique(d)) == len(d)
    def add(self, x):
        d = self._diffs(x)
        self.mask[d] = True
        if self.n == self.cap:
            self.cap *= 2
            arr = np.zeros(self.cap, dtype=np.int64); arr[:self.n] = self.arr[:self.n]; self.arr = arr
        self.arr[self.n] = x; self.pos[x] = self.n; self.n += 1
    def remove(self, x):
        i = self.pos.pop(x)
        last = self.n - 1
        if i != last:
            y = int(self.arr[last]); self.arr[i] = y; self.pos[y] = i
        self.n -= 1
        self.mask[self._diffs(x)] = False

# ------------------------------------------------------------------ self-tests
def _brute_sidon(A):
    A = sorted(A); S = set()
    for i in range(len(A)):
        for j in range(i, len(A)):
            s = A[i] + A[j]
            if s in S: return False
            S.add(s)
    return len(set(A)) == len(A)

def _self_test():
    import time
    t0 = time.time()
    rng = random.Random(20261227)
    # Singer (exact perfect difference set checks inside singer())
    for q in (2, 3, 5, 7, 11, 13, 31, 101, 211):
        D = singer(q); assert len(D) == q + 1
    print("singer ok (q = 2..211)", round(time.time() - t0, 1), "s")
    for q in (3, 5, 7, 11, 13, 31, 101):
        B = bose(q); assert len(B) == q
    print("bose ok (q = 3..101)")
    for p in (5, 7, 11, 13, 31, 101):
        R = ruzsa(p); assert len(R) == p - 1
    print("ruzsa ok (p = 5..101)")
    for p in (3, 5, 7, 11, 31, 101):
        E = erdos_turan(p); assert is_sidon_np(E) and _brute_sidon(E) and max(E) <= 2 * p * p - p - 1
    print("erdos_turan ok")
    mc = mian_chowla(500)
    assert mc[:20] == [1, 2, 4, 8, 13, 21, 31, 45, 66, 81, 97, 123, 148, 182, 204, 252, 290, 361, 401, 475], mc[:20]
    print("mian_chowla ok (OEIS A005282 first 20)")
    # images of Singer sets are Sidon in Z
    for q in (11, 31):
        m = q * q + q + 1
        for _ in range(5):
            E = image(singer(q), m, random_unit(m, rng), rng.randrange(m))
            assert _brute_sidon(E) and is_sidon_np(E)
    # is_sidon_np against brute force
    for _ in range(300):
        A = rng.sample(range(1, 60), rng.randint(0, 9))
        assert is_sidon_np(A) == _brute_sidon(A), A
    print("is_sidon_np ok")
    # G_of_T against brute force
    for _ in range(200):
        X = rng.randint(3, 40)
        Y = rng.randint(X + 5, 400)
        T = random_greedy_sidon(X + 1, Y, rng, max_fail=50, max_size=rng.randint(1, 12))
        G = G_of_T(T, X)
        Gb = [v for v in range(1, X + 1) if _brute_sidon(T + [v])]
        assert G == Gb, (X, Y, T, G, Gb)
        mu = mu_of_T(T, X)
        for v in range(1, X + 1):
            Dt = {b - a for a in T for b in T if b > a}
            assert mu[v - 1] == sum(1 for t in T if t - v in Dt)
    print("G_of_T / mu_of_T ok (200 random cases)")
    # reverse_constraints against brute force
    for _ in range(200):
        X = rng.randint(5, 30)
        Y = rng.randint(2 * X, 300)
        S1 = random_greedy_sidon(1, X, rng, max_fail=30, max_size=rng.randint(1, 6))
        V = random_greedy_sidon(X + 1, Y, rng, max_fail=40, max_size=rng.randint(2, 9))
        allowed, pairs, triples = reverse_constraints(S1, V)
        for r in range(1 << len(V)):
            Tt = [V[i] for i in range(len(V)) if r >> i & 1]
            ok = (all(t in allowed for t in Tt)
                  and not any(a in Tt and b in Tt for (a, b) in pairs)
                  and not any(all(x in Tt for x in tr) for tr in triples))
            assert ok == _brute_sidon(S1 + Tt), (S1, V, Tt)
    print("reverse_constraints ok (200 random cases, all subsets)")
    # s1_constraints against brute force
    for _ in range(150):
        X = rng.randint(8, 30)
        Y = rng.randint(X + 5, 200)
        T = random_greedy_sidon(X + 1, Y, rng, max_fail=40, max_size=rng.randint(1, 7))
        G = G_of_T(T, X)
        if len(G) > 11: G = sorted(rng.sample(G, 11))
        pairs, triples, quads = s1_constraints(T, G)
        for r in range(1 << len(G)):
            S = [G[i] for i in range(len(G)) if r >> i & 1]
            Ss = set(S)
            ok = (not any(a in Ss and b in Ss for (a, b) in pairs)
                  and not any(all(x in Ss for x in tr) for tr in triples)
                  and not any(all(x in Ss for x in qd) for qd in quads))
            assert ok == _brute_sidon(S + T), (T, S)
    print("s1_constraints ok (150 random cases, all subsets of G)")
    # DiffGrower
    for _ in range(100):
        g = DiffGrower(500)
        cur = []
        for _ in range(60):
            x = rng.randint(0, 500)
            if rng.random() < 0.3 and cur:
                y = rng.choice(cur); g.remove(y); cur.remove(y)
            elif g.can_add(x) != (x not in cur and _brute_sidon(cur + [x])):
                raise AssertionError("DiffGrower")
            elif g.can_add(x):
                g.add(x); cur.append(x)
        assert g.members() == sorted(cur)
        assert np.array_equal(np.nonzero(g.mask)[0], np.array(sorted({abs(a - b) for a in cur for b in cur if a != b}), dtype=np.int64))
    print("DiffGrower ok")
    # Schur triples: T in top half of (X, Y] has no 'abs' triple when X small
    X, Y = 10, 10 ** 4
    tr = schur_triples(X, Y, 8, "abs")
    assert all(min(i, j) < 4 for (i, j, k) in tr)
    print("schur ok; total", round(time.time() - t0, 1), "s")

if __name__ == "__main__":
    _self_test()
