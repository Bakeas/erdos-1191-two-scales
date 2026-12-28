"""M5 subagent B: census of G(T) (B1), adversarial spread T (B2), baselines for m_beta(X) (B3a, B3c, B3 table).

Run with a Python 3 that has numpy:  python -X utf8 code/m5_census.py <cmd> [args]
  selftest                 self-tests of the new routines (greedy/exact S1, incremental G, round_pow, Mian-Chowla)
  b1 <X> [<X> ...]         census for the listed X (all beta with Y <= 10^7); writes data/m5_census_X<X>.csv
                           and data/m5_census_verify_X<X>.json
  b1sum                    merges data/m5_census_X*.csv into data/m5_census.csv and writes data/m5_census_summary.txt
  b2 <X> <beta> [secs]     adversarial local search; writes data/m5_census_b2_X<X>_b<beta>.txt/.json
  b3a                      single-Singer baseline (sampling + full t-scan); data/m5_baselines_a.csv
  b3c                      beta >= 2 splice baseline; data/m5_baselines_c.csv, data/m5_baselines_c_verify.json
  b3table                  merges a, b (from code/m5_m4recheck.py), c into data/m5_baselines.txt

Definitions (brief B): Y = round(X^beta) (exact, beta rational); T in (X, Y]; G(T) = {v in [1,X] : T u {v} Sidon};
d2 = |T|/sqrt Y; tau = |T cap (Y/2, Y]|/|T|; W_8 = sum p_i p_j p_k over triples of blocks of (X, Y] (K = 8) with
block_i + block_j meeting block_k (mode 'abs', literal) -- also the cross-sum mode 'cs' ((B_i+B_j-B_k) meets [1,X]).
Exact arithmetic everywhere except the descriptive floats W_8, d2, rho (never used in a decision).
"""
import sys, os, math, random, time, json, csv, glob
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m5_common as mc

DATA = os.path.join(os.path.dirname(HERE), 'data')
BETAS = ['1.25', '1.5', '1.75', '2', '2.5', '3']
YMAX = 10 ** 7

# ------------------------------------------------------------------ exact helpers
def round_pow(X, beta):
    """round(X^beta) (half up), exact, for integer X >= 1 and rational beta (Fraction)"""
    beta = Fraction(beta)
    a, b = beta.numerator, beta.denominator
    T = (2 ** b) * X ** a
    N = int(round(X ** (a / b)))
    while N > 0 and (2 * N - 1) ** b > T: N -= 1
    while (2 * N + 1) ** b <= T: N += 1
    return N

def ceil_pow(X, beta):
    """ceil(X^beta), exact"""
    beta = Fraction(beta); a, b = beta.numerator, beta.denominator
    T = X ** a
    N = int(math.ceil(X ** (a / b)))
    while N > 0 and (N - 1) ** b >= T: N -= 1
    while N ** b < T: N += 1
    return N

def sidon_ub(X):
    """largest n with n(n-1)/2 <= X - 1 (= floor(1/2 + sqrt(2X - 7/4)) <= 1/2 + sqrt(2X)); exact"""
    n = int(math.isqrt(2 * X)) + 2
    while n * (n - 1) // 2 > X - 1: n -= 1
    return n

def q_singer_max(Y):
    q = int(math.isqrt(Y)) + 1
    while q >= 2 and (q * q + q + 1 > Y or not mc.is_prime(q)): q -= 1
    return q

def q_singer_half(Y):
    """smallest prime q with 2(q^2+q+1) >= Y"""
    q = 2
    while 2 * (q * q + q + 1) < Y: q += 1
    q = mc.next_prime(q)
    while 2 * (q * q + q + 1) < Y: q = mc.next_prime(q + 1)
    return q

def q_bose(Y):
    q = int(math.isqrt(Y + 1)) + 1
    while q >= 2 and (q * q - 1 > Y or not mc.is_prime(q)): q -= 1
    return q

def p_ruzsa(Y):
    p = int(math.isqrt(Y)) + 2
    while p >= 3 and (p * (p - 1) > Y or not mc.is_prime(p)): p -= 1
    return p

def p_et(Y):
    """largest odd prime p with T0(p) + 1 subset [1, Y], i.e. 2p^2 - p <= Y"""
    p = int(math.isqrt(Y // 2)) + 2
    while p >= 3 and (2 * p * p - p > Y or not mc.is_prime(p)): p -= 1
    return p

_mc_cache = {}
def mian_chowla_fast(N):
    """Mian-Chowla sequence cap [1, N] (a1 = 1, greedy).  x is admissible iff x not in A + D(A) (new differences
    x - a are pairwise distinct automatically; they must avoid D(A), Fact 0).  forb[y] = 1 for y in A + D(A)."""
    if N in _mc_cache: return _mc_cache[N]
    forb = np.zeros(N + 1, dtype=bool)
    A = []; Dl = []
    x = 1
    while x <= N:
        if forb[x]:
            c = 1024; y = x; nxt = None
            while y <= N:
                nz = np.flatnonzero(~forb[y:y + c])
                if len(nz): nxt = y + int(nz[0]); break
                y += c; c *= 2
            if nxt is None: break
            x = nxt
        Aa = np.array(A, dtype=np.int64)
        nd = x - Aa                                   # new differences
        # new forbidden values y > x: y in (A u {x}) + nd, and x + (old D)
        if len(A):
            Ax = np.append(Aa, x)
            s = (Ax[:, None] + nd[None, :]).ravel()
            s = s[s <= N]; forb[s] = True
            if Dl:
                s2 = x + np.array(Dl, dtype=np.int64); s2 = s2[s2 <= N]; forb[s2] = True
        A.append(x); Dl.extend(nd.tolist())
        forb[x] = True
        x += 1
    _mc_cache[N] = A
    return A

# ------------------------------------------------------------------ G, profile, representation counts
_tr_cache = {}
def triples(X, Y, mode):
    k = (X, Y, mode)
    if k not in _tr_cache: _tr_cache[k] = mc.schur_triples(X, Y, 8, mode)
    return _tr_cache[k]

def profile_stats(T, X, Y):
    if not T: return 0.0, 0.0, 0.0
    p = mc.block_profile(T, X, Y, 8)
    return (mc.schur_weight(p, X, Y, 8, 'abs', triples(X, Y, 'abs')),
            mc.schur_weight(p, X, Y, 8, 'cs', triples(X, Y, 'cs')), p)

# ------------------------------------------------------------------ S1 search inside G(T)
def small_diffs(T, X):
    """sorted array of the positive differences of T that are <= X - 1 (exact; via searchsorted)"""
    A = np.array(sorted(T), dtype=np.int64)
    n = len(A)
    if n < 2: return np.zeros(0, dtype=np.int64)
    hi = np.searchsorted(A, A + X - 1, 'right')
    lo = np.arange(n) + 1
    cnt = np.maximum(hi - lo, 0)
    if cnt.sum() == 0: return np.zeros(0, dtype=np.int64)
    ii = np.repeat(np.arange(n), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    jj = np.repeat(lo, cnt) + off
    return np.unique(A[jj] - A[ii])

class S1Searcher:
    """Constraints for S1 subset G = G(T) (max G < min T, T Sidon): S1 u T Sidon iff
      (i) S1 Sidon; (ii) D(S1) cap D(T) = empty; (iii) T cap (S1 + S1 - S1) = empty
    (S1 cap (T+T-T) = empty holds because S1 subset G).  Only t < 2X matter in (iii) (s1 + s2 - s3 < 2X).
    Greedy: forb[w] marks every w that can no longer be added (derivation in N18 s1)."""
    def __init__(self, T, G, X):
        self.X = X
        self.T = sorted(T)
        self.G = sorted(G)
        self.dts = small_diffs(self.T, X)                           # D(T) cap [1, X-1]
        self.T2 = np.array([t for t in self.T if t < 2 * X], dtype=np.int64)
        self.inG = np.zeros(X + 1, dtype=bool); self.inG[np.array(self.G, dtype=np.int64)] = True

    def _mark(self, forb, idx):
        idx = idx[(idx >= 1) & (idx <= self.X)]
        forb[idx] = True

    def greedy(self, order):
        X = self.X
        forb = ~self.inG
        forb[0] = True
        S1 = []; DS = []           # DS: list of differences of S1
        ordarr = np.asarray(order, dtype=np.int64)
        i = 0
        while i < len(ordarr):
            rest = np.flatnonzero(~forb[ordarr[i:]])
            if len(rest) == 0: break
            i += int(rest[0]); w = int(ordarr[i]); i += 1
            Sa = np.array(S1, dtype=np.int64)
            nd = np.abs(w - Sa)
            forb[w] = True
            self._mark(forb, w + self.dts); self._mark(forb, w - self.dts)          # cross differences
            Dn = np.concatenate([np.array(DS, dtype=np.int64), nd])
            self._mark(forb, w + Dn); self._mark(forb, w - Dn)                      # w' - w in D(S1')
            if len(Sa):
                self._mark(forb, (Sa[:, None] + nd[None, :]).ravel())               # w' - s in new diffs
                self._mark(forb, (Sa[:, None] - nd[None, :]).ravel())
                sm = w + Sa; self._mark(forb, sm[sm % 2 == 0] // 2)                 # 2w' = w + s
            if len(self.T2):
                S1x = np.append(Sa, w)
                sm = w + self.T2; self._mark(forb, sm[sm % 2 == 0] // 2)            # 2w' = w + t
                if len(Sa):
                    self._mark(forb, (self.T2[:, None] + w - Sa[None, :]).ravel())  # w' = t + w - a
                    self._mark(forb, (self.T2[:, None] + Sa[None, :] - w).ravel())  # w' = t + b - w
                self._mark(forb, (w + S1x[None, :] - self.T2[:, None]).ravel())     # w' = w + s - t
            S1.append(w); DS.extend(nd.tolist())
        return sorted(S1)

    def best_greedy(self, runs, rng, first=None):
        best, src = [], None
        if first is not None:
            fs = set(first)
            order = list(first) + [g for g in self.G if g not in fs]
            best = self.greedy(order); src = 'U-first'
        for r in range(runs):
            order = list(self.G); rng.shuffle(order)
            S = self.greedy(order)
            if len(S) > len(best): best, src = S, 'random'
        return best, src

    def exact(self, node_limit=4 * 10 ** 5, lower=()):
        """exact maximum by branch and bound over the constraints of m5_common.s1_constraints (complete for
        max S1 < min T; self-tested there).  Returns (S1, exact_flag)."""
        G = self.G; n = len(G)
        pairs, trip, quads = mc.s1_constraints(self.T, G, max_G=max(200, n))
        idx = {g: i for i, g in enumerate(G)}
        pm = [0] * n
        for a, b in pairs:
            pm[idx[a]] |= 1 << idx[b]; pm[idx[b]] |= 1 << idx[a]
        tm = {}
        for tr in trip:
            a, b, c = (idx[x] for x in tr)
            for (x, y, z) in ((a, b, c), (a, c, b), (b, c, a)):
                key = (min(x, y), max(x, y)); tm[key] = tm.get(key, 0) | (1 << z)
        qm = {}
        for qd in quads:
            ii = [idx[x] for x in qd]
            for k in range(4):
                rest = tuple(sorted(ii[:k] + ii[k + 1:])); qm[rest] = qm.get(rest, 0) | (1 << ii[k])
        ub_s = sidon_ub(self.X)
        best = [len(lower), [idx[x] for x in lower]]
        nodes = [0]
        class Lim(Exception): pass
        def rec(chosen, P):
            nodes[0] += 1
            if nodes[0] > node_limit: raise Lim
            if min(len(chosen) + bin(P).count('1'), ub_s) <= best[0] or len(chosen) >= ub_s:
                if len(chosen) > best[0]: best[0], best[1] = len(chosen), list(chosen)
                return
            if P == 0:
                if len(chosen) > best[0]: best[0], best[1] = len(chosen), list(chosen)
                return
            v = (P & -P).bit_length() - 1
            # include v
            Q = P & ~(1 << v) & ~pm[v]
            for a in chosen:
                Q &= ~tm.get((min(a, v), max(a, v)), 0)
            for x in range(len(chosen)):
                for y in range(x + 1, len(chosen)):
                    key = tuple(sorted((chosen[x], chosen[y], v)))
                    Q &= ~qm.get(key, 0)
            chosen.append(v); rec(chosen, Q); chosen.pop()
            rec(chosen, P & ~(1 << v))
        try:
            rec([], (1 << n) - 1); ex = True
        except Lim:
            ex = False
        return sorted(G[i] for i in best[1]), ex

def structured_seeds(G, X, rng, per_k=4):
    """backbones for the greedy when G is large: k * (Singer image mod m1 <= (X - r)/k) + r, for k = 1, 2, 3 and
    the residue r mod k holding most of G (dilations and translates of Sidon sets are Sidon)."""
    out = []
    Gs = set(G)
    for k in (1, 2, 3):
        r = max(range(k), key=lambda c: (sum(1 for g in G if g % k == c % k), -c)) if k > 1 else 0
        r0 = r if r > 0 else k                 # smallest element of [1, X] in the class r mod k
        L = (X - r0) // k + 1                  # elements r0 + k*j, j = 0..L-1, lie in [1, X]
        q = q_singer_max(L) if L >= 7 else None
        if not q: continue
        m = q * q + q + 1; D = mc.singer(q)
        for _ in range(per_k):
            u = mc.random_unit(m, rng); t = rng.randrange(m)
            S0 = [r0 + k * (e - 1) for e in mc.image(D, m, u, t)]
            out.append(('k=%d' % k, [s for s in S0 if s in Gs]))
    return out

def best_S1(T, G, X, U_low, rng, runs=50, structured=True):
    """returns (S1, method, exact_flag, source)"""
    srch = S1Searcher(T, G, X)
    S_g, src = srch.best_greedy(runs, rng, first=[u for u in U_low if u in set(G)])
    if len(G) <= 60:
        S_e, ex = srch.exact(lower=S_g)
        if ex: return S_e, 'exact', 1, 'bnb'
        return (S_e if len(S_e) > len(S_g) else S_g), 'bnb-timeout', 0, src
    nst = 0
    if structured:
        for nm, S0 in structured_seeds(G, X, rng):
            rng.shuffle(S0); s0 = set(S0)
            rest = [g for g in G if g not in s0]; rng.shuffle(rest)
            S = srch.greedy(S0 + rest); nst += 1
            if len(S) > len(S_g): S_g, src = S, 'struct ' + nm
    return S_g, 'greedy%d+%ds' % (runs + 1, nst), 0, src

# ------------------------------------------------------------------ classes
def build_classes(X, beta, Y):
    """list of (cls, img, U (sorted, in [1, Y]), params string)"""
    out = []
    bkey = int(Fraction(beta) * 100)
    def rng_for(cid, k): return random.Random(1000003 * X + 101 * bkey + 7919 * cid + k)
    # Singer, largest modulus <= Y
    q = q_singer_max(Y); m = q * q + q + 1; D = mc.singer(q)
    for k in range(3):
        r = rng_for(1, k); u = mc.random_unit(m, r); t = r.randrange(m)
        out.append(('singer_max', k, mc.image(D, m, u, t), 'q=%d m=%d u=%d t=%d' % (q, m, u, t)))
    q = q_singer_half(Y); m = q * q + q + 1
    if m <= Y:
        D = mc.singer(q)
        for k in range(3):
            r = rng_for(2, k); u = mc.random_unit(m, r); t = r.randrange(m)
            out.append(('singer_half', k, mc.image(D, m, u, t), 'q=%d m=%d u=%d t=%d' % (q, m, u, t)))
    q = q_bose(Y); m = q * q - 1; D = mc.bose(q)
    r = rng_for(3, 0); u = mc.random_unit(m, r); t = r.randrange(m)
    out.append(('bose', 0, mc.image(D, m, u, t), 'q=%d m=%d u=%d t=%d' % (q, m, u, t)))
    p = p_ruzsa(Y); m = p * (p - 1); D = mc.ruzsa(p)
    r = rng_for(4, 0); u = mc.random_unit(m, r); t = r.randrange(m)
    out.append(('ruzsa', 0, mc.image(D, m, u, t), 'p=%d m=%d u=%d t=%d' % (p, m, u, t)))
    p = p_et(Y); E0 = mc.erdos_turan(p)
    r = rng_for(5, 0); s = 1 + r.randrange(Y - (2 * p * p - p) + 1)
    out.append(('erdos_turan', 0, sorted(e + s for e in E0), 'p=%d shift=%d' % (p, s)))
    out.append(('mian_chowla', 0, mian_chowla_fast(Y), 'prefix N=%d' % Y))
    r = rng_for(7, 0)
    out.append(('random_greedy', 0, mc.random_greedy_sidon(1, Y, r, max_fail=3000), 'max_fail=3000'))
    for c in out:
        assert c[2][0] >= 1 and c[2][-1] <= Y, c[0]
    return out

def variants(Tfull, X, Y, rng):
    out = [('base', Tfull)]
    for p, nm in ((Fraction(3, 4), 'keep0.75'), (Fraction(1, 2), 'keep0.5'), (Fraction(1, 4), 'keep0.25')):
        out.append((nm, [t for t in Tfull if rng.random() < p]))
    out.append(('top_half', [t for t in Tfull if 2 * t > Y]))
    out.append(('top_half+X', [t for t in Tfull if 2 * t > Y + 2 * X]))
    out.append(('top_2/3', [t for t in Tfull if 3 * t > Y]))
    out.append(('odd', [t for t in Tfull if t % 2 == 1]))
    cnt = [sum(1 for t in Tfull if t % 3 == r) for r in range(3)]
    r3 = max(range(3), key=lambda r: (cnt[r], -r))
    out.append(('mod3=%d' % r3, [t for t in Tfull if t % 3 == r3]))
    return out

FIELDS = ['X', 'beta', 'Y', 'cls', 'img', 'params', 'variant', 'T_size', 'd2', 'tau', 'W8_abs', 'W8_cs', 'rho', 'mean_mu',
          'U_le_X', 'G_size', 'G_minus_U', 'G_sub_U', 'S1_max', 'S1_method', 'S1_exact', 'S1_source', 'ub_G', 'ub_sidon',
          'GmU_over_sqrtX', 'S1_over_sqrtX', 'check', 'secs']

def census_X(X, log=print):
    t_all = time.perf_counter()
    rows, vrecs = [], []
    for beta in BETAS:
        Y = round_pow(X, Fraction(beta))
        if Y > YMAX:
            log('skip X=%d beta=%s (Y=%d > 10^7)' % (X, beta, Y)); continue
        t0 = time.perf_counter()
        classes = build_classes(X, beta, Y)
        log('X=%d beta=%s Y=%d classes built %.1fs' % (X, beta, Y, time.perf_counter() - t0))
        for (cls, img, U, params) in classes:
            Ulow = [u for u in U if u <= X]
            Tfull = [u for u in U if u > X]
            rngv = random.Random(7 * X + 13 * img + len(cls) * 1009 + int(Fraction(beta) * 1000))
            for (vn, T) in variants(Tfull, X, Y, rngv):
                t1 = time.perf_counter()
                if len(T) == 0:
                    G = list(range(1, X + 1)); mean_mu = 0.0
                else:
                    Dm = mc.diff_mask(T)
                    mu = mc.mu_of_T(T, X, Dm)
                    G = (np.flatnonzero(mu == 0) + 1).tolist(); mean_mu = float(mu.mean())
                Us = set(Ulow)
                GmU = sum(1 for g in G if g not in Us)
                W8a, W8c, _ = profile_stats(T, X, Y)
                S1, meth, ex, src = best_S1(T, G, X, Ulow, random.Random(99 + X + img), runs=50)
                ok = mc.is_sidon_np(sorted(S1 + T)) and set(S1) <= set(G)
                tau = Fraction(sum(1 for t in T if 2 * t > Y), len(T)) if T else Fraction(0)
                row = dict(X=X, beta=beta, Y=Y, cls=cls, img=img, params=params, variant=vn, T_size=len(T),
                           d2=round(len(T) / math.sqrt(Y), 4), tau=str(tau), W8_abs=round(W8a, 4), W8_cs=round(W8c, 4),
                           rho=round(len(T) ** 3 / (2 * Y), 2), mean_mu=round(mean_mu, 2), U_le_X=len(Ulow),
                           G_size=len(G), G_minus_U=GmU, G_sub_U=int(GmU == 0), S1_max=len(S1), S1_method=meth,
                           S1_exact=ex, S1_source=src, ub_G=len(G), ub_sidon=sidon_ub(X),
                           GmU_over_sqrtX=round(GmU / math.sqrt(X), 4), S1_over_sqrtX=round(len(S1) / math.sqrt(X), 4),
                           check=int(ok), secs=round(time.perf_counter() - t1, 2))
                rows.append(row)
                if not ok: log('!!! CHECK FAILED', row)
                vrecs.append((row, dict(name='B1 X=%d b=%s %s#%d %s' % (X, beta, cls, img, vn), X=X, Y=Y, S1=S1, T=T, G=G,
                                  claims=dict(S1_size=len(S1), T_size=len(T), tau=str(tau)))))
            log('  %s#%d done (%s) %.1fs' % (cls, img, params, time.perf_counter() - t0))
    with open(os.path.join(DATA, 'm5_census_X%d.csv' % X), 'w', newline='', encoding='utf8') as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS); wr.writeheader()
        for r in rows: wr.writerow(r)
    # verification records: all records for X <= 300; for X >= 1000, per (beta, class, image) the base variant, the
    # variant with the largest max S1 and the variant with the largest |G \ U|.  One file per (X, beta).
    from collections import defaultdict
    byb = defaultdict(list)
    for row, rec in vrecs: byb[row['beta']].append((row, rec))
    for beta, L in byb.items():
        if X <= 300: sel = [rec for row, rec in L]
        else:
            grp = defaultdict(list)
            for row, rec in L: grp[(row['cls'], row['img'])].append((row, rec))
            sel = []
            for k, G_ in grp.items():
                pick = {id(G_[0][1]): G_[0][1]}
                a = max(G_, key=lambda z: z[0]['S1_max']); pick[id(a[1])] = a[1]
                b_ = max(G_, key=lambda z: z[0]['G_minus_U']); pick[id(b_[1])] = b_[1]
                sel += list(pick.values())
        with open(os.path.join(DATA, 'm5_census_verify_X%d_b%s.json' % (X, beta)), 'w', encoding='utf8') as fh:
            json.dump(sel, fh)
    log('X=%d total %.1fs' % (X, time.perf_counter() - t_all))

def census_summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, 'm5_census_X*.csv'))):
        rows += list(csv.DictReader(open(f, encoding='utf8')))
    rows.sort(key=lambda r: (int(r['X']), float(r['beta']), r['cls'], int(r['img']), r['variant']))
    with open(os.path.join(DATA, 'm5_census.csv'), 'w', newline='', encoding='utf8') as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS); wr.writeheader()
        for r in rows: wr.writerow(r)
    from collections import defaultdict
    grp = defaultdict(list)
    for r in rows:
        v = r['variant'] if not r['variant'].startswith('mod3') else 'mod3'
        grp[(r['cls'], v, r['beta'])].append(r)
    Xs = sorted({int(r['X']) for r in rows})
    out = []
    out.append('M5 B1 census summary (data/m5_census.csv, %d instances). Per (class, variant, beta), for each X:' % len(rows))
    out.append('  a/b/c/d = mean over images of |G\\U|/sqrt X, max S1/sqrt X, W_8(abs), d2 = |T|/sqrt Y; e = all S1 exact.')
    out.append('  (W_8(cs) is in the csv; it differs from W_8(abs) only when X/Y is not small.)')
    out.append('  max S1 = exact branch and bound if |G| <= 60, else best of 51 greedy runs + 12 structured-backbone runs (lower bound).')
    out.append('  Images per cell: singer_max, singer_half 3; others 1.')
    order_v = ['base', 'keep0.75', 'keep0.5', 'keep0.25', 'top_2/3', 'top_half', 'top_half+X', 'odd', 'mod3']
    for cls in ['singer_max', 'singer_half', 'bose', 'ruzsa', 'erdos_turan', 'mian_chowla', 'random_greedy']:
        out.append('')
        out.append('=== class %s ===' % cls)
        for v in order_v:
            for beta in BETAS:
                L = grp.get((cls, v, beta))
                if not L: continue
                cells = []
                for X in Xs:
                    R = [r for r in L if int(r['X']) == X]
                    if not R: cells.append('%5d: -' % X); continue
                    f = lambda k: sum(float(r[k]) for r in R) / len(R)
                    e = 'e' if all(r['S1_exact'] == '1' for r in R) else ' '
                    cells.append('%5d: %.3f/%.3f/%.2f/%.2f%s' % (X, f('GmU_over_sqrtX'), f('S1_over_sqrtX'), f('W8_abs'), f('d2'), e))
                out.append('%-11s b=%-4s %s' % (v, beta, '  '.join(cells)))
    open(os.path.join(DATA, 'm5_census_summary.txt'), 'w', encoding='utf8').write('\n'.join(out) + '\n')
    print('\n'.join(out[:60]))

# ------------------------------------------------------------------ B2: incremental representation counts
class RepState:
    """T subset of a Sidon set V (so T stays Sidon), min T > X.  r[v] (v in [1, X]) = number of
    (multiset {t1, t2}, t3) with t1 + t2 - t3 = v, t3 not in {t1, t2}.  G(T) = {v : r[v] = 0}
    (T u {v} Sidon iff no v + t3 = t1 + t2; 2v < 2 min T excludes the other relation types)."""
    def __init__(self, T, X):
        self.X = X
        self.A = np.zeros(0, dtype=np.int64)
        self.r = np.zeros(X + 1, dtype=np.int64)
        for x in sorted(T):          # build by adding one at a time
            self._apply_add(x)

    def _contrib(self, x, A):
        """v-values of the triples that contain x, w.r.t. the set A u {x} (x not in A)"""
        X = self.X
        parts = []
        n = len(A)
        if n:
            # (a) t3 = x: v = t1 + t2 - x, t1 <= t2 in A, t1 + t2 in [x+1, x+X]
            lo = np.searchsorted(A, x + 1 - A, 'left'); hi = np.searchsorted(A, x + X - A, 'right')
            lo = np.maximum(lo, np.arange(n))
            cnt = np.maximum(hi - lo, 0)
            if cnt.sum():
                ii = np.repeat(np.arange(n), cnt)
                off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                jj = np.repeat(lo, cnt) + off
                parts.append(A[ii] + A[jj] - x)
            # (b1) t1 = t2 = x: v = 2x - t3, t3 in A cap [2x - X, 2x - 1]
            l2 = np.searchsorted(A, 2 * x - X, 'left'); h2 = np.searchsorted(A, 2 * x - 1, 'right')
            if h2 > l2: parts.append(2 * x - A[l2:h2])
            # (b2) t1 = x, t2 in A, t3 in A: t3 - t2 in [x - X, x - 1]
            lo = np.searchsorted(A, A + x - X, 'left'); hi = np.searchsorted(A, A + x - 1, 'right')
            cnt = np.maximum(hi - lo, 0)
            if cnt.sum():
                ii = np.repeat(np.arange(n), cnt)
                off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                jj = np.repeat(lo, cnt) + off
                parts.append(x + A[ii] - A[jj])
        if not parts: return np.zeros(0, dtype=np.int64)
        v = np.concatenate(parts)
        assert v.min() >= 1 and v.max() <= X
        return v

    def _apply_add(self, x):
        v = self._contrib(x, self.A)
        np.add.at(self.r, v, 1)
        self.A = np.insert(self.A, np.searchsorted(self.A, x), x)

    def _apply_remove(self, x):
        i = int(np.searchsorted(self.A, x)); assert self.A[i] == x
        self.A = np.delete(self.A, i)
        v = self._contrib(x, self.A)
        np.add.at(self.r, v, -1)

    def G(self):
        return (np.flatnonzero(self.r[1:] == 0) + 1).tolist()

def _selftest():
    rng = random.Random(5)
    # round_pow / ceil_pow
    for X in (100, 133, 300, 1000, 3000, 10000, 10303):
        for b in ('1.25', '1.5', '1.75', '2', '2.25', '2.5', '3'):
            N = round_pow(X, Fraction(b)); f = Fraction(b)
            assert Fraction(2 * N - 1, 2) ** f.denominator <= X ** f.numerator < Fraction(2 * N + 1, 2) ** f.denominator
            C = ceil_pow(X, f)
            assert (C - 1) ** f.denominator < X ** f.numerator <= C ** f.denominator
    print('round_pow / ceil_pow ok')
    assert mian_chowla_fast(5000) == mc.mian_chowla(5000)
    print('mian_chowla_fast ok (= m5_common.mian_chowla(5000))')
    assert all(sidon_ub(X) * (sidon_ub(X) - 1) // 2 <= X - 1 < (sidon_ub(X) + 1) * sidon_ub(X) // 2 for X in range(2, 500))
    # RepState against G_of_T, with random add/remove sequences
    for _ in range(60):
        X = rng.randint(5, 60); Y = rng.randint(3 * X, 3000)
        V = mc.random_greedy_sidon(X + 1, Y, rng, max_fail=200)
        T = rng.sample(V, max(1, len(V) // 2))
        st = RepState(T, X)
        assert st.G() == mc.G_of_T(sorted(T), X)
        cur = set(T)
        for _ in range(20):
            x = rng.choice(V)
            if x in cur:
                if len(cur) > 1: st._apply_remove(x); cur.discard(x)
            else:
                st._apply_add(x); cur.add(x)
            assert st.G() == mc.G_of_T(sorted(cur), X), 'RepState mismatch'
    print('RepState ok (60 random sequences)')
    # greedy S1 always compatible; exact = brute force on tiny cases
    from itertools import combinations
    for trial in range(150):
        X = rng.randint(6, 40); Y = rng.randint(X + 3, 600)
        T = mc.random_greedy_sidon(X + 1, Y, rng, max_fail=30, max_size=rng.randint(1, 8))
        G = mc.G_of_T(T, X)
        if len(G) > 13: G = sorted(rng.sample(G, 13))
        srch = S1Searcher(T, G, X)
        for _ in range(5):
            o = list(G); rng.shuffle(o)
            S = srch.greedy(o)
            assert mc.is_sidon_np(sorted(S + T)), (T, S)
            # maximality: no g in G \ S can be added
            for g in G:
                if g not in S: assert not mc.is_sidon_np(sorted(S + T + [g])), ('greedy not maximal', T, S, g)
        Se, ex = srch.exact()
        assert ex and mc.is_sidon_np(sorted(Se + T))
        bf = 0
        for k in range(len(G), 0, -1):
            if any(mc.is_sidon_np(sorted(list(c) + T)) for c in combinations(G, k)): bf = k; break
        assert len(Se) == bf, (T, G, Se, bf)
    print('S1Searcher greedy (compatible, maximal) and exact (= brute force) ok (150 cases)')

# ------------------------------------------------------------------ B2 adversarial local search
def b2(X, beta, secs_total, log=print):
    t_all = time.perf_counter()
    Y = round_pow(X, Fraction(beta))
    q = q_singer_max(Y); m = q * q + q + 1; D = mc.singer(q)
    r0 = random.Random(424242 + X + int(Fraction(beta) * 100))
    u = mc.random_unit(m, r0); tt = r0.randrange(m)
    U = mc.image(D, m, u, tt)
    Ulow = [x for x in U if x <= X]
    V = [x for x in U if x > X]
    # n_min = ceil(0.6 sqrt Y): smallest n with 25 n^2 >= 9 Y
    n_min = int(math.isqrt(9 * Y // 25));
    while 25 * n_min * n_min < 9 * Y: n_min += 1
    log('B2 X=%d beta=%s Y=%d q=%d m=%d u=%d t=%d |U cap [1,X]|=%d |V|=%d n_min=%d' % (X, beta, Y, q, m, u, tt, len(Ulow), len(V), n_min))
    top = lambda x: 2 * x > Y
    Vtop = [x for x in V if top(x)]; Vbot = [x for x in V if not top(x)]
    def feasible(n, ntop): return n >= n_min and 5 * ntop <= 3 * n
    results = []
    per = secs_total / 20.0
    for rs in range(20):
        rng = random.Random(1000 + rs)
        # initial T by strategy
        strat = rs % 5
        if strat == 0:      # random
            pool = V[:]; rng.shuffle(pool)
        elif strat == 1:    # odd first
            a = [x for x in V if x % 2]; b_ = [x for x in V if not x % 2]; rng.shuffle(a); rng.shuffle(b_); pool = a + b_
        elif strat == 2:    # top (Y/2 + X, Y] first, then the lowest elements
            a = [x for x in V if 2 * x > Y + 2 * X]; rng.shuffle(a); b_ = sorted(x for x in V if 2 * x <= Y + 2 * X); pool = a + b_
        elif strat == 3:    # one residue class mod 3 first
            rr = rng.randrange(3); a = [x for x in V if x % 3 == rr]; b_ = [x for x in V if x % 3 != rr]
            rng.shuffle(a); rng.shuffle(b_); pool = a + b_
        else:               # residue class mod 4 / mod 6 first
            mod = rng.choice((4, 6)); rr = rng.randrange(mod); a = [x for x in V if x % mod == rr]
            b_ = [x for x in V if x % mod != rr]; rng.shuffle(a); rng.shuffle(b_); pool = a + b_
        T = []; ntop = 0
        for x in pool:
            if len(T) >= n_min and 5 * ntop <= 3 * len(T): break
            if top(x) and 5 * (ntop + 1) > 3 * max(n_min, len(T) + 1):
                continue
            T.append(x); ntop += top(x)
        if not feasible(len(T), ntop):          # fill with bottom elements
            for x in pool:
                if x in T or top(x): continue
                T.append(x)
                if feasible(len(T), ntop): break
        assert feasible(len(T), ntop)
        st = RepState(T, X)
        inT = set(T)
        def evaluate(seed):
            G = st.G()
            s = S1Searcher(sorted(inT), G, X)
            rr = random.Random(seed)
            best = s.greedy([g for g in Ulow if g in set(G)] + [g for g in G if g not in set(Ulow)])
            for _ in range(2):
                o = G[:]; rr.shuffle(o); S = s.greedy(o)
                if len(S) > len(best): best = S
            # potential P = sum_v 2^(-r(v)) (search guide only; float, never used in a reported claim)
            P = float(np.ldexp(1.0, -np.minimum(st.r[1:], 60)).sum())
            return (len(best), len(G), P), best, G
        cur, curS, curG = evaluate(rs)
        bestT = (cur, sorted(inT), curS, curG)
        t_end = time.perf_counter() + per
        it = acc = 0
        while time.perf_counter() < t_end:
            it += 1
            n = len(inT); nt = sum(1 for x in inT if top(x))
            mv = rng.random()
            if mv < 0.3 and n > n_min:
                x = rng.choice(sorted(inT))
                if not feasible(n - 1, nt - top(x)): continue
                st._apply_remove(x); inT.discard(x); undo = ('add', x)
            elif mv < 0.5:
                y = rng.choice(V)
                if y in inT or not feasible(n + 1, nt + top(y)): continue
                st._apply_add(y); inT.add(y); undo = ('rem', y)
            else:
                x = rng.choice(sorted(inT)); y = rng.choice(V)
                if y in inT or not feasible(n, nt - top(x) + top(y)): continue
                st._apply_remove(x); st._apply_add(y); inT.discard(x); inT.add(y); undo = ('swap', x, y)
            val, S, G = evaluate(rs * 100003 + it)
            if val >= cur:
                if val > cur: acc += 1
                cur, curS, curG = val, S, G
                if val > bestT[0]: bestT = (val, sorted(inT), S, G)
            else:
                if undo[0] == 'add': st._apply_add(undo[1]); inT.add(undo[1])
                elif undo[0] == 'rem': st._apply_remove(undo[1]); inT.discard(undo[1])
                else:
                    st._apply_remove(undo[2]); st._apply_add(undo[1]); inT.discard(undo[2]); inT.add(undo[1])
        (val, Tb, Sb, Gb) = bestT
        S1f, meth, ex, src = best_S1(Tb, Gb, X, Ulow, random.Random(rs), runs=50)
        if len(Sb) > len(S1f): S1f, meth, ex = Sb, 'search', 0
        ok = mc.is_sidon_np(sorted(S1f + Tb)) and Gb == mc.G_of_T(Tb, X)
        nt = sum(1 for x in Tb if top(x))
        W8a, W8c, prof = profile_stats(Tb, X, Y)
        res = dict(restart=rs, strategy=strat, iters=it, improvements=acc, potential=val[2], T_size=len(Tb), tau='%d/%d' % (nt, len(Tb)),
                   d2=len(Tb) / math.sqrt(Y), W8_abs=W8a, W8_cs=W8c, G_size=len(Gb), S1=len(S1f), S1_method=meth,
                   S1_exact=ex, S1_over_sqrtX=len(S1f) / math.sqrt(X), check=int(ok), T=Tb, S1sets=S1f, G=Gb, profile=prof)
        results.append(res)
        log('  restart %2d strat %d iters %5d impr %3d |T|=%d tau=%d/%d |G|=%d S1=%d (%s) W8=%.3f/%.3f ok=%s'
            % (rs, strat, it, acc, len(Tb), nt, len(Tb), len(Gb), len(S1f), meth, W8a, W8c, ok))
    best = max(results, key=lambda r: (r['S1'], r['G_size']))
    # baseline: full T = U cap (X, Y]
    Gfull = mc.G_of_T(V, X)
    S1full, mfull, exfull, _ = best_S1(V, Gfull, X, Ulow, random.Random(1), runs=50)
    lines = []
    lines.append('B2 adversarial T: X=%d beta=%s Y=%d; U = Singer image q=%d m=%d u=%d t=%d; |U cap [1,X]| = %d; |U cap (X,Y]| = %d'
                 % (X, beta, Y, q, m, u, tt, len(Ulow), len(V)))
    lines.append('constraints: |T| >= n_min = %d (= ceil(0.6 sqrt Y)), tau <= 0.6; 20 restarts (seeds 1000..1019), %.0f s each'
                 % (n_min, per))
    lines.append('search objective (lexicographic): (greedy S1 size [3 runs], |G(T)|, P = sum_v 2^(-r(v))); moves drop/add/swap,'
                 ' accepted if the objective does not decrease')
    lines.append('baseline T = U cap (X,Y] (|T|=%d): |G|=%d, max S1=%d (%s), S1/sqrtX=%.4f'
                 % (len(V), len(Gfull), len(S1full), mfull, len(S1full) / math.sqrt(X)))
    for r in results:
        lines.append('restart %2d strat %d: |T|=%d tau=%s d2=%.4f W8abs=%.4f W8cs=%.4f |G|=%d S1=%d (%s) S1/sqrtX=%.4f check=%d iters=%d impr=%d P=%.3f'
                     % (r['restart'], r['strategy'], r['T_size'], r['tau'], r['d2'], r['W8_abs'], r['W8_cs'], r['G_size'],
                        r['S1'], r['S1_method'], r['S1_over_sqrtX'], r['check'], r['iters'], r['improvements'], r['potential']))
    Tb = best['T']
    lines.append('')
    lines.append('BEST: restart %d: |T|=%d tau=%s d2=%.4f W8abs=%.4f W8cs=%.4f |G|=%d S1=%d (%s) S1/sqrtX=%.4f'
                 % (best['restart'], best['T_size'], best['tau'], best['d2'], best['W8_abs'], best['W8_cs'], best['G_size'],
                    best['S1'], best['S1_method'], best['S1_over_sqrtX']))
    lines.append('block profile of best T (8 blocks of (X,Y]): ' + ' '.join('%.3f' % p for p in best['profile']))
    for mod in range(2, 13):
        hT = [sum(1 for x in Tb if x % mod == r) for r in range(mod)]
        hV = [sum(1 for x in V if x % mod == r) for r in range(mod)]
        hS = [sum(1 for x in best['S1sets'] if x % mod == r) for r in range(mod)]
        hG = [sum(1 for x in best['G'] if x % mod == r) for r in range(mod)]
        lines.append('mod %2d: T %s | V %s | G %s | S1 %s' % (mod, hT, hV, hG, hS))
    lines.append('G (best) = %s' % best['G'][:200])
    lines.append('S1 (best) = %s' % best['S1sets'])
    lines.append('total %.1f s' % (time.perf_counter() - t_all))
    tag = 'X%d_b%s' % (X, beta)
    open(os.path.join(DATA, 'm5_census_b2_%s.txt' % tag), 'w', encoding='utf8').write('\n'.join(lines) + '\n')
    vr = [dict(name='B2 %s best restart %d' % (tag, best['restart']), X=X, Y=Y, S1=best['S1sets'], T=Tb, G=best['G'],
               claims=dict(S1_size=best['S1'], T_size=best['T_size'], tau=best['tau'])),
          dict(name='B2 %s baseline full T' % tag, X=X, Y=Y, S1=S1full, T=V, G=Gfull,
               claims=dict(S1_size=len(S1full), T_size=len(V)))]
    json.dump(vr, open(os.path.join(DATA, 'm5_census_b2_%s.json' % tag), 'w', encoding='utf8'))
    print('\n'.join(lines[:3] + lines[-20:]))

# ------------------------------------------------------------------ B3a: single Singer image baseline
def primes_near(qs, k=6):
    c = []
    lo = max(2, int(qs)); hi = lo + 1
    while len(c) < 4 * k:
        if lo >= 2 and mc.is_prime(lo): c.append(lo)
        if mc.is_prime(hi): c.append(hi)
        lo -= 1; hi += 1
    c = sorted(set(c), key=lambda p: (abs(p - qs), p))[:k]
    return sorted(c)

def b3a_point(X, beta, nU=60, scan=True):
    Y = round_pow(X, Fraction(beta))
    ms = X ** ((1 + float(Fraction(beta))) / 2)
    qs = (-1 + math.sqrt(4 * ms - 3)) / 2
    Q = primes_near(qs, 6)
    rng = random.Random(777 + X * 31 + int(Fraction(beta) * 100))
    best_s = (Fraction(-1), None); best_f = (Fraction(-1), None)
    for q in Q:
        D = mc.singer(q); m = q * q + q + 1
        Da = np.array(D, dtype=np.int64)
        for k in range(nU):
            u = mc.random_unit(m, rng); t = rng.randrange(m)
            E = ((u * Da + t) % m) + 1
            a = int((E <= X).sum()); b = int((E <= Y).sum())
            v = min(Fraction(a * a, X), Fraction(b * b, Y))
            if v > best_s[0]: best_s = (v, (q, m, u, t, a, b))
            if scan:
                # all t at once: E_t = ((P + t) mod m) + 1;  a(t) = #{p : (p + t) mod m < X}
                P = (u * Da) % m
                cnt = np.zeros(m, dtype=np.int64); np.add.at(cnt, P, 1)
                c2 = np.concatenate([cnt, cnt]); cs = np.concatenate([[0], np.cumsum(c2)])
                tt_ = np.arange(m)
                def win(L):
                    if L >= m: return np.full(m, q + 1, dtype=np.int64)
                    st_ = (m - tt_) % m           # p + t in [0, L) mod m  <=> p in [m - t, m - t + L) mod m
                    return cs[st_ + L] - cs[st_]
                A_ = win(X); B_ = win(Y)
                # exact maximisation of min(a^2/X, b^2/Y): compare a^2 Y vs b^2 X with integers
                lhs = A_ * A_ * Y; rhs = B_ * B_ * X        # < 2^63: a,b <= q+1 <= 1e4, X,Y <= 1e8 -> 1e16
                mn_num = np.where(lhs <= rhs, A_ * A_, B_ * B_)
                # value = mn_num / (X if lhs<=rhs else Y); compare exactly via Fractions on the top candidates
                vals = np.where(lhs <= rhs, A_ * A_ * Y, B_ * B_ * X)   # = value * X * Y, integer
                j = int(np.argmax(vals))
                v2 = Fraction(int(vals[j]), X * Y)
                if v2 > best_f[0]: best_f = (v2, (q, m, u, j, int(A_[j]), int(B_[j])))
    return Y, Q, best_s, best_f

def b3a():
    pts = []
    for beta in ('1.25', '1.5', '1.75'):
        for X in (133, 1000, 10303): pts.append((X, beta))
    M4 = {'1.25': (133, 307, 553, 993, 1893, 3541, 6321, 10303), '1.5': (133, 307, 553, 993, 1893, 3541, 6321, 10303),
          '1.75': (133, 307, 553, 993, 1893, 3541, 6321), '2': (133, 307, 553, 993, 1893, 3541), '2.25': (133, 307, 553, 993, 1893)}
    for beta, xs in M4.items():
        for X in xs:
            if (X, beta) not in pts: pts.append((X, beta))
    for beta in ('2', '2.5', '3'):
        for X in (100, 300, 1000, 3000, 10000):
            if round_pow(X, Fraction(beta)) <= YMAX and (X, beta) not in pts: pts.append((X, beta))
    fields = ['X', 'beta', 'Y', 'primes', 'sampled_min_d', 'sampled_q', 'sampled_u', 'sampled_t', 'sampled_a', 'sampled_b',
              'scan_min_d', 'scan_q', 'scan_u', 'scan_t', 'scan_a', 'scan_b', 'scan_min_d2_exact']
    recs = []
    with open(os.path.join(DATA, 'm5_baselines_a.csv'), 'w', newline='', encoding='utf8') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
        for (X, beta) in pts:
            t0 = time.perf_counter()
            Y, Q, bs, bf = b3a_point(X, beta)
            (vs, (q, m, u, t, a, b)) = bs
            (vf, (q2, m2, u2, t2, a2, b2)) = bf
            row = dict(X=X, beta=beta, Y=Y, primes=' '.join(map(str, Q)), sampled_min_d=round(math.sqrt(vs), 4), sampled_q=q,
                       sampled_u=u, sampled_t=t, sampled_a=a, sampled_b=b, scan_min_d=round(math.sqrt(vf), 4), scan_q=q2,
                       scan_u=u2, scan_t=t2, scan_a=a2, scan_b=b2, scan_min_d2_exact=str(vf))
            wr.writerow(row); fh.flush()
            D = mc.singer(q2); E = mc.image(D, m2, u2, t2)
            S = [e for e in E if e <= Y]
            assert sum(1 for e in S if e <= X) == a2 and len(S) == b2
            recs.append(dict(name='B3a X=%d b=%s scan best q=%d u=%d t=%d' % (X, beta, q2, u2, t2), X=X, Y=Y,
                             S1=[e for e in S if e <= X], T=[e for e in S if e > X],
                             claims=dict(S1_size=a2, T_size=b2 - a2)))
            print('X=%5d beta=%-4s Y=%8d primes %s sampled %.4f (q=%d) scan %.4f (q=%d u=%d t=%d) %.1fs'
                  % (X, beta, Y, Q, math.sqrt(vs), q, math.sqrt(vf), q2, u2, t2, time.perf_counter() - t0))
    json.dump(recs, open(os.path.join(DATA, 'm5_baselines_a_verify.json'), 'w', encoding='utf8'))

# ------------------------------------------------------------------ B3c: beta >= 2 splice
def mis_greedy_conflicts(T0, DS1set, rng, tries=20):
    """max independent set (heuristic) of the graph on T0 with edges t' - t in D(S1)"""
    T0 = sorted(T0); Ts = set(T0)
    adj = {t: set() for t in T0}
    for t in T0:
        for d in DS1set:
            if t + d in Ts: adj[t].add(t + d); adj[t + d].add(t)
    best = None
    for k in range(tries):
        alive = set(T0); deg = {t: len(adj[t]) for t in T0}; chosen = []
        order = sorted(T0, key=lambda t: (deg[t], rng.random()))
        # min-degree greedy (static order refreshed lazily)
        import heapq
        h = [(deg[t], rng.random(), t) for t in T0]; heapq.heapify(h)
        cd = dict(deg)
        while h:
            d, _, t = heapq.heappop(h)
            if t not in alive or d != cd[t]: continue
            chosen.append(t); alive.discard(t)
            for w in adj[t]:
                if w in alive:
                    alive.discard(w)
                    for z in adj[w]:
                        if z in alive: cd[z] -= 1; heapq.heappush(h, (cd[z], rng.random(), z))
        if best is None or len(chosen) > len(best): best = chosen
    nedges = sum(len(a) for a in adj.values()) // 2
    return sorted(best), nedges

def b3c(thin=False):
    """thin=False: S1 = a full Singer image (brief); thin=True: also Beatty-thinned S1 (fractions 0.85, 0.7, 0.55),
    the best kept (data/m5_baselines_cthin.*)."""
    fracs = (Fraction(1), Fraction(17, 20), Fraction(7, 10), Fraction(11, 20)) if thin else (Fraction(1),)
    suf = 'cthin' if thin else 'c'
    pts = []
    for beta in ('2', '2.25'):
        for X in (133, 307, 553, 993, 1893, 3541):
            if beta == '2.25' and X > 1893: continue
            pts.append((X, beta))
    for beta in ('2', '2.5', '3'):
        for X in (100, 300, 1000, 3000, 10000):
            if round_pow(X, Fraction(beta)) <= YMAX and (X, beta) not in pts: pts.append((X, beta))
    fields = ['X', 'beta', 'Y', 'S1_q', 'S1_frac', 'S1_size', 'block', 'block_q', 'block_m', 'T0_size', 'conflict_edges', 'T_size',
              'S_Y', 'd1', 'd2', 'min_d', 'min_d2_exact', 'check']
    recs = []
    with open(os.path.join(DATA, 'm5_baselines_%s.csv' % suf), 'w', newline='', encoding='utf8') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
        for (X, beta) in pts:
            t0 = time.perf_counter()
            Y = round_pow(X, Fraction(beta))
            rng = random.Random(55 + X + int(Fraction(beta) * 100))
            q1 = q_singer_max(X); m1 = q1 * q1 + q1 + 1; D1 = mc.singer(q1)
            # the block must lie in (Y/2 + X, Y]: modulus <= Y - floor(Y/2) - X
            L = Y - Y // 2 - X
            best = None
            for kind in ('singer', 'bose'):
                if kind == 'singer':
                    q2 = q_singer_max(L); m2 = q2 * q2 + q2 + 1; D2 = mc.singer(q2)
                else:
                    q2 = q_bose(L); m2 = q2 * q2 - 1; D2 = mc.bose(q2)
                for k in range(3):
                    u1 = mc.random_unit(m1, rng); t1 = rng.randrange(m1)
                    S1full = mc.image(D1, m1, u1, t1)
                    u2 = mc.random_unit(m2, rng); t2 = rng.randrange(m2)
                    T0 = [e + (Y - m2) for e in mc.image(D2, m2, u2, t2)]
                    assert 2 * T0[0] > Y + 2 * X and T0[-1] <= Y
                    for f in fracs:
                        S1 = [S1full[i] for i in range(len(S1full)) if ((i + 1) * f).__floor__() > (i * f).__floor__()]
                        DS1 = {b - a for i, a in enumerate(S1) for b in S1[i + 1:]}
                        T, ne = mis_greedy_conflicts(T0, DS1, rng, tries=5)
                        val = min(Fraction(len(S1) ** 2, X), Fraction((len(S1) + len(T)) ** 2, Y))
                        if best is None or val > best[0]:
                            best = (val, kind, q2, m2, S1, T0, T, ne, q1, f)
            val, kind, q2, m2, S1, T0, T, ne, q1, f = best
            ok = mc.is_sidon_np(sorted(S1 + T))
            row = dict(X=X, beta=beta, Y=Y, S1_q=q1, S1_frac=str(f), S1_size=len(S1), block=kind, block_q=q2, block_m=m2, T0_size=len(T0),
                       conflict_edges=ne, T_size=len(T), S_Y=len(S1) + len(T), d1=round(len(S1) / math.sqrt(X), 4),
                       d2=round((len(S1) + len(T)) / math.sqrt(Y), 4), min_d=round(math.sqrt(val), 4),
                       min_d2_exact=str(val), check=int(ok))
            wr.writerow(row); fh.flush()
            recs.append(dict(name='B3%s X=%d b=%s' % (suf, X, beta), X=X, Y=Y, S1=S1, T=T,
                             claims=dict(S1_size=len(S1), T_size=len(T))))
            print('X=%5d beta=%-4s Y=%8d S1=%d (q=%d) block %s q=%d |T0|=%d edges=%d |T|=%d d1=%.4f d2=%.4f min=%.4f ok=%s %.1fs'
                  % (X, beta, Y, len(S1), q1, kind, q2, len(T0), ne, len(T), len(S1) / math.sqrt(X),
                     (len(S1) + len(T)) / math.sqrt(Y), math.sqrt(val), ok, time.perf_counter() - t0))
    json.dump(recs, open(os.path.join(DATA, 'm5_baselines_%s_verify.json' % suf), 'w', encoding='utf8'))

def b3table():
    A = {(r['X'], r['beta']): r for r in csv.DictReader(open(os.path.join(DATA, 'm5_baselines_a.csv'), encoding='utf8'))}
    pb = os.path.join(DATA, 'm5_baselines_b.csv')
    B = {}
    if os.path.exists(pb):
        for r in csv.DictReader(open(pb, encoding='utf8')):
            B[(r['X'], r['beta'].rstrip('0').rstrip('.') if '.' in r['beta'] else r['beta'])] = r
    C = {(r['X'], r['beta']): r for r in csv.DictReader(open(os.path.join(DATA, 'm5_baselines_c.csv'), encoding='utf8'))}
    pc2 = os.path.join(DATA, 'm5_baselines_cthin.csv')
    C2 = {(r['X'], r['beta']): r for r in csv.DictReader(open(pc2, encoding='utf8'))} if os.path.exists(pc2) else {}
    keys = sorted(set(A) | set(B) | set(C), key=lambda k: (float(k[1]), int(k[0])))
    out = ['B3 baselines for m_beta(X), direct formulation: best min(d1, d2) found (d1 = S[X]/sqrt X, d2 = S[Y]/sqrt Y,',
           'Y = round(X^beta)).  (a) single Singer image, 6 primes near q*, 60 units u, full scan over t (sampled value in',
           'brackets); (b) best M4 restricted-class pair after the N11 4.1 placement, evaluated at the integer X* given',
           'in data/m5_baselines_b.csv; (c) Singer S1 in [1,X] + Singer/Bose block in (Y/2+X, Y] minus conflicts (beta >= 2);',
           "(c') the same with S1 Beatty-thinned to 1, 0.85, 0.7 or 0.55 of the Singer image (best kept).",
           'Winner decided by exact comparison of min(d1^2, d2^2) (Fractions).',
           '%-5s %6s  %-18s %-16s %-8s %-8s %-8s' % ('beta', 'X', '(a) scan [sampled]', '(b) placed (X*)', '(c)', "(c')", 'winner')]
    for k in keys:
        X, beta = k
        va = Fraction(A[k]['scan_min_d2_exact']) if k in A else None
        vb = Fraction(B[k]['min_d2_exact']) if k in B else None
        vc = Fraction(C[k]['min_d2_exact']) if k in C else None
        vc2 = Fraction(C2[k]['min_d2_exact']) if k in C2 else None
        cand = [(v, n) for v, n in ((va, 'a'), (vb, 'b'), (vc, 'c'), (vc2, "c'")) if v is not None]
        top = max(v for v, n in cand); win = '+'.join(n for v, n in cand if v == top)
        sa = '%.4f [%.4f]' % (math.sqrt(va), float(A[k]['sampled_min_d'])) if va is not None else '-'
        sb = '%.4f (%s)' % (math.sqrt(vb), B[k]['Xstar']) if vb is not None else '-'
        sc = '%.4f' % math.sqrt(vc) if vc is not None else '-'
        sc2 = '%.4f' % math.sqrt(vc2) if vc2 is not None else '-'
        out.append('%-5s %6s  %-18s %-16s %-8s %-8s %-8s' % (beta, X, sa, sb, sc, sc2, win))
    open(os.path.join(DATA, 'm5_baselines.txt'), 'w', encoding='utf8').write('\n'.join(out) + '\n')
    print('\n'.join(out))

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if cmd == 'selftest': _selftest()
    elif cmd == 'b1':
        for X in map(int, sys.argv[2:]): census_X(X)
    elif cmd == 'b1sum': census_summary()
    elif cmd == 'b2': b2(int(sys.argv[2]), sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 120)
    elif cmd == 'b3a': b3a()
    elif cmd == 'b3c': b3c()
    elif cmd == 'b3cthin': b3c(thin=True)
    elif cmd == 'b3table': b3table()
    else: print(__doc__)
