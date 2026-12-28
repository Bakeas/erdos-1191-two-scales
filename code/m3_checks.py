"""M3 checks (standard library only).  Usage:  python -X utf8 code/m3_checks.py > data/m3_checks.txt
Expected runtime: under 2 minutes.

Part A  N13 §1 (Step 2): the exact two-piece window identity
          (n1 h)^2/tau_S1 + (n2 h)^2/tau_T + V_S1 + V_T + 2 W^x + 2 M_h = h(h-1) + (n1+n2) h
        in exact rationals, with sum_t F^2 computed directly from window counts (not from pairs),
        and W^x, M_h computed from the pairs.  Then the corollary (b) in exact rationals.
Part B  N13 §2 (Step 3): one sample of the random two-piece model (simulation; floats only for the
        coin flips, all counts exact integers).  Not a proof; a sanity check of the size of E r_S(d)
        and of the number of repeated differences below h.
Part C  N13 §4 (Step 5): the beta > 2 splice construction for small parameters: Singer set S1 in [1,X],
        Bose-Chowla set W in [W1, W1+m) with W1 = V2 + m, deletion as in O'Bryant I Lemma 9 (splice),
        union checked Sidon two independent ways (distinct differences / distinct sums).
"""
from fractions import Fraction
import math, random, sys, time

T0 = time.time()

# ---------------------------------------------------------------- helpers
def is_prime(n):
    if n < 2: return False
    if n % 2 == 0: return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0: return False
        f += 2
    return True

def sidon_by_differences(S):
    S = sorted(S); seen = set()
    for i in range(len(S)):
        for j in range(i):
            d = S[i] - S[j]
            if d in seen: return False
            seen.add(d)
    return True

def sidon_by_sums(S):
    S = sorted(S); seen = set()
    for i in range(len(S)):
        for j in range(i + 1):
            s = S[i] + S[j]
            if s in seen: return False
            seen.add(s)
    return True

def mian_chowla(limit):
    a = [1]; used = set()
    x = 1
    while True:
        x += 1
        if x > limit: return a
        ok = True
        for y in a:
            if (x - y) in used: ok = False; break
        if ok:
            for y in a: used.add(x - y)
            a.append(x)

def et0(p):  # {2pa + (a^2 mod p) : 0 <= a < p}
    return [2 * p * a + (a * a) % p for a in range(p)]

# ---------------------------------------------------------------- Part A
def window_sq_sum(U, h):
    """sum over t of F_U(t)^2, F_U(t) = |U cap [t, t+h-1]|, computed by sliding the window (no pair counting)."""
    if not U: return 0, 0
    U = sorted(U); lo, hi = U[0] - h + 1, U[-1]
    Us = set(U); F = sum(1 for u in U if lo <= u <= lo + h - 1)
    tot = F * F; t = lo
    while t < hi:
        if t in Us: F -= 1            # leaves the window [t, t+h-1] when moving to t+1
        if (t + h) in Us: F += 1      # enters
        t += 1; tot += F * F
    return tot, hi - lo + 1           # tau = max - min + h

def identity_check(name, S, X_floor, h, Xb_upper=None, exact=None):
    """S sorted Sidon set; S1 = S cap [1, X_floor], T = rest.  Checks the identity exactly and prints the corollary."""
    S = sorted(S); S1 = [s for s in S if s <= X_floor]; T = [s for s in S if s > X_floor]
    n1, n2 = len(S1), len(T)
    q1, tau1 = window_sq_sum(S1, h); q2, tau2 = window_sq_sum(T, h)
    V1 = Fraction(q1) - Fraction((n1 * h) ** 2, tau1) if n1 else Fraction(0)
    V2 = Fraction(q2) - Fraction((n2 * h) ** 2, tau2) if n2 else Fraction(0)
    Wx = sum(h - (t - s) for s in S1 for t in T if t - s < h)
    D = set(S[i] - S[j] for i in range(len(S)) for j in range(i))
    Mh = sum(h - d for d in range(1, h) if d not in D)
    lhs = (Fraction((n1 * h) ** 2, tau1) if n1 else 0) + (Fraction((n2 * h) ** 2, tau2) if n2 else 0) + V1 + V2 + 2 * Wx + 2 * Mh
    rhs = h * (h - 1) + (n1 + n2) * h
    # independent second computation of sum F^2 through pairs: sum F_U^2 = |U| h + 2 W_h(U)
    def Wh(U): return sum(h - (U[i] - U[j]) for i in range(len(U)) for j in range(i) if U[i] - U[j] < h)
    pair_ok = (q1 == n1 * h + 2 * Wh(S1)) and (q2 == n2 * h + 2 * Wh(T))
    Q = (V1 + V2 + 2 * Wx + 2 * Mh) / (h * h)
    print(f" {name}: X = {X_floor}, h = {h}, n1 = {n1}, n2 = {n2}, tau_S1 = {tau1}, tau_T = {tau2}")
    print(f"   identity exact: {lhs == rhs}   (both sides = {rhs});  sum F^2 via windows = via pairs: {pair_ok}")
    print(f"   V_S1/h^2 = {float(V1/h/h):.5f}, V_T/h^2 = {float(V2/h/h):.5f}, 2W^x/h^2 = {float(Fraction(2*Wx, h*h)):.5f}, 2M_h/h^2 = {float(Fraction(2*Mh, h*h)):.5f};  Q = {float(Q):.5f}")
    # corollary (b), exact form: Q <= 1 - 1/h + (n1+n2)/h - n1^2/(X+h) - n2^2/X^beta, with X^beta replaced by a rational upper bound
    if exact is not None:          # exact = (X, Xbeta, Xbeta_half, X_pow_half_minus) all rational: d1, d2, err rational
        X, Xb, Xb2, Xr = exact     # Xr = X^((1-beta)/2)
        d1 = Fraction(n1) / Fraction(math.isqrt(int(X))) if math.isqrt(int(X)) ** 2 == X else None
        d2 = Fraction(n1 + n2) / Xb2
        err = d1 * d1 * Fraction(h) / X + 2 * d1 * d2 * Xr + d2 * Xb2 / h - Fraction(1, h)
        rhs_b = 1 - d1 * d1 - d2 * d2 + err
        print(f"   corollary (b): d1 = {float(d1):.4f}, d2 = {float(d2):.4f}, d1^2+d2^2 = {float(d1*d1+d2*d2):.4f}, err = {float(err):.4f};"
              f"  Q <= 1 - d1^2 - d2^2 + err exactly: {Q <= rhs_b}")
    else:
        bound = 1 - Fraction(1, h) + Fraction(n1 + n2, h) - Fraction(n1 * n1, X_floor + h) - Fraction(n2 * n2) / Xb_upper
        print(f"   corollary (b), exact form with X^beta <= {float(Xb_upper):.3f}: Q <= 1 - 1/h + (n1+n2)/h - n1^2/(X+h) - n2^2/X^beta: {Q <= bound}")
    return lhs == rhs

print("Part A: two-piece window identity (N13 §1), exact rationals")
ok = True
mc = mian_chowla(200000)
print(f" Mian-Chowla: {len(mc)} elements up to 2*10^5, largest {mc[-1]}; Sidon (diff/sum): {sidon_by_differences(mc)}/{sidon_by_sums(mc)}")
# X = 2000, beta = 3/2: X^beta = 2000*sqrt(2000) = sqrt(8*10^9); rational upper bound (isqrt + 1)
Xb_up = Fraction(math.isqrt(8 * 10 ** 9 * 10 ** 6) + 1, 10 ** 3)
Xb_floor = math.isqrt(8 * 10 ** 9)          # floor(X^beta) = 89442
assert Xb_floor ** 2 <= 8 * 10 ** 9 < (Xb_floor + 1) ** 2
S = [a for a in mc if a <= Xb_floor]
for h in (773, 400, 1500):
    ok &= identity_check(f"MC cap [1, {Xb_floor}] (beta = 1.5)", S, 2000, h, Xb_upper=Xb_up)
ok &= identity_check("MC cap [1, 2*10^5] (identity holds for any split)", mc, 2000, 773, Xb_upper=Fraction(200000))
# ET set T0(719)+1 in [1, 2^20], X = 2^16, beta = 5/4: X^beta = 2^20, X^(beta/2) = 2^10, X^((1-beta)/2) = 2^-2 (all rational)
p = 719; E = [t + 1 for t in et0(p)]
assert max(E) <= 2 ** 20 and sidon_by_differences(E) and sidon_by_sums(E)
for h in (1500, 4099, 30000):
    ok &= identity_check("T0(719)+1 (beta = 1.25)", E, 2 ** 16, h, exact=(Fraction(2 ** 16), Fraction(2 ** 20), Fraction(2 ** 10), Fraction(1, 4)))
print(f" Part A all identities exact: {ok}")

# ---------------------------------------------------------------- Part B
print("\nPart B: one sample of the random two-piece model (N13 §2), X = 10^4, beta = 3/2, d1 = d2 = 2^(-1/2), h = 3000")
random.seed(20261226)
X, Xb = 10 ** 4, 10 ** 6
p1, p2 = math.sqrt(0.5) / 100, math.sqrt(0.5) / 1000
S1 = [x for x in range(1, X + 1) if random.random() < p1]
T = [x for x in range(X + 1, Xb + 1) if random.random() < p2]
Sr = S1 + T; h = 3000
r = [0] * h; Sset = set(Sr)
for x in Sr:
    for d in range(1, h):
        if x + d in Sset: r[d] += 1
mean_r = Fraction(sum(r[1:]), h - 1)
rep = sum(1 for d in range(1, h) if r[d] >= 2)
pairs_same = sum(r[d] * (r[d] - 1) // 2 for d in range(1, h))
weighted = sum((h - d) * r[d] for d in range(1, h))
expected_mean = sum((X - d) * p1 * p1 + (Xb - X - d) * p2 * p2 + d * p1 * p2 for d in range(1, h)) / (h - 1)
print(f" |S1| = {len(S1)} (mean {p1*X:.1f}), |T| = {len(T)} (mean {p2*(Xb-X):.1f})")
print(f" mean r_S(d) over 1 <= d < h: {float(mean_r):.4f} (exact expectation formula: {expected_mean:.4f})")
print(f" d < h with r_S(d) >= 2: {rep} of {h-1} ({rep/(h-1):.3f}; Poisson heuristic with the same mean: {1 - math.exp(-expected_mean)*(1+expected_mean):.3f})")
print(f" sum_(d<h) C(r_S(d),2) = {pairs_same}  (heuristic (h-1) E[r]^2/2 = {(h-1)*expected_mean**2/2:.0f})")
print(f" sum_(d<h) (h-d) r_S(d) / (h(h-1)/2) = {weighted / (h*(h-1)/2):.4f}   (a Sidon set has <= 1)")
print(f" the sample is Sidon: {sidon_by_differences(Sr)}")

# ---------------------------------------------------------------- Part C
print("\nPart C: beta > 2 splice construction (N13 §4)")
def singer(q):
    """Perfect difference set mod q^2+q+1 (q prime), as in code/m2_checks.py Part D."""
    m = q * q + q + 1; N = q ** 3 - 1
    def mul_x(v, c):
        v0, v1, v2 = v
        return ((v2 * c[0]) % q, (v0 + v2 * c[1]) % q, (v1 + v2 * c[2]) % q)
    for c0 in range(1, q):
        for c1 in range(q):
            for c2 in range(q):
                c = (c0, c1, c2); v = (1, 0, 0); order = None; D = set()
                for i in range(1, N + 1):
                    if v[2] == 0: D.add((i - 1) % m)
                    v = mul_x(v, c)
                    if v == (1, 0, 0):
                        order = i; break
                if order == N: return m, sorted(D)
    raise RuntimeError

def bose(q):
    """Bose-Chowla: theta primitive in GF(q^2) = F_q[x]/(x^2 - c1 x - c0); B = {a in [1, q^2-1) : theta^a - theta in F_q}.
    |B| = q and B is Sidon modulo q^2 - 1 [Bose 1942].  Here: a mod (q^2-1) with theta^a = u + v theta, v == 1."""
    N = q * q - 1
    for c0 in range(1, q):
        for c1 in range(q):
            v = (0, 1); B = []; order = None   # v = theta^a as (u, w): u + w theta
            for a in range(1, N + 1):
                if v[1] == 1: B.append(a % N)
                u, w = v
                v = ((w * c0) % q, (u + w * c1) % q)   # multiply by theta: theta^2 = c0 + c1 theta
                if v == (0, 1): order = a; break
            if order == N: return N, sorted(B)
    raise RuntimeError

def splice_example(X, beta_num, beta_den):
    # X^beta for rational beta: work with floor(X^beta) via integer root
    Xb = round(X ** (beta_num / beta_den))
    while Xb ** beta_den > X ** beta_num: Xb -= 1
    while (Xb + 1) ** beta_den <= X ** beta_num: Xb += 1          # Xb = floor(X^beta), exact
    # S1: Singer set for the largest prime q1 with q1^2+q1+1 <= X, shifted into [1, X]
    q1 = max(q for q in range(2, math.isqrt(X) + 1) if is_prime(q) and q * q + q + 1 <= X)
    m1, D1 = singer(q1); V = [d + 1 for d in D1]                    # V in [1, m1] subset [1, X]
    V2 = X + 1                                                      # V subset [0, V2)
    # W: Bose-Chowla set for the largest prime q2 with m := q2^2 - 1 and V2 + 2m <= Xb + 1, placed at W1 = V2 + m
    q2 = max(q for q in range(2, math.isqrt(Xb) + 1) if is_prime(q) and V2 + 2 * (q * q - 1) <= Xb + 1)
    m, B = bose(q2); W1 = V2 + m
    assert W1 - V2 >= max(V2, m)
    W = [W1 + b for b in B]
    # splice: delete the left endpoint of every W-pair whose difference lies in D(V)
    DV = set(V[i] - V[j] for i in range(len(V)) for j in range(i))
    R = set()
    Ws = sorted(W)
    for i in range(len(Ws)):
        for j in range(i):
            if Ws[i] - Ws[j] in DV: R.add(Ws[j])
    Wst = [w for w in W if w not in R]
    U = sorted(V + Wst)
    sid = sidon_by_differences(U) and sidon_by_sums(U)
    inside = U[0] >= 1 and U[-1] <= Xb
    SX = sum(1 for u in U if u <= X)
    d1sq = Fraction(SX * SX, X); d2sq = Fraction(len(U) ** 2, Xb)   # d2^2 >= |U|^2 / floor... (X^beta >= Xb): report lower bound with Xb+1
    d2sq_lo = Fraction(len(U) ** 2, Xb + 1)
    print(f" X = {X}, beta = {beta_num}/{beta_den}, floor(X^beta) = {Xb}: q1 = {q1} (|V| = {len(V)}), q2 = {q2} (|W| = {len(W)}, m = {m}), "
          f"deleted {len(R)} (<= C(|V|,2) = {len(V)*(len(V)-1)//2}: {len(R) <= len(V)*(len(V)-1)//2})")
    print(f"   union Sidon (diff and sum): {sid}; inside [1, X^beta]: {inside}; S[X]^2/X = {float(d1sq):.4f}; "
          f"S[X^beta]^2/X^beta >= {float(d2sq_lo):.4f} (target 1/2 as X -> infinity)")
    return sid and inside

okC = True
okC &= splice_example(100, 5, 2)     # X^beta = 10^5
okC &= splice_example(64, 7, 3)      # beta = 7/3: X^beta = 2^14 = 16384
okC &= splice_example(400, 9, 4)     # beta = 9/4: X^beta = 400^2.25 = 718,...
print(f" Part C all checks pass: {okC}")

# ---------------------------------------------------------------- Part D
print("\nPart D: LTS step R2.H2.R2.H1.R1.H1.R1.H2.R1, hypothesis H2, against the N7 chain (N13 §6); d = 3, J = 12, first block only")
J, d = 12, 3
p0 = 37                                   # prime in (2^(J/2)/2, 0.6 * 2^(J/2)] = (32, 38.4]
S0 = [t + 1 for t in et0(p0)]             # start set, subset of [1, 2*37^2 - 37] = [1, 2701]
a = len(S0); XJ = 2 ** J
assert max(S0) <= XJ and is_prime(p0)
print(f" start: T0({p0})+1, a = {a}; 2^J < 4a^2: {XJ < 4*a*a}; 1000 d a^2 < (1000 d - 1) 2^J: {1000*d*a*a < (1000*d-1)*XJ};"
      f" C 2^J < a^2 J holds exactly for C <= {(a*a*J - 1)//XJ}")
X0 = XJ; p1 = 2 * X0 + 1
while not is_prime(p1): p1 += 1
assert p1 <= 4 * X0
Y = 2 * p1 * p1
blk = [t + Y + X0 + 1 for t in et0(p1)]   # Lemma E block, in [Y+X+1, 2Y+X]
U = sorted(S0 + blk); X1 = 2 * Y + X0
# Sidon check of the union, two ways, with byte arrays (differences and sums up to 2*X1)
def sidon_bytes_diff(U):
    seen = bytearray(U[-1] + 1)
    for i in range(len(U)):
        ui = U[i]
        for j in range(i):
            dd = ui - U[j]
            if seen[dd]: return False
            seen[dd] = 1
    return True
def sidon_bytes_sum(U):
    seen = bytearray(2 * U[-1] + 1)
    for i in range(len(U)):
        ui = U[i]
        for j in range(i + 1):
            s = ui + U[j]
            if seen[s]: return False
            seen[s] = 1
    return True
sd = sidon_bytes_diff(U); ss = sidon_bytes_sum(U)
print(f" block 1: p = {p1}, Y = {Y}, block in [{Y+X0+1}, {X1}], union of {len(U)} elements Sidon (differences / sums): {sd} / {ss}")
def E_of(k, Uset_sorted):
    b = 2 ** (k - k // 4); tot = 0
    import bisect
    for t in range(2 ** (k // 4)):
        lo, hi = 2 ** k + t * b, 2 ** k + (t + 1) * b     # interval (lo, hi]
        c = bisect.bisect_right(Uset_sorted, hi) - bisect.bisect_right(Uset_sorted, lo)
        tot += c * c
    return Fraction(tot, b)
Kmax = 40                                 # 2^40 < 8 X1^2 <= start of block 2, so S cap [1, 2^(J+n)] = U cap [1, 2^(J+n)] for J+n <= 40
assert 2 ** Kmax < 8 * X1 * X1
Es = {k: E_of(k, U) for k in range(J, Kmax)}
good = [k for k in Es if Es[k] >= Fraction(1, 20)]
print(f" shells k with E(k) >= 1/20: {good}; E there = {[round(float(Es[k]), 4) for k in good]}")
allfail = True; worst = None
for n in range(0, Kmax - J + 1):
    # S = U cap [1, 2^(J+n)]; E(J+i) for i < n only uses shells (2^(J+i), 2^(J+i+1)] inside [1, 2^(J+n)]
    lhs = 6 * d * (1 + sum(Es[J + i] for i in range(n)))
    rhs = sum(Fraction(1, J + i + 1) for i in range(n))
    if not lhs >= rhs: allfail = False
    gap = lhs - rhs
    if worst is None or gap < worst[1]: worst = (n, gap)
print(f" for every n = 0..{Kmax-J}: 6d(1 + sum E) >= sum 1/(J+i+1), i.e. H2's conclusion fails: {allfail}; smallest margin {float(worst[1]):.3f} at n = {worst[0]}")
print(f"\nruntime {time.time() - T0:.1f} s")
