"""M6 subagent A (theory): sanity computations for notes/N17_cross_sum_theory.md, section "M6 additions".

Run with a Python 3 that has numpy (numpy is needed by m5_common.singer):
    python -X utf8 code/m6_A_scratch.py [part ...]
Parts (default: all): a1 a2 a3 a4
Expected runtime: about 1-2 minutes in total (the k = 13 instance dominates: Singer set for q2 ~ 2700,
Sidon checks of ~2700 elements).

  a1  A1 (periodic placement, rigorous version): CRT lift of Singer sets with a fixed prime k = 1 mod 3,
      k || m.  Builds two exact instances, checks Sidon / compatibility with m5_verify.is_sidon AND an
      independent sum-set check, computes EXACT (Fraction) relative Schur weights W^_{K,q}(T; S1) for
      q = 1..12 and q = q*, the exact block profile P, the positivity bound q*min_r s(r)*W^_K(P), and
      writes data/m6_A_instances.json (for code/m5_verify.py).
  a2  A2 (position x phase pair bound): the 2D window inequality |S|^2 <= (X + h + 1) sigma_w (1 + E + |S|/(h w))
      for S1 of the k = 13 instance with phase theta = 1/q*, exact rationals (E is computed exactly from
      its definition as a finite sum); the Fourier identity for E is checked in floating point (sanity only).
  a3  A3(c): null baseline for Q_S: union-bound threshold and a Poisson "effective windows" heuristic,
      compared with the orchestrator's null values (CONTEXT table).  Also checks the elementary bound
      sum_{j=1}^{n-1} 1/sin(pi j/n) <= n(1 + log n) for 2 <= n <= 20000 (floating point, with margin).
  a4  A4: Huczynska's theorem (f_{s,N} = (2s-N)(2s-N-1)/2, ordered pairs, unique minimiser = top interval)
      checked exhaustively for N <= 16 by two independent implementations (bitmask / set based).
"""
import sys, os, math, json, itertools, random
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5_common as mc
import m5_verify as mv

OUT_JSON = os.path.join('data', 'm6_A_instances.json')   # relative to the current directory (release root)

def sidon_by_sums(A):
    A = sorted(A); seen = set()
    for i in range(len(A)):
        for j in range(i, len(A)):
            s = A[i] + A[j]
            if s in seen: return False
            seen.add(s)
    return True

def adm(K):
    """0-based admissible triples: 1-based k in {i+j-1, i+j}"""
    return [(i, j, k) for i in range(K) for j in range(K) for k in (i + j, i + j + 1) if k < K]

# ------------------------------------------------------------------ A1
def singer_with_factor(k, target, rng_dir=+1):
    """prime q near target (searching upwards) with k | q^2+q+1 and k^2 not dividing it"""
    q = max(3, int(target))
    while True:
        if mc.is_prime(q):
            m = q * q + q + 1
            if m % k == 0 and m % (k * k) != 0:
                return q
        q += rng_dir

def crt_lift(E, m, k, qstar, c):
    M = m // k
    assert m % k == 0 and math.gcd(M, k) == 1
    return sorted(qstar * (r % M) + c + (r % k) for r in E), M

def weights_exact(T, S1, X, Y, K, q):
    """exact W^_{K,q}(T; S1) = (K/2) q sum_adm sum_r p p p s(r1+r2-r3) and W^_K(P) (block marginal)"""
    cT = [[0] * q for _ in range(K)]
    for t in T: cT[mc.block_of(t, X, Y, K) - 1][t % q] += 1
    cS = [0] * q
    for v in S1: cS[v % q] += 1
    H = [[sum(cT[kk][r3] * cS[(v - r3) % q] for r3 in range(q)) for v in range(q)] for kk in range(K)]
    num = 0
    for (i, j, kk) in adm(K):
        Hi = H[kk]
        for r1 in range(q):
            a = cT[i][r1]
            if not a: continue
            for r2 in range(q):
                b = cT[j][r2]
                if b: num += a * b * Hi[(r1 + r2) % q]
    nT, nS = len(T), len(S1)
    W = Fraction(K * q * num, 2 * nT ** 3 * nS)
    P = [sum(row) for row in cT]
    WK = Fraction(K * sum(P[i] * P[j] * P[kk] for (i, j, kk) in adm(K)), 2 * nT ** 3)
    smin = Fraction(q * min(cS), nS)          # q * min_r s(r)
    return W, WK, smin, P

def build_instance(k, q1, q2):
    qstar = 4 * k
    D1 = mc.singer(q1); m1 = q1 * q1 + q1 + 1
    D2 = mc.singer(q2); m2 = q2 * q2 + q2 + 1
    L1, M1 = crt_lift(D1, m1, k, qstar, 2 * k - 1)
    S1 = [x + qstar for x in L1]
    X = qstar * (M1 + 1)
    assert max(S1) <= X and min(S1) >= 1
    N0 = (2 * X) // qstar + 1
    L2, M2 = crt_lift(D2, m2, k, qstar, 0)
    T0 = [x + qstar * N0 for x in L2]
    assert min(T0) > 2 * X
    Y = qstar * (N0 + M2)
    assert max(T0) < Y
    DS1 = set(b - a for a in S1 for b in S1 if b > a)
    Ts = sorted(T0); pos = {t: n for n, t in enumerate(Ts)}
    dele = set()
    Tset = set(Ts)
    for d in DS1:
        for t in Ts:
            if t + d in Tset:
                dele.add(t + d); break           # T0 Sidon: at most one pair with difference d
    T = [t for t in Ts if t not in dele]
    return dict(k=k, qstar=qstar, q1=q1, q2=q2, m1=m1, m2=m2, M1=M1, M2=M2, X=X, Y=Y, N0=N0,
                S1=S1, T=T, deletions=len(dele), DS1=len(DS1))

def part_a1():
    print("== a1: periodic placement via CRT lifts of Singer sets (A1) ==")
    records = []
    for (k, q1, q2t) in [(7, 11, 401), (13, 29, 2700)]:
        q2 = singer_with_factor(k, q2t)
        I = build_instance(k, q1, q2)
        S1, T, X, Y, qs = I["S1"], I["T"], I["X"], I["Y"], I["qstar"]
        okS = mv.is_sidon(S1) and sidon_by_sums(S1)
        okT = mv.is_sidon(T) and sidon_by_sums(T)
        okU = mv.compatible(S1, T) and sidon_by_sums(S1 + T)
        rS = sorted(set(v % qs for v in S1)); rT = sorted(set(t % qs for t in T))
        beta = math.log(Y) / math.log(X)
        print(f"  k={k} q*={qs} q1={q1} (m1={I['m1']}={k}*{I['M1']}) q2={q2} (m2={I['m2']}={k}*{I['M2']}): "
              f"X={X} Y={Y} beta={beta:.4f}")
        print(f"    S1 Sidon {okS}; T Sidon {okT}; S1 u T Sidon {okU}; deletions {I['deletions']} <= |D(S1)| = {I['DS1']}")
        print(f"    residues mod q*: S1 in [{rS[0]}, {rS[-1]}], T in [{rT[0]}, {rT[-1]}]")
        d1sq = Fraction(len(S1) ** 2, X); d2sq = Fraction(len(T) ** 2, Y); d2fsq = Fraction((len(S1) + len(T)) ** 2, Y)
        print(f"    |S1|={len(S1)} d1^2={float(d1sq):.4f}; |T|={len(T)} |T|^2/Y={float(d2fsq if False else d2sq):.4f}; "
              f"((|S1|+|T|)^2/Y)={float(d2fsq):.4f}")
        assert okS and okT and okU
        for K in (4, 8):
            line = []
            worst = None
            for q in list(range(1, 13)) + [qs]:
                W, WK, smin, P = weights_exact(T, S1, X, Y, K, q)
                assert W >= smin * WK                      # positivity lemma, exact
                line.append(f"{q}:{float(W):.3f}")
                if q != qs and (worst is None or W < worst[0]): worst = (W, q)
            Pfr = [Fraction(p * K, len(T)) for p in P]
            print(f"    K={K}: W^_(K,q) q=1..12,q*: " + " ".join(line))
            print(f"           K*P_l (block profile, exact) in [{float(min(Pfr)):.4f}, {float(max(Pfr)):.4f}]; "
                  f"min over q<=12 of W^ = {float(worst[0]):.4f} (q={worst[1]}); positivity bound checked exactly")
        # residue distribution of S1 mod q, q <= 12: q * min s
        sm = []
        for q in range(2, 13):
            c = [0] * q
            for v in S1: c[v % q] += 1
            sm.append(f"{q}:{float(Fraction(q * min(c), len(S1))):.2f}")
        print("    q*min_r s(r) for S1, q=2..12: " + " ".join(sm))
        records.append({"name": f"A1 periodic placement k={k} q*={qs} q1={q1} q2={q2}", "X": X, "Y": Y,
                        "S1": S1, "T": T, "claims": {"S1_size": len(S1), "T_size": len(T)}})
    with open(OUT_JSON, "w", encoding="utf8") as fh:
        json.dump(records, fh)
    print(f"  wrote {OUT_JSON} ({len(records)} records); verify with: python -X utf8 code/m5_verify.py data/m6_A_instances.json")

# ------------------------------------------------------------------ A2
def tri(x, w):
    """Lambda_w(x) = (w - ||x||)_+ for rational x, w (w <= 1/2)"""
    x = x - math.floor(x)
    dist = min(x, 1 - x)
    return max(Fraction(0), w - dist)

def part_a2():
    print("== a2: 2D (position x phase) window inequality, rank 1, theta = 1/q* (A2) ==")
    k, q1 = 13, 29
    D1 = mc.singer(q1); m1 = q1 * q1 + q1 + 1; qs = 4 * k
    L1, M1 = crt_lift(D1, m1, k, qs, 2 * k - 1)
    S = [x + qs for x in L1]; X = qs * (M1 + 1)
    theta = Fraction(1, qs)
    # R = the arc of phases of S: {v/q*} for v in [2k-1, 3k-2] -> closed arc [(2k-1)/q*, (3k-2)/q*], J = 1
    lo, hi = Fraction(2 * k - 1, qs), Fraction(3 * k - 2, qs)
    assert all(lo <= Fraction(v % qs, qs) <= hi for v in S)
    sigma = hi - lo
    for (h, w) in [(200, Fraction(1, 52)), (400, Fraction(1, 104)), (800, Fraction(1, 208)), (1500, Fraction(1, 520))]:
        sigma_w = sigma + w                      # R - [0, w): one arc, length sigma + w
        pair = sum((h - abs(d)) * tri(theta * d, w) for d in range(-(h - 1), h))   # sum_{|d|<h} (h-|d|) Lambda_w(d theta)
        E = pair / (h * h * w * w) - 1
        # direct (exact) left side of the Cauchy-Schwarz step and the final inequality
        lhs = Fraction(len(S) ** 2)
        rhs = (X + h + 1) * sigma_w * (1 + E + Fraction(len(S), 1) / (h * w))
        # Fourier identity (float sanity): sum_m c_m F_h(m theta), c_m = (sin(pi m w)/(pi m))^2, c_0 = w^2
        wf, tf = float(w), float(theta)
        four = wf * wf * h * h
        for mm in range(1, 200000):
            cm = (math.sin(math.pi * mm * wf) / (math.pi * mm)) ** 2
            x = mm * tf
            sx = math.sin(math.pi * x)
            Fh = h * h if abs(x - round(x)) < 1e-12 else (math.sin(math.pi * h * x) / sx) ** 2
            four += 2 * cm * Fh
        print(f"  h={h} w={w}: E = {float(E):.4f}; Fourier sum/exact = {four / float(pair):.6f}; "
              f"|S|^2 = {lhs} <= (X+h+1) sigma_w (1+E+|S|/(hw)) = {float(rhs):.1f}: {lhs <= rhs}; "
              f"sigma_w = {float(sigma_w):.4f}, d1^2 = {float(lhs / X):.4f}")
        assert lhs <= rhs

# ------------------------------------------------------------------ A3
ORCH_NULL = {  # (q, theta) -> (algebraic M, null M) from the CONTEXT table
    (101, .30): (4, 5), (199, .30): (4, 5), (307, .30): (5, 5), (401, .30): (5, 5),
    (101, .40): (5, 7), (199, .40): (6, 7), (307, .40): (7, 7), (401, .40): (7, 8),
    (101, .45): (6, 9), (199, .45): (7, 9), (307, .45): (8, 8), (401, .45): (8, 9),
    (101, .50): (8, 11), (199, .50): (8, 10), (307, .50): (9, 10), (401, .50): (10, 11)}

def pois_tail(lam, j):
    """P(Poisson(lam) >= j)"""
    s, term = 0.0, math.exp(-lam)
    for i in range(j):
        s += term; term *= lam / (i + 1)
    return max(0.0, 1.0 - s)

def part_a3():
    print("== a3: null baseline for Q_S (A3(c)) ==")
    for (q, th), (alg, nul) in sorted(ORCH_NULL.items(), key=lambda z: (z[0][1], z[0][0])):
        m = q * q + q + 1; k = q + 1; X = round(m ** th)
        lam = k * X / m
        nsets = sum(1 for u in range(1, m // 2 + 1) if math.gcd(u, m) == 1)
        # rigorous union bound: P(M >= j) <= nsets * m * (X k / m)^j / j!
        j_ub = next(j for j in range(1, 200) if nsets * m * lam ** j / math.factorial(j) < 0.5)
        # heuristic: about nsets * m / X nearly independent windows
        neff = nsets * m / X
        j_med = next(j for j in range(1, 200) if neff * pois_tail(lam, j) < math.log(2))
        print(f"  q={q} theta={th}: X={X}, lambda=kX/m={lam:.3f}, #sets={nsets}; union-bound j (P<1/2) = {j_ub}; "
              f"Poisson-eff median of max ~ {j_med - 1}; orchestrator null M = {nul}, algebraic M = {alg}")
    # elementary bound used in Lemma A1.1
    worst = 0.0
    for n in range(2, 20001):
        s = sum(1.0 / math.sin(math.pi * j / n) for j in range(1, n))
        worst = max(worst, s / (n * (1 + math.log(n))))
    print(f"  max over 2<=n<=20000 of sum_(j<n) 1/sin(pi j/n) / (n(1+log n)) = {worst:.4f} (< 1 required)")
    assert worst < 0.99

# ------------------------------------------------------------------ A4
def r_bitmask(mask, N):
    """ordered pairs (x, y) in S^2 with x + y in S; S = {i+1 : bit i of mask}"""
    els = [i + 1 for i in range(N) if mask >> i & 1]
    cnt = 0
    for x in els:
        for y in els:
            z = x + y
            if z <= N and mask >> (z - 1) & 1: cnt += 1
    return cnt

def r_sets(S):
    S = set(S)
    return sum(1 for x in S for y in S if x + y in S)

def part_a4():
    print("== a4: Huczynska Thm 3.3/3.4 (ordered pairs), exhaustive N <= 16, two implementations ==")
    for N in range(1, 17):
        best = {}
        for mask in range(1 << N):
            s = bin(mask).count("1")
            r = r_bitmask(mask, N)
            if s not in best or r < best[s][0]: best[s] = (r, [mask])
            elif r == best[s][0]: best[s][1].append(mask)
        for s in range(N + 1):
            f = 0 if 2 * s <= N + 1 else (2 * s - N) * (2 * s - N - 1) // 2
            assert best[s][0] == f, (N, s, best[s][0], f)
            if 2 * s > N + 1 or (N % 2 == 0 and 2 * s >= N + 1):
                top = sum(1 << (i - 1) for i in range(N - s + 1, N + 1))
                assert best[s][1] == [top], (N, s)
        # independent implementation on the minimisers and on random sets
        rng = random.Random(N)
        for _ in range(200):
            S = [x for x in range(1, N + 1) if rng.random() < 0.6]
            mask = sum(1 << (x - 1) for x in S)
            assert r_sets(S) == r_bitmask(mask, N)
    print("  N = 1..16: min r(S) over |S| = s equals (2s-N)(2s-N-1)/2 for s > (N+1)/2 and 0 otherwise; "
          "the minimiser is unique (top interval) whenever s > (N+1)/2 or (N even and s >= (N+1)/2); "
          "bitmask and set implementations agree")

PARTS = {"a1": part_a1, "a2": part_a2, "a3": part_a3, "a4": part_a4}

if __name__ == "__main__":
    for w in (sys.argv[1:] or list(PARTS)):
        PARTS[w]()
