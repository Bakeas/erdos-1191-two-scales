"""M5 subagent B: B4 independent re-check of M4 Step 4 (alpha of the conflict graphs), and B3(b) (best M4
restricted-class pair, placed by N11 Prop. 4.1, evaluated in the direct formulation).

Run with a Python 3 that has numpy:  python -X utf8 code/m5_m4recheck.py <cmd>
  selftest   DP against brute force on random interval-type graphs
  b4         re-check; writes data/m5_m4recheck.csv and data/m5_m4recheck.txt
  b3b        writes data/m5_baselines_b.csv and data/m5_baselines_b_verify.json

New exact algorithm (B4).  Graph G(S1, E): vertices E (sorted), edge {e, e'} iff |e - e'| in D(S1).  All edges join
vertices at distance <= w := max D(S1) = max S1 - min S1.  Sweep e_1 < e_2 < ... ; before vertex i, the state is the
set of chosen vertices e_j (j < i) with e_i - e_j <= w (vertices further left can never conflict with e_i or any later
vertex, so they are forgotten).  Transition: skip e_i, or take it if no chosen vertex in the state is adjacent.
States with the same set keep the larger count.  alpha = max count at the end.  Exact by construction (the standard
path-decomposition DP); the state count is the number of independent sets inside a window, capped at 10^6.

Rebuilding (from the seeds in code/m4_conflict.py, imported only for the set constructions and the random streams):
E = affine_image(D2, m2, u, t); S1 from rngS = Random(31 q1 + int(d1*1000) + 17u mod 100003), u1, t1, base, then
Random(seed*7777 + q1*13 + int(d1*100)).sample(base, size) (random) or structured_subset(base, d1) (Beatty).
Checks: |S1| = S1size, |E| = E, edge count = edges (edge count computed by this file's own code).
"""
import sys, os, csv, math, random, time, json
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4_conflict as m4
import m5_common as mc
DATA = os.path.join(os.path.dirname(HERE), 'data')

# ------------------------------------------------------------------ rebuild
_D = {}
def get_set(etype, q):
    """Singer / Bose set; m4_conflict's own (pure Python) construction when the modulus is <= 3e6, otherwise
    m5_common's (same field polynomial search, same orbit, same selection rule; identity asserted on small q)."""
    k = (etype, q)
    if k in _D: return _D[k]
    m = q * q + q + 1 if etype == 'singer' else q * q - 1
    if m <= 3 * 10 ** 6:
        D = m4.singer(q) if etype == 'singer' else m4.bose(q)
        if m <= 4 * 10 ** 5:
            D5 = mc.singer(q) if etype == 'singer' else mc.bose(q)
            assert list(D) == list(D5), ('construction mismatch', etype, q)
    else:
        D = mc.singer(q) if etype == 'singer' else mc.bose(q)
    _D[k] = D
    return D

def rebuild(r):
    q1 = int(r['q1']); X = int(r['X']); m2 = int(r['m2']); q2 = int(r['q2'])
    u = int(r['u']); t = int(r['t']); d1 = float(r['d1_target']); seed = int(r['seed'])
    D1 = get_set('singer', q1); D2 = get_set(r['Etype'], q2)
    E = m4.affine_image(D2, m2, u, t)
    rngS = random.Random(31 * q1 + int(d1 * 1000) + 17 * u % 100003)
    u1, t1 = m4.coprime_units(X, rngS, 1)[0], rngS.randrange(X)
    base = m4.affine_image(D1, X, u1, t1)
    size = max(2, round(d1 * len(base)))
    if r['S1kind'] == 'random':
        S1 = sorted(random.Random(seed * 7777 + q1 * 13 + int(d1 * 100)).sample(base, size))
    else:
        S1 = m4.structured_subset(base, d1)
    return S1, E

def graph(E, S1):
    """own code: list of (i, j), i < j, with E[j] - E[i] in D(S1)"""
    DS = set()
    for i in range(len(S1)):
        for j in range(i + 1, len(S1)): DS.add(abs(S1[j] - S1[i]))
    w = max(S1) - min(S1)
    ed = []
    for i in range(len(E)):
        j = i + 1
        while j < len(E) and E[j] - E[i] <= w:
            if E[j] - E[i] in DS: ed.append((i, j))
            j += 1
    return ed, w, DS

def frontier(E, w):
    """max over i of #{j <= i : E[i] - E[j] <= w}"""
    best, lo = 0, 0
    for i in range(len(E)):
        while E[i] - E[lo] > w: lo += 1
        best = max(best, i - lo + 1)
    return best

class TooMany(Exception): pass

def alpha_dp(E, edges, w, cap=10 ** 6, deadline=None):
    n = len(E)
    cm = [0] * n
    for i, j in edges: cm[j] |= 1 << i
    states = {0: (0, None)}
    lo = 0; maxst = 1
    for i in range(n):
        if deadline is not None and time.perf_counter() > deadline: raise TooMany('time')
        nlo = lo
        while E[i] - E[nlo] > w: nlo += 1
        if nlo != lo:
            keep = ~((1 << nlo) - 1); lo = nlo
            ns = {}
            for msk, val in states.items():
                k = msk & keep
                o = ns.get(k)
                if o is None or val[0] > o[0]: ns[k] = val
            states = ns
        ns = dict(states)
        bit = 1 << i; c = cm[i]
        for msk, (cnt, node) in states.items():
            if msk & c == 0:
                k = msk | bit
                o = ns.get(k)
                if o is None or cnt + 1 > o[0]: ns[k] = (cnt + 1, (i, node))
        states = ns
        maxst = max(maxst, len(states))
        if len(states) > cap: raise TooMany('states')
    cnt, node = max(states.values(), key=lambda v: v[0])
    T = []
    while node is not None: T.append(node[0]); node = node[1]
    return cnt, sorted(T), maxst

def _selftest():
    rng = random.Random(3)
    from itertools import combinations
    for _ in range(300):
        n = rng.randint(1, 14)
        E = sorted(rng.sample(range(1, 80), n))
        S1 = sorted(rng.sample(range(1, 25), rng.randint(2, 5)))
        ed, w, DS = graph(E, S1)
        a, T, _ = alpha_dp(E, ed, w)
        es = set(ed)
        bf = max(k for k in range(n + 1) for c in [None] if any(all((x, y) not in es for x, y in combinations(cc, 2)) for cc in combinations(range(n), k)))
        assert a == bf and len(T) == a and all((x, y) not in es for x, y in combinations(T, 2)), (E, S1, a, bf)
    print('alpha_dp = brute force on 300 random cases')

def verify_indep(T, E, S1):
    """independent check: T subset E, S1 Sidon, T Sidon (subset of Sidon E checked separately), D(T) cap D(S1) empty"""
    DS = set(abs(a - b) for a in S1 for b in S1 if a != b)
    Ts = sorted(T)
    return set(T) <= set(E) and all(Ts[j] - Ts[i] not in DS for i in range(len(Ts)) for j in range(i + 1, len(Ts)))

# ------------------------------------------------------------------ B4
def b4(total_budget=600.0):
    t_all = time.perf_counter()
    rows = list(csv.DictReader(open(os.path.join(DATA, 'm4_conflict.csv'), encoding='utf8')))
    ex = [(k, r) for k, r in enumerate(rows) if r['exact'] == '1']
    info = []
    for k, r in ex:
        S1, E = rebuild(r)
        ed, w, DS = graph(E, S1)
        ok_rb = (len(S1) == int(r['S1size']) and len(E) == int(r['E']) and len(ed) == int(r['edges']))
        info.append(dict(k=k, r=r, S1=S1, E=E, ed=ed, w=w, f=frontier(E, w), rebuilt=ok_rb))
    lit = sorted(info, key=lambda z: (z['w'], z['f'], z['k']))[:20]
    litk = {z['k'] for z in lit}
    rest = sorted([z for z in info if z['k'] not in litk], key=lambda z: (z['f'], z['k']))
    out = []
    fields = ['set', 'row', 'beta', 'X', 'Etype', 'm2', 'd1_target', 'S1kind', 'seed', 'u', 't', 'S1size', 'E', 'edges',
              'window_w', 'frontier', 'rebuilt', 'alpha_M4', 'alpha_DP', 'match', 'max_states', 'witness_ok', 'secs', 'status']
    res = []
    for tag, L in (('literal20', lit), ('extended', rest)):
        for z in L:
            r = z['r']
            row = dict(set=tag, row=z['k'] + 2, beta=r['beta'], X=r['X'], Etype=r['Etype'], m2=r['m2'], d1_target=r['d1_target'],
                       S1kind=r['S1kind'], seed=r['seed'], u=r['u'], t=r['t'], S1size=len(z['S1']), E=len(z['E']),
                       edges=len(z['ed']), window_w=z['w'], frontier=z['f'], rebuilt=int(z['rebuilt']),
                       alpha_M4=r['alpha_lower'], alpha_DP='', match='', max_states='', witness_ok='', secs='', status='')
            if not z['rebuilt']:
                row['status'] = 'not rebuilt exactly: skipped'; res.append(row); continue
            if tag == 'extended' and time.perf_counter() - t_all > total_budget:
                row['status'] = 'skipped (time budget)'; res.append(row); continue
            t0 = time.perf_counter()
            try:
                a, Ti, mx = alpha_dp(z['E'], z['ed'], z['w'], cap=10 ** 6, deadline=t0 + 60)
                T = [z['E'][i] for i in Ti]
                row.update(alpha_DP=a, match=int(a == int(r['alpha_lower']) == int(r['alpha_upper'])), max_states=mx,
                           witness_ok=int(len(T) == a and verify_indep(T, z['E'], z['S1'])), status='done')
            except TooMany as e:
                row['status'] = 'aborted (%s cap)' % e.args[0]
            row['secs'] = round(time.perf_counter() - t0, 2)
            res.append(row)
    with open(os.path.join(DATA, 'm5_m4recheck.csv'), 'w', newline='', encoding='utf8') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
        for row in res: wr.writerow(row)
    done = [x for x in res if x['status'] == 'done']
    mism = [x for x in done if x['match'] != 1 or x['witness_ok'] != 1]
    lines = ['B4 re-check of M4 Step 4 (data/m4_conflict.csv, %d rows, %d with exact=1).' % (len(rows), len(ex)),
             'Rebuilt exactly (|S1|, |E|, edge count all equal to the CSV): %d of %d exact rows.' % (sum(z['rebuilt'] for z in info), len(info)),
             'MISMATCHES (alpha_DP != alpha_M4, or witness fails): %d' % len(mism)]
    for x in mism: lines.append('  MISMATCH %s' % x)
    for tag in ('literal20', 'extended'):
        L = [x for x in res if x['set'] == tag]
        D_ = [x for x in L if x['status'] == 'done']
        lines.append('%s: %d instances, %d solved by the DP, %d match, %d aborted/skipped; max states %s; window w range %s..%s; frontier range %s..%s'
                     % (tag, len(L), len(D_), sum(1 for x in D_ if x['match'] == 1), len(L) - len(D_),
                        max((x['max_states'] for x in D_), default='-'), min((x['window_w'] for x in L), default='-'),
                        max((x['window_w'] for x in L), default='-'), min((x['frontier'] for x in L), default='-'),
                        max((x['frontier'] for x in L), default='-')))
    from collections import Counter
    cov = Counter((x['beta'], x['X']) for x in done)
    lines.append('solved instances per (beta, X): ' + ', '.join('%s/%s:%d' % (b, X, c) for (b, X), c in sorted(cov.items(), key=lambda z: (float(z[0][0]), int(z[0][1])))))
    lines.append('total %.1f s' % (time.perf_counter() - t_all))
    open(os.path.join(DATA, 'm5_m4recheck.txt'), 'w', encoding='utf8').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

# ------------------------------------------------------------------ B3(b)
def ceil_pow(X, beta):
    beta = Fraction(beta); a, b = beta.numerator, beta.denominator
    T = X ** a; N = int(math.ceil(X ** (a / b)))
    while N > 0 and (N - 1) ** b >= T: N -= 1
    while N ** b < T: N += 1
    return N

def round_pow(X, beta):
    beta = Fraction(beta); a, b = beta.numerator, beta.denominator
    T = (2 ** b) * X ** a; N = int(round(X ** (a / b)))
    while N > 0 and (2 * N - 1) ** b > T: N -= 1
    while (2 * N + 1) ** b <= T: N += 1
    return N

def norm_beta(s):
    return s.rstrip('0').rstrip('.') if '.' in s else s

def b3b():
    rows = list(csv.DictReader(open(os.path.join(DATA, 'm4_conflict.csv'), encoding='utf8')))
    best = {}
    for k, r in enumerate(rows):
        if r['verified'] != '1': continue
        key = (norm_beta(r['beta']), int(r['X']))
        v = min(float(r['d1']), float(r['d2']))         # selection only (not decisive)
        if key not in best or v > best[key][0]: best[key] = (v, k, r)
    fields = ['X', 'beta', 'row', 'Etype', 'S1kind', 'd1_target', 'S1size', 'alpha_M4', 'T_size', 'T_method', 'M', 'maxS',
              'Xstar', 'Ystar', 'd1', 'd2', 'min_d', 'min_d2_exact', 'restricted_min_d_M4', 'check']
    recs = []
    with open(os.path.join(DATA, 'm5_baselines_b.csv'), 'w', newline='', encoding='utf8') as fh:
        wr = csv.DictWriter(fh, fieldnames=fields); wr.writeheader()
        for key in sorted(best, key=lambda z: (float(z[0]), z[1])):
            v, k, r = best[key]
            beta, X = key
            t0 = time.perf_counter()
            S1, E = rebuild(r)
            ed, w, DS = graph(E, S1)
            assert len(S1) == int(r['S1size']) and len(E) == int(r['E']) and len(ed) == int(r['edges'])
            try:
                a, Ti, mx = alpha_dp(E, ed, w, cap=10 ** 6, deadline=time.perf_counter() + 60)
                T = [E[i] for i in Ti]; how = 'exact DP'
            except TooMany:
                adj, _ = m4.conflict_graph(E, S1)
                lo, up, exf, Tidx = m4.solve_alpha(adj, 2.0, 3.0, random.Random(int(r['seed']) + 12345))
                T = sorted(E[i] for i in Tidx); how = 'm4 solver lower bound (exact=%d)' % int(exf)
            assert verify_indep(T, E, S1)
            fb = Fraction(beta)
            M = ceil_pow(X, fb) + X                              # N11 4.1: M = ceil(X^beta) + ceil(X)
            assert max(E) <= ceil_pow(X, fb)
            S = sorted(S1 + [x + M for x in T])
            maxS = S[-1]
            Xs = max(X, int(maxS ** (1 / float(fb))) - 2)
            while round_pow(Xs, fb) < maxS: Xs += 1             # smallest X* with round(X*^beta) >= max S
            Ys = round_pow(Xs, fb)
            a1 = sum(1 for s in S if s <= Xs); b1 = sum(1 for s in S if s <= Ys)
            val = min(Fraction(a1 * a1, Xs), Fraction(b1 * b1, Ys))
            ok = mc.is_sidon_np(S)
            row = dict(X=X, beta=beta, row=k + 2, Etype=r['Etype'], S1kind=r['S1kind'], d1_target=r['d1_target'],
                       S1size=len(S1), alpha_M4=r['alpha_lower'], T_size=len(T), T_method=how, M=M, maxS=maxS, Xstar=Xs,
                       Ystar=Ys, d1=round(a1 / math.sqrt(Xs), 4), d2=round(b1 / math.sqrt(Ys), 4),
                       min_d=round(math.sqrt(val), 4), min_d2_exact=str(val), restricted_min_d_M4=round(v, 4), check=int(ok))
            wr.writerow(row); fh.flush()
            recs.append(dict(name='B3b beta=%s X=%d placed at X*=%d' % (beta, X, Xs), X=Xs, Y=Ys,
                             S1=[s for s in S if s <= Xs], T=[s for s in S if s > Xs],
                             claims=dict(S1_size=a1, T_size=b1 - a1)))
            print('beta=%s X=%d row %d |S1|=%d |T|=%d (%s, M4 %s) X*=%d Y*=%d d1=%.4f d2=%.4f min=%.4f (restricted %.4f) ok=%s %.1fs'
                  % (beta, X, k + 2, len(S1), len(T), how, r['alpha_lower'], Xs, Ys, a1 / math.sqrt(Xs), b1 / math.sqrt(Ys),
                     math.sqrt(val), v, ok, time.perf_counter() - t0))
    json.dump(recs, open(os.path.join(DATA, 'm5_baselines_b_verify.json'), 'w', encoding='utf8'))

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if cmd == 'selftest': _selftest()
    elif cmd == 'b4': b4(float(sys.argv[2]) if len(sys.argv) > 2 else 600.0)
    elif cmd == 'b3b': b3b()
    else: print(__doc__)
