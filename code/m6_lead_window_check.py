"""M6 Step 3, lead: third, independent implementation of S's M_alg (code/m6_singer_route.py).
Base sets D from m5_common (singer/bose/ruzsa) but re-checked here exactly (Sidon mod m; Singer: perfect).
M_alg(theta) = max over ALL units u <= m/2 (no multiplier reduction) and all windows of X = round(m^theta)
consecutive residues of |uD ∩ window|; plain Python two-pointer on sorted rows. Exact integers.
Compares with data/m6_singer_route.csv. Usage (from the repository root): python -X utf8 code/m6_lead_window_check.py
"""
import sys, os, csv, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5_common as mc

THETAS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

def check_base(fam, D, m):
    seen = {}
    for a in D:
        for b in D:
            if a != b:
                d = (a - b) % m
                assert d not in seen, (fam, 'not Sidon mod m')
                seen[d] = 1
    if fam == 'singer':
        assert len(seen) == m - 1, 'not perfect'
    return len(seen)

def window_max(row_sorted, m, X):
    k = len(row_sorted); ext = row_sorted + [x + m for x in row_sorted]
    best = 0; j = 0
    for i in range(k):
        if j < i: j = i
        while j < i + k and ext[j] - ext[i] <= X - 1: j += 1
        best = max(best, j - i)
    return best

def run(fam, par):
    if fam == 'singer': D, m = mc.singer(par), par * par + par + 1
    if fam == 'bose':   D, m = mc.bose(par), par * par - 1
    if fam == 'ruzsa':  D, m = mc.ruzsa(par), par * (par - 1)
    D = sorted(int(x) % m for x in D)
    check_base(fam, D, m)
    Xs = [round(m ** th) for th in THETAS]
    best = [0] * len(THETAS)
    for u in range(1, m // 2 + 1):
        if math.gcd(u, m) != 1: continue
        row = sorted((u * d) % m for d in D)
        for i, X in enumerate(Xs):
            w = window_max(row, m, X)
            if w > best[i]: best[i] = w
    return m, len(D), Xs, best

ref = {}
with open('data/m6_singer_route.csv', encoding='utf8') as f:
    for r in csv.DictReader(f):
        ref[(r['family'], int(r['param']), round(float(r['theta']), 2))] = r
t0 = time.time(); allok = True
for fam in ('singer', 'bose', 'ruzsa'):
    for par in (101, 199):
        m, k, Xs, best = run(fam, par)
        for th, X, M in zip(THETAS, Xs, best):
            r = ref.get((fam, par, th))
            keyM, keyX = 'M_alg', 'X'
            ok = int(r[keyM]) == M and int(r[keyX]) == X
            allok &= ok
            print(f'{fam:6s} {par:4d} m={m:6d} theta={th:.2f} X={X:5d} M_lead={M:3d} M_S={r[keyM]:>3s} {"OK" if ok else "MISMATCH"}')
print('ALL AGREE' if allok else 'SOME MISMATCH', f'runtime {time.time() - t0:.1f} s')
