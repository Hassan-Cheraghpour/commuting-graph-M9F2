"""Independent spot-check of the search result (written after the run; does not touch its files).

For a matrix S in GL9(F2), V = M3(K) (centraliser of c = diag(C,C,C), K = F2[c] ~ F8) and V' = S^-1 V S.
The search claims: some non-scalar X in V commutes with some non-scalar Y in V'.
Here we find an explicit witness (X, Y) with plain Python bit arithmetic (no numpy rank code, no galois)
and verify directly:  X c = c X,  Y = S^-1 B S with B c = c B,  XY = YX,  X and Y not in {0, I}.

Samples: (1) random S in GL9(F2)  (every S lies in some double coset, and the property is invariant);
         (2) random representatives from each enumerated part A0..A5 and BC.
Also checks that the 6 classes used for Z1 are exactly the twisted-conjugacy classes (Lang: they match the
6 conjugacy classes of GL3(F2), centraliser orders 168, 8, 4, 3, 7, 7).
usage: python verify_independent.py [N_RANDOM] [N_PER_PART]
"""
import sys, os, random, itertools, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
N_RANDOM = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
N_PART = int(sys.argv[2]) if len(sys.argv) > 2 else 200
rnd = random.Random(20261225)

# ---------- 9x9 matrices over F2 as lists of 9 row bitmasks (bit j = column j) ----------
def mul(A, B):
    out = []
    for r in A:
        v = 0; j = 0
        while r:
            if r & 1: v ^= B[j]
            r >>= 1; j += 1
        out.append(v)
    return out
def add(A, B): return [a ^ b for a, b in zip(A, B)]
def inv(A):
    n = 9; M = [(A[i] | (1 << (9 + i))) for i in range(n)]
    for c in range(n):
        p = next((i for i in range(c, n) if M[i] >> c & 1), None)
        if p is None: return None
        M[c], M[p] = M[p], M[c]
        for i in range(n):
            if i != c and M[i] >> c & 1: M[i] ^= M[c]
    return [m >> 9 for m in M]
I9 = [1 << i for i in range(9)]
Z9 = [0] * 9
def from_np(S): return [sum(int(S[i][j]) << j for j in range(9)) for i in range(9)]

C3 = [[0, 0, 1], [1, 0, 1], [0, 1, 0]]
c = [0] * 9
for b in range(3):
    for i in range(3):
        for j in range(3):
            if C3[i][j]: c[3 * b + i] |= 1 << (3 * b + j)
# basis of V = centraliser of c (computed from scratch: solve Xc = cX over all 81 entries)
def unit(i, j): M = [0] * 9; M[i] = 1 << j; return M
def nullspace(vecs, nbits):
    """vecs: list of int bitmasks (columns of a linear map, as images). returns basis of kernel as int masks over len(vecs)."""
    rows = [(v, 1 << k) for k, v in enumerate(vecs)]
    basis = []; piv = {}
    for v, tag in rows:
        for b, (pv, pt) in piv.items():
            if v >> b & 1: v ^= pv; tag ^= pt
        if v == 0: basis.append(tag); continue
        b = v.bit_length() - 1
        for bb in list(piv):
            pv, pt = piv[bb]
            if pv >> b & 1: piv[bb] = (pv ^ v, pt ^ tag)
        piv[b] = (v, tag)
    return basis
def flat(M): return sum(r << (9 * i) for i, r in enumerate(M))
units = [unit(i, j) for i in range(9) for j in range(9)]
kern = nullspace([flat(add(mul(E, c), mul(c, E))) for E in units], 81)
def comb(mask, mats):
    M = [0] * 9; k = 0
    while mask:
        if mask & 1: M = add(M, mats[k])
        mask >>= 1; k += 1
    return M
V = [comb(m, units) for m in kern]
assert len(V) == 27, len(V)

def witness(S):
    Si = inv(S)
    Vp = [mul(mul(Si, B), S) for B in V]           # basis of V'
    # candidate X: all rank-one elements of V (as F2-matrices of rank 3) suffice to try first; fall back to all of V
    for X in CANDIDATES:
        ker = nullspace([flat(add(mul(X, Y), mul(Y, X))) for Y in Vp], 81)
        for m in ker:
            Y = comb(m, Vp)
            if Y != Z9 and Y != I9:
                return X, Y, Si
    return None
def check(S):
    w = witness(S)
    if w is None: return False
    X, Y, Si = w
    B = mul(mul(S, Y), Si)                          # Y = S^-1 B S  =>  B = S Y S^-1
    ok = (mul(X, c) == mul(c, X) and mul(B, c) == mul(c, B) and mul(X, Y) == mul(Y, X)
          and X not in (Z9, I9) and Y not in (Z9, I9))
    if not ok: raise SystemExit('WITNESS FAILED VERIFICATION')
    return True

# rank-one-over-K elements of V: u v^T with u,v in K^3; build from F8 arithmetic via c
Kel = [comb(m, [I9, c, mul(c, c)]) for m in range(8)]   # K = F2[c] (9x9, block scalar)
def blockmat(entries):  # 3x3 array of K-elements (as 3x3 blocks) -> 9x9
    M = [0] * 9
    for bi in range(3):
        for bj in range(3):
            E = entries[bi][bj]
            for i in range(3):
                M[3 * bi + i] |= ((E[i] >> 0) & 7) << (3 * bj)   # blocks of a block-scalar matrix
    return M
k3 = [[(Kel[x][i] & 7) for i in range(3)] for x in range(8)]   # 3x3 block of K-element x
kmul = [[next(z for z in range(8) if mul(Kel[x], Kel[y]) == Kel[z]) for y in range(8)] for x in range(8)]
def outer(u, v):
    M = [0] * 9
    for bi in range(3):
        for bj in range(3):
            blk = k3[kmul[u[bi]][v[bj]]]
            for i in range(3): M[3 * bi + i] |= blk[i] << (3 * bj)
    return M
CANDIDATES = []
seen = set()
for u in itertools.product(range(8), repeat=3):
    if not any(u): continue
    for v in itertools.product(range(8), repeat=3):
        if not any(v): continue
        X = outer(u, v); key = tuple(X)
        if key not in seen and X != Z9:
            seen.add(key); CANDIDATES.append(X)
for X in CANDIDATES: assert mul(X, c) == mul(c, X)
CANDIDATES += [b for b in V if b not in (Z9, I9)]       # fall back: every basis element of V

t0 = time.time()
print(f'V has F2-dimension {len(V)}; {len(CANDIDATES)} candidate X', flush=True)
# (1) random S in GL9(F2)
n = bad = 0
while n < N_RANDOM:
    S = [rnd.getrandbits(9) for _ in range(9)]
    if inv(S) is None: continue
    n += 1; bad += not check(S)
print(f'(1) random S in GL9(F2): {n} checked, {bad} without a verified commuting pair  ({time.time()-t0:.0f} s)', flush=True)

# (2) random representatives from each enumerated part, built with the search's own S construction
import numpy as np
sys.path.insert(0, os.getcwd())
from orb import enc, dec, GF, I3, lin_table, apply, frob
from zform import S_of
from nf import reps, stabs, norm_inv, solve_twisted
def S_np(Zcol): return from_np(np.array(S_of(Zcol)).astype(np.uint8))
for pi, k in enumerate(reps):
    R = reps[k]; m = bad = 0
    while m < N_PART:
        S = S_np([I3, R, dec(rnd.getrandbits(27))])
        if inv(S) is None: continue
        m += 1; bad += not check(S)
    print(f'(2) part A{pi} class {k}: {m} checked, {bad} without a verified pair  ({time.time()-t0:.0f} s)', flush=True)
import glob
items = []
for f in sorted(glob.glob('st2_*.npy')):
    _, name, r, R1 = f[:-4].split('_'); arr = np.load(f)
    items += [(name, r, int(R1), int(x)) for x in arr]
m = bad = tries = 0
while m < N_PART and tries < 50 * N_PART:
    tries += 1
    name, r, R1, x = items[rnd.randrange(len(items))]
    Z0 = I3 if name == 'B' else GF.Zeros((3, 3))
    if name == 'C':
        for i in range(int(r)): Z0[i, i] = 1
    S = S_np([Z0, dec(R1), dec(x)])
    if inv(S) is None: continue
    m += 1; bad += not check(S)
print(f'(2) part BC: {m} checked (of {len(items)} items), {bad} without a verified pair  ({time.time()-t0:.0f} s)', flush=True)

# (3) the 6 Z1-classes: random invertible Z must match one of the 6 invariants AND be twisted-conjugate to its rep
m = miss = 0; orders = sorted(len(stabs[k]) for k in reps)
while m < 300:
    Z = GF(np.array([[rnd.randrange(8) for _ in range(3)] for _ in range(3)]))
    if np.linalg.det(Z) == 0: continue
    m += 1; k = norm_inv(Z)
    if k not in reps or not solve_twisted(Z, reps[k])[0]: miss += 1
print(f'(3) classes: stabiliser orders {orders} (GL3(F2) centralisers: [3, 4, 7, 7, 8, 168]); '
      f'{m} random invertible Z1, {miss} not twisted-conjugate to a listed rep  ({time.time()-t0:.0f} s)')
