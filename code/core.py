"""Exact test of d(A, S^-1 A S) for p=3 over F2 (K = F8 inside M9(F2)).

V  = M3(K) = centraliser of K = F2[c], c = diag(C,C,C), C companion of x^3+x+1.
V' = S^-1 V S.
d(A, A^S) <= 5  iff  some non-scalar X in V commutes with some non-scalar Y in V'.
It suffices to test "minimal" X: rank-one K-idempotents, rank-one square-zero,
and generators of subfields ~F8 (incl. K itself).
"""
import numpy as np, itertools

C = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0]], dtype=np.uint8)
I3 = np.eye(3, dtype=np.uint8)
def mm(a, b): return (a.astype(np.int64) @ b.astype(np.int64) % 2).astype(np.uint8)
C2 = mm(C, C)
Kel = [((a * I3 + b * C + c * C2) % 2).astype(np.uint8) for a, b, c in itertools.product([0, 1], repeat=3)]
idx = {k.tobytes(): i for i, k in enumerate(Kel)}
MUL = np.array([[idx[mm(Kel[i], Kel[j]).tobytes()] for j in range(8)] for i in range(8)])
ADD = np.array([[idx[(Kel[i] ^ Kel[j]).tobytes()] for j in range(8)] for i in range(8)])
ZERO = idx[np.zeros((3, 3), np.uint8).tobytes()]; ONE = idx[I3.tobytes()]
INV = [None] * 8
for i in range(8):
    for j in range(8):
        if MUL[i, j] == ONE: INV[i] = j

def emb(M):
    E = np.zeros((9, 9), np.uint8)
    for i in range(3):
        for j in range(3): E[3*i:3*i+3, 3*j:3*j+3] = Kel[M[i][j]]
    return E

vecs = list(itertools.product(range(8), repeat=3))
def norm(u):
    for x in u:
        if x != ZERO: return tuple(MUL[INV[x], y] for y in u)
proj = sorted({norm(u) for u in vecs if any(x != ZERO for x in u)})
def dot(u, v):
    s = ZERO
    for a, b in zip(u, v): s = ADD[s, MUL[a, b]]
    return s
def outer(u, v): return [[MUL[u[i], v[j]] for j in range(3)] for i in range(3)]

def minimal_idem_sqzero():
    I, N = [], []
    for u in proj:
        for v in vecs:
            if all(x == ZERO for x in v): continue
            d = dot(u, v)
            if d == ONE: I.append(emb(outer(u, v)))
            elif d == ZERO: N.append(emb(outer(u, v)))
    return np.array(I), np.array(N)

def gf2_inv(S):
    n = len(S); A = np.concatenate([S % 2, np.eye(n, dtype=np.uint8)], 1).astype(np.uint8)
    for c in range(n):
        p = [i for i in range(c, n) if A[i, c]]
        if not p: return None
        A[[c, p[0]]] = A[[p[0], c]]
        for i in range(n):
            if i != c and A[i, c]: A[i] ^= A[c]
    return A[:, n:]

basisV = []
for i in range(3):
    for j in range(3):
        for B in (I3, C, C2):
            M = np.zeros((9, 9), np.uint8); M[3*i:3*i+3, 3*j:3*j+3] = B; basisV.append(M)
basisV = np.array(basisV)  # 27 x 9 x 9

def batched_rank(rows):
    """rows: (N, R) uint32 bitmasks over <=32 columns. returns ranks (N,)"""
    rows = rows.copy(); N, R = rows.shape
    rank = np.zeros(N, np.int64)
    used = np.zeros((N, R), bool)
    ar = np.arange(N)
    for bit in range(32):
        m = np.uint32(1 << bit)
        has = ((rows & m) != 0) & ~used
        anyp = has.any(1)
        if not anyp.any(): continue
        piv = np.argmax(has, 1)
        prow = rows[ar, piv]
        elim = ((rows & m) != 0)
        elim[ar, piv] = False
        rows ^= np.where(elim, prow[:, None], np.uint32(0))
        sel = anyp
        used[ar[sel], piv[sel]] = True
        rank += anyp
    return rank

PACK = (np.uint32(1) << np.arange(27, dtype=np.uint32))

def kerdims(Xs, S, Si=None):
    """For each X in Xs, dim of {Y in V' : XY=YX}. (>=1 because I in V')."""
    if Si is None: Si = gf2_inv(S)
    Bp = np.einsum('ij,njk,kl->nil', Si.astype(np.int64), basisV.astype(np.int64), S.astype(np.int64)) % 2
    X = Xs.astype(np.int64)
    out = np.empty(len(Xs), np.int64)
    for s in range(0, len(Xs), 2048):
        Xb = X[s:s+2048]
        comm = (np.einsum('aij,njk->anik', Xb, Bp) + np.einsum('nij,ajk->anik', Bp, Xb)) % 2  # a,27,9,9
        comm = comm.reshape(len(Xb), 27, 81).transpose(0, 2, 1)  # a,81,27
        rows = (comm.astype(np.uint32) * PACK).sum(2).astype(np.uint32)
        out[s:s+2048] = 27 - batched_rank(rows)
    return out

def dim_intersection(S, Si=None):
    if Si is None: Si = gf2_inv(S)
    Bp = np.einsum('ij,njk,kl->nil', Si.astype(np.int64), basisV.astype(np.int64), S.astype(np.int64)) % 2
    M = np.concatenate([basisV.reshape(27, 81), Bp.reshape(27, 81)]).astype(np.uint32)
    # rank of 54x81 -> pack along 81 using python ints
    rows = [int(''.join(map(str, r)), 2) for r in M]
    r = 0; rows = list(rows)
    for bit in range(81):
        piv = next((i for i in range(r, len(rows)) if rows[i] >> bit & 1), None)
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i] >> bit & 1: rows[i] ^= rows[r]
        r += 1
    return 54 - r
