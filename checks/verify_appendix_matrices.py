"""Verify the claims made about the ten matrices S_1..S_10 of the appendix of
'On the diameter of commuting graphs of matrix algebras over finite fields'.
F = F_2, C = companion matrix of x^3+x+1, c = C+C+C (block diagonal), K = F_2[c] = F_8.
For each S it checks:
 (1) S is invertible over F_2;
 (2) W1 = span(K^S K) has dimension 9 and every nonzero element is invertible (spread set),
     so the first hypothesis of the zero-product theorem fails;
 (3) W2 = span(K K^S) contains a nonzero singular matrix;
 (4) dimensions over F_2 of C(W1) (left nucleus) and of {T : T W1 in W1}, {T : W1 T in W1}
     (expected 1, 3, 3: nuclei of orders 2, 8, 8);
 (5) there are idempotents X in M_3(K), Y in M_3(K)^S, both of rank three, with XY = YX
     (one explicit pair is printed and re-checked; the total number of such pairs among
     K-rank-one idempotents is also reported).
Only numpy is needed.  Usage: python checks/verify_appendix_matrices.py data/appendix_matrices.json
"""
import sys, json, itertools
import numpy as np

def mul(A, B): return (A @ B) % 2
def rank2(M):
    M = (np.array(M) % 2).astype(np.uint8).copy(); r = 0
    rows, cols = M.shape
    for c in range(cols):
        p = next((i for i in range(r, rows) if M[i, c]), None)
        if p is None: continue
        M[[r, p]] = M[[p, r]]
        for i in range(rows):
            if i != r and M[i, c]: M[i] ^= M[r]
        r += 1
    return r
def inv2(A):
    n = len(A); M = np.concatenate([A % 2, np.eye(n, dtype=int)], 1).astype(np.uint8)
    for c in range(n):
        p = next(i for i in range(c, n) if M[i, c]); M[[c, p]] = M[[p, c]]
        for i in range(n):
            if i != c and M[i, c]: M[i] ^= M[c]
    return M[:, n:].astype(int)
def span_basis(mats):
    vecs = np.array([m.reshape(-1) for m in mats]) % 2
    M = vecs.astype(np.uint8).copy(); basis = []
    r = 0; piv = []
    for c in range(M.shape[1]):
        p = next((i for i in range(r, len(M)) if M[i, c]), None)
        if p is None: continue
        M[[r, p]] = M[[p, r]]
        for i in range(len(M)):
            if i != r and M[i, c]: M[i] ^= M[r]
        r += 1
    return [M[i].reshape(9, 9).astype(int) for i in range(r)]
def all_elements(basis):
    for bits in itertools.product([0, 1], repeat=len(basis)):
        if any(bits):
            yield sum((b for b, t in zip(basis, bits) if t), np.zeros((9, 9), int)) % 2
def solve_dim(cond_rows):
    # dimension of the solution space {T in M_9(F_2)} of a homogeneous linear system
    return 81 - rank2(np.array(cond_rows))

C = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 0]])
I3 = np.eye(3, dtype=int)
Kblk = [np.zeros((3, 3), int)] + [np.linalg.matrix_power(C, e) % 2 for e in range(7)]  # 0, C^0..C^6
Kel = [np.kron(np.eye(3, dtype=int), b) for b in Kblk]   # the 8 elements of K in M_9(F_2)
def k_mat(entries):  # 3x3 matrix over K (entries as 3x3 blocks) -> 9x9
    return np.block([[entries[i][j] for j in range(3)] for i in range(3)]) % 2

# K-rank-one idempotents X = u w^T with w^T u = 1, u in P^2(F_8)
F8 = list(range(8))  # index into Kblk; multiplication via blocks
def bmul(a, b): return (a @ b) % 2
def badd(a, b): return (a + b) % 2
nonzero = Kblk[1:]
idem = []
us = []
for u in itertools.product(range(8), repeat=3):
    if not any(u): continue
    first = next(i for i in range(3) if u[i])
    if u[first] != 1: continue           # normalized: first nonzero entry = 1 (Kblk[1] = identity)
    us.append(u)
for u in us:
    for w in itertools.product(range(8), repeat=3):
        s = np.zeros((3, 3), int)
        for i in range(3): s = badd(s, bmul(Kblk[w[i]], Kblk[u[i]]))
        if np.array_equal(s, I3):
            idem.append(k_mat([[bmul(Kblk[u[i]], Kblk[w[j]]) for j in range(3)] for i in range(3)]))
idem = np.array(idem)
assert len(idem) == 73 * 64
assert all(np.array_equal(mul(X, X), X) and rank2(X) == 3 for X in idem[:50])

mats = json.load(open(sys.argv[1]))
allok = True
for k, Sl in enumerate(mats, 1):
    S = np.array(Sl); ok = True
    r = rank2(S); ok &= (r == 9)
    Si = inv2(S)
    KS = [mul(mul(Si, a), S) for a in Kel]
    W1 = span_basis([mul(a, b) for a in KS for b in Kel])
    W2 = span_basis([mul(b, a) for a in KS for b in Kel])
    spread1 = len(W1) == 9 and all(rank2(M) == 9 for M in all_elements(W1))
    sing2 = any(rank2(M) < 9 for M in all_elements(W2))
    ok &= spread1 and sing2
    # nuclei: linear conditions on T (81 unknowns, column-major vec)
    E = [np.eye(81, dtype=int)[i].reshape(9, 9) for i in range(81)]
    # complement test: M in W1  <=> M reduced against W1 basis is 0; build projector via augmented rank
    Wv = np.array([w.reshape(-1) for w in W1])
    # functionals vanishing on W1: null space of Wv (as 9x81), dimension 72
    A = Wv.astype(np.uint8).copy()
    # compute null space over F2
    def nullspace(A):
        A = A.copy() % 2; m, n = A.shape; r = 0; pivs = []
        for c in range(n):
            p = next((i for i in range(r, m) if A[i, c]), None)
            if p is None: continue
            A[[r, p]] = A[[p, r]]
            for i in range(m):
                if i != r and A[i, c]: A[i] ^= A[r]
            pivs.append(c); r += 1
        free = [c for c in range(n) if c not in pivs]; N = []
        for f in free:
            v = np.zeros(n, np.uint8); v[f] = 1
            for i, pc in enumerate(pivs):
                if A[i, f]: v[pc] = 1
            N.append(v)
        return np.array(N, int)
    Phi = nullspace(A)            # 72 x 81
    def dim_stab(side):
        rows = []
        for w in W1:
            imgs = np.array([(mul(e, w) if side == 'left' else mul(w, e)).reshape(-1) for e in E]).T  # 81 x 81
            rows.append((Phi @ imgs) % 2)
        return solve_dim(np.vstack(rows))
    rows = []
    for w in W1:
        imgs = np.array([((mul(e, w) + mul(w, e)) % 2).reshape(-1) for e in E]).T
        rows.append(imgs)
    dC = solve_dim(np.vstack(rows))
    dL, dR = dim_stab('left'), dim_stab('right')
    # commuting rank-three idempotents
    Y = np.einsum('ij,njk,kl->nil', Si, idem, S) % 2
    npairs = 0; ex = None
    for X in idem:
        XY = np.einsum('ij,njk->nik', X, Y) % 2
        YX = np.einsum('nij,jk->nik', Y, X) % 2
        hit = np.all((XY == YX).reshape(len(Y), -1), 1)
        c = int(hit.sum()); npairs += c
        if c and ex is None: ex = (X, Y[np.argmax(hit)])
    if ex is not None:
        X0, Y0 = ex
        C9 = np.kron(np.eye(3, dtype=int), C)
        SYSi = mul(mul(S, Y0), Si)
        cert = (np.array_equal(mul(X0, X0), X0) and np.array_equal(mul(Y0, Y0), Y0)
                and rank2(X0) == 3 and rank2(Y0) == 3
                and np.array_equal(mul(X0, C9), mul(C9, X0))        # X in M_3(K) = C(c)
                and np.array_equal(mul(SYSi, C9), mul(C9, SYSi))    # Y in M_3(K)^S
                and np.array_equal(mul(X0, Y0), mul(Y0, X0)))
    else:
        cert = False
    ok &= cert and (dC, dL, dR) in [(1, 3, 3)]
    allok &= ok
    print(f'S_{k}: invertible={r==9}  W1 dim={len(W1)} spread set={spread1}  W2 has singular={sing2}  '
          f'dim C(W1)={dC} dim{{T:TW1<=W1}}={dL} dim{{T:W1T<=W1}}={dR}  '
          f'commuting rank-3 idempotent pairs={npairs} (certificate ok={cert})  -> {"OK" if ok else "FAIL"}', flush=True)
print('ALL CLAIMS VERIFIED' if allok else 'SOME CHECK FAILED')
