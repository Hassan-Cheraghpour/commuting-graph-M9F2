import numpy as np, galois, sys
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
GF=galois.GF(8)   # x^3+x+1
C=np.array([[0,0,1],[1,0,1],[0,1,0]])
Cg=GF(C)
# eigenvector of C for primitive element a
a=GF.primitive_element
assert a**3+a+GF(1)==GF(0)
w=(Cg-a*GF.Identity(3)).null_space()[0]   # row vector, (C - a) w = 0 ?
w=GF(w)
if not np.all(Cg@w==a*w):
    raise SystemExit('eig fail')
def frob(M,k=1):
    out=M
    for _ in range(k): out=out**2
    return out
I3=GF.Identity(3)
cols=[]
for k in range(3):       # eigenvalue a^(2^k): block k
    wk=frob(w,k)
    for b in range(3):
        v=GF.Zeros(9); v[3*b:3*b+3]=wk; cols.append(v)
Xi=GF(np.stack(cols,1)); Xii=np.linalg.inv(Xi)
def Z_of(S): return Xii@GF(S%2)@Xi
def blk(Z,j,i): return Z[3*j:3*j+3,3*i:3*i+3]
def S_of(Zcol):  # Zcol=[Z00,Z10,Z20]; build full Z with Z_{j+k,k}=Z_{j0}^{sigma^k}
    Z=GF.Zeros((9,9))
    for j in range(3):
        for k in range(3):
            Z[3*((j+k)%3):3*((j+k)%3)+3,3*k:3*k+3]=frob(Zcol[j],k)
    S=Xi@Z@Xii
    return S
if __name__=='__main__':
    rng=np.random.default_rng(0)
    S=rng.integers(0,2,(9,9))
    Z=Z_of(S)
    ok=all(np.all(blk(Z,(j+1)%3,(i+1)%3)==frob(blk(Z,j,i))) for j in range(3) for i in range(3))
    print('Frobenius block relation Z_{j+1,i+1}=Z_ji^sigma:',ok)
    S2=S_of([blk(Z,j,0) for j in range(3)])
    print('reconstruct S over F2:',np.all(S2==GF(S%2)))
    c9=GF(np.kron(np.eye(3,dtype=int),C)); D=Xii@c9@Xi
    print('Xi^-1 c Xi diagonal by blocks:',np.all(D==GF(np.diag([a]*3+[a**2]*3+[a**4]*3))))
