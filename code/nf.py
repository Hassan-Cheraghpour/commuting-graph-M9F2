import numpy as np, galois, itertools, sys, time
from zform import GF, frob, Z_of, blk, S_of
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from common import count, has_pair
from core import gf2_inv
I3=GF.Identity(3)
# F2-linear structure of M3(F8): 27 bits. basis E_k = e_ij * a^m
basis=[]
for i in range(3):
    for j in range(3):
        for m in range(3):
            E=GF.Zeros((3,3)); E[i,j]=GF.primitive_element**m; basis.append(E)
def to_bits(M):
    v=[]
    for i in range(3):
        for j in range(3):
            vec=GF(M[i,j]).vector()  # high->low in a
            v+= [int(vec[2]),int(vec[1]),int(vec[0])]
    return np.array(v,dtype=np.uint8)
def solve_twisted(A,B):
    """all g with g^sigma A = B g  (F2-linear). returns list of invertible g"""
    cols=[to_bits(frob(E)@A - B@E) for E in basis]
    M=galois.GF(2)(np.stack(cols,1)); ns=M.null_space()
    sols=[]
    for co in itertools.product([0,1],repeat=ns.shape[0]):
        if not any(co): continue
        g=sum((basis[k] for k in range(27) if (sum(int(co[r])*int(ns[r,k]) for r in range(ns.shape[0]))%2)), GF.Zeros((3,3)))
        if np.linalg.det(g)!=0: sols.append(g)
        if len(sols)>2000: break
    return sols,ns.shape[0]
def norm_inv(Z):  # class invariant of N(Z)=Z^{s2} Z^{s} Z
    N=frob(Z,2)@frob(Z,1)@Z
    cp=tuple(int(x) for x in galois.Poly(np.poly(np.array(N)) if False else [1],field=GF).coeffs) if False else None
    D=N-I3
    return (int(np.linalg.matrix_rank(D)),int(np.linalg.matrix_rank(D@D)),int(np.linalg.matrix_rank(D@D@D)),
            tuple(int(x) for x in [np.trace(N), np.trace(N@N), np.linalg.det(N)]))
# find class reps of invertible Z1 under twisted conjugation
rng=np.random.default_rng(1); reps={}
while len(reps)<6:
    Z=GF(rng.integers(0,8,(3,3)))
    if np.linalg.det(Z)==0: continue
    k=norm_inv(Z)
    if k not in reps: reps[k]=Z
stabs={}
for k,R in reps.items():
    st,dim=solve_twisted(R,R); stabs[k]=st
    print('class',k,'stabilizer order',len(st),'kernel dim',dim,flush=True)
def normal_form(S):
    Z=Z_of(S); Zs=[blk(Z,j,0) for j in range(3)]
    if np.linalg.det(Zs[0])==0 or np.linalg.det(Zs[1])==0: return None
    Zi=np.linalg.inv(Zs[0]); Zs=[z@Zi for z in Zs]          # h = Z0 (g=1): Z0 -> I
    k=norm_inv(Zs[1]); R=reps[k]
    sols,_=solve_twisted(Zs[1],R)                              # g^s Z1 = R g  -> g^s Z1 g^-1 = R
    g=sols[0]; gi=np.linalg.inv(g)
    Z2=frob(g,2)@Zs[2]@gi
    # canonical over stabilizer
    best=None
    for s in stabs[k]:
        cand=frob(s,2)@Z2@np.linalg.inv(s); key=tuple(int(x) for x in np.array(cand).flatten())
        if best is None or key<best[0]: best=(key,cand)
    return k,best[0],S_of([I3,R,best[1]])
if __name__=='__main__':
    ok=0; tot=0; t=time.time()
    while tot<30:
        S=rng.integers(0,2,(9,9)).astype(np.uint8)
        if gf2_inv(S) is None: continue
        r=normal_form(S)
        if r is None: continue
        k,key,S2=r; S2=np.array(S2).astype(np.uint8)
        assert gf2_inv(S2) is not None
        c1=count(S); c2=count(S2); tot+=1; ok+=(c1==c2)
    print('normal form preserves partner count:',ok,'of',tot,'time',round(time.time()-t))
