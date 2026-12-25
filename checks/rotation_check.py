import sys,numpy as np, glob
import os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,'..','code'))
from zform import GF, frob, Z_of, blk, S_of, Xi, Xii, C
# stage1/stage2 file consistency
d=os.path.join(HERE,'..','data')+os.sep
for nm,f in [('B_None','B'),('C_0','C0'),('C_1','C1'),('C_2','C2')]:
    a=set(int(x) for x in np.load(d+f+'_stage1_reps.npy'))
    b=set(int(p.split('_')[-1][:-4]) for p in glob.glob(d+f'st2_{nm}_*.npy'))
    print(nm,'stage1 reps == stage2 files:',a==b)
# rotation = multiplication by a Galois matrix T in GL9(F2) normalizing K
I3=GF.Identity(3)
P=GF.Zeros((9,9))
for k in range(3):
    for i in range(3): P[3*((k+1)%3)+i,3*k+i]=1
rng=np.random.default_rng(5)
c9=GF(np.kron(np.eye(3,dtype=int),C))
def rot(Zs): return [frob(Zs[2]),frob(Zs[0]),frob(Zs[1])]
# find T over F2 with S_of(rot(Zs(S))) = S@T or T@S for all S: solve from a few S
ok=0
Ts=[]
for t in range(200):
    Si=rng.integers(0,2,(9,9)); S=GF(Si)
    if np.linalg.det(S)==0: continue
    Z=Z_of(Si); Zs=[blk(Z,j,0) for j in range(3)]
    S2=S_of(rot(Zs))
    Ts.append((S,S2))
    if len(Ts)==40: break
for side in ['right']:
    S,S2=Ts[0]; T=(np.linalg.inv(S)@S2) if side=='right' else (S2@np.linalg.inv(S))
    good=all(np.all((S@T if side=='right' else T@S)==S2) for S,S2 in Ts)
    inF2=np.all((np.array(T)<=1))
    # T normalizes K = F2[c]: T^-1 c T in span{1,c,c^2}
    cc=np.linalg.inv(T)@c9@T
    span=[GF.Identity(9),c9,c9@c9]
    import itertools
    inK=any(np.all(sum((s for s,b in zip(span,bits) if b),GF.Zeros((9,9)))==cc) for bits in itertools.product([0,1],repeat=3))
    print(side,'consistent T for 40 S:',good,' T over F2:',inF2,' T normalizes K:',inK)
