"""Faster drop-in replacement for driver.py (same arguments, same checkpoint and output files, so it resumes old checkpoints).
usage: python driver_fast.py PART WORKER NWORKERS [LIMIT]"""
import numpy as np, sys, json, os, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orb import *
from zform import S_of
from nf import reps, stabs
from fastcore import batch_inv, has_pair_batch
part,w,nw=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); limit=int(sys.argv[4]) if len(sys.argv)>4 else None
ck=f'ckpt_{part}_{w}.json'; st=json.load(open(ck)) if os.path.exists(ck) else {'pos':0,'tested':0,'bad':[]}
out=open(f'out_{part}_{w}.txt','a')
# S is F2-linear in the 81 bits of (Z0,Z1,Z2): tables TAB[j][c][v] = S of the bit-chunk v in chunk c of block j
TAB=np.zeros((3,3,512,9,9),np.uint8)
for j in range(3):
    for c in range(3):
        for b in range(9):
            zc=[GF.Zeros((3,3)) for _ in range(3)]; zc[j]=dec(1<<(9*c+b))
            Sb=np.array(S_of(zc)).astype(np.uint8)
            v=np.arange(512); TAB[j,c,(v>>b)&1==1]^=Sb
def S_codes(codes):
    """codes: (N,3) int64 array of block codes -> (N,9,9) uint8"""
    S=np.zeros((len(codes),9,9),np.uint8)
    for j in range(3):
        for c in range(3): S^=TAB[j,c,(codes[:,j]>>(9*c))&511]
    return S
def run(codes):
    S=S_codes(codes); Si,ok=batch_inv(S)
    S,Si,codes=S[ok],Si[ok],codes[ok]
    good=has_pair_batch(S,Si)
    return len(S), codes[~good]
t0=time.time(); n=0
if part.startswith('A'):
    k=list(reps)[int(part[1])]; R=reps[k]
    tabs=[lin_table(lambda Z,s=s: frob(s,2)@Z@np.linalg.inv(s)) for s in stabs[k]]
    cI,cR=enc(I3),enc(R)
    CH=1<<int(os.environ.get("CHB","16"))
    for ci in range((1<<27)//CH):
        if ci%nw!=w or ci<st['pos']: continue
        x=np.arange(ci*CH,(ci+1)*CH,dtype=np.int64); m=x.copy()
        for tb in tabs: m=np.minimum(m,apply(tb,x))
        x=x[m==x]
        codes=np.stack([np.full(len(x),cI),np.full(len(x),cR),x],1)
        t,bad=run(codes); st['tested']+=t; n+=t
        for b in bad: st['bad'].append(int(b[2])); out.write(f'NOPAIR {part} {int(b[2])}\n'); out.flush()
        st['pos']=ci+1; json.dump(st,open(ck,'w'))
        if limit and n>=limit: break
else:
    files=sorted(glob.glob('st2_*.npy')); items=[]
    for f in files:
        _,name,r,R1=f[:-4].split('_'); arr=np.load(f)
        for c in arr: items.append((name,r,int(R1),int(c)))
    def z0code(name,r):
        Z0=I3 if name=='B' else GF.Zeros((3,3))
        if name=='C':
            for i in range(int(r)): Z0[i,i]=1
        return enc(Z0)
    z0={}
    mine=[i for i in range(len(items)) if i%nw==w and i>=st['pos']]
    B=4096
    for s in range(0,len(mine),B):
        blk_=mine[s:s+B]
        codes=np.array([[z0.setdefault((items[i][0],items[i][1]),z0code(items[i][0],items[i][1])),items[i][2],items[i][3]] for i in blk_],dtype=np.int64)
        S=S_codes(codes); Si,ok=batch_inv(S)
        good=has_pair_batch(S[ok],Si[ok]); st['tested']+=int(ok.sum()); n+=int(ok.sum())
        okidx=np.nonzero(ok)[0]
        for j in okidx[~good]:
            name,r,R1,c=items[blk_[j]]; st['bad'].append([name,r,R1,c]); out.write(f'NOPAIR {name} {r} {R1} {c}\n'); out.flush()
        st['pos']=blk_[-1]+1; json.dump(st,open(ck,'w'))
        if limit and n>=limit: break
el=time.time()-t0
print(part,w,'tested',n,'in',round(el),'s ->',round(n/max(el,1e-9),1),'per s; no-pair so far',len(st['bad']),flush=True)
