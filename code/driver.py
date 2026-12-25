"""Checkpointed driver for Problem 10.3. usage: python3 driver.py PART WORKER NWORKERS [LIMIT]
PART = A0..A5 (main case, Z1 class k) or BC (remaining cases). Results appended to out_PART_WORKER.txt; progress in ckpt_PART_WORKER.json"""
import numpy as np, sys, json, os, glob, time
from orb import *
from zform import S_of
from nf import reps, stabs
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from common import has_pair
from core import gf2_inv
part,w,nw=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); limit=int(sys.argv[4]) if len(sys.argv)>4 else None
ck=f'ckpt_{part}_{w}.json'; st=json.load(open(ck)) if os.path.exists(ck) else {'pos':0,'tested':0,'bad':[]}
out=open(f'out_{part}_{w}.txt','a')
_lin={}
def S_fast(Zcol):
    # S depends F2-linearly on the 81 bits of (Z0,Z1,Z2): cache images of bit-chunks
    S=np.zeros((9,9),dtype=np.uint8)
    for j in range(3):
        code=enc(Zcol[j])
        for c in range(3):
            v=(code>>(9*c))&511
            key=(j,c,v)
            if key not in _lin:
                zc=[GF.Zeros((3,3)) for _ in range(3)]; zc[j]=dec(v<<(9*c))
                _lin[key]=np.array(S_of(zc)).astype(np.uint8)
            S^=_lin[key]
    return S
def test(Zcol):
    S=S_fast(Zcol); Si=gf2_inv(S)
    if Si is None: return None
    return has_pair(S,Si), S
t0=time.time(); n=0
if part.startswith('A'):
    k=list(reps)[int(part[1])]; R=reps[k]
    tabs=[lin_table(lambda Z,s=s: frob(s,2)@Z@np.linalg.inv(s)) for s in stabs[k]]
    CH=1<<int(os.environ.get("CHB","16")); chunks=range((1<<27)//CH)
    for ci in chunks:
        if ci%nw!=w or ci<st['pos']: continue
        x=np.arange(ci*CH,(ci+1)*CH,dtype=np.int64)
        m=x.copy()
        for tb in tabs: m=np.minimum(m,apply(tb,x))
        for code in x[m==x]:
            r=test([I3,R,dec(int(code))])
            if r is None: continue
            st['tested']+=1; n+=1
            if not r[0]: st['bad'].append(int(code)); out.write(f'NOPAIR {part} {int(code)}\n'); out.flush()
        st['pos']=ci+1; json.dump(st,open(ck,'w'))
        if limit and n>=limit: break
else:
    files=sorted(glob.glob('st2_*.npy')); items=[]
    for f in files:
        _,name,r,R1=f[:-4].split('_'); arr=np.load(f)
        for c in arr: items.append((name,r,int(R1),int(c)))
    for idx,(name,r,R1,c) in enumerate(items):
        if idx%nw!=w or idx<st['pos']: continue
        Z0=I3 if name=='B' else GF.Zeros((3,3))
        if name=='C':
            for i in range(int(r)): Z0[i,i]=1
        res=test([Z0,dec(R1),dec(c)])
        if res is not None:
            st['tested']+=1; n+=1
            if not res[0]: st['bad'].append([name,r,R1,c]); out.write(f'NOPAIR {name} {r} {R1} {c}\n'); out.flush()
        if idx%500==0: st['pos']=idx+1; json.dump(st,open(ck,'w'))
        if limit and n>=limit: break
    st['pos']=idx+1; json.dump(st,open(ck,'w'))
el=time.time()-t0
print(part,w,'tested',n,'in',round(el),'s ->',round(n/max(el,1e-9),1),'per s; no-pair so far',len(st['bad']),flush=True)
