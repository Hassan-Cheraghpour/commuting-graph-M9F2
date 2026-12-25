import sys, numpy as np, time
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','code'))
from orb import enc, dec, lin_table, apply
from zform import GF, frob, S_of
from nf import reps, stabs
I3=GF.Identity(3)
# row-int tables: S rows as 9-bit ints, linear in 81 bits
TR=np.zeros((3,3,512,9),np.uint16)
w=(1<<np.arange(9)).astype(np.uint16)
for j in range(3):
    for c in range(3):
        for b in range(9):
            zc=[GF.Zeros((3,3)) for _ in range(3)]; zc[j]=dec(1<<(9*c+b))
            Sb=np.array(S_of(zc)).astype(np.uint16); rb=(Sb*w).sum(1).astype(np.uint16)
            v=np.arange(512); TR[j,c,(v>>b)&1==1]^=rb
def rows_of(c0,c1,x):
    r=np.zeros((len(x),9),np.uint16)
    for c in range(3):
        r^=TR[0,c,(c0>>(9*c))&511]; r^=TR[1,c,(c1>>(9*c))&511]
        r^=TR[2,c,(x>>(9*c))&511]
    return r
def invertible(rows):
    rows=rows.copy(); N=len(rows); ar=np.arange(N); used=np.zeros((N,9),bool); ok=np.ones(N,bool)
    for bit in range(9):
        m=np.uint16(1<<bit); has=((rows&m)!=0)&~used; anyp=has.any(1); ok&=anyp
        piv=np.argmax(has,1); prow=rows[ar,piv]
        el=(rows&m)!=0; el[ar,piv]=False; el&=anyp[:,None]
        rows^=np.where(el,prow[:,None],np.uint16(0)); used[ar[anyp],piv[anyp]]=True
    return ok
def fixed_basis(tab):
    # fixed space of linear map on F2^27: kernel of (A - I)
    cols=[int(apply(tab,np.array([1<<b]))[0])^(1<<b) for b in range(27)]
    M=np.array([[(cols[b]>>r)&1 for b in range(27)] for r in range(27)],np.uint8)
    import galois; ns=galois.GF(2)(M).null_space()
    return [int(sum(int(ns[i,b])<<b for b in range(27))) for i in range(ns.shape[0])]
def span_iter(basis,chunk=1<<22):
    d=len(basis); B=np.array(basis,np.int64)
    tot=1<<d
    for s in range(0,tot,chunk):
        idx=np.arange(s,min(tot,s+chunk),dtype=np.int64); x=np.zeros(len(idx),np.int64)
        for i in range(d): x^=np.where((idx>>i)&1==1,B[i],0)
        yield x
cI=enc(I3)
res={}
for ci,k in enumerate(reps):
    R=reps[k]; cR=enc(R); t=time.time(); total=0
    for s in stabs[k]:
        tab=lin_table(lambda Z,s=s: frob(s,2)@Z@np.linalg.inv(s))
        fb=fixed_basis(tab); cnt=0
        for x in span_iter(fb): cnt+=int(invertible(rows_of(cI,cR,x)).sum())
        total+=cnt
    orbits=total/len(stabs[k])
    print(f'A{ci} stab {len(stabs[k])} Burnside orbits with invertible S = {orbits}  ({round(time.time()-t)} s)',flush=True)
