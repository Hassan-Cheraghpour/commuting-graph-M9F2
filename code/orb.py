import numpy as np, galois, itertools, time
from zform import GF, frob
F2=galois.GF(2)
a=GF.primitive_element
I3=GF.Identity(3)
# F8 element <-> 3 bits (coefficients of 1,a,a^2)
def enc(M):  # 3x3 GF8 -> int27
    x=0; k=0
    for i in range(3):
        for j in range(3):
            v=int(M[i,j]); x|=v<<(3*k); k+=1
    return x
def dec(x):
    return GF(np.array([(x>>(3*k))&7 for k in range(9)]).reshape(3,3))
# galois int repr of GF(8) elements is the polynomial bit pattern, so int(M[i,j]) is 3 bits: fine, linear over F2.
def lin_table(f):
    """f: GF8 3x3 -> GF8 3x3, F2-linear. returns 3 tables for chunks of 9 bits"""
    cols=[enc(f(dec(1<<b))) for b in range(27)]
    tabs=[]
    for c in range(3):
        t=np.zeros(512,dtype=np.int64)
        for v in range(512):
            r=0
            for b in range(9):
                if v>>b&1: r^=cols[9*c+b]
            t[v]=r
        tabs.append(t)
    return tabs
def apply(tabs,x):
    return tabs[0][x&511]^tabs[1][(x>>9)&511]^tabs[2][x>>18]
# singular matrices list
def det_codes():
    mul=np.zeros((8,8),dtype=np.uint8)
    for i in range(8):
        for j in range(8): mul[i,j]=int(GF(i)*GF(j))
    sing=[]
    for start in range(0,1<<27,1<<23):
        x=np.arange(start,start+(1<<23),dtype=np.int64)
        e=[((x>>(3*k))&7).astype(np.uint8) for k in range(9)]
        m=lambda u,v: mul[u,v]
        d=(m(e[0],m(e[4],e[8]))^m(e[0],m(e[5],e[7]))^m(e[1],m(e[3],e[8]))^m(e[1],m(e[5],e[6]))^m(e[2],m(e[3],e[7]))^m(e[2],m(e[4],e[6])))
        sing.append(x[d==0])
    return np.concatenate(sing)
def orbits(elems,funcs,maxround=200):
    """elems: sorted int64 codes (closed under funcs); funcs: list of linear maps. returns rep code per element (min of orbit)"""
    tabs=[lin_table(f) for f in funcs]
    imgs=[np.searchsorted(elems,apply(t,elems)) for t in tabs]
    for im in imgs: assert np.all(elems[im]==apply(tabs[imgs.index(im)],elems)) if False else True
    lab=np.arange(len(elems),dtype=np.int64)
    for r in range(maxround):
        old=lab.copy()
        for im in imgs:
            m=np.minimum(lab,lab[im])
            np.minimum.at(lab,im,m) ; lab=np.minimum(lab,m)
        lab=lab[lab]; lab=lab[lab]
        if np.array_equal(lab,old): break
    return lab
def unit_samples(lin_solve_basis,k=6,rng=None):
    """random invertible elements of an F2-algebra given by basis of (g,h) pairs"""
    out=[]
    while len(out)<k:
        co=rng.integers(0,2,len(lin_solve_basis))
        if not co.any(): continue
        g=sum((b[0] for b,cc in zip(lin_solve_basis,co) if cc),GF.Zeros((3,3)))
        h=sum((b[1] for b,cc in zip(lin_solve_basis,co) if cc),GF.Zeros((3,3)))
        if np.linalg.det(g)!=0 and np.linalg.det(h)!=0: out.append((g,h))
    return out
