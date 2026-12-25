import sys, numpy as np, time
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from core import *
I,N=minimal_idem_sqzero(); X=np.concatenate([I,N])
def count(S,Si=None):
    if Si is None: Si=gf2_inv(S)
    return int((kerdims(X,S,Si)>1).sum())
def has_pair(S,Si):
    for s,e in ((0,32),(32,160),(160,672),(672,2720)):
        if (kerdims(X[s:e],S,Si)>1).any(): return True
    return (kerdims(X,S,Si)>1).any()
