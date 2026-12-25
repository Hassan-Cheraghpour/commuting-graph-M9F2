"""Batched version of the inner test (same mathematics as common.has_pair / core.kerdims)."""
import numpy as np
from core import minimal_idem_sqzero, basisV, batched_rank, gf2_inv
from common import has_pair
I_, N_ = minimal_idem_sqzero(); X = np.concatenate([I_, N_])
X1 = X[:32].astype(np.float32)               # first stage of has_pair
BV = basisV.astype(np.float32)               # 27 x 9 x 9
PACK = (np.uint32(1) << np.arange(27, dtype=np.uint32))
def batch_inv(S):
    """S: (N,9,9) uint8 over F2. returns (inv (N,9,9) uint8, ok mask)"""
    N = len(S); w = (np.uint32(1) << np.arange(9, dtype=np.uint32))
    rows = (S.astype(np.uint32) * w).sum(2).astype(np.uint32) | (np.uint32(1) << (9 + np.arange(9, dtype=np.uint32)))[None, :]
    used = np.zeros((N, 9), bool); ar = np.arange(N); ok = np.ones(N, bool); piv_all = np.zeros((N, 9), np.int64)
    for bit in range(9):
        m = np.uint32(1 << bit)
        has = ((rows & m) != 0) & ~used
        anyp = has.any(1); ok &= anyp
        piv = np.argmax(has, 1); piv_all[:, bit] = piv
        prow = rows[ar, piv]
        elim = ((rows & m) != 0); elim[ar, piv] = False
        elim &= anyp[:, None]
        rows ^= np.where(elim, prow[:, None], np.uint32(0))
        used[ar[anyp], piv[anyp]] = True
    invrows = rows[ar[:, None], piv_all] >> 9          # (N,9) row c of inverse
    inv = ((invrows[:, :, None] >> np.arange(9, dtype=np.uint32)) & 1).astype(np.uint8)
    return inv, ok
def stage_x(S, Si, Xg):
    N = len(S); k = len(Xg)
    P = np.matmul(np.matmul(S.astype(np.float32)[:, None], Xg[None]), Si.astype(np.float32)[:, None]) % 2
    PB = np.matmul(P[:, :, None], BV[None, None]); BP = np.matmul(BV[None, None], P[:, :, None])
    comm = ((PB + BP) % 2).astype(np.uint32).reshape(N * k, 27, 81).transpose(0, 2, 1)
    rows = (comm * PACK).sum(2).astype(np.uint32)
    return ((27 - batched_rank(rows)).reshape(N, k) > 1).any(1)
def has_pair_batch(S, Si, groups=(4, 4, 8, 16)):
    out = np.zeros(len(S), bool); idx = np.arange(len(S)); start = 0
    for g in groups:
        if len(idx) == 0: break
        r = stage_x(S[idx], Si[idx], X1[start:start+g]); start += g
        out[idx[r]] = True; idx = idx[~r]
    for i in np.nonzero(~out)[0]:                     # rare: full original test
        out[i] = has_pair(S[i], Si[i])
    return out
