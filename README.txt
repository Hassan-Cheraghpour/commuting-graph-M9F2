Supplementary material: computer verification for M_9(F_2)  (p = 3, q = 2)
==========================================================================

Claim checked
  For every double coset GL3(K) S GL3(K) in GL9(F2) (K = F2[c] ~ F8, c = diag(C,C,C), C the companion
  matrix of x^3+x+1) with S invertible, some non-scalar X in V = M3(K) commutes with some non-scalar Y in
  S^-1 V S. Combined with the reduction in the paper, this gives diameter 5 for the commuting graph of M_9(F_2).

Result
  RESULT.txt: "NOPAIR candidates: 0". 39,881,960 invertible representatives tested; see COMPUTATION_SUMMARY.txt
  for the per-part counts, coverage check, run history, environment and the independent spot-check.

Files
  code/      zform.py   F8-structure, the map S <-> (Z0,Z1,Z2) (S_of, Z_of)
             orb.py     27-bit encoding of 3x3 F8 matrices, linear-map tables, orbit tools
             nf.py      the 6 twisted-conjugacy classes of Z1 and their stabilisers
             core.py    exact inner test: dimension of {Y in V' : XY = YX}
             common.py  has_pair(S, Si): the test applied to rank-one idempotent and square-zero X
             driver.py  original checkpointed driver;  driver_fast.py  batched driver (same results)
             fastcore.py batched inner test used by driver_fast.py (fallback to common.has_pair)
             run_all.py launches all parts on several cores;  status.py  progress count
             verify_independent.py  independent pure-Python spot-check with explicit witnesses
  checks/    rotation_check.py  checks that the stage-1 representatives of cases B and C coincide with the
                        stage-2 data files, and that the cyclic rotation (Z0,Z1,Z2) -> (Z2^s,Z0^s,Z1^s)
                        equals right multiplication S -> ST by a fixed T in GL9(F2) normalizing K.
                        Output: results/rotation_check_output.txt (all True). Runs in seconds.
             burnside_A.py      recomputes, by Burnside's lemma over the stabilisers, the number of orbits
                        with invertible S in each case-A part; these must equal the tested counts
                        A0..A5 = 12,944,982; 5,526,758; 9,710,176; 5,526,758; 4,895,920; 237,809.
                        Output: results/burnside_A_output.txt (all six equal the tested counts). Needs galois; about 45 minutes.
             verify_appendix_matrices.py  checks the claims about the ten appendix matrices S_1..S_10
                        (data/appendix_matrices.json): S invertible; W1 = span(K^S K) 9-dimensional with
                        all 511 nonzero elements invertible; W2 = span(K K^S) contains a singular element;
                        nucleus dimensions 1, 3, 3; commuting rank-3 idempotents X in M_3(K), Y in M_3(K)^S.
                        Output: results/appendix_matrices_output.txt (ALL CLAIMS VERIFIED; reproduced
                        identically on two machines). Needs only numpy; about 15-25 minutes.
                        Usage: python checks/verify_appendix_matrices.py data/appendix_matrices.json
             Run both from the repository root:  python checks/rotation_check.py ;  python checks/burnside_A.py
  data/      st2_*.npy, *_stage1_reps.npy   precomputed representatives for the remaining cases (part BC)
  results/   RESULT.txt, ckpt_*.json (final checkpoints), out_*.txt (NOPAIR lines; all empty),
             progress.log (full run log), verify_independent_output.txt
  SHA256SUMS.txt  checksums of every file in this package

Reproduce
  Python 3.9+ with numpy and galois (tested: Python 3.12.10, numpy 2.5.5, galois 0.5.1).
  Put code/ and data/ in one folder, then:
      python run_all.py            (all cores but one; resumable; writes RESULT.txt)
      python status.py             (progress)
      python verify_independent.py 20000 2000
  Running time on a 4-core Intel Pentium Silver N5030 (3 workers): about 13 hours with driver_fast.py.
