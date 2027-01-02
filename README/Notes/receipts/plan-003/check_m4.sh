#!/bin/bash
# Re-run validation independent of the BLAS path that warned on this NumPy version.
set -eu
sed -e "s/'kernels.jsonl'/'recheck.jsonl'/" -e 's/return idx,x.astype(np.float64)@w.reshape(128,k).T/return idx,np.einsum("ik,jk->ij",x.astype(np.float64),w.reshape(128,k),optimize=False)/' kernels.py > recheck.py
grep -q einsum recheck.py
v/bin/python recheck.py >evidence/recheck.txt 2>evidence/recheck.log
