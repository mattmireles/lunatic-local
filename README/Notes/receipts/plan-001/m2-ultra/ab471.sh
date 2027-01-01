#!/bin/bash
# PR 471 head 1e8a685c against stock 42d14e94 on the M2 Ultra: Qwen3.5-9B Q5_K_M decode, alternating pairs
A=$1; B=$2; OUT=$3; N=${4:-8}; M=$5
mkdir -p $OUT; export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1
: > $OUT/ab.txt
for i in $(seq 1 $N); do for v in A B; do
  bin=$A; [ $v = B ] && bin=$B
  g=$("$bin" --model $M 2>&1 | grep -o 'full (gpu): [0-9.]*' | grep -o '[0-9.]*$')
  echo "pair $i $v $g" >> $OUT/ab.txt
done; done
$A --model $M --pp 512 --n-gen 48 > $OUT/pp-A.txt 2>&1
$B --model $M --pp 512 --n-gen 48 > $OUT/pp-B.txt 2>&1
python3 - "$OUT" <<'PY'
import statistics,sys
O=sys.argv[1]+'/'
d={'A':[],'B':[]}
for l in open(O+'ab.txt'):
    p=l.split()
    if len(p)==4: d[p[2]].append(float(p[3]))
a,b=statistics.median(d['A']),statistics.median(d['B'])
def text(f): return open(O+f).read().split('greedy verify:')[-1].split('pp512 trial')[0]
same=text('pp-A.txt')==text('pp-B.txt')
pa=[l for l in open(O+'pp-A.txt') if 'pp512 avg' in l]; pb=[l for l in open(O+'pp-B.txt') if 'pp512 avg' in l]
print(f"stock {a:.3f} ms/token ({1000/a:.1f} tok/s), PR 471 {b:.3f} ms/token ({1000/b:.1f} tok/s): {(1000/b)/(1000/a)-1:+.1%} percent in tokens a second; faster in {sum(y<x for x,y in zip(d['A'],d['B']))}/{len(d['A'])} pairs; greedy text {'IDENTICAL' if same else 'DIFFERS'}; prefill: stock {pa[0].strip() if pa else '-'} | PR {pb[0].strip() if pb else '-'}")
PY
