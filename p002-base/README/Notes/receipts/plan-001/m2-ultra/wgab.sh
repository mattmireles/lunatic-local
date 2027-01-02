#!/bin/bash
# K-quant matvec threadgroup width, 256 against 128 threads, alternating pairs
cd <a checkout with perf_graph built in target/release>
M=<models dir>
OUT=<scratch dir>/wg; mkdir -p $OUT
export LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1
for m in 4B 9B; do : > $OUT/ab-$m.txt
  for i in 1 2 3 4; do for wg in 256 128; do
    g=$(LUNATIC_KQ_WG=$wg ./target/release/perf_graph --model $M/Qwen3.5-$m-Q4_K_M.gguf 2>&1 | grep -o 'full (gpu): [0-9.]*' | grep -o '[0-9.]*$')
    echo "pair $i wg=$wg $g" >> $OUT/ab-$m.txt
  done; done
  for wg in 256 128; do LUNATIC_KQ_WG=$wg ./target/release/perf_graph --model $M/Qwen3.5-$m-Q4_K_M.gguf --pp 512 --n-gen 48 2>&1 | grep -E "greedy verify" -A 12 > $OUT/pp-$m-$wg.txt; done
done
python3 - <<'PY'
import statistics,re
O='<scratch dir>/wg/'
for m in ('4B','9B'):
    d={'256':[],'128':[]}
    for l in open(O+f'ab-{m}.txt'):
        p=l.split()
        if len(p)==4: d[p[2].split('=')[1]].append(float(p[3]))
    a,b=statistics.median(d['256']),statistics.median(d['128'])
    same=open(O+f'pp-{m}-256.txt').read()==open(O+f'pp-{m}-128.txt').read()
    print(f"{m}: 256 threads {a:.3f} ms/token, 128 threads {b:.3f} ms/token ({(b/a-1)*100:+.1f}%), 128 faster in {sum(y<x for x,y in zip(d['256'],d['128']))}/{len(d['256'])}; prefill and greedy text {'IDENTICAL' if same else 'DIFFER'}")
PY
