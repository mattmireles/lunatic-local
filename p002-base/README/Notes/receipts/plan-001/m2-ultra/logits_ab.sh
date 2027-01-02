#!/bin/bash
# logits after a long prefill, 64-token tile against the default; exact comparison
cd <a checkout with the binaries built in target/release>
M=<models dir>; T=<scratch dir>/runs; export LUNATIC_SIDECAR=memory
for m in 4B 9B; do for n in 130 512 2000; do for bn in 64 128; do
  LUNATIC_PF_TRUNK_BN=$bn ./target/release/pf_logits_dump $M/Qwen3.5-$m-Q4_K_M.gguf $T/prompt35.txt $T/log-$m-$n-$bn.bin $n 512 > /dev/null 2>&1 || echo "run failed $m $n $bn"
done
  python3 - $m $n <<'PY'
import struct,sys
m,n=sys.argv[1:3]; T='<scratch dir>/runs/'
a=open(T+f'log-{m}-{n}-64.bin','rb').read(); b=open(T+f'log-{m}-{n}-128.bin','rb').read()
if len(a)!=len(b): print(m,n,'lengths differ',len(a),len(b)); sys.exit()
fa=struct.unpack(f'<{len(a)//4}f',a); fb=struct.unpack(f'<{len(b)//4}f',b)
print(f"{m} {n} tokens: {sum(x!=y for x,y in zip(fa,fb))} of {len(fa)} logits differ, max abs diff {max(abs(x-y) for x,y in zip(fa,fb)):.3e}")
PY
done; done
for bn in 64 128; do LUNATIC_PF_TRUNK_BN=$bn ./target/release/pf_logits_dump $M/Qwen3.5-4B-Q4_K_M.gguf $T/prompt35.txt $T/log-4b-seg-$bn.bin 411 512 segmented > /dev/null 2>&1 || echo "segmented run failed $bn"; done
python3 - <<'PY'
import struct
T='<scratch dir>/runs/'
a=open(T+'log-4b-seg-64.bin','rb').read(); b=open(T+'log-4b-seg-128.bin','rb').read()
fa=struct.unpack(f'<{len(a)//4}f',a); fb=struct.unpack(f'<{len(b)//4}f',b)
print(f"4B segmented (411 tokens in four segments): {sum(x!=y for x,y in zip(fa,fb))} of {len(fa)} logits differ, max abs diff {max(abs(x-y) for x,y in zip(fa,fb)):.3e}")
PY
echo "wide/narrow dispatches in one 512-token prefill (4B):"; LUNATIC_PF_DEBUG=1 LUNATIC_PF_TRUNK_BN=128 ./target/release/perf_graph --model $M/Qwen3.5-4B-Q4_K_M.gguf --pp 512 2>&1 | grep -c "wide=true"; LUNATIC_PF_DEBUG=1 ./target/release/perf_graph --model $M/Qwen3.5-4B-Q4_K_M.gguf --pp 512 2>&1 | grep -c "wide=false"
