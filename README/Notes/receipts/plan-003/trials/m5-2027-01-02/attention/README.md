# M5 Ultra: same-file Q4 attention ABBA control (`LUNATIC_ATTN_NAX=0/1/1/0`)

Provenance: Apple M5 Ultra, macOS 27.3.0, branch `plan/003-bonsai-25-metal` at
`da2955027869f96c0a67ec3c8834d0d47eeaf5e3`; controls binary rebuilt from clean
`d3a4629e` + `p003v2.patch` (SHA-256
`2fb78256d3b9403fa86ef614e10f86dd966dc4cf9f88a3df36c2f55898c922c2`, identical to
the historical controls hash). Checkpoint
`lmstudio-community/Qwen3.8-27B-GGUF@5a7da681f60570ab5b439a587e912d2e5eddb582`
`Qwen3.8-27B-Q4_K_M.gguf` 16,810,714,336 bytes SHA-256
`e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520`.
Frozen input IDs `short.json` SHA `4df04801…aad`, `suffix.json` SHA
`f4e1e2a1…231` (exactly `d8dc8319…00b8` suffix bytes). Host lock
`/tmp/qween-gpu.lock` + `heavy.sh --quiet`; rsync transfer cleared 02:03:38 PT,
arms started 02:04:41 / 02:05:53 / 02:06:55 / 02:07:56 PT (no overlap with the
transfer). Full text of `run.jsonl`, `chunks.jsonl`, `config.txt`, `run.log`,
and `bin.sha` is in `attn-{a0,b1,c1,d0}/`; raw logits stayed in scratch, their
SHA-256 and comparison are in `attention-summary.json`.

Command (from a scratch dir with `controls_d3`, `data/q.gguf`, `short.json`,
`suffix.json`):

```sh
export LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_EXTEND=1 CAP=262144
for t in a0 b1 c1 d0; do
  LUNATIC_ATTN_NAX=${t:1:1} ./controls_d3 data/q.gguf short.json suffix.json out/attn-$t 1
done
```

## Results

| arm | LUNATIC_ATTN_NAX | prefill s | decode tok/s | cached 65-tok TTFT ms | generated IDs == a0 |
| --- | ---: | ---: | ---: | ---: | --- |
| attn-a0 | 0 | 47.951 | 27.759752 | 354.733458 | baseline |
| attn-b1 | 1 | 37.613 | 27.873788 | 211.061334 | yes (prefix & cached) |
| attn-c1 | 1 | 38.169 | 27.679629 | 212.658959 | yes (prefix & cached) |
| attn-d0 | 0 | 48.148 | 27.763689 | 357.765125 | yes (prefix & cached) |

- **ABBA prefill:** off median 48.050 s vs on median 37.891 s → **21.14% less
  prefill time**; non-overlapping (`max(on) = 38.169 < min(off) = 47.951`).
  First pair −10.339 s, second pair −9.979 s.
- **Cached continuation:** 65-token suffix TTFT fell from 354.733458/357.765125 ms to
  211.061334/212.658959 ms (40.53% less); cached `cached_tokens = 32063`.
- **Decode:** unchanged (27.759752 vs 27.873788/27.679629 tok/s; d0 27.763689;
  differences within clock noise).
- **Outputs:** all 64 generated IDs match a0 on both prefix and cached branches;
  top-1 logits match. Logits are not bit-identical as expected from a changed
  FP32 reduction tree: prefix `cos=0.9999939036`, `max_abs=0.031945`; cached
  `cos=0.9999943655`, `max_abs=0.069228`. a0/d0 prefix logits SHA
  `a7da54256f6e0985800decc5346434e3a3c5b4ea89f1cc9b1e8b23da8c7cdaf` and cached
  SHA `4c2473fb9a785b1663edfe32dd9fe9f4a7a9838e38a8fb6fd27b59452449caf1` are
  identical to the historical frozen controls; b1/c1 hashes differ as listed in
  `attention-summary.json`.

Memory/pressure samples (from `chunks.jsonl`, `info.json` and `32000/{prefix,cached,replay}.json`
now included per arm): every arm stayed at sampled pressure 1 with zero
swapout delta (`swapouts_start = swapouts_end = 30247681`), wired bytes
48.3–49.8 GB (host-wide), process `phys_bytes` 36.77 GB steady; `info.json`
records `ctx=262144`, `sidecar_in_memory=true`, `sidecar_bytes=16805543936`,
`working_set_bytes=35059154944`.

Verdict: **adopt/in-baseline clean M5 win** for constant-attention on this Q4
checkpoint (already the opt-in `LUNATIC_ATTN_NAX=1` path for 27B; default stays
off because the 4B free-running mismatch caveat in `README/Notes/m5-ultra-decode.md`
was measured on a different shape). The win is a removal/activation control for
the 32K M5 budget: ~10 s of the 32K prefill is removable by NAX attention on
this checkpoint, consistent with the historical 21% result (45.29→35.69 s).
