# COORD.md — session coordination ledger

Append one line per contribution when it lands, newest at the bottom:

`- [YYYY-MM-DD HH:MMZ] [session] <request> -> <result> | evidence: <exit code / commit / path>`

## LEDGER

- [2026-12-31 01:22Z] [lunatic-local-unopened-tuxedo] Plan 001 research -> 299 local full texts from 305 candidates; guide stopped before writer dispatch, same-ID recovery pending runner update | evidence: [source index](README/Papers/README.md), [guide checkpoint](README/Guides/.briefs/hybrid-inference-serving-create-guide-brief.md#local-appendix)
- [2026-12-31 01:35Z] [lunatic-local-unopened-tuxedo] Guide recovery -> deployed writer fix `llm-workflows@686bafdc54` to M2; resumed `4104c978` at round 6, revision 3 | evidence: [resume receipt](README/Guides/.briefs/hybrid-inference-serving-create-guide-brief.md#local-appendix)
- [2026-12-31 02:36Z] [lunatic-local-unopened-tuxedo] Guide verification -> `4104c978` sealed incomplete, eight outstanding objections; no draft published | evidence: [failure and checkpoint](README/Guides/.briefs/hybrid-inference-serving-create-guide-brief.md#local-appendix)
- [2026-12-31 02:44Z] [lunatic-local-unopened-tuxedo] Checked counterevidence -> deployed `llm-workflows@b8abdaa926` to M2; `82ba0928` recovered the saved draft and evidence from `4104c978` | evidence: [seed and checkpoint](README/Guides/.briefs/hybrid-inference-serving-create-guide-brief.md#local-appendix), `#llm-workflows` #20
- [2026-12-31 03:19Z] [lunatic-local-unopened-tuxedo] Direct paper submission, outside the 299-paper search -> [Fast Weight Attention for Continual Learning](README/Papers/fast-weight-attention-for-continual-learning.md), arXiv:2608.27763v1 | evidence: `check-cleanup.py` passed; 57/57 equation tags, 9 algorithms, 4 tables, 11 captions, 41 references, 14 reciprocal links; source PDF ignored
- [2026-12-31 03:56Z] [lunatic-local-unopened-tuxedo] Guide `82ba0928` sealed incomplete after seven repairs -> four verification objections remain, no verified guide published | evidence: [checkpoint and verification record](README/Guides/.briefs/hybrid-inference-serving-create-guide-brief.md#local-appendix)
- [2026-12-31 10:15Z] [lunatic-local-side-chat] Plan 001 Phase 1 implementation -> cache pin, Glimmer restore/handoff, slot reservation and per-row prefix reports; offline checks pass (3+3+2 tests; cuda/serve/metal typecheck) | evidence: [prefix-cache notes](README/Notes/prefix-cache.md), [plan](README/Plans/001-inference-throughput-and-latency-plan.md)
- [2026-12-31 10:20Z] [lunatic-local-side-chat] Guide research restarted on m2-studio -> `312c56e2-29e2-427b-8a5d-c032ab53b9de`, seeded from `82ba0928` draft | evidence: [r2 brief](README/Guides/.briefs/hybrid-inference-serving-r2-create-guide-brief.md#local-appendix)
- [2026-12-31 10:50Z] [lunatic-local-side-chat] Guide research complete and ingested -> verified report (7 repairs, passed) transferred with matching attempt seal digests after Borg fetch rejected `timing.mode: replay` | evidence: [guide](README/Guides/inference/hybrid-inference-serving-guide.md), raw SHA-256 `20b6f2fd…`, verification SHA-256 `73d7c7b9…`
- [2026-12-31 18:38Z] [lunatic-local-herbs-strawberry] Plan 001 M2 Ultra lane: stock breakdown + PR 443 (Q4_K decode matvec bit-identical: 9B 5.935 -> 4.945 ms/token, 7/8 pairs) | evidence: [notes](README/Notes/m2-ultra-decode.md), [PR 443](https://github.com/lunaroute/lunatic-local/pull/443), branch `perf/m2-ultra-gemv`
