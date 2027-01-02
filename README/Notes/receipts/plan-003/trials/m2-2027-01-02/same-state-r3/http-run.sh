#!/bin/bash
# Real-surface retest of the candidate through serve (M2 Ultra). Build lunatic-local from d3a4629e plus
# m2-r3-candidate.patch, then run four arms in A-B-B-A order under the GPU lock with the staged monitor:
#   A: LUNATIC_ATTN_STAGE=8 (stock, best staged schedule)   B: LUNATIC_ATTN_R3=1 LUNATIC_ATTN_SPLIT=32
# Each arm: serve --ctx 49152 --slots 1, a streamed chat completion with a 34,540-token coding prompt
# (max_tokens 128, temperature 0), then a follow-up turn (max_tokens 64). The server's own "lunatic: done" lines
# give prompt, cached, first_ms, gen and total_ms. See run_srv.sh and http_check.py.
