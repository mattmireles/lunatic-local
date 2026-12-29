#!/usr/bin/env python3
"""Controlled Apple Silicon (M5 Pro, 48 GB) benchmark for Qwen4-35B-A3B engines.

Runs the same requests against Splash and lunatic-local on the exact same UD-Q4_K_M GGUF shards:

  --suite head2head (run identically on Splash 1.9.1 and lunatic-local v0.7.0):
    1. warmup        (low effort, T=1.0, short reply)
    2. code_gen      (high effort, T=1.0, top_p=0.95, top_k=20, max_tokens=2048)
    3. warm_prefix   (repeat prefix follow-up after code_gen -> warm KV cache TTFT)
    4. code_edit     (high effort, T=1.0, ~270-tok Python module edit, max_tokens=1536)
    5. longctx_qa    (high effort, T=1.0, 38.7k-tok C19 doc + 6/6 numeric QA accuracy check)
    5b. longctx_followup (second turn over the same document -> prefix cache on a long prompt)
    5c. longctx_new_question (a new conversation that opens with the same document)
    6. concurrent_3  (3 parallel high-effort T=1.0 coding requests, max_tokens=1536)

  --suite ablation (single-slot lunatic-local configs: nodraft / dflash mmap / dflash pread):
    1. code_gen_T0_off   (T=0.0, thinking=off, max_tokens=512)
    2. code_gen_T0_high  (T=0.0, thinking=high, max_tokens=512)
    3. code_gen_T1_high  (T=1.0, thinking=high, max_tokens=512; reuses #2 prefix -> warm TTFT)
    4. code_edit_T0_off  (T=0.0, thinking=off, max_tokens=512)
    5. code_edit_T1_high (T=1.0, thinking=high, max_tokens=512)
    6. pp38k             (optional --include-pp38k: cold ~38k prompt, T=0.0, thinking=off, 128 out)

  --suite accuracy (is one engine's long-context accuracy worse than another's?):
    Asks the C19 question at T=1.0 with --samples different seeds and reports the share of perfect answers.
    One reply says little: even a correct engine answers all six questions only some of the time. Every
    request after the first reuses the cached prompt. An existing --out file is continued, so the samples can
    be collected in several sittings. With --compare other.json it also reports the difference.

Timing conventions (measured identically on the client over SSE stream):
  - ttft_s     = t_first_delta - t_start
  - prompt_tps = uncached_prompt_tokens / ttft_s
  - gen_tps    = output_tokens / (t_done - t_first_delta)  [matches Dec 21 findings doc]
  - gen_tps_span = (output_tokens - 1) / (t_last_delta - t_first_delta)
  - agg_tps    = sum(output_tokens) / wall_s  (for concurrent_3)

The C19 document is read from the `edgebench` repository: ../edgebench, or $EDGEBENCH_REPO.
For a comparison, use --repeats 3 or more: replies are sampled, so one run is noisy. Reply lengths differ
too, so compare gen_tps and ttft_s between engines, not wall_s. Restart the server before each invocation.

Usage:
  python3 scripts/bench_qwen4_engines.py --suite head2head --model qwen4-35b-a3b \
      --label splash-1.9.1 --out local/bench-qwen4/splash-1.9.1.json
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
import os
import pathlib
import random
import re
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
# The C19 long-context fixture lives in the `edgebench` repository, not here.
C19_REPO = pathlib.Path(os.environ.get("EDGEBENCH_REPO", REPO_ROOT.parent / "edgebench"))
C19_COMMIT = "1ebb210ff24c4705e2078820ba8fc1a1cbfe9703"

CODE_GEN_PROMPT = (
    "Implement a complete, self-contained Python 3.11+ concurrent task scheduler with "
    "DAG dependency resolution, per-task retry with exponential backoff, priority queues, "
    "cancellation propagation, and a structured execution timeline summary. "
    "Include comprehensive unittest coverage for diamond DAGs, cycle detection, retries, "
    "and cancellation."
)

CODE_EDIT_MODULE = '''"""In-memory sliding-window rate limiter."""
import threading
import time


class RateLimiter:
    def __init__(self, limit: int, window_s: float = 60.0):
        self.limit = limit
        self.window_s = window_s
        self._lock = threading.Lock()
        self._buckets = {}

    def _prune(self, key: str, now: float) -> list[float]:
        cutoff = now - self.window_s
        ts = self._buckets.get(key, [])
        kept = [t for t in ts if t > cutoff]
        if kept:
            self._buckets[key] = kept
        else:
            self._buckets.pop(key, None)
        return kept

    def allow(self, key: str, cost: int = 1, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            kept = self._prune(key, now)
            if len(kept) + cost > self.limit:
                return False
            kept.extend([now] * cost)
            self._buckets[key] = kept
            return True

    def remaining(self, key: str, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        with self._lock:
            kept = self._prune(key, now)
            return max(0, self.limit - len(kept))

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)
'''

CODE_EDIT_PROMPT = (
    "Update this Python module and output the complete updated file with three changes:\n"
    "1. Validate `limit > 0`, `window_s > 0`, and `cost >= 0` (raise ValueError otherwise).\n"
    "2. Add `retry_after(key: str, cost: int = 1, now: float | None = None) -> float` "
    "returning 0.0 when allowed, else seconds until enough oldest timestamps expire "
    "(or `window_s` when `cost > limit`).\n"
    "3. Add a `snapshot() -> dict[str, int]` method returning active counts per key.\n\n"
    "```python\n" + CODE_EDIT_MODULE + "```"
)

CONCURRENT_PROMPTS = [
    (
        "c0_rust_btree",
        "Write a self-contained Rust implementation of an order-4 B-tree map supporting "
        "insert, get, range iteration, and delete, with unit tests verifying sorted order "
        "and split/merge invariants across 500 keys.",
    ),
    (
        "c1_c99_alloc",
        "Write a self-contained C99 segregated free-list memory allocator operating over a "
        "caller-supplied byte buffer, supporting malloc, free, realloc, coalescing, and "
        "alignment to 16 bytes, plus a deterministic stress test in main().",
    ),
    (
        "c2_go_raftlog",
        "Write a self-contained Go package implementing a Raft replicated log store with "
        "append, conflict truncation, snapshot compaction, and commit-index advancement, "
        "plus table-driven tests covering term conflicts and compaction edge cases.",
    ),
]


# Prompts no earlier request shares, so a prefix-cache hit means an earlier invocation warmed the server.
COLD_WORKLOADS = ("code_gen", "code_edit", "longctx_qa")
# Follow-ups: prompt_tps covers only their few uncached tokens, so a better cache would look slower.
WARM_WORKLOADS = ("warm_prefix", "longctx_followup", "longctx_new_question")


def git_show(spec: str) -> str:
    out = subprocess.check_output(
        ["git", "-C", str(C19_REPO), "show", spec],
        text=True,
        encoding="utf-8",
    )
    return out


def load_c19_fixture() -> tuple[str, str, dict]:
    doc = git_show(f"{C19_COMMIT}:tasks/C19/document.txt")
    prompt_tpl = git_show(f"{C19_COMMIT}:tasks/C19/prompt.md")
    expected = json.loads(git_show(f"{C19_COMMIT}:tasks/C19/oracle/expected.json"))
    return doc, prompt_tpl, expected


def extract_json_object(text: str) -> dict | None:
    stripped = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    candidates = [m.group(1)] if m else []
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def score_c19_answers(content: str, expected_doc: dict) -> dict:
    parsed = extract_json_object(content)
    answers = parsed.get("answers") if isinstance(parsed, dict) else None
    if not isinstance(answers, dict):
        return {"parsed": False, "correct": 0, "total": len(expected_doc["questions"]), "details": {}}

    correct = 0
    details = {}
    for q in expected_doc["questions"]:
        qid = q["id"]
        exp = q["expected"]
        tol = q.get("tolerance")
        got = answers.get(qid)
        ok = False
        if q["kind"] == "unanswerable":
            ok = isinstance(got, str) and got.strip().lower() == "not stated"
        elif isinstance(got, (int, float)) and not isinstance(got, bool):
            try:
                diff = abs(Decimal(str(got)) - Decimal(str(exp)))
                ok = diff <= Decimal(str(tol or "0"))
            except InvalidOperation:
                ok = False
        if ok:
            correct += 1
        details[qid] = {"expected": exp, "got": got, "ok": ok}
    return {
        "parsed": True,
        "correct": correct,
        "total": len(expected_doc["questions"]),
        "details": details,
    }


def fetch_models(base: str) -> dict:
    req = urllib.request.Request(base.rstrip("/") + "/v1/models")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(
    base: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int,
    effort: str,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0.0:
        body["top_p"] = top_p
        body["top_k"] = top_k
    if effort == "off":
        body["enable_thinking"] = False
    else:
        body["enable_thinking"] = True
        body["reasoning_effort"] = effort

    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    content: list[str] = []
    reasoning: list[str] = []
    usage: dict = {}
    timings: dict = {}
    done = False
    finish_reason: str | None = None
    first: float | None = None
    last: float | None = None
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            if raw.startswith(b"data: [DONE]"):
                done = True
            if not raw.startswith(b"data: ") or done:
                continue
            ev = json.loads(raw[6:])
            if "error" in ev:
                raise RuntimeError(f"Server error: {ev['error']}")
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tc = delta.get("tool_calls")
                if c or r or tc:
                    now = time.monotonic()
                    if first is None:
                        first = now
                    last = now
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
    end = time.monotonic()
    if not done:
        raise RuntimeError("the stream ended without [DONE]")
    # Chunks are no substitute: with speculative decoding one chunk carries several tokens.
    if usage.get("completion_tokens") is None or usage.get("prompt_tokens") is None:
        raise RuntimeError("the server reported no token usage")

    prompt_tok = int(usage["prompt_tokens"])
    prompt_details = usage.get("prompt_tokens_details") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    cached_tok = int(prompt_details.get("cached_tokens") or timings.get("cache_n") or 0)
    out_tok = int(usage["completion_tokens"])
    reasoning_tok = comp_details.get("reasoning_tokens")
    ttft = (first - start) if first is not None else (end - start)
    done_span = (end - first) if first is not None and end > first else 0.0
    delta_span = (last - first) if (first is not None and last is not None and last > first) else 0.0
    uncached = max(0, prompt_tok - cached_tok)
    content_str = "".join(content)
    reasoning_str = "".join(reasoning)

    return {
        "prompt_tokens": prompt_tok,
        "cached_tokens": cached_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reasoning_tok,
        "completion_tokens_details": comp_details,
        "prompt_tokens_details": prompt_details,
        "content_chars": len(content_str),
        "reasoning_chars": len(reasoning_str),
        "finish_reason": finish_reason,
        "ttft_s": round(ttft, 4),
        "wall_s": round(end - start, 3),
        "prompt_tps": round(uncached / ttft, 1) if ttft > 0 and uncached > 0 else None,
        "gen_tps": round(out_tok / done_span, 2) if done_span > 0 and out_tok > 0 else None,
        "gen_tps_span": round((out_tok - 1) / delta_span, 2) if delta_span > 0 and out_tok > 1 else None,
        "timings": timings or None,
        "load_1m": round(os.getloadavg()[0], 2),
        "content": content_str,
    }


def strip_content(row: dict, *, preview_chars: int = 160) -> dict:
    clean = dict(row)
    text = clean.pop("content", "")
    clean["content_preview"] = text[:preview_chars]
    return clean


def run_head2head(url: str, model: str, label: str, *, repeats: int, out: pathlib.Path) -> dict:
    """Runs the suite `repeats` times and reports the median of each metric.

    Run 0 uses the original prompts and seeds. Later runs prefix each cold prompt with a unique tag,
    so the prefix cache cannot serve them, and shift the seed, so sampled text differs between runs.
    Run 0 is untagged, so start each invocation with a fresh server.

    `out` is rewritten after every run, and a run that fails is listed in `failed_runs` without its numbers.
    """
    runs: list[dict] = []
    failed: list[str] = []
    res: dict = {}
    for rep in range(repeats):
        if repeats > 1:
            print(f"--- run {rep + 1}/{repeats} ---", flush=True)
        try:
            runs.append(run_head2head_once(url, model, label, rep))
        except Exception as exc:
            failed.append(f"run {rep + 1}: {type(exc).__name__}: {exc}")
            print(f"  FAILED: {failed[-1]}", flush=True)
        workloads = [r["workloads"] for r in runs]
        head = runs[0] if runs else {"suite": "head2head", "label": label, "url": url, "model": model, "workloads": {}}
        res = {**head, "repeats": repeats, "runs": workloads, "failed_runs": failed, "median": summarize_runs(workloads)}
        write_results(out, res)
    print(f"\n=== Median over {len(runs)} of {repeats} run(s) [min..max] ===", flush=True)
    for name, metrics in res["median"].items():
        cells = "  ".join(
            f"{k}={v['median']} [{v['min']}..{v['max']}]" + (f" (n={v['n']})" if v["n"] != repeats else "")
            for k, v in metrics.items()
        )
        print(f"  {name:18} {cells}", flush=True)
    return res


def write_results(out: pathlib.Path, res: dict) -> None:
    """Replace `out` in one step, so an interrupted write cannot lose the runs already saved."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)


def summarize_runs(runs: list[dict]) -> dict:
    out: dict = {}
    for name in runs[0] if runs else ():
        metrics: dict = {}
        for key in ("ttft_s", "prompt_tps", "gen_tps", "wall_s", "aggregate_tps", "cached_tokens"):
            if key == "prompt_tps" and name in WARM_WORKLOADS:
                continue
            vals = [r[name][key] for r in runs if r[name].get(key) is not None]
            if vals:
                metrics[key] = {
                    "median": round(statistics.median(vals), 4), "min": min(vals), "max": max(vals), "n": len(vals),
                }
        if "per_stream_ttft_s" in runs[0][name]:
            vals = [max(r[name]["per_stream_ttft_s"]) for r in runs if not r[name]["errors"]]
            if vals:
                metrics["worst_ttft_s"] = {
                    "median": round(statistics.median(vals), 4), "min": min(vals), "max": max(vals), "n": len(vals),
                }
        if "accuracy" in runs[0][name]:
            vals = [r[name]["accuracy"]["correct"] for r in runs]
            metrics["correct"] = {
                "median": statistics.median(vals), "min": min(vals), "max": max(vals), "n": len(vals),
            }
        out[name] = metrics
    return out


def run_head2head_once(url: str, model: str, label: str, rep: int) -> dict:
    seed = 42 + 1000 * rep

    def tagged(text: str) -> str:
        return text if rep == 0 else f"[run-{uuid.uuid4().hex[:8]}]\n{text}"

    models_resp = fetch_models(url)
    results: dict = {
        "suite": "head2head",
        "label": label,
        "url": url,
        "model": model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "models_endpoint": models_resp,
        "workloads": {},
    }
    print(f"=== Head-to-Head: {label} ({model} @ {url}) ===", flush=True)

    # 1. Warmup (low)
    w = stream_chat(
        url, model,
        [{"role": "user", "content": tagged("Reply with OK and nothing else.")}],
        max_tokens=64, effort="low", temperature=1.0, seed=seed,
    )
    results["workloads"]["warmup"] = strip_content(w)
    print(
        f"  [1/6] warmup       in={w['prompt_tokens']:5d} out={w['output_tokens']:4d} "
        f"ttft={w['ttft_s']:6.3f}s gen={w['gen_tps']} tok/s reason_tok={w['reasoning_tokens']} "
        f"(r_ch={w['reasoning_chars']})",
        flush=True,
    )

    # 2. code_gen (high, T=1.0, max_tokens=2048)
    cg_msgs = [{"role": "user", "content": tagged(CODE_GEN_PROMPT)}]
    cg = stream_chat(url, model, cg_msgs, max_tokens=2048, effort="high", temperature=1.0, seed=seed)
    results["workloads"]["code_gen"] = strip_content(cg)
    print(
        f"  [2/6] code_gen     in={cg['prompt_tokens']:5d} out={cg['output_tokens']:4d} "
        f"ttft={cg['ttft_s']:6.3f}s gen={cg['gen_tps']} tok/s wall={cg['wall_s']:6.2f}s "
        f"reason_tok={cg['reasoning_tokens']} (r_ch={cg['reasoning_chars']})",
        flush=True,
    )

    # 3. warm_prefix (exact repeat prefix + follow-up)
    wp_msgs = cg_msgs + [
        {"role": "assistant", "content": cg["content"][:200] or "Done."},
        {"role": "user", "content": "Reply with the single word READY."},
    ]
    wp = stream_chat(url, model, wp_msgs, max_tokens=32, effort="high", temperature=1.0, seed=seed)
    results["workloads"]["warm_prefix"] = strip_content(wp)
    print(
        f"  [3/6] warm_prefix  in={wp['prompt_tokens']:5d} cached={wp['cached_tokens']:5d} "
        f"out={wp['output_tokens']:4d} ttft={wp['ttft_s']*1000:6.1f}ms gen={wp['gen_tps']} tok/s",
        flush=True,
    )

    # 4. code_edit (high, T=1.0, max_tokens=1536)
    ce = stream_chat(
        url, model,
        [{"role": "user", "content": tagged(CODE_EDIT_PROMPT)}],
        max_tokens=1536, effort="high", temperature=1.0, seed=seed,
    )
    results["workloads"]["code_edit"] = strip_content(ce)
    print(
        f"  [4/6] code_edit    in={ce['prompt_tokens']:5d} out={ce['output_tokens']:4d} "
        f"ttft={ce['ttft_s']:6.3f}s gen={ce['gen_tps']} tok/s wall={ce['wall_s']:6.2f}s",
        flush=True,
    )

    # 5. longctx_qa (38.7k tokens, C19 + 6/6 accuracy)
    doc, prompt_tpl, expected = load_c19_fixture()
    lq_prompt = tagged(prompt_tpl.replace("{{DOCUMENT}}", doc))
    lq = stream_chat(
        url, model,
        [{"role": "user", "content": lq_prompt}],
        max_tokens=2048, effort="high", temperature=1.0, seed=seed,
    )
    acc = score_c19_answers(lq["content"], expected)
    lq_clean = strip_content(lq, preview_chars=400)
    lq_clean["accuracy"] = acc
    results["workloads"]["longctx_qa"] = lq_clean
    print(
        f"  [5/6] longctx_qa   in={lq['prompt_tokens']:5d} cached={lq['cached_tokens']:5d} "
        f"out={lq['output_tokens']:4d} ttft={lq['ttft_s']:6.2f}s pp={lq['prompt_tps']} tok/s "
        f"gen={lq['gen_tps']} tok/s wall={lq['wall_s']:6.2f}s acc={acc['correct']}/{acc['total']}",
        flush=True,
    )

    # 5b. longctx_followup: a second turn over the same document, so a working prefix cache
    # skips almost all of the prompt. Follow-ups keep the first turn's effort: Qwen4's template writes it
    # at the start of the prompt, so changing it makes any engine read everything again.
    fu = stream_chat(
        url, model,
        [
            {"role": "user", "content": lq_prompt},
            {"role": "assistant", "content": lq["content"] or "Done."},
            {"role": "user", "content": "In one sentence, what is this document about?"},
        ],
        max_tokens=256, effort="high", temperature=1.0, seed=seed,
    )
    results["workloads"]["longctx_followup"] = strip_content(fu)
    print(
        f"  [5b]  longctx_followup in={fu['prompt_tokens']:5d} cached={fu['cached_tokens']:5d} "
        f"out={fu['output_tokens']:4d} ttft={fu['ttft_s']:6.3f}s gen={fu['gen_tps']} tok/s",
        flush=True,
    )

    # 5c. longctx_new_question: a new conversation that shares only the document, as agents share a long
    # system prompt between sessions.
    opening = lq_prompt.partition(doc)[0] + doc
    nq = stream_chat(
        url, model,
        [{"role": "user", "content": opening + "\n\nIn one sentence, who would need to read this document?"}],
        max_tokens=256, effort="high", temperature=1.0, seed=seed,
    )
    results["workloads"]["longctx_new_question"] = strip_content(nq)
    print(
        f"  [5c]  longctx_new_question in={nq['prompt_tokens']:5d} cached={nq['cached_tokens']:5d} "
        f"out={nq['output_tokens']:4d} ttft={nq['ttft_s']:6.3f}s gen={nq['gen_tps']} tok/s",
        flush=True,
    )

    # 6. concurrent_3 (3 parallel high, T=1.0, max_tokens=1536)
    out_list: list[dict | None] = [None] * len(CONCURRENT_PROMPTS)
    errs: list[str] = []
    t0 = time.monotonic()

    def worker(idx: int, name: str, ptext: str) -> None:
        try:
            tag = f"[run-{uuid.uuid4()}]"
            r = stream_chat(
                url, model,
                [{"role": "user", "content": f"{tag}\n{ptext}"}],
                max_tokens=1536, effort="high", temperature=1.0, seed=seed + 58 + idx,
            )
            r["name"] = name
            out_list[idx] = strip_content(r)
        except Exception as exc:
            errs.append(f"{name}: {exc}")

    threads = [
        threading.Thread(target=worker, args=(i, name, text))
        for i, (name, text) in enumerate(CONCURRENT_PROMPTS)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.monotonic() - t0
    ok = [x for x in out_list if x is not None]
    tot_out = sum(x["output_tokens"] for x in ok)
    # With a stream missing, the others had the machine to themselves: no rate or wall time to compare.
    agg_tps = round(tot_out / wall, 2) if wall > 0 and not errs else None
    c3 = {
        "wall_s": round(wall, 3) if not errs else None,
        "total_output_tokens": tot_out,
        "aggregate_tps": agg_tps,
        "per_stream_gen_tps": [x["gen_tps"] for x in ok],
        "per_stream_ttft_s": [x["ttft_s"] for x in ok],
        "streams": ok,
        "errors": errs,
    }
    results["workloads"]["concurrent_3"] = c3
    print(
        f"  [6/6] concurrent_3 wall={wall:6.2f}s tot_out={tot_out:4d} agg={agg_tps} tok/s "
        f"per={c3['per_stream_gen_tps']} ttfts={c3['per_stream_ttft_s']} errs={len(errs)}",
        flush=True,
    )
    for err in errs:
        print(f"  FAILED: {err} (this run is left out of the concurrent_3 medians)", flush=True)
    for name in COLD_WORKLOADS:
        row = results["workloads"][name]
        if row["cached_tokens"] > row["prompt_tokens"] // 10:
            print(
                f"  WARNING: {name} should be cold, but {row['cached_tokens']} of {row['prompt_tokens']} prompt "
                "tokens came from the cache. Restart the server before each invocation.",
                flush=True,
            )

    return results


def run_ablation(url: str, model: str, label: str, *, include_pp38k: bool) -> dict:
    models_resp = fetch_models(url)
    results: dict = {
        "suite": "ablation",
        "label": label,
        "url": url,
        "model": model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "models_endpoint": models_resp,
        "workloads": {},
    }
    print(f"=== Ablation: {label} ({model} @ {url}) ===", flush=True)

    # Short warmup to prime Metal shaders
    w = stream_chat(
        url, model,
        [{"role": "user", "content": "Say OK."}],
        max_tokens=16, effort="off", temperature=0.0, seed=1,
    )
    results["workloads"]["warmup"] = strip_content(w)

    # Fresh run tag so code_gen_T0_high and code_gen_T1_high share the same prompt
    cg_tag = f"[ablation-{uuid.uuid4().hex[:8]}]"
    cg_prompt = f"{cg_tag}\n{CODE_GEN_PROMPT}"
    ce_tag = f"[ablation-{uuid.uuid4().hex[:8]}]"
    ce_prompt = f"{ce_tag}\n{CODE_EDIT_PROMPT}"

    cases = [
        ("code_gen_T0_off", cg_prompt, 0.0, "off", 512),
        ("code_gen_T0_high", cg_prompt, 0.0, "high", 512),
        ("code_gen_T1_high", cg_prompt, 1.0, "high", 512),
        ("code_edit_T0_off", ce_prompt, 0.0, "off", 512),
        ("code_edit_T1_high", ce_prompt, 1.0, "high", 512),
    ]
    for name, prompt, temp, eff, max_tok in cases:
        r = stream_chat(
            url, model,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tok, effort=eff, temperature=temp, seed=42,
        )
        results["workloads"][name] = strip_content(r)
        print(
            f"  {name:18} in={r['prompt_tokens']:5d} cached={r['cached_tokens']:5d} "
            f"out={r['output_tokens']:4d} ttft={r['ttft_s']*1000:7.1f}ms "
            f"gen={r['gen_tps']} tok/s wall={r['wall_s']:5.2f}s",
            flush=True,
        )

    if include_pp38k:
        doc, _, _ = load_c19_fixture()
        pp_prompt = (
            f"[cold-pp-{uuid.uuid4()}]\n"
            "Summarize the three most important relief expenditure categories in the document below "
            "in 3 concise bullet points.\n\n<document>\n"
            + doc
            + "\n</document>"
        )
        r = stream_chat(
            url, model,
            [{"role": "user", "content": pp_prompt}],
            max_tokens=128, effort="off", temperature=0.0, seed=42,
        )
        results["workloads"]["pp38k"] = strip_content(r)
        print(
            f"  {'pp38k':18} in={r['prompt_tokens']:5d} cached={r['cached_tokens']:5d} "
            f"out={r['output_tokens']:4d} ttft={r['ttft_s']:6.2f}s pp={r['prompt_tps']} tok/s "
            f"gen={r['gen_tps']} tok/s wall={r['wall_s']:5.2f}s",
            flush=True,
        )

    return results


ACCURACY_MAX_TOKENS = 4096


def run_accuracy(url: str, model: str, label: str, *, samples: int, out: pathlib.Path) -> dict:
    """Adds `samples` seeds of the C19 question to those already in `out`, saving after each one."""
    doc, tpl, expected = load_c19_fixture()
    messages = [{"role": "user", "content": tpl.replace("{{DOCUMENT}}", doc)}]
    res = {"suite": "accuracy", "label": label, "model": model, "max_tokens": ACCURACY_MAX_TOKENS, "samples": []}
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        for key in ("suite", "label", "model", "max_tokens"):
            if old.get(key) != res[key]:
                raise SystemExit(f"{out} holds {key}={old.get(key)!r}, not {res[key]!r}; choose another --out")
        res = old
    first_seed = 1 + max((s["seed"] for s in res["samples"]), default=0)
    for seed in range(first_seed, first_seed + samples):
        r = stream_chat(url, model, messages, max_tokens=ACCURACY_MAX_TOKENS, effort="high", temperature=1.0, seed=seed)
        score = score_c19_answers(r["content"], expected)
        res["samples"].append({
            "seed": seed, "correct": score["correct"], "total": score["total"], "parsed": score["parsed"],
            "wrong": sorted(q for q, d in score["details"].items() if not d["ok"]),
            "finish_reason": r["finish_reason"], "output_tokens": r["output_tokens"],
            "cached_tokens": r["cached_tokens"], "ttft_s": r["ttft_s"], "gen_tps": r["gen_tps"],
        })
        write_results(out, res)
        print(f"  seed {seed:4d}: {score['correct']}/{score['total']} {r['output_tokens']:5d} tok "
              f"cached={r['cached_tokens']}", flush=True)
    return res


def describe_accuracy(res: dict) -> str:
    rows = res["samples"]
    perfect = sum(r["correct"] == r["total"] for r in rows)
    cut = sum(r["finish_reason"] == "length" for r in rows)
    points = 100 * sum(r["correct"] for r in rows) / sum(r["total"] for r in rows)
    return (f"{res['label']}: {perfect}/{len(rows)} perfect ({100 * perfect / len(rows):.0f}%), "
            f"{points:.0f}% of single answers right, {cut} cut off at {res['max_tokens']} tokens")


def compare_accuracy(ours: dict, other: dict, *, margin: float = 10.0) -> str:
    """The difference in the share of perfect answers, in points, with a bootstrap 95% interval."""
    a, b = ([r["correct"] == r["total"] for r in res["samples"]] for res in (ours, other))
    rng = random.Random(0)
    diffs = sorted(
        100 * (statistics.fmean(rng.choices(a, k=len(a))) - statistics.fmean(rng.choices(b, k=len(b))))
        for _ in range(10_000)
    )
    low, high = diffs[250], diffs[9749]
    if high < 0:
        verdict = "WORSE"
    elif low > -margin:
        verdict = f"no worse (by at most {margin:.0f} points)"
    else:
        verdict = "no difference shown, but too few samples to rule one out"
    diff = 100 * (statistics.fmean(a) - statistics.fmean(b))
    return f"{ours['label']} minus {other['label']}: {diff:+.0f} points [95% {low:+.0f}..{high:+.0f}]: {verdict}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=("head2head", "ablation", "accuracy"), required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-pp38k", action="store_true")
    ap.add_argument("--repeats", type=int, default=1, help="head2head only; medians are reported")
    ap.add_argument("--samples", type=int, default=40, help="accuracy only; seeds to add (0 = only report)")
    ap.add_argument("--compare", type=pathlib.Path, help="accuracy only; another engine's --out file")
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("--repeats must be at least 1")

    out = pathlib.Path(args.out)
    ok = True
    if args.suite == "head2head":
        res = run_head2head(args.url, args.model, args.label, repeats=args.repeats, out=out)
        ok = not res["failed_runs"] and not any(r["concurrent_3"]["errors"] for r in res["runs"])
    elif args.suite == "accuracy":
        res = run_accuracy(args.url, args.model, args.label, samples=args.samples, out=out)
        if not res["samples"]:
            ap.error("no samples yet: --samples must be at least 1")
        print(describe_accuracy(res), flush=True)
        if args.compare:
            other = json.loads(args.compare.read_text(encoding="utf-8"))
            print(describe_accuracy(other) + "\n" + compare_accuracy(res, other), flush=True)
    else:
        write_results(out, run_ablation(args.url, args.model, args.label, include_pp38k=args.include_pp38k))
    print(f"\nWrote {out}" + ("" if ok else " (incomplete: see FAILED above)"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
