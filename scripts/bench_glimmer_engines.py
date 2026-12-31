#!/usr/bin/env python3
"""Controlled Apple Silicon (M5 Pro, 48 GB) benchmark for Muse Glimmer 1.5 30B engines.

Runs identical OpenAI chat-completions requests against Splash 1.9.3 and lunatic-local on the
exact same Meta Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf trunk (with each engine's native DFlash-2
drafter):

  --suite head2head (Meta official Glimmer sampling: T=1.0, top_p=0.95, top_k=64, effort=high):
    0. warmup_long   (untimed ~600-tok low-effort warmup to prime Metal pipelines & Splash ANE)
    1. warmup        (low effort, T=1.0, short reply)
    2. code_gen      (high effort, T=1.0, top_p=0.95, top_k=64, max_tokens=2048)
    3. warm_prefix   (repeat prefix follow-up after code_gen -> warm KV cache TTFT)
    4. code_edit     (high effort, T=1.0, ~270-tok Python module edit, max_tokens=1536)
    5. longctx_qa    (high effort, T=1.0, 38.7k-tok C19 doc + 6/6 numeric QA accuracy check)
    5b. longctx_followup (second turn over the same document -> prefix cache on a long prompt)
    5c. longctx_new_question (new conversation sharing only the document)
    6. concurrent_3  (3 parallel high-effort T=1.0 coding requests, max_tokens=1536)

  --suite greedy (deterministic T=0.0, effort=low, max_tokens=512; matches both Splash & lunatic):
    code, prose, copy (fresh prompt tag per repeat so prefix cache cannot hide prefill)

Note on effort parity:
  Splash 1.9.3's muse_glimmer.jinja only supports low/medium/high/xhigh (silently mapping
  `none`/`enable_thinking: false` to `low`). Both engines render `low` (8), `medium` (32),
  `high` (256), and `xhigh` (512) identically when `LUNATIC_GLIMMER_CURRENT_DATE` matches
  the local date.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
import os
import pathlib
import re
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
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

GREEDY_PROMPTS = {
    "code": "Write a complete Python LRU cache with type hints and five unit tests.",
    "prose": "Explain why a rainbow forms to a ten-year-old in six detailed paragraphs.",
    "copy": "Repeat the following lines exactly, preserving whitespace:\n" + "".join(
        f"item {i:03d}: status=ready, queue={i % 7}\n" for i in range(128)
    ),
}

WARM_WORKLOADS = ("warm_prefix", "longctx_followup", "longctx_new_question")


def git_show(spec: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(C19_REPO), "show", spec],
        text=True,
        encoding="utf-8",
    )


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
    top_k: int = 64,
    seed: int = 42,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0.0:
        body["top_p"] = top_p
        body["top_k"] = top_k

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
    with urllib.request.urlopen(req, timeout=1800) as resp:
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


def write_results(out: pathlib.Path, res: dict) -> None:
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
                    "median": round(statistics.median(vals), 4),
                    "min": min(vals),
                    "max": max(vals),
                    "n": len(vals),
                }
        if "per_stream_ttft_s" in runs[0][name]:
            vals = [max(r[name]["per_stream_ttft_s"]) for r in runs if not r[name]["errors"]]
            if vals:
                metrics["worst_ttft_s"] = {
                    "median": round(statistics.median(vals), 4),
                    "min": min(vals),
                    "max": max(vals),
                    "n": len(vals),
                }
        if "accuracy" in runs[0][name]:
            vals = [r[name]["accuracy"]["correct"] for r in runs]
            metrics["correct"] = {
                "median": statistics.median(vals),
                "min": min(vals),
                "max": max(vals),
                "n": len(vals),
            }
        out[name] = metrics
    return out


def prime_server(url: str, model: str) -> None:
    """One-time ~2100-token warmup to trigger Metal JIT + Splash's deferred 2048-row ANE calibration."""
    filler = (
        "Telemetry checkpoint: memory channels nominal, queue depth zero, thermal headroom steady. "
    ) * 140
    t0 = time.monotonic()
    r = stream_chat(
        url,
        model,
        [{"role": "user", "content": f"[prime-{uuid.uuid4().hex[:8]}]\n{filler}\nReply OK."}],
        max_tokens=16,
        effort="low",
        temperature=1.0,
        seed=1,
    )
    print(
        f"  [prime] in={r['prompt_tokens']} out={r['output_tokens']} "
        f"ttft={r['ttft_s']:.2f}s wall={time.monotonic() - t0:.2f}s",
        flush=True,
    )


def run_head2head_once(url: str, model: str, label: str, rep: int, *, skip_longctx: bool) -> dict:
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
    print(f"=== Head-to-Head (Glimmer): {label} ({model} @ {url}) ===", flush=True)

    # 1. Warmup (low)
    w = stream_chat(
        url,
        model,
        [{"role": "user", "content": tagged("Reply with OK and nothing else.")}],
        max_tokens=64,
        effort="low",
        temperature=1.0,
        seed=seed,
    )
    results["workloads"]["warmup"] = strip_content(w)
    print(
        f"  [1/6] warmup       in={w['prompt_tokens']:5d} out={w['output_tokens']:4d} "
        f"ttft={w['ttft_s']:6.3f}s gen={w['gen_tps']} tok/s reason_tok={w['reasoning_tokens']} "
        f"(r_ch={w['reasoning_chars']})",
        flush=True,
    )

    # 2. code_gen (high, T=1.0, top_p=0.95, top_k=64, max_tokens=2048)
    cg_msgs = [{"role": "user", "content": tagged(CODE_GEN_PROMPT)}]
    cg = stream_chat(url, model, cg_msgs, max_tokens=2048, effort="high", temperature=1.0, seed=seed)
    results["workloads"]["code_gen"] = strip_content(cg)
    print(
        f"  [2/6] code_gen     in={cg['prompt_tokens']:5d} out={cg['output_tokens']:4d} "
        f"ttft={cg['ttft_s']:6.3f}s gen={cg['gen_tps']} tok/s wall={cg['wall_s']:6.2f}s "
        f"reason_tok={cg['reasoning_tokens']} (r_ch={cg['reasoning_chars']})",
        flush=True,
    )

    # 3. warm_prefix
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

    # 4. code_edit
    ce = stream_chat(
        url,
        model,
        [{"role": "user", "content": tagged(CODE_EDIT_PROMPT)}],
        max_tokens=1536,
        effort="high",
        temperature=1.0,
        seed=seed,
    )
    results["workloads"]["code_edit"] = strip_content(ce)
    print(
        f"  [4/6] code_edit    in={ce['prompt_tokens']:5d} out={ce['output_tokens']:4d} "
        f"ttft={ce['ttft_s']:6.3f}s gen={ce['gen_tps']} tok/s wall={ce['wall_s']:6.2f}s",
        flush=True,
    )

    # 5. longctx_qa + 5b followup + 5c new_question
    if not skip_longctx:
        doc, prompt_tpl, expected = load_c19_fixture()
        lq_prompt = tagged(prompt_tpl.replace("{{DOCUMENT}}", doc))
        lq = stream_chat(
            url,
            model,
            [{"role": "user", "content": lq_prompt}],
            max_tokens=2048,
            effort="high",
            temperature=1.0,
            seed=seed,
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

        fu = stream_chat(
            url,
            model,
            [
                {"role": "user", "content": lq_prompt},
                {"role": "assistant", "content": lq["content"] or "Done."},
                {"role": "user", "content": "In one sentence, what is this document about?"},
            ],
            max_tokens=256,
            effort="high",
            temperature=1.0,
            seed=seed,
        )
        results["workloads"]["longctx_followup"] = strip_content(fu)
        print(
            f"  [5b]  longctx_followup in={fu['prompt_tokens']:5d} cached={fu['cached_tokens']:5d} "
            f"out={fu['output_tokens']:4d} ttft={fu['ttft_s']:6.3f}s gen={fu['gen_tps']} tok/s",
            flush=True,
        )

        opening = lq_prompt.partition(doc)[0] + doc
        nq = stream_chat(
            url,
            model,
            [{"role": "user", "content": opening + "\n\nIn one sentence, who would need to read this document?"}],
            max_tokens=256,
            effort="high",
            temperature=1.0,
            seed=seed,
        )
        results["workloads"]["longctx_new_question"] = strip_content(nq)
        print(
            f"  [5c]  longctx_new_question in={nq['prompt_tokens']:5d} cached={nq['cached_tokens']:5d} "
            f"out={nq['output_tokens']:4d} ttft={nq['ttft_s']:6.3f}s gen={nq['gen_tps']} tok/s",
            flush=True,
        )

    # 6. concurrent_3
    out_list: list[dict | None] = [None] * len(CONCURRENT_PROMPTS)
    errs: list[str] = []
    t0 = time.monotonic()

    def worker(idx: int, name: str, ptext: str) -> None:
        try:
            tag = f"[run-{uuid.uuid4()}]"
            r = stream_chat(
                url,
                model,
                [{"role": "user", "content": f"{tag}\n{ptext}"}],
                max_tokens=1536,
                effort="high",
                temperature=1.0,
                seed=seed + 58 + idx,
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
        print(f"  FAILED: {err}", flush=True)
    return results


def run_head2head(url: str, model: str, label: str, *, repeats: int, out: pathlib.Path, skip_longctx: bool) -> dict:
    prime_server(url, model)
    runs: list[dict] = []
    failed: list[str] = []
    res: dict = {}
    for rep in range(repeats):
        if repeats > 1:
            print(f"--- run {rep + 1}/{repeats} ---", flush=True)
        try:
            runs.append(run_head2head_once(url, model, label, rep, skip_longctx=skip_longctx))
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
        print(f"  {name:20} {cells}", flush=True)
    return res


def run_greedy(url: str, model: str, label: str, *, repeats: int, out: pathlib.Path) -> dict:
    prime_server(url, model)
    runs: list[dict] = []
    for rep in range(repeats):
        print(f"=== Greedy T=0 low-effort run {rep + 1}/{repeats}: {label} ===", flush=True)
        wl: dict = {}
        for name, prompt in GREEDY_PROMPTS.items():
            tag = f"[greedy-{rep}-{uuid.uuid4().hex[:6]}]\n"
            r = stream_chat(
                url,
                model,
                [{"role": "user", "content": tag + prompt}],
                max_tokens=512,
                effort="low",
                temperature=0.0,
                seed=42,
            )
            wl[name] = strip_content(r)
            print(
                f"  {name:8} in={r['prompt_tokens']:4d} out={r['output_tokens']:4d} "
                f"ttft={r['ttft_s']*1000:7.1f}ms gen={r['gen_tps']} tok/s wall={r['wall_s']:5.2f}s",
                flush=True,
            )
        runs.append(wl)
    res = {
        "suite": "greedy",
        "label": label,
        "url": url,
        "model": model,
        "repeats": repeats,
        "runs": runs,
        "median": summarize_runs(runs),
    }
    write_results(out, res)
    print(f"\n=== Greedy Median over {repeats} run(s) ===", flush=True)
    for name, metrics in res["median"].items():
        cells = "  ".join(f"{k}={v['median']} [{v['min']}..{v['max']}]" for k, v in metrics.items())
        print(f"  {name:10} {cells}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8090")
    p.add_argument("--model", default="muse-glimmer-1-5-30b")
    p.add_argument("--label", default="lunatic-local")
    p.add_argument("--suite", choices=("head2head", "greedy"), default="head2head")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--skip-longctx", action="store_true")
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be >= 1")
    if args.suite == "head2head":
        run_head2head(args.url, args.model, args.label, repeats=args.repeats, out=args.out, skip_longctx=args.skip_longctx)
    else:
        run_greedy(args.url, args.model, args.label, repeats=args.repeats, out=args.out)


if __name__ == "__main__":
    main()
