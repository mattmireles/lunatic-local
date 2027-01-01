#!/usr/bin/env python3
"""Decision state K/V cache rows (PR 466): each request sent twice, first builds the cache,
second should hit. Reuses decision_rows.call and decision_rows.mem.
  decision_cache_rows.py --port 8109 --tag q8 --pid 1234
"""
import argparse, importlib.util, json
spec = importlib.util.spec_from_file_location("dr", "tmp/decision_rows.py"); dr = importlib.util.module_from_spec(spec); spec.loader.exec_module(dr)
QS = {"Q1": [{"type": "predicate", "name": "ok", "instructions": "Is the agent making progress?"}],
      "Q8": [{"type": "predicate", "name": f"p{i}", "instructions": f"Question {i}: is step {i} done?"} for i in range(4)]
            + [{"type": "choice", "name": f"c{i}", "instructions": f"Choice {i}", "choices": [{"value": "a", "description": "A"}, {"value": "b", "description": "B"}]} for i in range(4)]}
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, required=True); ap.add_argument("--tag", required=True); ap.add_argument("--pid", type=int, required=True)
a = ap.parse_args()
print(json.dumps({"tag": a.tag, "after_load": dr.mem(a.pid)}), flush=True)
for lines in (15, 30):
    text = "Transcript of an agent session:\n" + (dr.LINE * lines)
    for q in ("Q1", "Q8"):
        r1 = dr.call(a.port, text, QS[q]); r2 = dr.call(a.port, text, QS[q])
        print(json.dumps({"tag": a.tag, "state_lines": lines, "q": q, "first": r1, "second": r2, "same": r1["digest"] == r2["digest"]}), flush=True)
    print(json.dumps({"tag": a.tag, "state_lines": lines, "after": dr.mem(a.pid)}), flush=True)
