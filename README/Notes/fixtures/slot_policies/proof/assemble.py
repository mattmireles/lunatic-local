"""Assemble a host-only differential test from the PR and candidate Rust sources.

Usage: python3 assemble.py /path/to/generated.rs [candidate-checkout-or-commit]
Run from the repository or pass the checkout path. A commit argument refers to
the local Git object store. Neither scheduler nor either hint is reimplemented.
"""
from pathlib import Path
from hashlib import sha256
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = "90966fcdec0c85e13470b31268b2f811594eb520"
if not 2 <= len(sys.argv) <= 3:
    raise SystemExit(__doc__)
output = Path(sys.argv[1])
candidate = sys.argv[2] if len(sys.argv) == 3 else "a737b2fa666751475cdc2671951708ee4d43cc5f"
if not (ROOT / ".git").exists():
    ROOT = Path.cwd()


def source(ref, filename):
    filename = "crates/" + filename
    if Path(ref).is_dir():
        data = (Path(ref) / filename).read_bytes()
    else:
        data = subprocess.check_output(["git", "show", f"{ref}:{filename}"], cwd=ROOT)
    print(("old" if ref == OLD else "candidate"), filename, sha256(data).hexdigest())
    return data.decode()


def function(text, name):
    # Rustfmt groups the closing brace at the function declaration's indentation.
    found = list(re.finditer(r"^( *)(?:pub(?:\(crate\))? )?fn " + name + r"\(", text, re.M))
    if len(found) != 1:
        raise ValueError(f"{name}: expected a single definition, found {len(found)}")
    m = found[0]
    close = "\n" + m[1] + "}"
    return text[m.start():text.index(close, m.end()) + len(close)]


parts = ["""#![allow(dead_code, unused_imports)]
#[derive(Clone)] struct QueuedGenReq { ids: Vec<u32>, order: usize }
#[derive(Clone, Default)] struct Snap { tokens: Vec<u32> }
struct Q35<'a> { batch_cache: &'a [Snap], prefix_lru: &'a PrefixLru }
struct Q4<'a> { prefix_snaps: &'a [Snap], prefix_lru: &'a PrefixLru }
"""]
for module, ref in (("old", OLD), ("candidate", candidate)):
    text = source(ref, "serve/src/lib.rs")
    selected = [function(text, name) for name in
                ["reserve_batched_hint", "pick_batched_slot", "assign_batched_slots"]]
    if module == "candidate" and "victim" not in selected[-1]:
        raise ValueError("candidate assign_batched_slots does not use victim")
    # Place wrappers inside each module to maintain visibility of private methods.
    call = "assign_batched_slots(free, wave, hint" + (", victim" if module == "candidate" else "") + ")"
    parts.extend(["mod " + module + " {", "use super::QueuedGenReq;", *selected, """
pub(super) fn assign(
    free: &mut Vec<usize>,
    wave: Vec<QueuedGenReq>,
    hint: impl FnMut(&[u32], &[usize]) -> Option<usize>,
    #[allow(unused_variables)] victim: impl FnMut(&[usize]) -> Option<usize>,
) -> Vec<(usize, QueuedGenReq)> { """ + call + " }", "}"])

for model, filename in [("Q35", "qwen35"), ("Q4", "qwen4_slots")]:
    path = "cuda/src/" + filename + ".rs"
    published, updated = source(OLD, path), source(candidate, path)
    min_len = "const " + model + "_BATCH_PREFIX_MIN: usize = 16;"
    if min_len not in published or min_len not in updated:
        raise ValueError(f"{model} minimum length differs from test assumptions")
    hint = function(published, "batched_slot_hint")
    if function(updated, "batched_slot_hint") != hint:
        raise ValueError(f"{model} hint changed between revisions")
    parts.extend([min_len, "impl " + model + "<'_> {", hint, function(updated, "batched_slot_victim"), "}"])
parts.extend(["mod prefix_lru {", source(candidate, "cuda/src/prefix_lru.rs"), "}",
              "use prefix_lru::PrefixLru;", (HERE / "cases.rs").read_text()])
data = ("\n".join(parts) + "\n").encode()
output.write_bytes(data)
print("generated Rust sha256", sha256(data).hexdigest())
