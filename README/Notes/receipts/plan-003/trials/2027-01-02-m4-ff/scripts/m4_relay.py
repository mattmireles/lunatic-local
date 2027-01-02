#!/usr/bin/env python3
"""M4 standard runner for relayed Plan 003 GEMV/attention prototypes.

Creates a fresh directory per variant, copies the relayed sources and the
verified #82 decode inputs, patches only the known M2 GGUF/COMMON literals,
builds, runs under the host GPU lock + heavy guard + memory monitor with a
pressure watchdog, preserves raw logs/results/outputs, hashes vectors, and
runs the coordinator's signed scalar oracle on the final outputs.

Example (adapt --build/--run to the relayed harness; shell quoting is fine):
  m4_relay.py --variant floatfloor --source /tmp/p003-floatfloor \
    --build 'xcrun clang++ -fobjc-arc -std=c++17 -O3 ffhost.mm -framework Metal -framework Foundation -o ffhost' \
    --run '$M4_PY ffrun.py ff --reps 21' \
    --check-dir .
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path("/Users/mattmireles/GitHub/lunatic-local/tmp/p003-m4")
GGUF = ROOT.parents[1] / "models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
DECODE = ROOT / "decode-inputs"
MONITOR = ROOT / "monitor"
RELAY = ROOT / "relay"
VERIFY_ROOT = pathlib.Path("/Users/mattmireles/GitHub/lunatic-local/tmp/p003-m4/verify-caa1b0f")
CHECKER = VERIFY_ROOT / "half-mask/check_outputs.py"
PY = ROOT / "venv/bin/python"
M2_GGUF = "/Users/mm/GitHub/lunatic-local/tmp/models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
M2_COMMON = "/tmp/p003-common-JagllPqZ/decode"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_tree(base, out_name, skip_names=()):
    base = pathlib.Path(base)
    rows = []
    skipped = []
    for p in sorted(base.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(base).as_posix()
        if rel in skip_names:
            skipped.append(rel)
            continue
        rows.append(f"{sha256(p)}  {rel}")
    (base / out_name).write_text("\n".join(rows) + "\n")
    return rows, skipped


def patch_sources(work):
    """Patch only known M2 default path literals; abort on residual M2 paths."""
    replacements = [
        (M2_GGUF, str(GGUF)),
        (M2_COMMON, str(work / "decode")),
    ]
    changed = []
    for p in sorted(work.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix not in (".py", ".mm", ".sh", ".metal", ".txt"):
            continue
        try:
            txt = p.read_text()
        except UnicodeDecodeError:
            continue
        orig = txt
        for a, b in replacements:
            if a in txt:
                txt = txt.replace(a, b)
                changed.append(f"{p.relative_to(work)}: {a} -> {b}")
        if txt != orig:
            p.write_text(txt)
    residual = []
    for p in sorted(work.rglob("*")):
        if p.is_file() and not p.is_symlink() and p.suffix in (".py", ".mm", ".sh", ".metal"):
            txt = p.read_text(errors="ignore")
            for bad in ("/Users/mm/", "/tmp/p003-common-"):
                if bad in txt:
                    residual.append(f"{p.relative_to(work)} contains {bad}")
    if residual:
        raise RuntimeError("residual M2 paths (inspect manually): " + "; ".join(residual))
    return changed


def monitor_summary(mem_csv):
    rows = []
    with open(mem_csv, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        return {"samples": 0}
    def iv(k):
        vals = [int(r[k]) for r in rows]
        return {"first": vals[0], "last": vals[-1], "min": min(vals), "max": max(vals)}
    return {
        "samples": len(rows),
        "duration_s_est": round(float(rows[-1]["epoch"]) - float(rows[0]["epoch"]), 3),
        "phys_bytes": iv("phys"),
        "peak_bytes": iv("peak"),
        "rss_bytes": iv("rss"),
        "wired_bytes": iv("wired"),
        "swapouts": iv("swapouts"),
        "swapins": iv("swapins"),
        "compressed_pages": iv("compressed_pages"),
        "pressure": iv("pressure"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--build", default="")
    ap.add_argument("--run", required=True)
    ap.add_argument("--post", default="")
    ap.add_argument("--check-dir", default=".")
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--lock-timeout", type=int, default=7200)
    ap.add_argument("--no-pressure-guard", action="store_true")
    args = ap.parse_args()

    if not GGUF.is_file():
        sys.exit(f"missing GGUF {GGUF}")
    if not DECODE.is_dir() or not CHECKER.is_file():
        sys.exit("missing decode inputs or signed checker")
    if not MONITOR.is_file():
        sys.exit(f"missing monitor {MONITOR}")

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RELAY.mkdir(parents=True, exist_ok=True)
    work = RELAY / f"{stamp}-{args.variant}"
    if work.exists():
        sys.exit(f"fresh directory already exists: {work}")
    shutil.copytree(args.source, work, ignore=shutil.ignore_patterns(
        "tiles.bin", "*.f32", "v3host", "*.log", "*.err", "*.jsonl"))
    # fresh verified input copy + read-only symlink to the GGUF
    shutil.copytree(DECODE, work / "decode")
    (work / "b.gguf").symlink_to(GGUF)
    shutil.copy2(MONITOR, work / "monitor")
    os.chmod(work / "monitor", 0o755)

    src_orig = []
    for p in sorted(pathlib.Path(args.source).rglob("*")):
        if p.is_file() and not p.is_symlink():
            src_orig.append(f"{sha256(p)}  {p.relative_to(args.source)}")
    (work / "source.orig.sha256").write_text("\n".join(src_orig) + "\n")

    try:
        changed = patch_sources(work)
    except Exception as e:
        (work / "RUNNER_ERROR").write_text(str(e) + "\n")
        sys.exit(str(e))
    (work / "path-patches.txt").write_text("\n".join(changed) + "\n")
    digest_tree(work, "source.sha256",
                skip_names={"source.orig.sha256", "source.sha256", "path-patches.txt"})

    manifest = {
        "variant": args.variant,
        "work": str(work),
        "source": str(pathlib.Path(args.source).resolve()),
        "gguf": str(GGUF),
        "gguf_sha256": sha256(GGUF),
        "decode": str(work / "decode"),
        "decode_sha256": {p.name: sha256(p) for p in sorted((work / "decode").iterdir())},
        "path_patches": changed,
        "build_cmd": args.build,
        "run_cmd": args.run,
        "post_cmd": args.post,
        "started_utc": stamp,
    }

    env = os.environ.copy()
    env.update({
        "M4_WORK": str(work),
        "M4_ROOT": str(ROOT),
        "M4_GGUF": str(GGUF),
        "M4_DECODE": str(work / "decode"),
        "M4_PY": str(PY),
        "PYTHONPATH": str(ROOT / "venv/lib/python3.9/site-packages"),
    })

    # Build (no GPU lock needed, but cheap; record exact command/log).
    if args.build:
        with open(work / "build.log", "wb") as log:
            p = subprocess.run(["/bin/bash", "-o", "pipefail", "-c", args.build],
                               cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        manifest["build_rc"] = p.returncode
        if p.returncode != 0:
            (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            sys.exit(f"build failed rc={p.returncode}; see {work}/build.log")

    # Run under both locks, heavy guard, monitor and pressure watchdog.
    lock_cmd = [
        "/usr/bin/lockf", "-k", "-t", str(args.lock_timeout), "/tmp/qween-gpu.lock",
        str(pathlib.Path.home() / "GitHub/Borg/scripts/heavy.sh"),
        "--quiet", "--wait", str(args.lock_timeout),
    ]
    inner = [str(PY), str(pathlib.Path(__file__).with_name("m4_run_guard.py")),
             str(work), "mem.csv", "run.log", "run.err", "pressure.log"]
    if args.no_pressure_guard:
        inner = [str(work / "monitor"), "mem.csv"] + ["/bin/bash", "-c", args.run]
    else:
        inner += ["/bin/bash", "-o", "pipefail", "-c", args.run]
    with open(work / "lock.log", "wb") as log:
        p = subprocess.run(lock_cmd + inner, cwd=work, env=env, stdout=log,
                           stderr=subprocess.STDOUT)
    manifest["run_rc"] = p.returncode
    if not (work / "mem.csv").exists() or (work / "mem.csv").stat().st_size == 0:
        (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        sys.exit(f"run produced no mem.csv rc={p.returncode}; see {work}/lock.log")
    manifest["monitor"] = monitor_summary(work / "mem.csv")

    # Post-execution checks provided by the harness (e.g. tail/repeat checks).
    if args.post:
        with open(work / "post.log", "wb") as log:
            pp = subprocess.run(["/bin/bash", "-o", "pipefail", "-c", args.post],
                                cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        manifest["post_rc"] = pp.returncode

    # Signed independent oracle on final outputs.
    if not args.skip_check:
        check_dir = (work / args.check_dir).resolve()
        with open(work / "signed-check.json", "wb") as out, \
                open(work / "signed-check.err", "wb") as err:
            cp = subprocess.run(["python3", "-B", str(CHECKER), str(GGUF),
                                 str(work / "decode"), str(check_dir)],
                                stdout=out, stderr=err)
        manifest["check_rc"] = cp.returncode
        try:
            chk = json.loads((work / "signed-check.json").read_text())
            manifest["signed_check"] = {
                "rows": len(chk),
                "all_ok": all(x.get("ok") for x in chk),
                "max_rel_l2": max(x.get("relative_l2", 0.0) for x in chk),
                "names": [x.get("name") for x in chk],
            }
        except Exception as e:
            manifest["signed_check"] = {"parse_error": str(e)}

    # Final hashes of outputs/logs (raw f32 kept on disk, digests in Git receipts).
    rows, skipped = digest_tree(work, "digests.sha256")
    manifest["digest_files"] = len(rows)
    manifest["digest_skipped"] = skipped
    manifest["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    ok = (manifest.get("run_rc") == 0 and
          manifest.get("post_rc", 0) == 0 and
          manifest.get("check_rc", 0) == 0 and
          (args.skip_check or manifest.get("signed_check", {}).get("all_ok", False)) and
          manifest["monitor"].get("pressure", {}).get("max", 99) == 1 and
          manifest["monitor"].get("swapouts", {}).get("last", 0) ==
          manifest["monitor"].get("swapouts", {}).get("first", 0))
    print(json.dumps({"work": str(work), "ok": ok,
                      "run_rc": manifest.get("run_rc"),
                      "post_rc": manifest.get("post_rc"),
                      "check_rc": manifest.get("check_rc"),
                      "signed_check": manifest.get("signed_check"),
                      "monitor": manifest.get("monitor")}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
