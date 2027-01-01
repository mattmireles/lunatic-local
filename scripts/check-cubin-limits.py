#!/usr/bin/env python3
"""Gate CUBIN_TABLES-selected CUDA cubins via `cuobjdump --dump-resource-usage`.

Reads ONLY the explicit manifest generated from `CUBIN_TABLES` during the current build
(never `.cubin-cache` or an uncleaned `OUT_DIR` glob) and fails closed if `cuobjdump` is
unavailable or any kernel exceeds per-SM hardware limits.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Hard per-SM CUDA hardware limits (not diff-based rubber-stamping):
# - Static shared memory per CTA cannot exceed 48 KiB (49,152 B).
# - Registers per thread cannot exceed the 255 architectural ceiling (`ptxas` spills above 255).
# - `cuobjdump --dump-resource-usage` does not statically report launch-bounds threads-per-block,
#   so this gate checks per-thread REG, static SHARED, and STACK spill bytes directly.
# - `stack <= 16_384` is a runaway-spill guard pending calibration from the first Linux CI run.
DEFAULT_LIMITS = {
    "smem": 49_152,
    "reg": 255,
    "stack": 16_384,
}

FUNC_RE = re.compile(r"Function\s+([^\s:]+):")
REG_RE = re.compile(r"\bREG:(\d+)\b")
STACK_RE = re.compile(r"\bSTACK:(\d+)\b")
SHARED_RE = re.compile(r"\bSHARED:(\d+)\b")


def parse_resource_usage(output: str) -> list[dict]:
    """Parse `cuobjdump --dump-resource-usage` output into per-kernel records."""
    records: list[dict] = []
    current_name: str | None = None
    for line in output.splitlines():
        fm = FUNC_RE.search(line)
        if fm:
            current_name = fm.group(1)
            continue
        if current_name is None:
            continue
        rm = REG_RE.search(line)
        sm = STACK_RE.search(line)
        shm = SHARED_RE.search(line)
        if rm or sm or shm:
            records.append({
                "function": current_name,
                "reg": int(rm.group(1)) if rm else 0,
                "stack": int(sm.group(1)) if sm else 0,
                "smem": int(shm.group(1)) if shm else 0,
            })
            current_name = None
    return records


def load_manifest(manifest_path: Path) -> list[tuple[str, str, Path]]:
    """Load `(arch, name, cubin_path)` rows from `cubin-manifest.tsv`."""
    entries: list[tuple[str, str, Path]] = []
    for raw in manifest_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"invalid manifest line (expected 3 tab-separated fields): {raw!r}")
        arch, name, cubin_str = parts
        entries.append((arch, name, Path(cubin_str)))
    if not entries:
        raise ValueError(f"manifest {manifest_path} contains no cubin entries")
    return entries


def check_entries(
    entries: list[tuple[str, str, Path]],
    cuobjdump: str,
    max_reg: int = DEFAULT_LIMITS["reg"],
    max_smem: int = DEFAULT_LIMITS["smem"],
    max_stack: int = DEFAULT_LIMITS["stack"],
) -> tuple[int, list[str]]:
    """Inspect each manifest cubin and return `(kernel_count, violations)`."""
    violations: list[str] = []
    kernel_count = 0
    for arch, name, cubin_path in entries:
        if not cubin_path.is_file():
            violations.append(f"{arch}/{name}: missing cubin file {cubin_path}")
            continue
        proc = subprocess.run(
            [cuobjdump, "--dump-resource-usage", str(cubin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[:200]
            violations.append(f"{arch}/{name}: cuobjdump failed (exit {proc.returncode}): {detail}")
            continue
        records = parse_resource_usage(proc.stdout)
        if not records:
            violations.append(f"{arch}/{name}: no kernels parsed from cuobjdump output (fail-closed)")
            continue
        for rec in records:
            kernel_count += 1
            fn = rec["function"]
            if rec["reg"] > max_reg:
                violations.append(f"{arch}/{name}::{fn}: REG {rec['reg']} > {max_reg}")
            if rec["smem"] > max_smem:
                violations.append(f"{arch}/{name}::{fn}: SHARED {rec['smem']} > {max_smem}")
            if rec["stack"] > max_stack:
                violations.append(f"{arch}/{name}::{fn}: STACK {rec['stack']} > {max_stack}")
    return kernel_count, violations


def resolve_cuobjdump(explicit: str | None) -> str:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found
        raise FileNotFoundError(f"cuobjdump not found at {explicit!r}")
    for cand in ("/usr/local/cuda/bin/cuobjdump",):
        if Path(cand).is_file():
            return cand
    found = shutil.which("cuobjdump")
    if found:
        return found
    raise FileNotFoundError("cuobjdump is required to gate CUDA cubin resource usage")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path, help="Path to cubin-manifest.tsv")
    ap.add_argument("--cuobjdump", default=None, help="Explicit path to cuobjdump")
    ap.add_argument("--max-reg", type=int, default=DEFAULT_LIMITS["reg"])
    ap.add_argument("--max-smem", type=int, default=DEFAULT_LIMITS["smem"])
    ap.add_argument("--max-stack", type=int, default=DEFAULT_LIMITS["stack"])
    args = ap.parse_args()

    try:
        cuobjdump = resolve_cuobjdump(args.cuobjdump)
        entries = load_manifest(args.manifest)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    kernel_count, violations = check_entries(
        entries,
        cuobjdump,
        max_reg=args.max_reg,
        max_smem=args.max_smem,
        max_stack=args.max_stack,
    )
    if violations:
        print(f"FAIL: {len(violations)} cubin resource violation(s) across {len(entries)} cubins ({kernel_count} kernels):", file=sys.stderr)
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        return 1
    print(f"OK: {len(entries)} CUBIN_TABLES cubins ({kernel_count} kernels) within REG<={args.max_reg}, SMEM<={args.max_smem}, STACK<={args.max_stack}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
