#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/slot-policies.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
python3 "$here/proof/assemble.py" "$work/proof.rs"
python3 "$here/policy/assemble.py" "$work/test.rs" "$work/proof.rs"
rustc --edition=2021 -C opt-level=2 "$work/test.rs" -o "$work/check"
"$work/check" --prior
"$work/check" >"$work/results.csv"
python3 "$here/report.py" "$work"
