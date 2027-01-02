#!/bin/bash
# Run in a fresh scratch copy. This downloads ~23 GB and runs for hours.
export PATH="$HOME/.cargo/bin:$PATH"
set -euo pipefail
: "${REPO:?Set REPO to an absolute lunatic-local git checkout}"
cd "$(dirname "$0")"
root=$PWD
case "${1:-}" in
    m2|m4|m5) host=$1 ;;
    *) echo "Usage: bash reproduce.sh m2|m4|m5" >&2; exit 1 ;;
esac
test ! -e evidence && test ! -e data && test ! -e qbench || { echo "Use a fresh directory"; exit 1; }
mkdir evidence data qbench
uv venv --python 3.12 v
uv pip install -p v/bin/python numpy==2.6.0
bash prism/fetch_prism.sh
bash prism/build_series.sh
git -C "$REPO" archive 3e5b8c026172eddc9ee0441e02a4160de85da3f3 Cargo.toml Cargo.lock crates | tar -xf - -C qbench
(cd qbench && git apply "$root/p003v2.patch")
bash build.sh
if [[ "$host" == m5 ]]; then
    for src in pf dense; do
        xcrun metal -std=metal4.0 -Werror -c "prefill/$src.metal" -o "prefill/$src.air"
        xcrun metallib "prefill/$src.air" -o "prefill/$src.metallib"
    done
fi
v/bin/python fetch.py >fetch.log
v/bin/python meta.py >evidence/meta.log
v/bin/python inputs.py >evidence/inputs.log
for arm in b q; do shasum -a 256 data/$arm.gguf >evidence/$arm.sha; done

measure() {
    if [[ -x "$HOME/GitHub/Borg/scripts/heavy.sh" ]]; then
        /usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock "$HOME/GitHub/Borg/scripts/heavy.sh" --quiet --wait 7200 "$@"
    else
        /usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock "$@"
    fi
}
qbin=p003v2
prompt=prompt.json
if [[ "$host" == m4 ]]; then
    python3 m4.py
    qbin=pm4
    prompt=prompt128.json
fi
(cd qbench && cargo build --release --locked -p model --features metal --bin "$qbin")
cp "qbench/target/release/$qbin" .
if [[ "$host" == m2 ]]; then
    python3 capacity.py
    bash prism/build_cap.sh
    (cd qbench && cargo build --release --locked -p model --features metal --bin cap)
    cp qbench/target/release/cap .
fi

if [[ "$host" == m5 ]]; then
    measure bash m5.sh
    measure bash nax.sh >evidence/nax.txt 2>evidence/nax.log
    measure bash kv8.sh
    measure bash sameq.sh
    bash controlbuild.sh
    measure bash attention.sh
else
    measure ./bandwidth >evidence/bw.jsonl
    measure ./prefill/calib prefill/dense_m2.metallib >evidence/dense.jsonl
    measure ./monitor evidence/p-mem.csv ./prism/series data/b.gguf prompt.u32 suffix.u32 >evidence/p.jsonl 2>evidence/p.log
    sleep 12
    measure ./monitor evidence/q-mem.csv env LUNATIC_SIDECAR=memory LUNATIC_BANK_BUDGET_MB=0 P003_PROBE=1 P003_EXTEND=1 "./$qbin" data/q.gguf "$prompt" suffix.json evidence/q 1 >evidence/q.jsonl 2>evidence/q.log
    shasum -a 256 prism/{series,project} "$qbin" custom monitor bandwidth *.metallib prefill/*.metallib evidence/q/32000/*.f32 >evidence/bin.sha
    measure v/bin/python kernels.py >evidence/kernels.txt 2>evidence/kernels.log
    if [[ "$host" == m2 ]]; then
        measure bash caprun
        measure bash settlerun
        measure bash stage4
    fi
    if [[ "$host" == m4 ]]; then measure bash check_m4.sh; fi
    bash controlbuild.sh
    measure bash controls.sh "$host"
fi
v/bin/python logits.py >evidence/control-logits.jsonl
v/bin/python check_validation.py
v/bin/python analysis.py >summary.json
