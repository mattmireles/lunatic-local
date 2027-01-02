#!/bin/bash
set -eu
python3 controls.py
(cd qbench && cargo build --release --locked --features metal -p model --bin controls)
cp qbench/target/release/controls .
