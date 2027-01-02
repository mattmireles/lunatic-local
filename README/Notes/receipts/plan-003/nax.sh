#!/bin/bash
set -eu
# Optional NAX prefill repetition, same prompt fixtures and validation.
sed 's/prefill\/pf_m2.metallib/prefill\/pf.metallib/' custom.mm > custom_nax.mm
xcrun clang++ -fobjc-arc -std=c++17 -O3 -framework Metal -framework Foundation custom_nax.mm -o custom_nax
sed -e "s/'kernels.jsonl'/'nax.jsonl'/" -e 's/for m in \[1,128\]:/for m in [128]:/' -e "s|'./custom'|'./custom_nax'|" -e "s/for which in \['prism'\]+/for which in /" kernels.py > nax.py
v/bin/python nax.py
