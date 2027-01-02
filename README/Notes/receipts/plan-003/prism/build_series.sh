#!/bin/sh
set -eu
cd "$(dirname "$0")"
bin=llama-prism-b12397-30256a2
xcrun clang++ -Wall -Wextra -Werror -O3 -std=c++17 -Isource/ggml/include -Isource/include series.cpp -L"$bin" -Wl,-rpath,@loader_path/"$bin" -lllama -o series
