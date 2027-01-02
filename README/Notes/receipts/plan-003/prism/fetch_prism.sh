#!/bin/sh
# Run in a scratch directory containing build.sh + project.cpp.
set -eu
cd "$(dirname "$0")"
tag=prism-b12397-30256a2
commit=30256a29ac568755d53fc5ee2eea3facd0a780a9
archive=llama-$tag-bin-macos-arm64.tar.gz
curl --retry 3 -fLsS "https://github.com/PrismML-Eng/llama.cpp/releases/download/$tag/$archive" -o "$archive"
echo "2b4613fbbaf8d847e8ef7188098de23279ab6df413d6eeda997accf64d10c870  $archive" | shasum -a 256 -c -
tar -xzf "$archive"
curl --retry 3 -fLsS "https://codeload.github.com/PrismML-Eng/llama.cpp/tar.gz/$commit" -o src.tar.gz
echo "cbfc9029368c6b13691bdddaa0613281f1a3ed6bf2cc60df491a97b1f2c9f2fb  src.tar.gz" | shasum -a 256 -c -
mkdir -p source
tar -xzf src.tar.gz -C source --strip-components 1
sh build.sh
