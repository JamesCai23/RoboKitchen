#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR=$PWD
g++ -std=c++17 -O3 -fno-semantic-interposition -fvisibility-inlines-hidden -mavx2 -mtune=znver3 -ffp-contract=off -fno-math-errno -DNDEBUG -fPIC -shared -I/usr/include/eigen3 contact.cpp coating.cpp -o contact.so
