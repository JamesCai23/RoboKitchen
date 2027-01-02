#!/bin/bash
set -eu
cd "$(dirname "$0")/task"
export TMPDIR="$PWD"
g++ -std=c++17 -O3 -ffp-contract=off -mavx2 -fPIC -shared rays.cpp support.cpp heat.cpp -o librays.new.so
mv librays.new.so librays.so
