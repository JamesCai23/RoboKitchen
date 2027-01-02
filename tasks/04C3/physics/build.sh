#!/bin/bash
set -eu
c++ -shared -fPIC -std=c++17 -O3 -march=native -ffp-contract=off -fno-math-errno -fopenmp "$(dirname "$0")"/{mesh,visible,packing}.cpp -lm -o "$1"
