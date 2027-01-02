#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -Wall -Wextra -O3 -march=native -ffp-contract=off -fno-math-errno -fPIC -fopenmp -shared support.cpp optics.cpp layout.cpp -o support.so
