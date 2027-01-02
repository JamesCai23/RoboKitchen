#!/bin/bash
set -eu
cd "$(dirname "$0")"
TMPDIR="$PWD" g++ -O3 -std=c++17 -fPIC -fopenmp -shared contact.cpp -o kernel.so
TMPDIR="$PWD" g++ -std=c++17 -O3 -fPIC -shared still.cpp -o cpu_mesh.so
TMPDIR="$PWD" g++ -std=c++17 -O3 -fPIC -march=native -ffp-contract=off -fno-math-errno -shared patina.cpp emulsion.cpp -o patina.so
