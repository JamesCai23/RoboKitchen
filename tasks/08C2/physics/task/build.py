"""Build only inside the private run folder. No cached binaries needed."""
import os,subprocess
from pathlib import Path
def compile_native():
    here=Path(__file__).parent
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fno-math-errno','-fPIC','-fopenmp','-shared',str(here/'register.cpp'),str(here/'film.cpp'),str(here/'crust.cpp'),'-o',str(here/'register.so')],check=True)
