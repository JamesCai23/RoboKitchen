"""Corner dairy handling with local cabbage surface resources."""
from pathlib import Path
HERE = Path(__file__).resolve().parent

def asset(name):
    return HERE / name
