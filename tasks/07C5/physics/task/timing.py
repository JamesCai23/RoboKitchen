"""Logged acquisition intervals on one monotonic time axis."""
from time import monotonic as now,sleep
from pathlib import Path
import numpy as np
import msgspec
from material import encode

def save(path,data):
    Path(path).write_bytes(msgspec.json.encode(data,enc_hook=encode))
