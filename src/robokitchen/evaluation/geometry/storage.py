import hashlib
import json
import os
from pathlib import Path


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, data):
    p = Path(p)
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    tmp = p.with_suffix(p.suffix + "." + str(os.getpid()) + ".tmp")
    tmp.write_text(text)
    tmp.replace(p)
