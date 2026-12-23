"""Build an isolated live layer over the archived Kitchen 01 release."""

import argparse, hashlib, json
from pathlib import Path
import author as a
import cold, printshop, counter, terrace


def main(root, library):
    a.start(root)
    printshop.make()
    cold.split()
    cold.steak(library)
    cold.stock()
    counter.fascia()
    counter.pantry()
    counter.sink()
    counter.tools()
    terrace.make()
    for k in ["lemon", "mushroom", "zucchini", "eggplant"]:
        a.prim("bite_" + k).SetActive(False)
    a.stage.GetRootLayer().Save()
    p = root / "scenes/kitchen_01/scene.usda"
    p.write_text(
        p.read_text().replace("layers/clearance.usda", "layers/furnished.usdc")
    )
    entries = {
        f.relative_to(root).as_posix(): dict(
            bytes=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest()
        )
        for f in sorted(root.rglob("*"))
        if f.is_file()
        and f != root / "manifest.json"
        and not any(k.startswith(".") for k in f.relative_to(root).parts[:-1])
    }
    (root / "manifest.json").write_text(
        json.dumps(
            dict(version=1, scene="scenes/kitchen_01/scene.usda", files=entries),
            indent=2,
        )
        + "\n"
    )
    print("Built", len(entries), "payload files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("library", type=Path)
    args = p.parse_args()
    main(args.out, args.library)
