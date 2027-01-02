"""Mount the packaged models used by the task-specific geometry constructors."""

import json

_STUDIES = {
    "02C4": ("chopping_board", "pot_lid", "fork", "spoon"),
    "03C1": ("chopping_board", "chef_knife"),
    "03C2": ("chopping_board",),
    "06P": ("mixing_bowl",),
    "07C4": ("fork", "spoon"),
    "08C5": ("chef_knife", "tomato"),
    "08E": ("chopping_board",),
    "09C5": ("chopping_board",),
    "10C5": ("plate",),
}

_ENTRY = {
    "chopping_board": "blenderkit/*/chopping_board.usda",
    "chef_knife": "blenderkit/*/parts/japan_knife/model.usda",
    "mixing_bowl": "blenderkit/*/mixing_bowl.usda",
    "pot_lid": "extwin/stockpot002/pot_lid/model.usda",
    "tomato": "extwin/Tomato_A/model.usda",
    **{key: f"blenderkit/*/isaaclab_split/model/{key}.usda" for key in ("fork", "spoon", "plate")},
}


def place_studies(task, refs, asset_path, link):
    """Expose only the selected model families, preserving their relative USD dependencies."""
    requested = _STUDIES.get(task)
    if not requested:
        return
    source = asset_path("assets/en26")
    target = refs / "visual_studies"
    entries = {}
    families = set()
    for key in requested:
        (path,) = source.glob(_ENTRY[key])
        relative = path.relative_to(source)
        families.add(source / relative.parts[0] / relative.parts[1])
        entries[key] = {"entry": f"objects/{relative.as_posix()}"}
    # The solvers use recursive globbing, which skips directory symlinks.
    for folder in sorted(families):
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                link(path, target / "objects" / path.relative_to(source))
    if {"fork", "spoon", "plate"}.intersection(requested):
        # The utensils share a model layer with a relative reference to the glass material.
        glass = "scenes/en26/02C4/files/ref/visual_studies/materials"
        link(asset_path(glass), refs / glass)
    if task == "02C4":
        (target / "index.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")
