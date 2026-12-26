"""A goal score. Which links contacted the door is diagnostic only."""


def measure(env):

    distances = [
        abs(float((env.read(f"robot_{side}_link{i}")[0] - p) @ r[:, 1])) - 0.041
        for p, r in (env.read("fridge"), env.read("freezer"))
        for side in ("fl", "fr")
        for i in (7, 8)
    ]
    row = {
        "angle_deg": env.live.stats["degrees"]["fridge"],
        "freezer_deg": env.live.stats["degrees"]["freezer"],
        "hand_clearance_m": min(distances),
        "door_contacts": sorted(env.touch),
    }
    env.touch.clear()
    return row


def score(spec, rows):
    n = spec["hold_ticks"]
    if len(rows) < n + 1 or rows[0]["angle_deg"] < spec["opening_deg"] - 3:
        raise ValueError("Incomplete observation window or invalid start")
    if rows[0]["freezer_deg"] < spec["freezer_deg"] - 3:
        raise ValueError("Invalid upper door reset")
    end = rows[-n:]
    upper = max(x["freezer_deg"] for x in end)
    largest = max(x["angle_deg"] for x in end)
    gap = min(x["hand_clearance_m"] for x in end)
    return {
        "freezer_max_deg": upper,
        "success": upper <= spec["closed_deg"]
        and largest <= spec["closed_deg"]
        and gap >= spec["withdraw_m"],
        "start_deg": rows[0]["angle_deg"],
        "last_deg": end[-1]["angle_deg"],
        "final_window_max_deg": largest,
        "final_window_min_clearance_m": gap,
        "contact_links": sorted({link for x in rows for link in x["door_contacts"]}),
    }
