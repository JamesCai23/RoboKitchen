"""Map privately measured facts to the written goal and explicit instructions only."""
from .registry import check


def verdict(text, clauses, measurements, witnesses):
    """One entry per required fact, tied to a published clause by the task author.

    The rule adapter must cover the whole goal and all required operations. Physical
    measurements are produced on the trusted host. Video and approach similarity
    do not appear in this signature. Unknown evidence invalidates the attempt.
    """
    allowed = [text["goal"]]
    if "batch" in text:
        allowed.append(text["batch"])
    if "procedure" in text:
        allowed.append(text["procedure"])
    allowed.extend(text.get("steps", []))
    check("goal" in clauses and clauses["goal"] == text["goal"], "goal binding required")
    check(all(isinstance(c, str) and c.strip() and any(c in sentence for sentence in allowed)
              for c in clauses.values()), "required operation is absent from written task")
    check(set(clauses) == set(measurements), "unbound or missing success measurement")
    if any(v is None for v in measurements.values()):
        return None
    check(all(type(v) is bool for v in measurements.values()), "expected Boolean physical checks")
    return dict(success=all(measurements.values()), witnesses=witnesses,
                failed=[name for name, value in measurements.items() if not value])
