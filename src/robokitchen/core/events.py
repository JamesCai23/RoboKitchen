from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Event:
    """Events are committed with the frame that produced them."""

    tick: int
    name: str
    entity: str
    value: float | str | None = None
