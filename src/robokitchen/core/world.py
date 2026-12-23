"""One world owns one clock, a bounded event stream and resource lifetime."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from types import MappingProxyType

from .events import Event
from .scheduler import Scheduler
from .state import Entity, State


@dataclass(slots=True)
class Frame:
    tick: int
    dt: float
    command: object
    observations: dict = field(default_factory=dict)
    _events: list = field(default_factory=list)

    def emit(self, name, entity, value=None):
        self._events.append(Event(self.tick, name, entity, value))


class World:
    def __init__(self, hz=20):
        self.scheduler = Scheduler(hz)
        self.dt = self.scheduler.dt
        self.tick = 0
        self._entities = {}
        self.entities = MappingProxyType(self._entities)
        self.state = State(0, 0.0, MappingProxyType({}), ())
        self._resources = ExitStack()
        self.closed = False
        self._running = False

    @property
    def elapsed_s(self):
        return self.tick * self.dt

    def add(self, entity: Entity):
        if self.closed or self._running or self.tick:
            raise RuntimeError("Register entities before stepping")
        if (
            not entity.id
            or entity.id in self.entities
            or (entity.parent is not None and entity.parent not in self.entities)
        ):
            raise ValueError(f"Invalid identity or parent: {entity.id}")
        self._entities[entity.id] = entity

    def on_close(self, callback):
        if self.closed:
            raise RuntimeError("Closed world")
        self._resources.callback(callback)

    def advance(self, command):
        if self.closed or self._running:
            raise RuntimeError("Closed or re-entrant world")
        frame = Frame(self.tick + 1, self.dt, command)
        self._running = True
        try:
            self.scheduler.advance(frame)
            if any(e.entity not in self.entities for e in frame._events):
                raise ValueError("Event for an unknown entity")
            self.tick = frame.tick
            self.state = State(
                self.tick,
                self.elapsed_s,
                MappingProxyType(dict(frame.observations)),
                tuple(frame._events),
            )
            return self.state
        except BaseException:
            # Native integration may have advanced. Never retry a partial step.
            self.close()
            raise
        finally:
            self._running = False

    def close(self):
        if not self.closed:
            self.closed = True
            self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
