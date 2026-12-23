"""A single owner of the room, fixed thermal clock and downstream observations.

Control adapters supply actuator readings (Isaac) or commands (headless).
A deck owns the load and its material solver. Rendering never advances time.
"""

from dataclasses import dataclass

import numpy as np

from robokitchen.core import Entity, Phase, World
from robokitchen.solvers.ports import Solvers


@dataclass(frozen=True)
class Controls:
    angles: tuple = (0.0, 0.0, 0.0, 0.0)
    fan: float = 0.0
    oven_deg: float = 0.0
    oven_on: bool = False
    setpoint: float | None = None
    fridge_deg: float = 0.0
    freezer_deg: float = 0.0
    smoke_test: float = 0.0


@dataclass(frozen=True)
class Command:
    controls: Controls
    sheet: object
    angles: np.ndarray
    actuation: tuple | None
    seat: str
    contacts: tuple


class KitchenRuntime(World):
    def __init__(
        self, stage, *, visual=False, connected=True, audio_seed=None, solvers=Solvers()
    ):
        from .system import System

        super().__init__(20)
        self.add(Entity("kitchen", "scene"))

        for name in ("range", "over_range", "sheet", "cold_storage"):
            self.add(Entity(name, "appliance", parent="kitchen"))
        self.solvers = solvers
        self.room = System(stage, visual=visual, air_factory=solvers.air)
        self.connected = connected
        self.stage = stage
        self.on_close(self.room.air.close)
        self.scheduler.register(Phase.CONTROL, "input", self._apply)
        self.scheduler.register(Phase.PHYSICS, "motion", self._motion)
        self.scheduler.register(Phase.EXCHANGE, "room", self._exchange)
        self.scheduler.register(Phase.OBSERVE, "observations", self._observe)
        self.scheduler.register(Phase.AUDIO, "sound", self._sound)
        self.deck = None
        self.last = {}
        self.kind = None
        self.mic = self.mixer = self.contacts = self.audio = None
        if audio_seed is not None:
            from robokitchen.renderers.audio.acoustics import Microphone
            from robokitchen.renderers.audio.spatial import Contacts

            from .audio import KitchenAudio

            self.mic = Microphone(audio_seed)
            self.mixer = KitchenAudio(stage)
            self.contacts = Contacts(audio_seed)

    def bind(self, deck, kind=None):
        if self.tick or self.deck is not None or self.closed:
            raise RuntimeError("Only bind a fresh world")
        self.add(Entity("load", "load", kind, "kitchen"))
        for entity in getattr(deck, "entities", ()):
            self.add(entity)
        self.deck = deck
        self.kind = kind
        self.room.joules += deck.stored()
        if kind:
            from .food import read

            self.food = read(deck, kind)

    def physics_sample(self, hz=120):
        """Return True when enough native physics ticks have elapsed for a step."""
        if self.closed:
            raise RuntimeError("Closed kitchen")
        return self.scheduler.physics_sample(hz)

    def step(self, controls, sheet, *, actuation=None, seat="stove", contacts=()):
        if self.closed:
            raise RuntimeError("Closed kitchen")
        angles = np.asarray(controls.angles, dtype=float)
        if angles.shape == (4,) and not angles.any():
            angles = np.zeros(len(self.room.sites))
        if (
            angles.shape != (len(self.room.sites),)
            or not np.isfinite(angles).all()
            or not 0 <= controls.fan <= 600
        ):
            raise ValueError(
                "Expected one finite reading per burner and valid hood flow"
            )
        deck = self.deck
        if self.mic is not None:
            from .audio import SEATS

            if seat not in SEATS:
                raise ValueError("Unknown listener")
        if deck is None and (actuation is not None or not self.connected):
            raise ValueError("Load required")
        # User errors must be recoverable before opening a simulation step.
        if actuation is not None and hasattr(deck, "validate_action"):
            deck.validate_action(*actuation)
        cmd = Command(controls, sheet, angles, actuation, seat, contacts)
        return dict(self.advance(cmd).observations)

    def _apply(self, frame):
        if frame.command.actuation is not None:
            apply = getattr(self.deck, "apply_validated", self.deck.apply)
            apply(*frame.command.actuation)

    def _motion(self, frame):
        if hasattr(self.deck, "advance_motion"):
            self.deck.advance_motion(frame)

    def _exchange(self, frame):
        deck = self.deck
        controls = frame.command.controls
        sheet = frame.command.sheet
        angles = frame.command.angles
        if self.connected:
            state = self.room.advance(
                self.dt,
                angles,
                sheet,
                fan=controls.fan,
                oven_deg=controls.oven_deg,
                oven_on=controls.oven_on,
                setpoint=controls.setpoint,
                fridge_deg=controls.fridge_deg,
                freezer_deg=controls.freezer_deg,
                smoke_test=controls.smoke_test,
                deck=deck,
            )
            if self.kind:
                deck.last.update(
                    room_J=state["total_energy_error_J"],
                    room_g=state["total_water_error_g"],
                )
                if getattr(deck, "plume", None) is not None:
                    deck.last.update(
                        {
                            k: state[k]
                            for k in (
                                "mist_g",
                                "suspended_mg",
                                "extracted_mg",
                                "smoke_error_mg",
                                "peak_RH",
                                "exhaust_net_g",
                                "vapor_gain_g",
                                "film_g",
                            )
                        }
                    )
        else:
            power = self.room.source(self.dt, angles, deck)["power_W"]
            deck.step(self.dt, self.room.sites, power, self.room.s["transfer"])
            state = {}
        frame.observations.update(state)

    def _observe(self, frame):
        deck = self.deck
        self.last = frame.observations
        if deck is not None:
            if self.kind:
                from .food import read

                self.food = read(deck, self.kind)
            self.last.update(deck.last)

    def _sound(self, frame):
        from .audio import SEATS

        deck = self.deck
        state = frame.observations
        controls = frame.command.controls
        seat = frame.command.seat
        contacts = frame.command.contacts
        if self.mic is not None:
            r = (
                deck.last
                if deck is not None
                else {"pan_C": 22.0, "oil_g": 0.0, "burner_W": state["gas_W"]}
            )
            if self.room.induction:
                r = dict(r, burner_W=0.0)
            dry = self.mic.step(r, self.dt)
            origin = deck.origin if deck is not None else self.room.sites[0]
            pcm = self.mixer.step(dry, origin, controls.fan, seat)
            hits = self.contacts.step(contacts, len(pcm), *SEATS[seat])
            self.audio = np.clip(pcm + hits, -1, 1).astype("f")
