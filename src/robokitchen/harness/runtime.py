"""Transport for the six robot calls. Only the host advances the simulation."""

import json
import select

from .control import InvalidCommand


def interact(channel, episode):
    channel.sendall(b"go\n")
    buffer = bytearray()
    try:
        while not episode.done:
            episode.catch_up()
            left = episode.options["timeout"] - episode.clock()
            if left <= 0:
                return "timeout"
            wait = min(left, 0.1)
            if episode.live:
                wait = min(wait, max(0, episode.t + 1 / episode.hz - episode.clock()))
            if not select.select([channel], [], [], wait)[0]:
                continue
            data = channel.recv(32769)
            if not data:
                return "disconnected"
            buffer.extend(data)
            if len(buffer) > 32769:
                raise ValueError("Invalid bridge frame")
            if not buffer.endswith(b"\n"):
                continue
            uid, name, args = json.loads(buffer)
            buffer.clear()
            episode.catch_up()
            try:
                reply = {"result": episode.call(uid, name, args)}
            except InvalidCommand as exc:
                reply = {"error": str(exc)}
            channel.sendall(json.dumps(reply, allow_nan=False).encode() + b"\n")
        return "done"
    except TimeoutError:
        return "timeout"
    except ConnectionError:
        return "disconnected"
