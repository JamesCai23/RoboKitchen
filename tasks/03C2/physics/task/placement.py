"""Respect the worker affinity provided by the runtime."""
import os
MASKS={}

def pin(role):
    if role in MASKS:os.sched_setaffinity(0,MASKS[role])
