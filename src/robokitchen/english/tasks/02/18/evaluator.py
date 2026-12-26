"""Private replay of measured English task evidence."""
from robokitchen.english.replay import replay


def score(directory, *, controls=True, sensors=False):
    return replay("02C3", directory, controls=controls, sensors=sensors)
