"""Private replay of measured English task evidence."""
from robokitchen.english.replay import replay


def score(directory, *, controls=True, sensors=False):
    return replay("06C3", directory, controls=controls, sensors=sensors)
