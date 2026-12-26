"""Private replay of measured English task evidence."""
from robokitchen.english.replay import replay


def score(directory, *, controls=True, sensors=False):
    return replay("07P", directory, controls=controls, sensors=sensors)
