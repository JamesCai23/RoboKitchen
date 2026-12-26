"""Assisted English kitchen operation trials. Actions are private to verification."""


def main(argv=None):
    """Run a guarded positive or negative Isaac worker."""
    from .run import main as execute
    return execute(argv)
