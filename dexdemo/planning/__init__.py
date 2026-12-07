"""Load the legacy planner lazily so the wire SDK needs no robot stack."""
from importlib import import_module


def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(name)
    return getattr(import_module(".mock_backend", __name__), name)
