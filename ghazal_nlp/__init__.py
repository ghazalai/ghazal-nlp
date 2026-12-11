"""Small deterministic tools for Persian."""

import importlib

__version__ = "0.18.0"
__all__ = ["arabic", "aruz", "ezafe", "normalize", "orthography", "verb", "verb_old", "vowels"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
