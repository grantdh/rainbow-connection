"""Format converters bridging solver codes in MUPPET."""

import importlib

_YAMBO_EPS_EXPORTS = (
    "read_yambo_eps",
    "add_antiresonant",
    "lorentzian_eps",
    "fit_lorentzian",
    "eV_to_meep_freq",
    "generate_meep_code",
)

__all__ = ["yambo_eps_to_meep", *_YAMBO_EPS_EXPORTS]


def __getattr__(name: str):
    if name == "yambo_eps_to_meep":
        return importlib.import_module(".yambo_eps_to_meep", __name__)
    if name in _YAMBO_EPS_EXPORTS:
        module = importlib.import_module(".yambo_eps_to_meep", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
