from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import waveforms
from .waveforms import (
    BlackmanSquare,
    Constant,
    Cosine,
    CosineDrag,
    Drag,
    Flattop,
    Gaussian,
    GaussianSquare,
    Hermite,
    Sine,
)

if TYPE_CHECKING:
    from .circuit import Circuit, Hamiltonian
    from .pulse import PulseInstruction, PulseSchedule


def __getattr__(name: str) -> Any:
    if name in ("Circuit", "Hamiltonian"):
        from .circuit import Circuit, Hamiltonian

        return {"Circuit": Circuit, "Hamiltonian": Hamiltonian}[name]
    if name in ("PulseInstruction", "PulseSchedule"):
        from .pulse import PulseInstruction, PulseSchedule

        return {
            "PulseInstruction": PulseInstruction,
            "PulseSchedule": PulseSchedule,
        }[name]
    raise AttributeError(name)


__all__ = [
    "Circuit",
    "Hamiltonian",
    "PulseInstruction",
    "PulseSchedule",
    "waveforms",
    "Gaussian",
    "GaussianSquare",
    "Drag",
    "Constant",
    "Sine",
    "Cosine",
    "CosineDrag",
    "Flattop",
    "Hermite",
    "BlackmanSquare",
]
