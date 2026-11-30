"""Static QCOS device catalog published on the WuYue cloud console.

WuYueSDK 1.1+/1.2 exposes task submission and query only; it has no
device-discovery API. This catalog is platform-specific QCOS metadata and
therefore lives under ``tyxonq.platforms.qcos`` rather than the device-agnostic
hardware configuration module.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


QCOS_DEVICE_CATALOG: tuple[Dict[str, Any], ...] = (
    {"id": "WuYue-QPUSim-FullAmpSim", "name": "FullAmpSim", "family": "simulator", "free_trial": False},
    {"id": "WuYue-QPUSim-SingleAmpSim", "name": "SingleAmpSim", "family": "simulator", "free_trial": False},
    {"id": "WuYue-QPUSim-PartialAmpSim", "name": "PartialAmpSim", "family": "simulator", "free_trial": False},
    {"id": "WuYue-QPUSim-DensitySim", "name": "DensitySim", "family": "simulator", "free_trial": False},
    {"id": "WuYue-QPUSim-TensorSim", "name": "TensorSim", "family": "simulator", "free_trial": False},
    {"id": "WuYue-QPUSim-CIMSim", "name": "CIMSim", "family": "simulator", "free_trial": False},
    {"id": "WuYue-QPU-Wukong-001", "name": "悟空180", "family": "superconducting", "free_trial": False},
    {"id": "WuYue-QPU-001", "name": "天玑M2", "family": "superconducting", "free_trial": False},
    {"id": "WuYue-QPU-002", "name": "天玑S2", "family": "superconducting", "free_trial": False},
    {"id": "WuYue-QPU-003", "name": "天璇S2", "family": "superconducting", "free_trial": False},
    {"id": "WuYue-QPU-Baihua", "name": "Baihua", "family": "superconducting", "free_trial": True},
    {"id": "WuYue-QPU-Dongling", "name": "Dongling", "family": "superconducting", "free_trial": True},
    {"id": "WuYue-QPU-Shenglian", "name": "Shenglian", "family": "superconducting", "free_trial": True},
    {"id": "WuYue-QPU-Shishan-002", "name": "狮山二号", "family": "superconducting", "free_trial": True},
    {"id": "WuYue-QPU-Qudoor-Q100", "name": "ABAQu100", "family": "ion_trap", "free_trial": True},
    {"id": "WuYue-QPU-Matrix2", "name": "Matrix2", "family": "ion_trap", "free_trial": True},
    {"id": "WuYue-QPU-Hanyuan-01", "name": "汉原1号", "family": "neutral_atom", "free_trial": True},
)


def qcos_devices(
    *, family: Optional[str] = None, free_trial: Optional[bool] = None
) -> List[Dict[str, Any]]:
    """Return structured QCOS devices from the platform-local catalog."""
    rows: List[Dict[str, Any]] = []
    for row in QCOS_DEVICE_CATALOG:
        if family is not None and row["family"] != family:
            continue
        if free_trial is not None and bool(row["free_trial"]) != free_trial:
            continue
        rows.append(dict(row))
    return rows


__all__ = ["QCOS_DEVICE_CATALOG", "qcos_devices"]
