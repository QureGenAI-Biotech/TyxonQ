"""SpinQ 平台方言；SDK 在 lowering、拓扑或驱动实际调用时才导入。"""

from .compiler import SpinQCompiler
from .lowering import to_spinq_circuit, to_spinq_exe
from .manifest import MANIFEST
from .topology import get_topology, supports_runtime_layout

__all__ = [
    "MANIFEST",
    "SpinQCompiler",
    "get_topology",
    "supports_runtime_layout",
    "to_spinq_circuit",
    "to_spinq_exe",
]
