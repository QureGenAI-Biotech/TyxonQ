"""SpinQit 原生门线路示例：默认离线编译，显式 --run-online 才登录并提交。"""

from __future__ import annotations

import argparse
import json

from tyxonq import Circuit
from tyxonq.compiler.api import compile as compile_circuit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circuit", choices=("x", "bell"), default="bell")
    parser.add_argument("--device", default="gemini_vp")
    parser.add_argument("--shots", type=int, default=100)
    parser.add_argument("--physical-qubits", default=None, help="例如 0,1；在 lowering 阶段映射")
    parser.add_argument("--spinq-optimization-level", type=int, default=0, choices=(0, 1, 2, 3))
    parser.add_argument("--run-online", action="store_true", help="显式提交一次真实云任务")
    parser.add_argument("--username", default=None)
    parser.add_argument("--keyfile", default=None)
    parser.add_argument("--host", default=None)
    return parser.parse_args()


def make_circuit(kind: str) -> Circuit:
    if kind == "x":
        return Circuit(1).x(0).measure_z(0)
    return Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)


def physical_layout(value: str | None) -> list[int] | None:
    if value is None:
        return None
    return [int(item) for item in value.split(",") if item.strip()]


def main() -> None:
    args = parse_args()
    circuit = make_circuit(args.circuit)
    layout = physical_layout(args.physical_qubits)
    options = {"spinq_optimization_level": args.spinq_optimization_level}
    if layout is not None:
        options["physical_qubits"] = layout

    if not args.run_online:
        result = compile_circuit(
            circuit,
            platform="spinq",
            output="spinq",
            options=options,
        )
        print(json.dumps(result["metadata"], ensure_ascii=False, indent=2, default=str))
        print("离线模式完成：未登录、未查询设备、未提交任务。")
        return

    if args.shots <= 0:
        raise ValueError("真机 shots 必须大于 0。")
    result = circuit.run(
        provider="spinq",
        device=args.device,
        shots=args.shots,
        physical_qubits=layout,
        spinq_optimization_level=args.spinq_optimization_level,
        username=args.username,
        keyfile=args.keyfile,
        host=args.host,
        wait_async_result=True,
    )
    payload = result[0] if isinstance(result, list) else result
    print(json.dumps({"status": payload.get("uni_status"), "counts": payload.get("result")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
