"""SpinQLab 原生矩形脉冲示例：默认离线，显式 --run-online 才连接设备。"""

from __future__ import annotations

import argparse
import json
import math

from tyxonq.platforms.spinq.waveform_adapter import (
    program_to_spinqlab_parameters,
    spinqlab_parameters_to_jsonable,
)
from tyxonq.core.ir.pulse import PulseProgram
from tyxonq.devices import base as device_base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-online", action="store_true")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--account", default=None)
    parser.add_argument("--password", default=None)
    return parser.parse_args()


def make_program() -> PulseProgram:
    # 2 GHz 采样率下 80000 样本 = 40 微秒，对应 SpinQLab 原生 width。
    return PulseProgram(1).constant(0, amp=0.5, duration=80000, phase=math.pi / 2)


def main() -> None:
    args = parse_args()
    draft = program_to_spinqlab_parameters(make_program())
    if not args.run_online:
        print(json.dumps(spinqlab_parameters_to_jsonable(draft), ensure_ascii=False, indent=2))
        print("离线模式完成：未连接设备、未注册或运行实验。")
        return

    tasks = device_base.run(
        provider="spinqlab",
        device=args.host or "spinqlab",
        source=draft,
        shots=1,
        host=args.host,
        port=args.port,
        account=args.account,
        password=args.password,
    )
    result = tasks[0].get_result(wait=True)
    print(json.dumps({
        "status": result.get("uni_status"),
        "result_keys": sorted(result.get("result", {})),
        "experiment_id": result.get("result_meta", {}).get("experiment_id"),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
