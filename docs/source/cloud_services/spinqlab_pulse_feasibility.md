# SpinQLab Link pulse 接入可行性

SpinQLab Link 与 SpinQit 云后端是两套独立接口。本项目使用独立 `spinqlab` provider，不混用量旋云账号/SSH 密钥与实验室 TCP 凭证。

## 结论

当前已实现：

- `PulseProgram` 到 SpinQLab 实验参数草案的纯函数适配。
- 官方原生矩形 `Pulse(path, phase, amplitude, width, detuning)` 的 fake SDK 生命周期测试。
- 连接、登录、NMR 实验注册、参数设置、执行、结果读取、注销和断开的驱动边界。
- JSON 往返和幅度、时长、通道、相位、频偏及有限数值校验。

当前**不支持也不能宣称**：

- 任意 Gaussian、DRAG 或用户采样数组直接作为 SpinQLab 原生 `Pulse` 提交。
- 通用 TQASM/OpenPulse 转换。
- 多通道编译调度、任意微波/磁体脉冲、编译期梯度优化。
- 真机 pulse 结果；目前只通过 fake SDK，未连接真实实验设备。

## 为什么区分 Constant 与其他波形

SpinQLab Link 1.0.2 的 NMR 示例使用：

```python
Pulse(path=0, phase=0, amplitude=100, width=40, detuning=0)
```

该对象表达一个带固定幅度和宽度的矩形脉冲，而不是 IQ 采样序列。因此：

- `Constant` 波形可映射为 `native=True` 的原生参数。
- `Gaussian`、`Drag` 等仍生成采样草案，但标记 `native=False`，驱动会在建立 TCP 连接前拒绝提交。
- 任意波形需要后续确认 `SHAPE_PULSE`、微波/磁体专用实验参数和硬件安全边界后再实现，不能用峰值幅度矩形脉冲静默近似。

## 参数范围

按官方 SpinQLab Link 文档执行本地校验：

| 字段 | 范围 |
|---|---|
| `path` | 0（氢）或 1（磷） |
| `width` | `(0, 200000]` 微秒 |
| `amplitude` | `[0, 100]` 百分比 |
| `phase` | `[0, 360]` 度 |
| `detuning` | `[0, 10000]` Hz |

TyxonQ 的 2 GHz 波形采样率只用于把 `duration` 换算为微秒；这不表示 SpinQLab 设备已经接受 2 GHz 任意采样。

## 离线示例

```bash
PYTHONPATH=src python examples/cloud/run_pulse_on_spinqlab.py
```

示例生成 40 微秒、50% 幅度、90 度相位的原生矩形脉冲参数。默认不连接设备。

## 显式设备运行

```bash
export TYXONQ_SPINQLAB_HOST='实验设备 IP'
export TYXONQ_SPINQLAB_PORT=8181
export TYXONQ_SPINQLAB_ACCOUNT='实验账号'
export TYXONQ_SPINQLAB_PASSWORD='实验密码'

PYTHONPATH=src python examples/cloud/run_pulse_on_spinqlab.py --run-online
```

运行前必须由设备负责人确认脉冲幅度、时长、通道和实验类型。驱动每次只执行一次实验，不把 `shots` 隐式转换为 `repeat`；统一入口要求 `shots=1`。实验完成后保存原始结果摘要，注销实验并断开连接，不自动重提。

后续若验证任意波形，应优先新增 SpinQ 方言适配和独立测试，不把 SpinQLab SDK、TCP 或设备规则放入设备无关 `pulse_compiler` 核心。
