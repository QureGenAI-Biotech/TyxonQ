# SpinQ / 量旋门线路接入指南

`spinq` provider 通过 SpinQit 云后端运行门线路。当前实现已经完成原生编译链、驱动和离线/mock 验证；**尚未使用真实账号执行真机任务**。

## 1. 编译架构

SpinQ 主链路不经过 Qiskit 或 OpenQASM：

```text
TyxonQ Circuit IR
  → GateCompiler（设备无关分解、优化、可选布局与 SWAP 路由）
  → SpinQit 原生 Circuit
  → get_compiler("native").compile(...)
  → backend.execute(...)
  → counts-first 结果
```

Qiskit/QASM 仍是 TyxonQ 的互操作能力，Qiskit 也可被核心路由引擎使用，但它们不是 SpinQ 线路的中间表示或提交格式。

## 2. 隔离安装与依赖冲突

PyPI `spinqit==0.3.0` 声明 `numpy<2.0.0`，TyxonQ 主依赖为 `numpy>=2.0.2`。因此本项目没有添加会强制降级 NumPy 的 `spinq` extra，也不应在 TyxonQ 主环境直接执行 `pip install spinqit`。

已在 `.venv-spinq` 验证 **SpinQit 0.3.0 + NumPy 2.4.6** 可导入并完成 Bell 原生离线编译。安装时使用 `--no-deps` 忽略 NumPy 的版本约束；不要执行普通 `pip install spinqit` 让它降级 NumPy。

```bash
python -m venv .venv-spinq
source .venv-spinq/bin/activate
pip install -e .
# 除 NumPy 外补齐 SDK 依赖；igraph 使用有 Apple Silicon 预编译 wheel 的新版。
pip install --only-binary=:all: python-igraph scikit-learn retworkx pycryptodome paramiko pybind11
pip install python-constraint zerorpc
# 关键：忽略 numpy<2.0.0；antlr 必须使用 SpinQit 生成代码要求的 4.9.2。
pip install --no-deps spinqit==0.3.0 antlr4-python3-runtime==4.9.2
python -c "import numpy, spinqit; print(numpy.__version__)"
```

注意：SpinQit 的 `antlr4==4.9.2` 与 `cqlib` 的 `antlr4>=4.13.2` 也冲突。已实测 `antlr4==4.13.2` 下 SpinQit 导入即失败：`Could not deserialize ATN with version 3 (expected 4)`，因此目前不能与 cqlib 共用同一导入环境。共享 `qc` 已恢复 `antlr4==4.13.2`，SpinQ 使用 `.venv-spinq`。

## 3. 凭证

先通过浏览器登录 `https://cloud.spinq.com/account`，在账号密钥管理中登记 SSH 公钥；未登录时该页面会跳转到 `/login?redirect=/account`。SDK 登录不使用网页密码，而是 `get_spinq_cloud(username, keyfile, host=...)`。

可在项目根目录 `.pypirc` 配置：

```ini
[spinqcloud]
username=你的量旋云账号
keyfile=/path/to/ssh-private-key
; 可选。省略时使用 SpinQit 0.3.0 默认 http://cloud.spinq.cn:6060
host=http://cloud.spinq.cn:6060
```

相对 `keyfile` 按 `.pypirc` 所在目录解析；也可用 `TYXONQ_SPINQ_CONFIG` 指定其他配置文件。环境变量方式为：

```bash
export TYXONQ_SPINQ_USERNAME='你的量旋云账号'
export TYXONQ_SPINQ_KEYFILE='/path/to/ssh-private-key'
export TYXONQ_SPINQ_HOST='http://cloud.spinq.cn:6060'  # 可选
```

优先级为显式 `username/keyfile/host` → 环境变量 → `.pypirc [spinqcloud]`。不会回退 `TYXONQ_API_KEY`，也不会打印或记录私钥内容。

**`keyfile` 必须是私钥，不能是 `.pub` 公钥。** 公钥用于网页登记，SDK 签名需要对应私钥；若配置成 `.pub`，会在提交前报 `This is not a private key`。私钥建议权限设为 `0600`。

## 4. 平台目录

当前静态目录来自 SpinQit 官方云后端文档：

| device | 文档比特上限 |
|---|---:|
| `gemini_vp` | 2 |
| `triangulum_vp` | 3 |
| `superconductor_vp` | 8 |
| `sqc_25_vp` | 25（当前耦合图含 20 个活跃比特） |

支持显示名别名 `Triangulum-pro-1` → `triangulum_vp`、`SQC-25` → `sqc_25_vp`。SQC-25 的未激活下标为 `0, 4, 9, 10, 14`；活跃集合为 `1,2,3,5,6,7,8,11,12,13,15,16,17,18,19,20,21,22,23,24`。活跃拓扑会动态变化，提交前应重新发现。

提交前调用 `backend.get_platform(device).available()` 检查可用性。平台目录查询本身不登录；拓扑发现需要凭证。

## 5. 离线编译与真机提交

默认只做原生编译，不登录、不查询拓扑、不提交：

```bash
PYTHONPATH=src python examples/cloud/run_circuit_on_spinq.py --circuit bell
```

显式提交一次：

```bash
PYTHONPATH=src python examples/cloud/run_circuit_on_spinq.py \
  --circuit bell --device gemini_vp --shots 100 --run-online
```

也可以在 Python 中使用统一入口：

```python
import tyxonq as tq

circuit = tq.Circuit(2).h(0).cx(0, 1).measure_z(0).measure_z(1)
results = circuit.run(
    provider="spinq",
    device="gemini_vp",
    shots=100,
    wait_async_result=True,
)
print(results[0]["result"])  # 与 TyxonQ 其他硬件一致，单任务返回长度为 1 的列表
```

## 6. 拓扑与物理映射

- 用户提供的 `device_rule["coupling_map"]` 优先；否则尝试通过 SpinQ 平台配置发现拓扑并使用统一缓存。
- 只有非空耦合图才启用核心布局/SABRE 路由。官方接口只返回平台能力而没有耦合图时，保持 `route=False`，不会伪造全连接拓扑。
- 拓扑发现失败会发出 warning 并退回原生直译；需要严格物理约束时应显式提供 `device_rule`，不要把该回退理解为已路由。
- Gemini/Triangulum 不支持自定义物理映射，仍在 lowering 阶段烘焙 `physical_qubits[i]`。
- SQC-25 支持 `configure_keep_layout()`：核心路由选择活跃物理比特，native 线路保持紧凑 `qnum=20`，运行期再提交 `keep_layout`；测量列表保持紧凑逻辑下标。这样不会让云端把 20 活跃比特任务误判为 25 比特任务。
- 核心路由也覆盖纯单比特线路：即使不需要 SWAP，也会避开未激活物理比特并回填有效布局。
- 路由后源 IR 不被改写，最终布局和测量映射保存在编译 metadata。

离线提供拓扑的示例：

```python
rule = {
    "coupling_map": [[0, 1], [1, 0]],
    "num_qubits": 2,
    "initial_layout": [0, 1],
}
circuit = tq.Circuit(
    2, compile_options={"device_rule": rule}
).cx(0, 1).measure_z(0).measure_z(1)
```

## 7. 支持范围与结果

当前直接支持：`i/id`、`h`、`x/y/z`、`s/sdg`、`t/tdg`、`rx/ry/rz`、`cx/cnot`、`cy`、`cz`、`swap`、`ccx`、`cswap`、`barrier` 和末尾 `measure_z`。`rzz` 使用 `CX-RZ-CX` 原生分解。

SpinQ Cloud 不接受显式 `MEASURE` 门。TyxonQ 的末尾测量会转换为 `configure_measure_qubits(...)`，原生 Circuit 中不保留测量门，由云端自动测量。Gemini 等平台会提示不支持子集测量并返回完整结果，后续使用子集测量时需结合 `measurement_map` 做边缘化。

其他任意旋转、自定义 `unitary`、非末尾测量、重复测量和未知 instruction 会在本地明确报错；自定义矩阵应先由核心分解。

- 真机 `shots` 必须是正整数；不支持 `shots=0` 或一次多个 shots 值。
- `result` 只来自真实 `SpinQCloudResult.counts`，不会把 `probabilities` 转换成伪采样 counts。
- bitstring 原样保留，并记录 `bit_order="little_endian"`；调用方不应盲目反转。
- 优先保留云任务号 `task_code`；`execute` 为同步结果对象，取消同步调用不受支持。

## 8. 真机测试

```bash
export TYXONQ_SPINQ_SHOTS=32
export TYXONQ_SPINQ_LIVE=1
PYTHONPATH=src .venv-spinq/bin/python -m pytest tests/platform/test_spinq_real.py -m live -q
```

当前双机用例：

- `Triangulum-pro-1`：3 比特 GHZ。
- `SQC-25`：覆盖当前全部 20 个活跃比特的确定性 X 冒烟；要求全 1 为主峰且每个比特多数为 1。

只有同时满足 `TYXONQ_SPINQ_LIVE=1`、SpinQit 可导入且账号/私钥配置完整时才运行；即使已有凭证，默认测试套件也不会联网。

## 9. 已验证的真机结果（2026-11-26）

- `G-261126-0001` / `G-261126-0003`：Gemini X 门，16 shots，均为 `{'0': 0, '1': 16}`。
- `G-261126-0002`：Gemini Bell，32 shots，`{'00': 17, '11': 12, '01': 0, '10': 3}`。
- `S-261126-0003`：Triangulum-pro-1 三比特 GHZ，32 shots，`000=14`、`111=14`，其余为少量噪声；pytest 通过。
- `C-261126-10818`：SQC-25 二十比特 GHZ 探索任务，修正后 `bitNum=20` 并成功返回；深线路相干结果不作为冒烟判据。
- `C-261126-10820`：SQC-25 全 20 活跃比特 X，32 shots，全 1 为最大频次（7 次），每个比特的 1 频次均超过 16；升级后的真机判据复核通过。

这些任务覆盖了原生 IR、真实拓扑路由、SQC-25 运行期布局、云自动测量和 counts 返回的完整链路。
