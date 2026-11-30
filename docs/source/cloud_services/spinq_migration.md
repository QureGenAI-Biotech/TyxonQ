# SpinQ 接入变更记录

## 范围

- 从当前 `main` HEAD 创建 `spinq` 分支，保留工作区已有未提交和未跟踪改动；未 stash、commit 或清理。
- 新增 SpinQit 门线路 provider，主链路为 TyxonQ IR → 核心编译/可选拓扑路由 → SpinQit 原生 Circuit/native exe，不使用 Qiskit/QASM 中间线路。
- 新增 SpinQLab Link pulse 可行性适配，仅允许官方原生矩形 Pulse 进入 fake/显式设备驱动。

## 主要实现

### 编译与拓扑

- `compiler/platforms/spinq/lowering.py`：原生门、旋转、`rzz` 分解、编译期物理映射和 little-endian metadata；TyxonQ 显式测量转换为云端 `configure_measure_qubits`，不提交 SpinQ Cloud 禁止的 MEASURE 门。
- `compiler/platforms/spinq/compiler.py`：复用 `GateCompiler(output="ir")`，native 优化默认 0。
- `compiler/platforms/spinq/topology.py`：平台能力/耦合图只读发现；未知拓扑为空，不伪造连接。
- `compiler/api.py`、`core/ir/circuit.py`、`devices/hardware/topology.py`：注册原生编译和拓扑路由链路。
- 用户或核心路由产生的布局在 lowering 中应用，不向 SpinQit 驱动传运行期 `initial_layout`。

### 设备与结果

- `devices/hardware/spinq/driver.py`：独立凭证、平台可用性、单次同步执行、counts/probabilities 和状态归一化。
- `devices/base.py`：注册 `spinq` 与独立 `spinqlab` provider。
- 完成态必须有真实 counts；概率不会被转换成伪 counts。
- 真机 shots 必须大于 0；不支持同步任务取消。

### SpinQLab pulse

- `waveform_adapter.py`：复用设备无关波形采样，输出 JSON-friendly 参数草案并校验安全范围。
- `spinqlab_driver.py`：连接、登录、NMR 实验注册、原生 Pulse 参数设置、执行、结果和清理。
- Constant 可原生提交；Gaussian/DRAG 等只保留非原生采样草案，连接前拒绝。
- 未实现通用 TQASM/OpenPulse，也未宣称任意波形真机支持。

## 示例与文档

- `examples/cloud/run_circuit_on_spinq.py`：默认离线，仅 `--run-online` 提交。
- `examples/cloud/run_pulse_on_spinqlab.py`：默认离线，仅 `--run-online` 连接实验设备。
- `docs/source/cloud_services/spinq_provider.md`、`docs/source/cloud_services/spinqlab_pulse_feasibility.md`。
- `tests_core_module/test_spinq_live.py`：`live` marker + `TYXONQ_SPINQ_LIVE=1` + 凭证/SDK skipif；有凭证时普通测试仍默认离线。

## 依赖说明

`spinqit==0.3.0` 的 `numpy<2.0.0` 与 TyxonQ `numpy>=2.0.2` 冲突，因此未增加可强制降级 NumPy 的 optional extra。已在 `.venv-spinq` 通过 `--no-deps` 安装并验证 SpinQit 0.3.0 + NumPy 2.4.6；`antlr4==4.9.2` 与 cqlib 的冲突通过独立环境隔离，qc 已恢复 `antlr4==4.13.2`。驱动支持显式参数、环境变量及 `.pypirc [spinqcloud]` 凭证，详见 `docs/source/cloud_services/spinq_provider.md`。

## 验证状态

- 真实 SpinQit 0.3.0 + NumPy 2.4.6 环境下，Bell 与 X 线路均通过 native 离线编译。
- `antlr4==4.13.2` 与 SpinQit 共存实测失败：ATN 版本 3/4 不兼容，仍需 `.venv-spinq`。
- 真机 X：`G-261126-0001` 和 `G-261126-0003` 均为 16 shots、`{'0': 0, '1': 16}`；正式 live pytest 通过。
- 真机 Bell：`G-261126-0002`，32 shots，`{'00': 17, '11': 12, '01': 0, '10': 3}`。
- 双机升级：Triangulum-pro-1 三比特 GHZ `S-261126-0003` 通过；SQC-25 当前 20 活跃比特 X 冒烟 `C-261126-10820` 返回 32 shots，全 1 为主峰且每个比特多数为 1。
- SQC-25 修正为紧凑 native qnum=20 + `configure_keep_layout`，不再把物理下标烘焙成 qnum=25；核心路由同时修复无 SWAP 线路误选未激活比特的问题。
- 认证时 `.pypirc` 的 `.pub` 公钥已识别并通过环境变量切换到匹配私钥；配置文档已明确 keyfile 必须使用私钥。
- LQCloud 回归：**92 passed**；Guodun/核心路由/拓扑缓存回归：**141 passed**；恢复 qc antlr 后另复查 Guodun **44 passed**。
- 新增 Python 文件 Ruff：`All checks passed!`；`pyproject.toml` TOML 解析通过。
