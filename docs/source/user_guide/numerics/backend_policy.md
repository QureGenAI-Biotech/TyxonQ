# TyxonQ 统一 numerics 后端策略

本文件记录 2026-11 的审计结论与本次重构后必须遵守的边界。目标是让工作流与可交付性优先于"纯数值模拟"时代的便利 API，不强制把所有模块改成后端抽象。

## 审计结论

| 区域 | 统一后端使用情况 | 判断 |
| --- | --- | --- |
| `devices/simulators/{statevector,mps,density_matrix}/engine.py` | 通过 `get_backend` 使用 `ArrayBackend` | 覆盖良好，保持 |
| `libs/quantum_library/kernels/*` | 通过 numerics 后端执行数组运算 | 覆盖良好，保持 |
| `core/ir/circuit.py`、部分 VQE 波函数 | 使用 `get_backend` | 覆盖良好 |
| `compiler/` | 无真实 numerics 调用（`lqcloud/topology.py` 的 `get_backend` 是硬件 SDK 方法） | 允许直连：编译与硬件方言不是数值模拟 |
| `applications/chem/dynamics/` 14 个文件 | 全部直接 `import numpy as np` | 允许直连：SciPy 积分器与数值传播 |
| VQE 波函数层（`statevector_ops.py`、`ucc_numeric.py`、`civector_ops.py`、`ci_state_mapping.py`、`hea.py`、`ucc_base.py`） | NumPy 与 `get_backend` 双栈 | 已知技术债；本次不改业务逻辑 |
| `postprocessing/readout.py` | 取回后端数组后再用 `np.clip/rint/nonzero/dot` | 已知技术债；本次不改 |
| `api.py` 协议 | 无 device/to 接口；`vmap` 仅文档可选 | 本次用 `numerics/accelerator.py` 补充设备能力，删除纸面 `vmap` |

## 策略边界

**必须使用统一后端**：`tyxonq.numerics` 自身、simulator 引擎、通用张量算子、新写的数值内核，以及 SQD GPU 业务层需要的数组操作。

**允许直接依赖**：PySCF 生态（SQD 采样、VQE 的 PySCF 接口）、SciPy（动力学积分、`expm`）、硬件 SDK（LQCloud/国盾波形与拓扑）、序列化与标量统计（`postprocessing/io.py`、`metrics.py`、`counts_expval.py`）。

**已删除的纸面 API**：`vectorize_or_fallback`、`VectorizationPolicy`、`safe_for_vectorization`、`warn_as_error`、`is_valid_vectorization_policy`、`vectorization_checks.py`。审计确认它们在生产代码零调用，测试签名与文档不一致，`enable_checks` 是空占位，安全检测函数从未接线。

**后端清单**：`ArrayBackend` 为 `numpy`、`pytorch`、`cupy`、`metal`（MLX）。通用自动数组按 CuPy、MLX、PyTorch CPU 选择。cuPyNumeric 已官方 EOL（最终版 v26.06.01）并彻底移除；CUDA-Q 不是通用数组后端且 macOS 仅 CPU-only，不纳入。SQD 使用 `numerics/sbd/` 中的 CUDA/Metal 原生算法或 PyTorch CPU，严格按硬件优先级选择。详细证据见 `docs/source/technical_references/numerics_acceleration_audit.md`。

## 后续工作（不在本次范围）

- 逐步收敛 VQE 波函数层与 `postprocessing/readout.py` 的双栈。
- 评估将 `device`/`to` 纳入 `ArrayBackend` 协议，以统一 `torch.device` 与 CuPy stream 语义。
- 若 dynamics 的 NumPy/SciPy 依赖因新需求需要替换，应在单独任务中评估 `torch.distributed` 或 CuPy + mpi4py，而非本次顺带修改。
