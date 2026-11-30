# TyxonQ 性能优化指南

本页只保留当前推荐做法。带日期的基准数字和实验边界见
`performance_leadership`，不再保留早期“比某个框架慢/快”的背景叙述。

## 1. 每次能量评估只执行一次线路

优先构建一次 Hamiltonian，再对同一状态向量计算所有 Pauli 项。不要在循环里对每个
observable 重复调用 `circuit.expectation()`；那会重复构建或执行线路。

推荐顺序：

1. 用 `Circuit.compile()` 得到可复用线路或编译结果。
2. 获取一次 statevector / MPS / counts。
3. 在结果上批量完成 expectation、后处理和误差缓解。

## 2. 选择合适的执行路径

- **算法开发与梯度计算**：优先 numeric/device 路径配合 PyTorch autograd。
- **无 PyTorch 依赖的部署**：使用 NumPy numeric 路径和框架内置梯度。
- **真实设备语义验证**：使用 shots > 0 的 device 路径，但不要把它当默认开发循环。
- **低纠缠大规模状态**：评估 MPS，而不是盲目使用 dense statevector。
- **Apple Silicon 上的 SBD**：使用原生 Metal 路径；它当前是单设备、混合精度实现。

## 3. 让编译器承担线路优化

使用 measurement grouping、shot scheduling、simplification / light-cone 等编译 pass
减少线路执行次数、总 shots 和门数。具体 pass 组合以当前 compiler manifest 和
`Circuit.compile()` 支持项为准。

## 4. 后端选择

- NumPy：依赖少、结果确定，适合小规模与验证。
- PyTorch：autograd 与批处理，适合 VQE/QAOA 和参数化线路。
- CuPy：NVIDIA GPU 上用于兼容的 dense/array 工作负载。
- MLX：Apple Silicon 上原生 SBD/SQD GPU 内核路径。

不要用“小线路一定 NumPy 更快”这类固定结论替代实测；后端选择取决于线路规模、
精度要求、批大小和是否反向传播。

## 5. 测量与复现

基准与正确性必须分开：

- 正确性由测试和数值 golden 决定，不通过放宽容差换速度。
- 性能由 `examples/benchmarks/` 下的脚本记录，使用冷启动 + 稳态重复样本。
- 不在单元测试中写死耗时阈值；性能结论必须带环境、命令和日期。

可复现命令见 `performance_leadership`，历史研究证据见 `numerics_optimization_report`
和 `sbd_metal_optimization`。
