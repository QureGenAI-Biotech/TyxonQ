<!-- docs/source/cloud_services/qcos_provider.md -->
# QCOS / 中国移动五岳量子云 Provider

TyxonQ 的 `qcos` provider 通过 **WuYueSDK** 把线路提交到中国移动五岳量子云平台。官方项目名为 `WuYueSDK`，pip 包名和 Python import 命名空间均为 `wuyue`；自 WuYueSDK 1.1.0 起，原来的独立 `WuYue-Plugin` 已合并进 SDK，云任务入口是：

```python
from wuyue.plugin.runner import Runner
```

TyxonQ 仍向 Runner 提交 Qiskit `QuantumCircuit`。Runner 内部使用其 `convert_qasm()` 把对象导出为 OpenQASM 2 并提交云平台；TyxonQ 不需要、也不应改成直接提交 QASM 字符串。

## Prerequisites

推荐 Python 3.11 的独立环境：

```bash
pip install 'wuyue>=1.1,<2'
# 官方建议版本：wuyue 1.2.0
```

也可源码安装：

```bash
python setup.py bdist_wheel
pip install ./dist/wuyue-1.2.0-py3-none-any.whl
```

WuYueSDK 固定了 `qiskit==1.4.3` 等较严格依赖，建议使用专用虚拟环境，避免影响其他项目。官方手册：[Quantum API文档](https://gitee.com/WUYUEQbit/WuYueSDK/blob/master/doc/Quantum%20API文档.md)。

## 认证方式

### 1. Access Key / Secret Key（默认）

从中国移动云控制台的 **accessKey 管理** 获取：

```python
c.run(
    provider="qcos",
    device="WuYue-QPUSim-FullAmpSim",
    access_key="...",
    secret_key="...",
)
```

或设置环境变量：

```bash
export QCOS_ACCESS_KEY="your_access_key"
export QCOS_SECRET_KEY="your_secret_key"
```

### 2. WUYUE_ENDPOINT（NO_AUTH）

WuYueSDK 的 `WuyueClient` 在检测到 `WUYUE_ENDPOINT` 时会切换到 NO_AUTH 模式，并从环境变量读取请求头：

```bash
export WUYUE_ENDPOINT="https://your-qcos-endpoint"
export WUYUE_USER_ID="your_user_id"
export WUYUE_CUSTOMER_ID="your_customer_id"
export WUYUE_SOURCE="plugin"  # 可选
```

该模式不需要 `access_key`/`secret_key`。注意：SDK 中 `WUYUE_ENDPOINT` 的优先级高于显式 `endpoint=` 参数；同时设置时会以环境变量为准。

旧版 `sdk_code` / `QCOS_SDK_CODE` 不再支持。

## Listing devices

```python
import tyxonq as tq
print(tq.api.list_devices(provider="qcos"))
# ['qcos::WuYue-QPUSim-FullAmpSim', 'qcos::WuYue-QPU-Wukong-001', ...]
```

官方 `Runner` / `WuyueClient` 没有设备发现接口，因此 TyxonQ 返回的目录是控制台公布的静态列表；实际可用状态请以移动云控制台为准。

结构化目录保存在 `tyxonq.platforms.qcos.catalog.QCOS_DEVICE_CATALOG`，包含设备 ID、展示名、技术路线和 `free_trial` 标记：

| Device ID | 展示名 | 类型 | 免费试用 |
|---|---|---|---|
| `WuYue-QPU-Wukong-001` | 悟空180 | superconducting | no |
| `WuYue-QPU-001` | 天玑M2 | superconducting | no |
| `WuYue-QPU-002` | 天玑S2 | superconducting | no |
| `WuYue-QPU-003` | 天璇S2 | superconducting | no |
| `WuYue-QPU-Baihua` | Baihua | superconducting | yes |
| `WuYue-QPU-Dongling` | Dongling | superconducting | yes |
| `WuYue-QPU-Shenglian` | Shenglian | superconducting | yes |
| `WuYue-QPU-Shishan-002` | 狮山二号 | superconducting | yes |
| `WuYue-QPU-Qudoor-Q100` | ABAQu100 | ion trap | yes |
| `WuYue-QPU-Matrix2` | Matrix2 | ion trap | yes |
| `WuYue-QPU-Hanyuan-01` | 汉原1号 | neutral atom | yes |

可用 `qcos_devices(free_trial=True)` 只取免费试用设备。

## Submitting a circuit

```python
import tyxonq as tq

c = tq.Circuit(2)
c.h(0).cx(0, 1).measure_z(0).measure_z(1)

results = c.run(
    provider="qcos",
    device="WuYue-QPUSim-FullAmpSim",
    shots=1024,
    access_key="abc...",
    secret_key="xyz...",
    timeout=100,
    wait_async_result=True,
    calculate_type=1,  # 模拟器常用参数
)
print(results[0]["result"])
# {'00': 510, '11': 514}
```

设备名可以带 `qcos::` 前缀，driver 会自动剥离。

## Run options

| Option | Purpose | Default |
|---|---|---|
| `device` | 设备 ID，如 `WuYue-QPUSim-FullAmpSim`，可带 `qcos::` 前缀。 | (required) |
| `shots` | 采样次数；列表形式时取第一个值。 | `1024` |
| `access_key` / `secret_key` | AK/SK 凭据；可用 `QCOS_ACCESS_KEY` / `QCOS_SECRET_KEY`。 | — |
| `endpoint` | 显式 endpoint；`WUYUE_ENDPOINT` 存在时由 SDK 优先采用。 | SDK 默认 `https://ecloud.10086.cn` |
| `auto_retry` | SDK 自动重试。 | `False` |
| `timeout` | Runner 同步等待秒数；`0` 异步提交，最大 `3600`。 | `100` |
| `task_name` | 任务名称，传给 Runner 的正式参数。 | SDK 生成 |
| `qboson_in_data` | 光量子输入数据。 | — |
| `matrix_type` | 矩阵类型。 | — |
| `qubits` | 量子比特数；默认从线路对象推导。 | inferred |
| `calculate_type`, `bit_info`, `qmachine_type`, ... | 设备相关参数，按 WuYueSDK `Runner.param_map` 映射或透传。 | — |

`timeout > 0` 时 Runner 会按官方退避策略同步等待结果；`timeout=0` 时仅提交并返回排队状态，可由 TyxonQ 统一轮询：

```python
tasks = c.run(provider="qcos", device="...", timeout=0, wait_async_result=False)
details = tq.api.get_task_details(tasks[0])
```

## Result shape

```python
{
    "result": {"00": 510, "11": 514},
    "result_meta": {
        "task_id": "...",
        "device": "WuYue-QPUSim-FullAmpSim",
        "status": "计算成功",
        "prob": {...},
        "amps": [...],
        "raw": ...,
    },
    "uni_status": "completed",
    "error": "",
}
```

状态映射来自 WuYueSDK 的 `task_status`：

| Upstream code | Meaning | Unified `uni_status` |
|---|---|---|
| 1 | Submitted | `submitted` |
| 2 | Queued | `queued` |
| 3 | Running | `running` |
| 4 | Waiting | `waiting` |
| 5 | Finished | `completed` |
| 6 | Failed | `failed` |
| any other | — | `unknown` |

## Limitations

- 官方 Runner 不提供作业取消 API，因此 `qcos` provider 的 `cancellation` 能力为 `False`。
- 设备列表为静态目录；动态发现需等待官方 SDK 提供接口。
- 真实硬件提交需要用户自己配置 endpoint 与授权；本仓库测试全部使用 fake SDK。
