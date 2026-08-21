# AIOS FP8 KV Cache V1：实现、数据与观测

这不是 fake quant。AIOS 主推理链现在会分配物理
`torch.float8_e4m3fn` KV Pool，在 KV 写入时由 Triton 融合完成
`scale → clamp → FP8 cast → scatter`，随后 FlashInfer 使用 BF16 Query、FP8
Paged KV 和每层独立的 K/V scale 直接执行 Attention。

## 一眼结论

> 2026-08-20，单张 NVIDIA GeForce RTX 4090（SM 8.9），Qwen3-4B，
> BF16 权重/Q、FP8 E4M3 KV，CUDA Graph 关闭。Scale 使用 4096-token
> 中英/code/Agent 语料校准，每层 K/V 独立并保留 5% headroom。

| 观测项 | BF16 KV | FP8 KV | 结论 |
| --- | ---: | ---: | ---: |
| KV bytes/token | 147,456 B | 73,728 B | **-50.0%** |
| 同显存预算可用页 | 25,854 | 50,785 | **1.964×** |
| 2048-token 输出一致 | 基线 | 64 / 64 token | **100%** |
| 2048-token 请求 P50 | 252.59 ms | 258.53 ms | **FP8 慢 2.35%** |
| 8192-token token 一致 | 基线 | 126 / 128 | **98.44%** |
| 8192-token 请求 P50 | 1,141.54 ms | 1,179.08 ms | **FP8 慢 3.29%** |

首版最好的、可复现的结论是容量和短上下文正确性，不是速度：KV 物理存储减半，
同预算容量接近翻倍，2048-token microbenchmark 的生成 token 全部一致；当前
RTX 4090 + FlashInfer FA2 + page size 1 组合没有带来稳定延迟加速。

### KV 容量图

同一轮 Qwen3-4B 进程、相同 `memory_ratio=0.65`，越长越好：

```text
BF16 KV   25,854 pages  ████████████████████                      1.000×
FP8 KV    50,785 pages  ███████████████████████████████████████  1.964×
```

每 token 物理 KV 字节数，越短越好：

```text
BF16 KV   144 KiB/token  ████████████████████████████████████████
FP8 KV     72 KiB/token  ████████████████████                      -50%
```

### 延迟与质量图

以下数据已使用完整 Prefill/Decode shape warmup，排除首次 JIT 编译：

```text
2048 tokens
  BF16    252.59 ms  █████████████████████████
  FP8     258.53 ms  ██████████████████████████  +2.35%

8192 tokens
  BF16   1141.54 ms  █████████████████████████
  FP8    1179.08 ms  ██████████████████████████  +3.29%
```

```text
生成 token 一致率
  2048   100.00%  ████████████████████████████████████████
  8192    98.44%  ███████████████████████████████████████
```

8192-token 的 4 个请求中有 3 个生成序列完全一致，另一个在第 20 个生成 token
首次分叉。这个结果说明 FP8 是有损格式，短样本通过不能替代 PPL、任务集和
needle-in-a-haystack 的发布门禁。

## 数据路径

```mermaid
flowchart LR
    C[校准语料] --> A[每层 K/V absmax<br/>+ 5% headroom]
    A --> J[版本化 scale JSON<br/>model fingerprint]
    K[BF16 K/V 新 token] --> T[Triton fused store<br/>divide + clamp + cast + scatter]
    J --> T
    T --> P[物理 FP8 E4M3<br/>Paged KV Pool]
    Q[BF16 Query] --> F[FlashInfer FA2]
    P --> F
    J -->|k_scale / v_scale| F
    F --> O[BF16 Attention output]
    J --> N[Prefix Cache namespace<br/>dtype + scale fingerprint]
```

关键点是 FP8 KV 不会整份反量化回 BF16 HBM。K scale 被合入 QK softmax scale，
V scale 作用于 Attention 输出；物理缓存始终保持 1 byte/element。

## 已实现功能

- `kv_cache_dtype="auto|bf16|fp16|fp8_e4m3"` 公共配置。
- E4M3 物理 KV Pool；模型权重、激活和 Query 仍保持 BF16。
- 每层独立 K/V 静态 scale，支持 JSON artifact 校验和 SHA-256 指纹。
- Triton 融合量化写入；不会建立 BF16 KV 中间缓存。
- FlashInfer Q/KV dtype 分离并逐层传入 `k_scale`、`v_scale`。
- KV 容量规划按实际 KV dtype 计算，因此 FP8 会得到接近两倍 page。
- Prefix Cache namespace 包含量化格式和 scale 指纹，禁止跨配置误共享。
- `llm.kv_cache_metrics()` 暴露 dtype、scale 来源/范围、bytes/token、实际 page、
  物理分配字节和容量倍数。
- FP8 V1 显式拒绝 CUDA Graph，避免进入未验证组合。

## 使用方法

先生成模型绑定的校准文件：

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=python \
python3 benchmark/calibrate_fp8_kv.py \
  --model /path/to/Qwen3-4B \
  --max-length 1024 \
  --headroom 1.05 \
  --output /tmp/qwen3-4b-fp8-kv-scales.json
```

在 AIOS 中启用：

```python
from aios import LLM

llm = LLM(
    "/path/to/Qwen3-4B",
    kv_cache_dtype="fp8_e4m3",
    kv_scale_path="/tmp/qwen3-4b-fp8-kv-scales.json",
    enable_cuda_graph=False,
)
print(llm.kv_cache_metrics())
```

不传 `kv_scale_path` 时使用兼容性的 unit scale；正式数据建议始终使用代表性语料
生成的模型绑定 artifact。

## 复现数据

融合写入 smoke：

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=python \
python3 benchmark/fp8_kv_smoke.py \
  --tokens 4096 --repetitions 100
```

该 smoke 实测 32 MiB BF16 K/V → 16 MiB FP8 K/V，容量 2.0×；融合写入
P50 均为 74.75 μs，FP8 相对 MAE 2.255%，clip 0，非有限值 0。

模型对照：

```bash
CUDA_VISIBLE_DEVICES=0 \
FLASHINFER_WORKSPACE_BASE=/tmp/agent-infra-flashinfer \
PYTHONPATH=python \
python3 benchmark/fp8_kv_model_bench.py \
  --model /path/to/Qwen3-4B \
  --kv-scale-path /tmp/qwen3-4b-fp8-kv-scales.json \
  --prompt-tokens 2048 \
  --max-tokens 8 \
  --requests 8 \
  --warmups 2 \
  --memory-ratio 0.65
```

汇总原始数值保存在 [fp8_kv_results/summary.json](fp8_kv_results/summary.json)。
脚本在 stdout 输出完整逐请求样本和生成 token，不会只输出汇总后的最好数字。

## 第一版边界

- 只实现 NVIDIA E4M3；未实现 E5M2、AMD FNUZ、INT8 或混合层回退。
- Scale 是每层 K/V 静态标量；没有 per-head、per-token dynamic scale。
- 校准脚本是第一版内置语料，正式上线应替换成真实业务分布并扩大质量评测。
- 本页原始结果只覆盖单进程、单 GPU、page size 1、FlashInfer 0.5.3 FA2；
  Qwen3-14B / TP=2 的分布式校准、Prefix 联合路径和通信拆分见
  [TP 优化全量验证](TP_OPTIMIZATION_PROFILE.md)。
- CUDA Graph、KV offload、跨 Worker KV 传输尚未进入 FP8 兼容矩阵。
- 在线 saturation/scale drift 监控尚未实现；当前可观测面覆盖配置、资源、
  microkernel 误差和端到端输出/延迟。

因此，这一版可以称为“真实 FP8 KV 功能 V1”，但还不是完成全部回退、灰度、
在线漂移监控和大规模质量矩阵的最终工业版本。
