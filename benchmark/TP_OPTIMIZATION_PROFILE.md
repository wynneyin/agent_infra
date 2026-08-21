# Qwen3-14B / TP=2：FP8 KV、分层 Prefix Cache 与通信全量验证

这份报告的结论来自真实的 `2 × RTX 4090` GPU 执行，不是理论吞吐或手填数据。最佳已测配置是 **BF16 KV + Agent-aware 分层 Prefix Cache**：6 个串行 Agent 请求的端到端 P50 从 **3033.57 ms 降到 1818.88 ms，提升 1.668×**。FP8 KV 将物理 KV 字节精确降低 **50%**，理论 token 容量提升 **2×**，但在这组 2096-token 短上下文上没有带来延迟收益。

![总览](tp_results/optimization/optimization_overview.svg)

## 测试口径

| 项目 | 配置 |
| --- | --- |
| 模型 | Qwen3-14B，BF16 权重 |
| 并行 | 单机 Tensor Parallel 2-way |
| GPU | 2 × NVIDIA GeForce RTX 4090 24GB |
| 卡间路径 | PHB；CUDA peer access 为 false；无 NVLink |
| Prompt | 每请求 2096 tokens：2048-token 分层前缀 + 48-token Session tail |
| 请求序列 | cold、同 Session 重放、跨 Agent 同工具栈、跨工具栈、返回热工具栈、再次同 Session 重放 |
| Decode | 每请求固定生成 4 tokens，greedy，忽略 EOS |
| Cache 容量 | 主实验 8192 tokens；压力实验 2600 tokens |
| 重复 | 主实验未插桩 3 次 + profiling 3 次；压力实验各 2 次 |
| CUDA Graph | 关闭 |

分层 Prompt 的共享边界是：

```text
GLOBAL System (1024)
  → TOOLSET Tool Definition (512)
    → REPOSITORY Context (512)
      → SESSION User tail (48)
```

每个 TP rank 保存自己的 KV-head 分片，但运行同一个确定性 Prefix 控制面。TP 模式使用逻辑时钟消除本地 `monotonic()` 漂移；每个 batch 前用 8-byte schedule fingerprint collective 检查两 rank 是否一致，生成结束后再检查 Prefix 状态指纹。本次所有运行均未发生指纹分叉。

## 第一结论：分层 Prefix Cache 是这组负载的主要收益

下表中的 Wall 是未开启 CUDA-event profiling 的真实端到端 P50。Compute、Communication 和 Host gap 来自单独的 profiling 轮次，不能与未插桩 Wall 逐项相加。

| KV / Prefix | Wall P50 | 相对 BF16-Off | Prefill tokens | Hit ratio | Profiled compute | Profiled communication | Host / 未归因 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 / Off | 3033.57 ms | 1.000× | 12,576 | 0% | 1579.00 ms | 1529.33 ms | 52.74 ms |
| BF16 / LRU | 1833.12 ms | 1.655× | 3,266 | 74.03% | 923.09 ms | 518.86 ms | 496.27 ms |
| **BF16 / Hierarchical** | **1818.88 ms** | **1.668×** | **3,266** | **74.03%** | **862.55 ms** | **495.12 ms** | **511.01 ms** |
| FP8 / Off | 3052.26 ms | 0.994× | 12,576 | 0% | 1750.44 ms | 1554.02 ms | 48.84 ms |
| FP8 / LRU | 1900.83 ms | 1.596× | 3,266 | 74.03% | 900.11 ms | 548.65 ms | 609.10 ms |
| FP8 / Hierarchical | 1967.33 ms | 1.542× | 3,266 | 74.03% | 958.97 ms | 491.20 ms | 602.55 ms |

主实验中 LRU 与 Agent-aware 没有发生淘汰，因此两者保留集合和命中率相同。BF16 Agent-aware 的 0.8% Wall 优势只能视为运行波动，不能解释成 eviction policy 收益。

Prefix 使实际 Prefill token 减少 **74.03%**，同时把每 rank 的逻辑 collective 输入从 **10.45 GB 降到 2.73 GB（-73.90%）**。collective 调用数仍是每序列 2022 次，因为每个请求的层数和 decode step 数没有变化，并且计入了 6 次最终状态 guard；下降的是 prefill collective tensor 的尺寸。

### 各共享层实际命中

![分层请求](tp_results/optimization/prefix_hierarchy.svg)

| 请求类型 | 复用 token | 重算 Prefill token | BF16-Off | BF16-Hierarchical | 加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 0 | 2096 | 505.57 ms | 558.77 ms | 0.90× |
| 同 Session 重放 | 2095 | 1 | 506.34 ms | 160.70 ms | 3.15× |
| 跨 Agent、同工具/仓库 | 2048 | 48 | 505.04 ms | 171.89 ms | 2.94× |
| 跨工具栈、只共享 System | 1024 | 1072 | 505.30 ms | 374.25 ms | 1.35× |
| 返回热工具/仓库 | 2048 | 48 | 505.09 ms | 179.57 ms | 2.81× |
| 再次同 Session 重放 | 2095 | 1 | 505.49 ms | 176.54 ms | 2.86× |

Cold 路径慢约 10.5%，因为它没有可复用 KV，却承担了 token 级 hash-chain 构建、metadata 插入和 TP 状态守卫。分层 Prefix 的收益来自后续请求，不能把 warm-hit 数字当成首次请求收益。

## 第二结论：FP8 KV 省显存，但这个负载不提速

14B 无法用原来的整模型单卡校准器加载。现在校准走 AIOS 的真实 TP serving path：每个 rank 只加载权重和 KV heads 分片，在写 KV 前流式观测每层 K/V absmax，最后用 NCCL `MAX` 合并两 rank 的范围。

| 指标 | BF16 KV | FP8 E4M3 KV | 结果 |
| --- | ---: | ---: | ---: |
| 物理字节 / token / rank | 81,920 | 40,960 | **-50%** |
| 理论容量倍数 | 1× | 2× | **2×** |
| 本次实际分配 pages / rank | 25,788 | 47,448 | **1.840×** |
| Prefix-Off Wall | 3033.57 ms | 3052.26 ms | FP8 慢 0.62% |
| Hierarchical Wall | 1818.88 ms | 1967.33 ms | FP8 慢 8.16% |

实测 page 倍数没有达到 2×，因为两种 dtype 在同一 torchrun 生命周期中先后建模，NCCL/FlashInfer/PyTorch 的持久分配使第二次建模的可用预算不同；物理 tensor element size 和引擎计算出的理论容量仍是严格 2×。

静态 scale 使用 4096 个中英/code/Agent calibration tokens、每层独立 K/V scale、5% headroom；40 层的 scale artifact 已保存到 [qwen3_14b_tp2_fp8_kv_scales.json](tp_results/optimization/qwen3_14b_tp2_fp8_kv_scales.json)。主实验和压力实验的六种配置均与 BF16-Off 参考 **24/24 生成 token 完全一致**。

这只能证明当前 prompts 上的 greedy token parity，不能替代 perplexity、LongBench 或业务评测，也不能据此声称“精度损失 <0.3%”。工业上线前仍需使用目标流量重新校准，并跑长上下文下游精度门禁。

## 第三结论：通信仍是最值得继续缩短的部分

最佳配置的关键 rank profiling P50：

| 时间项 | 每 6 请求序列 | 占 Engine GPU 时间 |
| --- | ---: | ---: |
| 非通信 GPU 计算 | 862.55 ms | 63.53% |
| Inline collective span | 495.12 ms | **36.47%** |
| Host / metadata / 未归因间隙 | 511.01 ms | 不在 Engine GPU 分母中 |

无 Prefix 时，collective span 是 1529.33 ms，占 Engine GPU 时间 **49.20%**。Prefix 不仅减少计算，还因为缩小 prefill activation，把通信时间降低 **67.63%**。

![通信组成](tp_results/optimization/communication_breakdown.svg)

最佳配置的 critical-rank collective span 主要由：

| 组件 | P50 / 序列 |
| --- | ---: |
| Attention O all-reduce | 281.4 ms |
| MLP Down all-reduce | 200.8 ms |
| Embedding all-reduce | 6.7 ms |
| LM Head all-gather | 1.2 ms |
| Token broadcast | 0.2 ms |
| TP Prefix schedule/state guard | 5.9 ms |

按 phase 汇总为 Prefill **380.3 ms**、Decode **117.0 ms**、最终 control guard **1.2 ms**；分项各自取 P50，合计不要求与总量 P50 完全相等。因此后续通信优化优先级应是 Attention O 和 MLP Down 的 all-reduce，再考虑 decode 小消息延迟；LM Head 和 token broadcast 不是当前主要矛盾。

### 手动替换通信时间

Raw 数据保留了每个请求、每个 rank 的 `wall / runtime / communication / by_phase / by_operation / by_name / layer`。若你在另一台设备上测得更短的通信时间，可以按请求计算：

```text
compute_r   = runtime_gpu_r - communication_r
host_gap_r  = max(0, profiled_wall_r - runtime_gpu_r)
estimate_request = max_r(host_gap_r + compute_r + new_communication_r)
estimate_sequence = sum(estimate_request)
```

若只知道新链路相对当前 PHB 的时间倍数 `m`，令 `new_communication = m × measured_communication`。预计算结果如下；这是 profiling 模型时间，不是未插桩 Wall：

| 通信时间倍数 | BF16-Off | BF16-Hierarchical |
| ---: | ---: | ---: |
| 1.00×（当前 PHB） | 3161.54 ms | 1913.50 ms |
| 0.75× | 2788.25 ms | 1790.24 ms |
| 0.50× | 2415.04 ms | 1666.98 ms |
| 0.25× | 2041.83 ms | 1543.71 ms |
| 0×（理想上界） | 1668.62 ms | 1420.45 ms |

![通信敏感度](tp_results/optimization/communication_sensitivity.svg)

模型假设 TP V1 的 collective 没有与计算重叠，这与当前同步执行路径一致。它不是 NVLink/PCIe 带宽公式，而是把本机真实测得的 collective span 替换掉；新设备若改变 kernel 调度、CPU 间隙或产生 overlap，需要重新实测。

## 2600-token 容量压力：策略负结果

![容量压力](tp_results/optimization/prefix_pressure.svg)

| KV / Policy | Wall P50 | Hit ratio | Evicted | Policy CPU P50 | Token parity |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 / LRU | 2078.44 ms | 69.50% | 1250 | 2.67 ms | 24/24 |
| BF16 / Agent-aware | 2070.33 ms | 69.50% | 1250 | 21.51 ms | 24/24 |
| FP8 / LRU | 2070.29 ms | 69.50% | 1250 | 2.91 ms | 24/24 |
| FP8 / Agent-aware | 2140.05 ms | 69.50% | 1250 | 19.98 ms | 24/24 |

两种策略在这条 trace 上选出了等价保留集合；Agent-aware 没有减少重算，并付出了约 17–19 ms 的额外策略计算。两次重复下的 Wall 差异不足以作为策略收益。要证明 Agent-aware 的价值，下一版需要增加“多个同时可淘汰分支、不同语义价值与热度、随后回访高价值分支”的定向 trace，而不是继续重复当前序列。

## 数据与图

| 文件 | 内容 |
| --- | --- |
| [主实验 compact summary](tp_results/optimization/qwen3_14b_tp2_fp8_prefix_ablation_summary.json) | 六配置 P50/P95、compute/communication/host、手工通信模型、KV 数据 |
| [主实验 raw](tp_results/optimization/qwen3_14b_tp2_fp8_prefix_ablation_raw.json) | 39MB；逐 repetition/request/rank/phase/op/name/layer 原始观测 |
| [压力实验 compact summary](tp_results/optimization/qwen3_14b_tp2_prefix_pressure_summary.json) | 命中、淘汰、lookup/policy 开销与正确性 |
| [压力实验 raw](tp_results/optimization/qwen3_14b_tp2_prefix_pressure_raw.json) | 逐请求/逐 rank 压力原始观测 |
| [FP8 scale artifact](tp_results/optimization/qwen3_14b_tp2_fp8_kv_scales.json) | 14B/TP2 全 rank MAX 静态逐层 K/V scale |
| `optimization_overview.svg/png` | 延迟、全时间拆分、命中、显存 |
| `prefix_hierarchy.svg/png` | 各层命中与请求延迟 |
| `communication_breakdown.svg/png` | collective 组件与 phase |
| `communication_sensitivity.svg/png` | 手动缩短通信的估算曲线 |
| `prefix_pressure.svg/png` | 容量压力与策略开销 |

## 复现

先用 TP serving path 校准 14B：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
FLASHINFER_WORKSPACE_BASE=/tmp/agent-infra-flashinfer \
PYTHONPATH=python \
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  benchmark/calibrate_fp8_kv.py \
  --model /path/to/Qwen3-14B \
  --tensor-parallel-size 2 \
  --max-length 1024 \
  --memory-ratio 0.72 \
  --headroom 1.05 \
  --output /tmp/qwen3-14b-tp2-fp8-kv-scales.json
```

运行完整消融：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
FLASHINFER_WORKSPACE_BASE=/tmp/agent-infra-flashinfer \
PYTHONPATH=python \
python3 -m torch.distributed.run --standalone --nproc-per-node=2 \
  benchmark/tp_optimization_profile.py \
  --model /path/to/Qwen3-14B \
  --kv-scale-path /tmp/qwen3-14b-tp2-fp8-kv-scales.json \
  --tensor-parallel-size 2 \
  --prefix-tokens 2048 \
  --max-tokens 4 \
  --warmups 1 \
  --baseline-repetitions 3 \
  --profile-repetitions 3 \
  --memory-ratio 0.72 \
  --cache-max-tokens 8192 \
  --output benchmark/tp_results/optimization/qwen3_14b_tp2_fp8_prefix_ablation_raw.json
```

渲染 compact 数据和图：

```bash
MPLCONFIGDIR=/tmp/agent-infra-matplotlib \
PYTHONPATH=python \
python3 benchmark/render_tp_optimization_report.py \
  --raw benchmark/tp_results/optimization/qwen3_14b_tp2_fp8_prefix_ablation_raw.json \
  --pressure-raw benchmark/tp_results/optimization/qwen3_14b_tp2_prefix_pressure_raw.json \
  --calibration benchmark/tp_results/optimization/qwen3_14b_tp2_fp8_kv_scales.json \
  --output-dir benchmark/tp_results/optimization
```

## 当前边界

- 这是 14B、TP=2、单机、PHB 双 4090 的 microbenchmark，不代表所有模型、链路或 Agent trace。
- 主实验只有 3 次重复，压力实验只有 2 次；报告 P50/P95，但压力 Wall 不用于小幅策略差异声明。
- Prefix 仍是 page size 1 的 token 粒度实现，CPU hash/index 的 Host gap 很大，是下一版明确优化点。
- FP8 scale 为静态逐层标量，适合 CUDA Graph replay 方向，但当前 TP+FP8+Prefix 路径仍关闭 CUDA Graph。
- 没有实现跨节点 Prefix KV 传输、CPU/NVMe offload 或 disaggregated prefill/decode。
- 24-token parity 是功能门禁，不是完整精度结论。
