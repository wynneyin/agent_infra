# Agent Prefix KV Cache：观测与结果

> FP8 E4M3 KV Cache 是独立的数据路径与实验口径，详见
> [FP8 KV Cache V1：实现、数据与观测](FP8_KV_README.md)。
>
> Qwen3-14B / TP=2 下 FP8、分层 Prefix、计算/通信全量拆分与手工链路模型见
> [TP 优化全量验证](TP_OPTIMIZATION_PROFILE.md)。

这份 README 是第一版的性能观测面板。它区分两类证据：

- `gpu_agent_prefix_bench.py`：不下载数据，使用仓库真实规则、Tool Schema 和 2048-token 公共前缀快速验证 GPU 收益。
- `agent_cache/`：可选的来源固定版完整 Benchmark，支持 `real`、`amplified` 和 `tool_order_negative`，保留逐请求原始数据与 provenance。

## 最佳已测结果

> 2026-08-20，单张 NVIDIA GeForce RTX 4090，Qwen3-4B，BF16，CUDA Graph 关闭；8 个串行 Agent 请求，每轮 2048 个公共前缀 token、生成 1 token，5 轮交替执行 cache-off/cache-on。模型只加载一次，计时边界执行 CUDA synchronize。

### 一眼结论

| 正确性 | Prefix 命中率 | 请求 P50 | Warm-hit P50 | 整轮加速 |
| ---: | ---: | ---: | ---: | ---: |
| **40 / 40 token 序列一致** | **86.36%** | **134.57 → 53.79 ms** | **53.55 ms** | **1.625×** |

单请求 P50 延迟，越短越好：

```text
cache_off       134.57 ms  █████████████████████████  1.00×
cache_on         53.79 ms  ██████████                 2.50×
cache_on warm    53.55 ms  ██████████                 2.51×
```

Prefix 查询 token 构成，命中越多越好：

```text
hit   86.36%  ███████████████████████████████████
miss  13.64%  ██████
```

整轮数据包含 cache-on 的首次冷请求和后续 warm hit，因此 **1.625× 整轮加速**是首版对 Agent 串行任务更有代表性的数字；2.50× 是所有单请求样本的 P50 比值，二者口径不同。

### 首版收益与代价

| 观测项 | 实测值 | 解读 |
| --- | ---: | --- |
| Query / Hit / Miss token | 83,005 / 71,680 / 11,325 | GPU Prefill 工作量明显下降 |
| Cross-Agent hit token | 71,680 | warm 公共前缀全部来自跨 Agent 授权复用 |
| Cache-on cold P50 | 162.99 ms | 包含首次 KV 建立与 CPU index 插入 |
| Cache-on P95 | 171.21 ms | 由每轮首次冷请求主导 |
| Lookup + policy / cache-on 时间 | 27.78% | 首版有效但 CPU hash/index 仍是明确优化点 |

五轮原始任务总时间均保留，单位为毫秒：

| Round | cache-off | cache-on | 当轮比值 |
| ---: | ---: | ---: | ---: |
| 1 | 1062.48 | 659.05 | 1.612× |
| 2 | 1057.54 | 673.59 | 1.570× |
| 3 | 1053.10 | 616.21 | 1.709× |
| 4 | 1116.86 | 616.95 | 1.810× |
| 5 | 1135.98 | 653.82 | 1.737× |

报告中的 1.625× 按设计口径计算为 `median(cache-off round) / median(cache-on round)`，不是逐轮比值的平均数。

这是一条用于证明实现收益的代表性 microbenchmark，不是完整 SWE-bench 质量评测，也不代表所有模型和 Prompt 分布。缓存收益会随模型规模、公共前缀长度、请求数量、Decode 占比和显存压力变化。

## 数据从哪里来

```mermaid
flowchart LR
    P[AgentPrompt<br/>token + span + domain] --> L[Prefix lookup]
    L -->|hit slots| S[Scheduler<br/>只 Prefill miss tail]
    L --> M[Cache metrics<br/>hit / miss / cross-agent]
    S --> G[GPU forward]
    G --> T[CUDA events<br/>Prefill / Decode]
    S --> K[KV state<br/>resident / protected / utilization]
    S --> E[Eviction events<br/>policy / score / reason]
    G --> C[Correctness<br/>cache-off vs on token IDs]
    M --> J[Result JSON]
    T --> J
    K --> J
    E --> J
    C --> J
```

所有时间指标来自真实 GPU 执行。CPU 离线 trace 分析只用于估计理论复用上界，不会被写成 GPU 性能结论。

## 可观测指标

### 主指标

| JSON 字段 | 含义 | 用来判断 |
| --- | --- | --- |
| `recomputed_prefill_tokens` | GPU 实际重新 Prefill 的 token 数 | Cache 是否真正减少计算 |
| `agent_task_completion_seconds` | 一整轮 Agent 请求的墙钟时间 | 最终任务级收益 |
| `request_latency_seconds.p50/p95/mean` | 单请求提交到结果可用 | TTFT 与尾延迟 |
| `prefill_gpu_seconds` | CUDA event 记录的 Prefill GPU 时间 | 收益是否来自 Prefill |
| `end_to_end_speedup_vs_off` | cache-off / 当前策略 | 加速比 |

### Cache 与隔离

| JSON 字段 | 含义 |
| --- | --- |
| `prefix_cache_query_tokens` | 查询过 Prefix Index 的 prompt token |
| `prefix_cache_hit_tokens` | 复用的连续前缀 token |
| `prefix_cache_miss_tokens` | 需要重算的 token；全命中也至少重算末 token |
| `prefix_cache_cross_agent_hit_tokens` | 命中此前由其他 Agent 使用过的授权 block |
| `prefix_cache_insert_tokens` | 新增 canonical KV token |
| `prefix_cache_evict_tokens` | 因容量压力淘汰的 KV token |

### 资源与策略

| JSON 字段 | 含义 |
| --- | --- |
| `prefix_cache_gpu_utilization` | 逻辑 Prefix KV 容量占用率 |
| `prefix_cache_resident_tokens` | 长期驻留 token |
| `prefix_cache_protected_tokens` | 被活跃 lease 保护、不可淘汰的 token |
| `prefix_cache_cpu_metadata_bytes` | Prefix Index CPU metadata 近似字节数 |
| `prefix_cache_lookup_seconds` | Hash-chain lookup CPU 时间 |
| `prefix_cache_policy_seconds` | 需要回收时的 eviction ranking CPU 时间 |
| `eviction_event_samples` | victim slot、策略、原因、上下文计数和 Agent-aware score；不含 prompt/token 内容 |

### 正确性门禁

```text
outputs_identical == false
        │
        └── 立即停止性能结论，查看 mismatch_samples

outputs_identical == true
        │
        ├── hit_tokens == 0       → 查 token、Tool 顺序和 sharing domain
        ├── miss_tokens 未下降    → 查 cache reset 与容量
        └── 时间未改善            → 查模型规模、前缀长度和 policy overhead
```

BF16 下 cached/uncached Attention tiling 可能让极接近的 top logits 出现一个 ULP 级别的次序交换。首版 greedy sampler 把最大值的前一个可表示值视为 tie，并按最低 token ID 决胜；这避免固定 epsilon，同时保证缓存开关的确定性比较。清晰领先的 logit 不受影响。

## 快速复现最佳口径

不需要下载 SWE-agent 或 SWE-bench 数据：

```bash
CUDA_VISIBLE_DEVICES=0 \
FLASHINFER_WORKSPACE_BASE=/tmp/agent-infra-flashinfer \
PYTHONPATH=python \
python3 benchmark/gpu_agent_prefix_bench.py \
  --model /path/to/Qwen3-4B \
  --prefix-tokens 2048 \
  --requests 8 \
  --repetitions 5 \
  --max-tokens 1
```

命令输出单个 JSON，并在以下任一条件不满足时返回非零状态：

- cache-off 与 cache-on 的生成 token 序列完全一致；
- 实际 Prefix hit token 大于 0。

## 完整观测回放（可选）

```bash
MODEL_PATH=/path/to/Qwen3-4B \
PROFILE=all \
NUM_TASKS=8 \
REPETITIONS=5 \
./benchmark/run_agent_cache_benchmark.sh
```

完整入口会校验固定 revision、文件大小和 SHA-256，构造以下三组工作负载：

| Profile | 观察目标 | 是否进入主加速结论 |
| --- | --- | --- |
| `real` | 单个 SWE-agent Session 的逐步增长历史 | 是 |
| `amplified` | 多 Agent 共享 2048-token System + Tools | 是，需标注为放大负载 |
| `tool_order_negative` | Tool 顺序循环移位造成的 miss | 否，只作负对照 |

同一个长期存活的 `LLM` 实例会轮换运行 `cache_off`、`cache_on_lru` 和 `cache_on_agent_aware`，分别测 1-token TTFT 与 16-token 短 Decode。结果原子写入 `benchmark/results/`，已有文件不会被覆盖。

## 建议看数顺序

1. 先看 `correctness.outputs_identical`，不一致时不讨论性能。
2. 再看 `recomputed_prefill_tokens` 和 hit/miss，确认 GPU 工作量确实下降。
3. 看 Prefill GPU 时间和任务总时间，区分计算收益与 CPU 管理开销。
4. 看 GPU KV utilization、metadata bytes 和 eviction count，确认收益的资源代价。
5. 最后对比 Agent-aware 与 LRU；若 Agent-aware 没有减少重算，保留负结果并检查 eviction event score，而不是调整统计口径。

## 第一版边界

- 只共享从 token 0 开始的精确连续前缀，不做语义相似或非前缀 KV 拼接。
- 普通 string/token-list 请求保持请求级私有生命周期；只有验证通过的 `AgentPrompt` 显式进入共享缓存。
- 本页数据是单进程、单 Engine、单 GPU；TP=2 的 replicated Prefix 控制面和联合数据在独立报告中。不包含 CPU/NVMe offload、跨 Worker 路由或 KV 传输。
- `agent_cache_max_tokens` 是公开的逻辑容量开关，可在同一物理 GPU 上稳定制造 LRU/Agent-aware 淘汰压力。
