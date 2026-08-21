# AIOS Tensor Parallel V1：双卡大模型推理

AIOS 已实现 Qwen3 单机 Tensor Parallel V1。它不是把同一模型复制到两张卡：
checkpoint 在 CPU 侧按 rank 直接切片，每张 GPU 只持有自己的权重、Attention
heads 和 KV Cache；行并行层通过 NCCL All-Reduce 合并结果。

## 一眼结论

> 2026-08-20，2×NVIDIA GeForce RTX 4090，Qwen3 BF16 权重、BF16 KV，
> FlashInfer FA2，CUDA Graph 与 Prefix Cache 在本页基线中关闭。所有计时都先 warmup 相同
> batch shape，报告两个 rank 中较慢者的关键路径时间。

| 观测项 | 结果 | 结论 |
| --- | ---: | --- |
| Qwen3-0.6B TP=1 → TP=2 每卡模型显存 | 1.296 GB → 0.663 GB | **每卡降低 48.87%** |
| Qwen3-0.6B TP=1 / TP=2 生成 token | 8 / 8 一致 | **100% 一致** |
| Qwen3-0.6B TP=1 → TP=2 延迟 | 55.19 ms → 79.38 ms | 小模型通信占主导，**慢 43.84%** |
| Qwen3-14B 全局 / 每卡模型显存 | 29.876 GB / 14.938 GB | **2×24 GB 卡可运行** |
| Qwen3-14B TP=2 每卡峰值显存 | 21.293 GB | 两个 rank 均成功完成生成 |
| Qwen3-14B TP=2 输出吞吐 | 43.67 output tok/s | 2 请求、每请求生成 8 token |

第一版最好的结论是**容量扩展和数值正确性**，不是“小模型双卡加速”。0.6B
的 TP=2 输出与 TP=1 逐 token 完全一致，但延迟更高；14B 的 BF16 模型驻留
估算为 29.876 GB，超过单张 24 GB 卡容量，切成两份后每卡约 14.938 GB，
真实完成了 Prefill 和 Decode。

### 模型权重显存图

越短越好；`│` 表示单张 RTX 4090 的约 24 GB 物理容量：

```text
Qwen3-0.6B TP=1    1.296 GB  ██
Qwen3-0.6B TP=2    0.663 GB  █

Qwen3-14B  未分片 29.876 GB  ████████████████████████│██████  放不下
Qwen3-14B  TP=2   14.938 GB  ███████████████         │        可运行
```

### 小模型正确性与延迟图

```text
逐 token 一致率
TP=1 vs TP=2  100.00%  ████████████████████████████████████████

关键路径延迟（128-token prompt × 2，生成 4 token/request）
TP=1           55.19 ms  ████████████████████████████
TP=2           79.38 ms  ████████████████████████████████████████  +43.84%
```

这个负收益符合 TP 的成本模型：0.6B 的 GEMM 太小，28 个 Decoder Layer 中每层
两次 All-Reduce，再加上词表 All-Gather，通信开销大于分片计算收益。TP 应用于
单卡放不下或单卡计算足够大的模型，而不是无条件提高所有模型速度。

## 数据路径

```mermaid
flowchart LR
    C[HF safetensors] -->|dim 0 shard| Q[Q/K/V + Gate/Up<br/>Column Parallel]
    C -->|dim 1 shard| R[O + Down<br/>Row Parallel]
    C -->|vocab shard| E[Embedding + LM Head]
    E -->|Embedding All-Reduce| Q
    Q --> A[本地 Q/K/V heads<br/>本地 Paged KV]
    A --> R
    R -->|NCCL All-Reduce| H[Replicated hidden state]
    H --> E
    E -->|Logits All-Gather| S[Rank 0 sampling]
    S -->|token Broadcast| N[所有 rank 下一步]
```

实现采用主流 Megatron-style 1D Tensor Parallel 布局：

- Q、K、V 分别沿输出维切分，再在每个 rank 本地打包，避免 GQA 的 Q/KV 边界
  被错误切开。
- Gate、Up 分别沿输出维切分；激活后 Down 沿输入维切分。
- O Projection 与 Down Projection 产生局部 partial sum，再执行 NCCL
  All-Reduce。
- Embedding 和 LM Head 做词表并行；当前 LM Head 会 All-Gather 完整 logits，
  由 rank 0 采样后广播 token。
- KV heads 和 KV pages 都是 rank-local；同一逻辑 token 的每卡 KV 字节数随
  TP=2 精确减半。
- 所有 rank 运行相同的 Prefill-First Continuous Batching 控制流，最小可用
  page 数通过 NCCL MIN 对齐，避免某个 rank 提前耗尽 KV。

## 使用方法

```bash
CUDA_VISIBLE_DEVICES=0,1 \
FLASHINFER_WORKSPACE_BASE=/tmp/agent-infra-flashinfer \
PYTHONPATH=python \
python3 -m torch.distributed.run \
  --standalone --nproc-per-node=2 \
  benchmark/tp_model_bench.py \
  --model /path/to/Qwen3-14B \
  --tensor-parallel-size 2 \
  --prompt-tokens 256 \
  --max-tokens 8 \
  --requests 2 \
  --warmups 1 \
  --memory-ratio 0.85
```

公共 API 的关键参数是：

```python
llm = LLM(
    "/path/to/Qwen3-14B",
    tensor_parallel_size=2,
    enable_cuda_graph=False,
    enable_agent_prefix_cache=False,
)
```

必须使用 `torchrun`/`torch.distributed.run` 启动，且 V1 要求
`WORLD_SIZE == tensor_parallel_size`。`LOCAL_RANK` 自动映射到对应 CUDA device。

完整汇总数值和生成 token 保存在
[tp_results/summary.json](tp_results/summary.json)。Benchmark 脚本会在 rank 0 的
stdout 输出逐 rank 显存、加载时间、延迟、KV 指标和生成 token，不会只输出一条
经过挑选的数字。

逐 phase、collective、组件、layer、rank 的通信占比，五轮原始调用数据和
Nsight Systems 交叉验证见
[Tensor Parallel 通信 Profiling](TP_COMMUNICATION_PROFILE.md)。

## 第一版边界

- 只支持单机 Qwen3、1D Tensor Parallel 和 NCCL；没有多节点、Pipeline
  Parallel、Expert Parallel 或 Data Parallel serving replicas。
- `num_attention_heads`、`num_key_value_heads`、`intermediate_size` 和
  `vocab_size` 必须能被 TP size 整除。
- TP V1 显式拒绝 CUDA Graph；分布式 graph capture/replay 尚未验收。
- TP Prefix V1 现已使用 rank-replicated control plane、确定性逻辑时钟和
  schedule/state fingerprint collective；联合消融见
  [TP 优化全量验证](TP_OPTIMIZATION_PROFILE.md)。
- FP8 KV 与 TP 的组合已经完成独立联合验收；本页早期基线仍全部使用 BF16 KV。
- LM Head 当前 All-Gather 完整词表 logits。后续可改为 distributed argmax /
  top-k，减少 decode 通信和临时显存。
- Scheduler 是各 rank 确定性复制执行，不是独立的集中式 worker control
  plane；进程异常恢复、超时和弹性伸缩尚未实现。

因此，这一版可以称为“真实 Qwen3 单机 Tensor Parallel V1”：它具备物理权重
分片、计算分片、KV 分片、NCCL collective、确定性采样和 14B 双卡实测，但还
不能称为拥有完整容错、跨节点拓扑优化和分布式 serving control plane 的最终
工业多卡系统。
