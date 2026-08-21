# AIOS Tensor Parallel V1：通信 Profiling

这份报告回答的不只是“通信占多少”，还把通信拆到 phase、collective、模型组件、
Decoder Layer 和 rank，并使用 Nsight Systems 对引擎内 CUDA Event 统计做独立
交叉验证。

## 一眼结论

> 2026-08-20/21，Qwen3-0.6B 与 Qwen3-14B，TP=2，2×RTX 4090，BF16
> 权重/KV，FlashInfer FA2，batch=2。GPU0/1 之间为 `PHB` 路径，无 NVLink，
> `torch.cuda.can_device_access_peer(0, 1) == False`。

| 观测项 | Qwen3-0.6B | Qwen3-14B |
| --- | ---: | ---: |
| 未插桩端到端 P50 | 79.33 ms | 303.00 ms |
| Event 插桩后端到端 P50 | 96.33 ms | 343.03 ms |
| Event 插桩 wall overhead | 21.42% | 13.21% |
| Rank 0 collective span / Engine GPU | 44.15% | 42.77% |
| Rank 1 collective span / Engine GPU | 45.42% | 31.17% |
| 每次生成 collective 数 | 236 | 664 |

因此，当前 14B 负载不能被严谨地压缩成一个不带口径的“通信占比”。用五轮
CUDA Event 数据看，两个 rank 的 application-observed collective span P50 为
**31.2%–42.8%**；用一次低插桩 Nsight-only trace 看，NCCL kernel / Engine
GPU time 为 **25.4%–46.3%**。范围而不是平均值更能表达真实行为，因为先到达
collective 的 rank 会在 NCCL kernel 内等待另一个 rank。

![通信总览](tp_results/communication/communication_overview.png)

## 14B 的通信到底花在哪里

一次 256-token×2 Prefill、每请求生成 8 token 的完整生成包含 8 个 forward
batch：1 个 Prefill 和 7 个 Decode。

| Collective | 次数/rank | 逻辑输入 payload/rank | Rank 0 P50 span | Rank 1 P50 span |
| --- | ---: | ---: | ---: | ---: |
| All-Reduce | 648 | 436.29 MB | 140.30 ms | 102.97 ms |
| All-Gather | 8 | 2.43 MB | 0.614 ms | 0.536 ms |
| Broadcast | 8 | 64 B | 0.047 ms | 0.260 ms |
| **合计** | **664** | **438.72 MB** | **142.42 ms** | **103.76 ms** |

`648 = 8 × (40 Attention O + 40 MLP Down + 1 Embedding)`。All-Reduce
占 collective span 的约 99%，因此 LM Head 的完整 logits All-Gather 虽然还有
优化空间，但不是当前第一瓶颈。

按模型组件拆分：

| 组件 | 次数 | 输入 payload | Rank 0 时间占通信 | Rank 1 时间占通信 |
| --- | ---: | ---: | ---: | ---: |
| Attention O All-Reduce | 320 | 215.45 MB | 61.12% | 62.00% |
| MLP Down All-Reduce | 320 | 215.45 MB | 37.05% | 35.80% |
| Embedding All-Reduce | 8 | 5.39 MB | 1.03% | 1.59% |
| LM Head All-Gather | 8 | 2.43 MB | 0.43% | 0.51% |
| Token Broadcast | 8 | 64 B | 0.03% | 0.25% |

### Prefill 与 Decode

| Phase | collective 次数 | 输入 payload/rank | Rank 0 P50 span | Rank 0 phase 占比 | Rank 1 phase 占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 83 | 424.98 MB | 58.40 ms | 55.42% | 54.07% |
| Decode（7 步合计） | 581 | 13.74 MB | 82.55 ms | 36.46% | 20.26% |

Decode 只承载约 3.1% 的逻辑输入字节，却发起 87.5% 的 collective。每一步、
每一层的 hidden state 只有 batch×hidden 的小消息，固定 launch/同步延迟无法被
带宽摊薄。这也是“小模型 TP 更慢”和 decode 对互联敏感的核心原因。

## 逐层结果

![逐层通信](tp_results/communication/communication_by_layer.png)

每层都执行相同 shape 的 collective，但两个 rank 的 span 不同，而且差异会沿
层传播。这不是 layer 19 的网络物理链路比 layer 1 更差；span 包含 NCCL 传输
和 peer arrival wait。较快 rank 会把另一个 rank 的计算/调度偏斜记在自己的
collective 上，所以逐层曲线适合定位同步等待，不应直接解释成某层的纯网络时间。

## Nsight Systems 交叉验证

为了避免逐 collective Event 本身改变调度，另跑了一次 Nsight-only capture：
引擎不记录逐 collective Event，只保留每个完整 forward batch 的 runtime Event，
并用外层 NVTX `tp_nsys_generation` 截取真实生成。

![Nsight 验证](tp_results/communication/communication_nsys_validation.png)

| Nsight-only 项目 | Rank 0 | Rank 1 |
| --- | ---: | ---: |
| Engine GPU time | 407.32 ms | 408.85 ms |
| NCCL All-Reduce kernels | 103.04 ms / 648 | 188.53 ms / 648 |
| NCCL All-Gather kernels | 0.490 ms / 8 | 0.570 ms / 8 |
| NCCL Broadcast kernels | 0.032 ms / 8 | 0.276 ms / 8 |
| NCCL kernel / Engine GPU | **25.42%** | **46.32%** |

两个 rank 的 Engine 时间几乎相等，但 NCCL kernel 驻留时间不相等，进一步证明
同步等待被分配到了先到达的 rank。Nsight 进程内未 capture 基线为 393.01 ms，
capture 为 416.84 ms，额外 wall overhead 约 6.1%；因此 Nsight 用于验证 kernel
数量、类型和范围，不与普通进程的 303.00 ms 基线混用。

Nsight trace 中 All-Reduce kernel 为
`ncclDevKernel_AllReduce_Sum_bf16_RING_LL`。这台机器 GPU0/1 经 PCIe Host
Bridge 通信，CUDA peer access 为 false，没有 NVLink；这些结果不能外推到
NVLink、NVSwitch 或支持 P2P 的生产 GPU。

## 计量口径

### CUDA Event 数据

- 在同步 `torch.distributed` All-Reduce、All-Gather 和 Broadcast 前后记录
  同一 CUDA execution stream 的 Event。
- `Engine GPU time` 是每个完整 Prefill/Decode `forward_batch` 外层 Event。
- `communication fraction = collective Event span / Engine GPU time`。
- 当前 TP V1 的 collective 位于模型依赖链上，没有显式计算通信 overlap；span
  包含 NCCL 执行和 peer arrival wait。
- 每个模型 warmup 2 轮，再采 5 轮未插桩基线和 5 轮插桩数据；P50/P95、min/max
  和全部样本均写入 JSON。

### 字节口径

表中的 payload 是进入 collective 的本地逻辑 tensor 字节，不是 PCIe/NVLink
硬件计数器，也没有将 ring 算法的 send/receive 放大系数伪装成实测流量。

### 已知扰动与盲区

- 逐 collective Event/NVTX 对 0.6B 和 14B 的 wall overhead 分别是 21.42%
  和 13.21%，所以未插桩延迟与通信分解分开报告。
- Nsight/CUPTI 也会改变 rank 到达顺序，因此同时展示两个 rank，不选择更好看的
  一个，也不把两者简单平均成“网络时间”。
- 当前没有 PCIe switch counter、CPU memory-copy counter、功耗或 SM/DRAM
  roofline；需要平台级权限才能进一步区分 host-staging 与链路传输。
- 这是 2×4090 PHB 数据，不代表 NVLink/NVSwitch 集群。

## 优化优先级

从这组数据出发，优先级很清楚：

1. 首先处理每层两次 All-Reduce，而不是优先优化 LM Head All-Gather。Attention
   O 与 MLP Down 合计超过 97% collective span。
2. 在支持 P2P/NVLink 的卡上复测；当前 PHB + no-P2P 是明显硬件上限。
3. 为 decode 探索 distributed CUDA Graph、NCCL launch 聚合和更粗粒度 batch，
   降低 581 个小 collective 的固定成本。
4. 评估 Reduce-Scatter/Sequence Parallel 以及可行的异步 overlap；不能简单删除
   Row Parallel 后的归约，因为下一层需要完整 hidden state。
5. Distributed argmax/top-k 可以消除完整词表 All-Gather，但当前只占约 0.5%，
   它是正确的后续优化，不是第一收益点。

## 数据与复现

- [完整汇总 JSON](tp_results/communication/communication_profile_summary.json)
- [Qwen3-0.6B 五轮原始调用数据](tp_results/communication/qwen3_0.6b_tp2_communication_profile.raw.json)
- [Qwen3-14B 五轮原始调用数据](tp_results/communication/qwen3_14b_tp2_communication_profile.raw.json)
- [Event profiling 脚本](tp_communication_profile.py)
- [Nsight-only 捕获脚本](tp_nsys_capture.py)
- [数据汇总与画图脚本](render_tp_communication_report.py)

Event profiling：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
FLASHINFER_WORKSPACE_BASE=/tmp/agent-infra-flashinfer \
PYTHONPATH=python \
python3 -m torch.distributed.run \
  --standalone --nproc-per-node=2 \
  benchmark/tp_communication_profile.py \
  --model /path/to/Qwen3-14B \
  --tensor-parallel-size 2 \
  --prompt-tokens 256 --max-tokens 8 --requests 2 \
  --warmups 2 --baseline-repetitions 5 --profile-repetitions 5 \
  --memory-ratio 0.85 --include-calls \
  --output /tmp/qwen3-14b-tp2-communication-profile.json
```

Nsight-only 命令较长，入口脚本已经将 capture 严格限制到
`tp_nsys_generation`；查看本文件对应 raw summary 和
`render_tp_communication_report.py` 中的 `nsys stats --filter-nvtx` 参数即可完整
复现。二进制 `.nsys-rep` 未提交，避免把工具版本绑定的临时 trace 放入仓库；
所有 NCCL kernel 汇总已写入 committed JSON。
