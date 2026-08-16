# Agent Infra

Agent Infra 是一个面向长周期 Agent 工作负载的 LLM 推理基础设施项目。

普通推理引擎以单个请求为调度单位。Agent 的工作方式不同：一个任务会经历多轮模型调用、工具执行和上下文增长。每轮调用通常都会重复携带 System Prompt、Tool Definition、仓库上下文和历史对话。如果推理引擎不理解这种跨请求关系，它就会反复执行 Prefill，并在显存紧张时淘汰本可以继续复用的 KV Cache。

这个项目试图让推理引擎理解 Agent 的上下文价值、共享边界和执行周期。

## 要解决的问题

一个 Coding Agent 的多轮任务可以简化为：

```text
System Prompt + Tool Definitions + Repository Context + User Request
                              │
                              ▼
                       LLM inference
                              │
                              ▼
                          Tool Call
                              │
                              ▼
                       Tool Result 追加
                              │
                              ▼
                       下一轮 inference
```

相邻两轮 Prompt 可能有很长的相同前缀。多个 Agent 也可能使用完全相同的 System Prompt 和 Tool Definition。当前常见的 LRU 策略只知道一个 KV block 最近什么时候被访问，它不知道：

- 这个 block 属于 System Prompt 还是临时 Reasoning。
- 它能否被其他 Agent 安全复用。
- 使用它的 Session 是否仍然活跃。
- 淘汰它会导致多少 Prefill 重算。

Agent Infra 将这些信息引入 KV Cache 的查找、保留和淘汰路径。

## 核心特性

### 跨请求 Prefix KV 复用

Prefix Cache 的生命周期属于长期存活的 Engine，而不是某一次临时请求。Agent 下一轮调用到来时，引擎查找最长的连续 token prefix，复用已计算的 KV slot，只对新增尾部执行 Prefill。

KV 是内容寻址的。它的身份由 token prefix、模型和 KV 布局等执行信息决定，不会无条件绑定到某个 Session。

### 受控的跨 Agent 共享

相同 token 不代表一定可以跨 Agent 共享。缓存键会带上显式 sharing domain，用来表达共享范围：

```text
GLOBAL
  → TENANT
    → TOOLSET / REPOSITORY
      → AGENT
        → SESSION
          → PRIVATE
```

共享范围沿 Prompt 只能保持不变或继续收紧。因此，System Prompt 和 Tool Definition 可以在授权范围内共享，而 User Input、Tool Result 和 Reasoning 可以进入 Session 或 Private 域。

普通请求默认不进入跨 Agent 共享域。共享必须由调用方明确授权。

### Agent-aware KV 保留策略

缓存淘汰不再只依赖 recency。策略会综合考虑：

```text
keep_score =
    recency
  + semantic value
  + access frequency
  + session hotness
  + recompute cost
  + cross-agent sharing value
```

不同类型的上下文具有不同的初始保留特征：

| 上下文 | 典型共享范围 | 保留特征 |
| --- | --- | --- |
| System Prompt | 全局或租户 | 长期复用，不易淘汰 |
| Tool Definition | 工具集 | 重算成本高，可跨 Agent 共享 |
| Repository Context | 仓库或任务 | 根据重算代价和访问频率保留 |
| Assistant History | Session | Session 活跃期间优先保留 |
| Tool Result | Session | 短期使用，价值随时间衰减 |
| Reasoning | Session 或 Private | 跨 Agent 价值低，但下一步仍可能复用 |

语义类型只是保留分数的一部分。真实访问频率和 Session 活跃度会持续修正初始判断。

### 确定性 Prompt 构造

跨 Agent 命中要求完全相同的 token prefix。即使两份 Tool Definition 语义相同，JSON key 顺序、工具排列和 chat template 差异也会造成 cache miss。

项目会为 System Prompt 和 Tool Definition 提供稳定的序列化规则，使被授权共享的 Agent 生成相同 token prefix。

### 面向 Agent 任务的指标

单次请求的 tokens/s 无法完整表达 Agent 基础设施的效果。项目优先观测一个 Agent 完成整个多轮任务的成本：

```text
Recomputed Prefill Tokens
Effective Prefill Tokens
Cross-Agent Hit Tokens
Time to First Token
Agent Task Completion Time
GPU KV Utilization
Eviction Policy Overhead
```

## 设计边界

第一版聚焦单进程、单 Engine 实例内的 Prefix KV 共享与淘汰：

- 只复用从 token 0 开始的连续前缀。
- Cache identity 和 Agent policy 分离。
- 活跃请求引用的 block 不可淘汰。
- Agent metadata 只保存在 CPU control plane。
- 不修改 Attention 和 CUDA kernel。
- 不在第一版实现 CPU KV offload 和跨机器 KV 共享。

## 当前实现进度

Agent Context Foundation 与单进程 Prefix KV 执行路径已经落地。无需加载模型、无需 GPU 即可验证：

- 用不可变 `AgentPrompt` 描述 token、Agent/Session/Step metadata 和语义 span。
- 在请求进入推理引擎前检查 span 的完整覆盖、共享范围单调收紧和 domain barrier。
- 使用严格、可版本化的 JSONL 保存和回放 Agent trace。
- 计算同 Session 与跨 Agent 的 exact-prefix 理论复用上界，为后续真实 KV 命中提供 baseline。
- 用内容寻址 Prefix Index 持有 canonical KV slot，并通过 lease 保护活跃引用。
- 在 Scheduler admission 时挂载命中 slot，只为 miss tail 构造 Prefill positions。
- 在请求结束后跨多次 `generate()` 保留已 forward 的 KV，并支持显式 reset。
- 在 LRU 与 Agent-aware eviction 之间切换。

运行 CPU 测试：

```bash
PYTHONPATH=python python3 -m pytest tests/agent_infra tests/aios -q
```

分析内置 smoke trace：

```bash
PYTHONPATH=python python3 \
  -m agent_infra.trace_cli \
  benchmark/traces/agent_prefix_smoke.jsonl \
  --json
```

当前 smoke trace 包含两个 Agent 共享 System/Tools，以及一个 Session 内逐步增长的 Prompt。分析结果为 16 个 baseline prefill token、5 个同 Session 理论复用 token、4 个跨 Agent 授权复用 token，理想 effective prefill 为 7。这里报告的是离线理论上界，不是已经发生的 KV Cache hit。

| Agent Infra 能力 | 状态 |
| --- | --- |
| Engine-neutral Agent Contract | 已实现 |
| Span / Scope / Domain 校验 | 已实现 |
| Agent Trace JSONL | 已实现 |
| Prefix 复用潜力分析 | 已实现 |
| Engine metadata adapter | 已实现 |
| 跨请求 Prefix KV Cache | 已实现，GPU 输出一致性待环境验收 |
| 受控跨 Agent KV 共享 | 已实现 |
| LRU Eviction | 已实现 |
| Agent-aware Eviction | 已实现 |

### 启用真实 Prefix KV Cache

只有 `AgentPrompt` 会进入共享 Prefix Cache；普通字符串和 token list 保持原有私有、请求级生命周期。

```python
from agent_infra import (
    AgentMetadata,
    AgentPrompt,
    ContextSpan,
    ContextType,
    SharingScope,
)
from aios import LLM, SamplingParams

token_ids = (101, 102, 103, 104)
prompt = AgentPrompt(
    token_ids=token_ids,
    spans=(
        ContextSpan(
            start_token=0,
            end_token=2,
            context_type=ContextType.SYSTEM,
            sharing_scope=SharingScope.GLOBAL,
            sharing_domain="system:v1",
        ),
        ContextSpan(
            start_token=2,
            end_token=4,
            context_type=ContextType.USER,
            sharing_scope=SharingScope.SESSION,
            sharing_domain="session:task-1",
        ),
    ),
    metadata=AgentMetadata("agent-1", "task-1", 0, "act"),
)

llm = LLM(
    "/path/to/model",
    enable_agent_prefix_cache=True,
    agent_cache_policy="agent_aware",  # 或 "lru"
)
result = llm.generate([prompt], SamplingParams(max_tokens=32))
print(llm.prefix_cache_metrics())

# 清除长期驻留的 Prefix KV；存在活跃 lease 时会拒绝 reset。
llm.reset_prefix_cache()
llm.close()
```

完全命中时仍会重算最后一个 prompt token，以生成正确的 next-token logits。因此 `prefix_cache_miss_tokens` 至少包含这一个 token。

真实 GPU 验收需要 CUDA、FlashInfer 和本地模型：

```bash
AGENT_INFRA_TEST_MODEL=/path/to/model \
PYTHONPATH=python python3 -m pytest \
  tests/aios/test_gpu_prefix_cache.py -q
```

## 当前基线

仓库中已有一个可运行的 vLLM-like 推理引擎基线，用于承载后续 Agent 基础设施实验。

| 能力 | 状态 |
| --- | --- |
| Qwen3 推理 | 已具备 |
| Paged KV Cache | 已具备 |
| Continuous Batching | 已具备 |
| FlashInfer Prefill/Decode | 已具备 |
| Fused Layers | 已具备 |
| CUDA Graph Decode | 已具备 |
| Sampling | 已具备 |

当前 API 和内部数据结构仍在调整。这个项目暂不作为生产级 serving 系统使用。

## 实现路线

### Phase 0：基线与 Agent trace

- 固化当前调度和 KV slot 生命周期行为。
- 定义 Agent trace 回放格式。
- 建立 effective prefill token 基线。

### Phase 1：Agent request contract

- 引入 Agent、Session、Step 和 Context Span metadata。
- 定义 sharing scope 与 domain。
- 保持普通请求兼容。

### Phase 2：Cache control plane 解耦

- 拆分 Page Allocator、Prefix Index 和 Eviction Policy。
- 用 Cache Coordinator 向 Scheduler 提供稳定接口。
- 保持现有 GPU KV 存储布局不变。

### Phase 3：Shared Prefix Cache

- 实现 block hash chain 和 longest-prefix lookup。
- 实现 lease、reference count 和 duplicate merge。
- 实现标准 LRU 作为对照组。

### Phase 4：Scheduler 集成

- 将命中 KV slot 挂载到新请求的 page table。
- 只对 cache miss 尾部执行 Prefill。
- 修正 admission、完成、取消和 reset 语义。

### Phase 5：Cross-Agent sharing

- 实现 sharing barrier 和 domain 隔离。
- 实现 System/Tool prompt canonicalization。
- 补齐跨租户、仓库和 Session 隔离测试。

### Phase 6：Agent-aware eviction

- 采集语义分布、Session hotness、重算代价和跨 Agent 访问统计。
- 实现 Agent-aware keep score。
- 在同一 Agent trace 上与 LRU 进行 A/B 对比。

### Phase 7：端到端验收

- 验证 Cache 开关前后 greedy token 完全一致。
- 报告 Prefix 命中、Prefill 重算、GPU KV 占用和 policy CPU 开销。
- 用完整 Agent 任务时间评估最终收益。

## 未来规划

### Lifecycle-aware KV memory

Agent 调用工具时会暂停 LLM 推理。未来的 Session Manager 将跟踪 `ACTIVE`、`PAUSED`、`PREFETCHING` 和 `CLOSED` 等状态，根据暂停时间、显存压力和 KV 价值选择：

```text
KEEP
OFFLOAD
EVICT
```

Tool 完成后，系统可以在下一轮请求到来前将 KV 预取回 GPU，把数据搬运时间隐藏在工具执行时间中。

### Cache-aware request routing

多 Worker 部署中，全局内容 hash 不代表物理 KV 已在每个 Worker 上存在。后续调度器可以根据 Worker 的 Prefix Cache 驻留情况路由请求，优先选择可复用 token 最多的执行位置。

### 跨 Worker KV 传输

在 cache-aware routing 无法满足负载均衡时，引擎可以在 Worker 之间传输 KV block。该能力需要稳定的 logical block identity、布局版本、转移协议和失败清理机制。

### 数据驱动的保留策略

第一版使用可解释的规则和配置权重。收集足够的 Agent trace 后，可以利用真实 reuse interval、tool duration 和 task pattern 校准策略。在规则基线没有完成之前，项目不引入复杂预测模型。

## 开发原则

- 正确性优先于命中率。
- 共享必须显式授权，私有上下文默认隔离。
- 新策略必须保留 LRU 基线，并允许随时回退。
- 性能报告同时记录收益和策略本身的开销。
- 不用未经实验验证的数字作为项目结论。

## 文档

- [Agent-aware Shared Prefix Cache 设计总纲](docs/superpowers/specs/2026-08-16-agent-aware-shared-prefix-cache-design.md)

设计总纲记录了数据结构、模块边界、分阶段任务、测试矩阵和完成定义。后续实现以该文档为准。

## 项目状态

项目已完成纯 CPU Agent control plane、物理 Prefix slot 生命周期、Scheduler miss-tail Prefill、跨请求复用、LRU 与 Agent-aware eviction。当前机器缺少 CUDA/FlashInfer，因此 CPU/Scheduler 行为已经自动化验收，真实模型的 greedy logits 一致性仍需在 GPU 环境运行仓库内的验收测试。
