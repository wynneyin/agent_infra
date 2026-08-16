# Agent Infra：Agent-aware Shared Prefix Cache 总纲

- 状态：CPU control plane 与 Scheduler 执行路径已实现；GPU 模型验收待运行
- 日期：2026-08-16
- 适用代码基线：`main` at `f5c2b63`
- 实现原则：先建立可验证的 Prefix KV 共享基线，再引入 Agent 语义策略；不修改 Attention/CUDA kernel

## 1. 文档用途

本文档是 Agent Infra 实现 Agent-aware Shared Prefix Cache 的长期指导文件。后续的实现计划、代码评审、测试和性能报告均以本文档为准。

本文档完成四件事：

1. 定义 Agent 多轮推理中要解决的 KV Cache 问题。
2. 将“语义价值感知的 KV 保留”和“受控的跨 Agent KV 共享”定义为两个可独立验收的贡献点。
3. 给出与当前推理引擎解耦的模块边界与必要的集成点。
4. 将实现拆分为可逐项完成、测试和回滚的小任务。

## 2. 问题定义

### 2.1 Agent 工作负载

一个 Coding Agent 会在同一个任务中多次调用推理引擎。一次典型调用由下列上下文组成：

```text
SYSTEM
TOOL_DEFINITION
REPOSITORY_CONTEXT
USER_INPUT
ASSISTANT_HISTORY
+ 当前轮 TOOL_RESULT
```

模型生成 tool call 后，Agent 会暂停 LLM 推理、执行工具，然后将工具结果追加到上下文中发起下一次调用。相邻两次调用通常共享大量 token prefix。

### 2.2 实现前的推理引擎差距

本轮工作开始前没有可用的 Prefix Cache 执行路径：

- `LLM.generate()` 每次调用都重建 `Scheduler` 和 `TableManager`。
- `Engine.reset_page_table()` 在每次 `generate()` 开始时清除请求到 KV slot 的映射。
- `Scheduler._free_req_resources()` 在请求结束时调用 `CacheManager.free_req()`，将该请求的物理 slot 全部归还 free list。
- `BaseCacheManager` 已声明 `match_prefix()`、`insert_prefix()`、`lock_handle()` 和 `evict()`，但 `Scheduler` 尚未使用这些接口。
- `scheduler.CacheManager` 当前只负责物理 page 分配和 page table 写入，没有内容索引、引用保护和缓存淘汰。

因此，实现顺序不是直接替换 LRU，而是先建立一个跨 `generate()` 存活的共享 Prefix Cache。当前这些缺口已由长期存活的 `CacheManager`、`SharedPrefixIndex`、lease、miss-tail Prefill 和请求完成提交路径补齐；本节保留为问题基线。

## 3. 两个贡献点

### 3.1 贡献点 A：Agent-semantic Value-aware KV Retention

传统 LRU 只使用最近访问时间。本方案额外理解：

- KV 对应的上下文类型。
- KV 的共享范围。
- 当前 Session 是否活跃。
- KV 在多少个 Agent 中被使用。
- 丢弃 KV 后的 Prefill 重算代价。

本方案不把 `REASONING` 简单定义为“无价值”。`REASONING` 在当前 Session 的下一步中可能有高复用价值，但通常不能跨 Agent 共享，且 Session 冷却后保留价值快速下降。

### 3.2 贡献点 B：Policy-controlled Cross-Agent Prefix Sharing

内容相同的 token prefix 可以指向同一组物理 KV slot，但共享必须受 namespace 和隔离策略约束。

本方案支持：

- 同一 Session 的跨 Step 复用。
- 同一 Agent 的跨请求复用。
- 多个 Agent 对相同 System Prompt 和 Tool Definition 的共享。
- 同一租户、工具集或仓库内的受控共享。
- 对用户输入、私有工具结果和 reasoning 的 Session/Private 隔离。

“相同 token 直接全局共享”不是本方案的最终亮点。本方案的价值在于确定性 Prompt 构造、分层共享域、多使用者统计和 Agent-aware 淘汰的组合。

## 4. 范围与非目标

### 4.1 第一版范围

- 单进程、单 `LLM`/`Engine` 实例内共享。
- 跨多次同步 `LLM.generate()` 调用保留 Prefix KV。
- 当前 `page_size == 1` 的 MHA KV 布局。
- 可选 Agent metadata 和预分词语义 span。
- 内容寻址的 Prefix Cache。
- LRU 与 Agent-aware 淘汰策略切换。
- CPU control-plane 指标与可重放 benchmark。

### 4.2 非目标

- 不实现 CPU KV offload、GPU↔CPU prefetch 或预测式迁移。
- 不实现跨进程、跨 GPU 或跨机器 KV 共享。
- 不修改 FlashInfer Attention、Triton KV store kernel 或 CUDA Graph 执行路径。
- 不使用 ML 模型预测复用率。
- 不将语义相似但 token 不同的上下文视为可直接复用的 KV。
- 不承诺未经 benchmark 验证的收益百分比。

## 5. 核心设计原则

### 5.1 Cache identity 与 Cache policy 分离

```text
Cache identity
    = token prefix + model/layout namespace + sharing barrier

Cache policy
    = recency + semantic value + frequency + session hotness
      + recompute cost + multi-agent sharing value
```

`agent_id` 和 `session_id` 不应无条件进入所有 block hash。它们只在 span 的共享范围收紧到 `AGENT` 或 `SESSION` 时作为 sharing barrier。

### 5.2 Prefix 依赖

位置 `i` 的 KV 依赖 `[0, i]` 的全部 token。本方案只复用从 token 0 开始的连续前缀，不会将中间语义片段任意拼接成 KV。

### 5.3 活跃引用不可淘汰

`ref_count > 0` 的 block 正在被运行请求使用，必须从淘汰候选集中排除。请求完成、取消或失败时必须对称释放引用。

### 5.4 共享范围只能单调收紧

从 Prompt 开头到结尾，共享范围只能保持不变或变得更严格：

```text
GLOBAL
  → TENANT
    → TOOLSET / REPOSITORY
      → AGENT
        → SESSION
          → PRIVATE
```

一旦用户私有内容使 hash chain 进入 `SESSION` 范围，后续 block 不允许重新回到 `GLOBAL`。非单调 span 在请求进入 Scheduler 前直接拒绝。

### 5.5 默认安全与向后兼容

- `enable_agent_prefix_cache=False` 时保持当前路径。
- 普通 `str`/token-list prompt 不传 Agent context 时不进入 Prefix Cache，继续使用请求级 KV 生命周期。
- 只有显式提供并通过校验的 `AgentPrompt` 才参与内容寻址与共享。
- 跨 Agent 共享必须显式指定 sharing domain。
- 缓存命中不影响模型输出语义；对同一 greedy workload，开关前后 token 序列必须一致。

## 6. 数据模型

### 6.1 Agent 与 Prompt Contract

纯控制面 contract 位于 `python/agent_infra/contracts.py`，不依赖 `torch` 或当前推理引擎：

```python
class ContextType(Enum):
    SYSTEM = "system"
    TOOL_DEFINITION = "tool_definition"
    REPOSITORY_CONTEXT = "repository_context"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_RESULT = "tool_result"
    REASONING = "reasoning"
    UNKNOWN = "unknown"


class SharingScope(Enum):
    GLOBAL = "global"
    TENANT = "tenant"
    TOOLSET = "toolset"
    REPOSITORY = "repository"
    AGENT = "agent"
    SESSION = "session"
    PRIVATE = "private"


@dataclass(frozen=True)
class AgentMetadata:
    agent_id: str
    session_id: str
    step_id: int
    phase: str
    priority: int = 0


@dataclass(frozen=True)
class ContextSpan:
    start_token: int
    end_token: int
    context_type: ContextType
    sharing_scope: SharingScope
    sharing_domain: str


@dataclass(frozen=True)
class AgentPrompt:
    token_ids: tuple[int, ...]
    spans: tuple[ContextSpan, ...]
    metadata: AgentMetadata
```

MVP 要求 `AgentPrompt` 提供已确定的 token IDs 和 token span。这避免底层 cache 根据渲染后的字符串猜测 System/Tool/Reasoning 边界。

`AgentPrompt` 使用不可变的 Python tuple 作为控制面表示。后续 `python/aios/` adapter 在请求进入 legacy inference engine 时才将 token IDs 转为 CPU tensor；Agent contract、trace 分析和 cache policy 因此可在无 GPU、无 PyTorch 的环境中独立测试。

Span 校验规则：

- `token_ids` 必须是非空的非负整数 tuple。
- `token_ids` 至少包含一个 token。
- Span 按 `start_token` 排序，不重叠，不越界。
- Span 必须覆盖全部 prompt token；未知部分由调用方显式标记 `UNKNOWN`。
- `sharing_domain` 不得为空。
- Sharing scope 必须单调收紧。
- `priority` 在配置范围内 clamp，不允许使用者通过极端数值阻止全局淘汰。

Scope 校验使用以下 rank：

```text
GLOBAL=0
TENANT=1
TOOLSET=2
REPOSITORY=2
AGENT=3
SESSION=4
PRIVATE=5
```

后一 span 的 rank 不得小于前一 span。rank 增大或同 rank 下 `sharing_domain` 改变时均注入新 barrier；新 hash chain 继承旧 parent hash，因此同 rank 的 Toolset→Repository 转换表示共享条件取交集，不会重新放宽共享范围。

### 6.2 Prefix Block Identity

```python
@dataclass(frozen=True)
class CacheNamespace:
    model_fingerprint: str
    adapter_id: str | None
    kv_dtype: str
    rope_fingerprint: str
    layout_version: int


@dataclass(frozen=True)
class BlockKey:
    parent_hash: bytes | None
    token_id: int
    namespace: CacheNamespace
    sharing_barrier: str | None
```

`sharing_barrier` 只在 sharing scope 收紧的边界注入 hash chain。后续 block 通过 `parent_hash` 自动继承隔离。

Hash 算法默认使用 SHA-256。除 hash 外仍保留 block token IDs 作为调试与防御性校验信息。

MVP 的 hash block size 固定等于当前 physical page size，即 1 token。这使 span barrier、prefix hit 和 physical slot 完全对齐。将来将 hash block 扩展为多 token 时，必须先定义 span boundary 与 block boundary 的对齐规则，不在 MVP 中暗中改变命中粒度。

### 6.3 共享 Block 与使用关系

一个物理 KV block 可以被多个 Agent 使用，因此不能在 block 上保存单一 `agent_id`/`session_id`。

```python
@dataclass
class SharedKVBlock:
    key: BlockKey
    block_hash: bytes
    physical_slot: int
    ref_count: int
    created_at: float
    last_access_at: float
    access_count: int
    recompute_cost: float = 1.0
    accessing_agents: set[str]
    accessing_sessions: set[tuple[str, str]]
    context_access_counts: dict[ContextType, int]
    children: set[bytes]


@dataclass(frozen=True)
class CacheLease:
    block_hashes: tuple[bytes, ...]
    physical_slots: tuple[int, ...]
    cached_len: int
    lease_id: int | None
```

`SharedKVBlock` 是物理共享对象；`CacheLease` 是请求对共享 block 的活跃引用。

MVP 为了可观测性保存精确 `accessing_agents` 集合。如果 CPU metadata 开销在长上下文 benchmark 中过高，后续替换为有界计数器或近似 distinct counter，不影响对外接口。

Block metadata 使用 CPU integer tuple 保存物理 slot ID，不在 Python 对象中长期保留 GPU tensor。`PageAllocator` 同样在 CPU 端管理 page ID，attach 时一次性将映射写入 GPU page table，避免 eviction policy 触发隐式 GPU 同步。

## 7. 模块设计

### 7.0 包边界

模块按依赖方向分为两层：

```text
python/agent_infra/          纯 Python 控制面
  contracts / prompt / trace / policy / metrics
              │
              ▼ 单向 adapter
python/aios/                 legacy inference engine 集成层
  tensor conversion / scheduler / page table / GPU KV pool
```

`agent_infra` 不得 import `aios`、`torch`、FlashInfer 或 Triton。当前引擎可以通过 adapter 使用控制面 contract，但控制面不能反向依赖引擎。涉及物理 KV slot、page table 和 forward execution 的实现继续位于 `python/aios/`。

### 7.1 `AgentPromptValidator`

位置：`python/agent_infra/prompt.py`

职责：

- 校验 `AgentPrompt` 和 span 覆盖。
- 校验 sharing scope 单调性。
- 将 token 位置映射到 `ContextType` 和 sharing barrier。
- 对显式 `UNKNOWN` span 保持保守的语义优先级。

依赖：只依赖 contract，不依赖 Scheduler 或 GPU。

### 7.2 `SessionActivityTracker`

位置：`python/agent_infra/session.py`

职责：

- 记录 Session 最近请求时间、步骤数、优先级和是否活跃。
- 计算时间衰减的 `session_hotness`。
- 在 Session 关闭或超时时降低其缓存保留价值。

依赖：纯 CPU，不直接操作 KV slot。

### 7.3 `SharedPrefixIndex`

位置：`python/agent_infra/cache.py`

职责：

- 构造 block hash chain。
- 查找最长连续前缀。
- 插入已计算的 KV slot。
- 管理 `CacheLease` 和 `ref_count`。
- 管理 hash 到物理 slot 的映射。
- 在重复插入时保留唯一 canonical block，并将重复 slot 归还 allocator。

该模块是独立的内容索引和引用控制面，不负责创建 GPU KV tensor，也不依赖 legacy `BaseCacheManager`。

### 7.4 `PageAllocator`

位置：`python/aios/scheduler/cache.py` 中的独立 `PageAllocator`。

职责：

- 管理 free physical pages。
- 分配和归还 slot。
- 报告 free size。
- 检测重复释放和非法 slot。

该模块不理解 Agent metadata、token hash 或淘汰分数。

### 7.5 `EvictionPolicy`

位置：`python/agent_infra/eviction.py`

接口：

```python
class EvictionPolicy(Protocol):
    def rank(self, blocks: Sequence[SharedKVBlock], now: float) -> list[bytes]: ...
```

实现：

- `LRUEvictionPolicy`：只按 `last_access_at` 排序，作为基线。
- `AgentAwareEvictionPolicy`：按配置化 `keep_score` 排序。

初始分数：

```text
keep_score =
    0.25 * recency_score
  + 0.25 * semantic_score
  + 0.15 * frequency_score
  + 0.15 * session_hotness
  + 0.10 * recompute_cost
  + 0.10 * cross_agent_score
```

约束：

- `ref_count > 0` 的 block 不进入候选集。
- 所有分项在 `[0, 1]` 范围归一化。
- 分数相同时使用 `last_access_at` 和 `physical_slot` 作为稳定 tie-breaker。
- 权重来自配置，不在业务逻辑中写死。
- 权重之和必须为 1，否则启动时拒绝配置。

### 7.6 `CacheCoordinator`

位置：`python/aios/scheduler/cache.py` 中的 `CacheManager` facade；后续若该文件继续增长，再机械拆分为 coordinator 模块。

组合：

```text
CacheCoordinator
  ├── PageAllocator
  ├── SharedPrefixIndex
  ├── EvictionPolicy
  ├── SessionActivityTracker
  └── CacheMetrics
```

对 Scheduler 提供稳定接口：

```python
match_prefix(request) -> CacheLease
attach_prefix(table_idx, lease) -> None
allocate_paged(requests) -> None
finish_request(request) -> None
abort_request(request) -> None
reset_prefix_cache() -> None
metrics_snapshot() -> dict[str, int | float]
check_integrity() -> None
```

Scheduler 不直接调用具体 Prefix Index 或 Eviction Policy。

### 7.7 `CacheMetrics`

位置：`python/agent_infra/metrics.py`

最小指标：

```text
prefix_cache_query_tokens
prefix_cache_hit_tokens
prefix_cache_miss_tokens
prefix_cache_insert_tokens
prefix_cache_evict_tokens
prefix_cache_cross_agent_hit_tokens
prefix_cache_lookup_seconds
prefix_cache_policy_seconds
```

指标实现使用进程内计数器和 snapshot，不引入外部 metrics 依赖。对显式 `AgentPrompt`，`prefix_cache_miss_tokens` 是本次请求需要实际 Prefill 的 token 数；完全命中时仍会强制重算最后一个 prompt token以产生 next-token logits。resident/protected slot 可通过 Prefix Index 调试属性检查，尚未作为稳定 metrics API 暴露。

## 8. 整体数据流

### 8.1 请求入场

```text
AgentPrompt / ordinary prompt
        │
        ▼
Prompt validation and normalization
        │
        ▼
SharedPrefixIndex.match_prefix
        │
        ├── 命中：acquire lease + attach physical slots
        └── 未命中：由 PageAllocator 分配新 slot
        │
        ▼
req.cached_len = min(hit_len, prompt_len - 1)
        │
        ▼
Scheduler 只提交未命中尾部进行 Prefill
```

全 Prompt 命中时仍重算最后一个 token，以获得正确 next-token logits。这与当前 `Req` 要求 `cached_len < device_len` 的不变式一致。

### 8.2 容量不足

```text
allocate_for(request)
        │
        ├── free slots 足够 → 直接分配
        └── free slots 不足
                │
                ▼
        EvictionPolicy.rank(ref_count == 0 blocks)
                │
                ▼
        从低 keep_score 到高 keep_score 释放
                │
                ├── 足够 → 分配
                └── 仍不足 → 本轮不 admission
```

容量不足不应在已部分修改 page table 后才抛出异常。分配流程必须先计算、再保留、最后提交，保证失败时无部分状态。

### 8.3 请求结束

```text
Request finished
      │
      ├── 可缓存的已计算 token/slot → insert/merge prefix
      ├── 重复 block → 保留 canonical block，释放重复 slot
      ├── release active lease
      └── 未进入 cache 的尾部 slot → PageAllocator.free
```

只缓存已经真正执行 forward 并写入 KV 的 `req.cached_len` token。已采样但未再次进入 forward 的最后一个 token 不得标记为已缓存。

### 8.4 取消和失败

- 请求取消时释放 lease。
- 尚未 commit 的私有 slot 全部归还 allocator。
- 已在 Prefix Index 中的 canonical block 不因单个请求取消而删除。
- `check_integrity()` 必须能检测负引用计数、slot 多重所有权和 hash 映射丢失。

## 9. 当前代码集成点

| 现有文件 | 必要变更 | 耦合程度 |
| --- | --- | --- |
| `python/aios/core.py` | `Req` 增加可选 Agent context、cache lease、prompt/allocated length | 低 |
| `python/aios/scheduler/common.py` | `PendingReq` 携带 Agent context | 低 |
| `python/aios/llm/llm.py` | 接收 `AgentPrompt`；将 `CacheManager` 的生命周期提升到 `LLM` 实例 | 中 |
| `python/aios/scheduler/prefill.py` | admission 前 prefix match；按 miss tokens 而不是完整 prompt 计算预算 | 中 |
| `python/aios/scheduler/scheduler.py` | 构造 miss-tail mapping；完成/取消/失败释放 | 中 |
| `python/aios/scheduler/cache.py` | `PageAllocator`、物理 slot 挂载、提交、淘汰协调 facade | 中 |
| `python/aios/kvcache/base.py` | 保持原有底层 KV pool 接口，不承载 Prefix Index | 无 |
| `python/aios/kvcache/mha_pool.py` | 不改物理布局和 store 路径 | 无 |
| Attention/Kernel | 不修改 | 无 |

`Engine.reset_page_table()` 可以继续清理短生命的 request table，但不得清空 `SharedPrefixIndex` 或将其持有的物理 KV slot 放回 free list。

## 10. 配置设计

当前 `LLM` kwargs 支持：

```text
enable_agent_prefix_cache: bool = False
agent_cache_policy: "lru" | "agent_aware" = "lru"
agent_cache_session_tau_seconds: float = 300.0
```

SHA-256 是当前固定的 cache identity 算法。`AgentAwareEvictionConfig` 在纯控制面支持六项权重和 recency tau 校验；权重尚未作为 `LLM` kwargs 暴露。启动时完成所有已公开配置校验，配置错误 fail fast，不允许在运行中静默回退到另一种淘汰语义。

## 11. 分阶段任务总纲

以下顺序是强依赖顺序。每个阶段都必须独立测试和评审，未通过验收不进入下一阶段。

### 当前里程碑：Agent Prefix KV Execution

已完成：

- 独立的 `python/agent_infra/` 纯 Python control plane package。
- 不可变 Agent request contract、span/scope/domain 校验和 priority normalization。
- 严格的 trace JSONL codec 与 smoke workload。
- 同 Session 与跨 Agent exact-prefix 理论复用上界分析。

后续已完成：

- `LLM → PendingReq → Req` metadata adapter。
- 跨 `generate()` 存活的物理 Prefix KV slot 与显式 reset。
- Scheduler longest-prefix lookup、lease attach 和 miss-tail Prefill。
- LRU 与 Agent-aware eviction、Session hotness 和 cache metrics。
- 普通 prompt 默认不缓存；GLOBAL/SESSION/PRIVATE 隔离矩阵。

当前未完成的是带真实模型的 GPU 输出一致性与性能数据。仓库提供条件式 GPU 测试；只有 CUDA、FlashInfer 和 `AGENT_INFRA_TEST_MODEL` 均可用时才执行，不能以 CPU Scheduler 测试替代该最终证据。

### Phase 0：基线与测试骨架

#### 0.1 固化当前行为

- 为 PageAllocator 分配/释放、`Req.cached_len` 和 Prefill admission 增加回归测试。
- 记录当前 greedy 生成输出作为开关关闭时的正确性基线。

达成结果：在不启用 Prefix Cache 时，后续重构不改变当前输出和 slot 生命周期。

#### 0.2 建立 Agent trace benchmark 输入格式

- 定义包含 `agent_id/session_id/step_id/token_ids/spans` 的 trace JSONL。
- 支持回放同一 Session 逐步增长 prompt 和多 Agent 共享 System/Tools 的 workload。

达成结果：benchmark 可在尚未实现 cache 时报告 baseline effective prefill tokens。

### Phase 1：Agent Contract，不改变 Cache 行为

#### 1.1 实现 Agent data classes

- 实现 `ContextType`、`SharingScope`、`AgentMetadata`、`ContextSpan`、`AgentPrompt`。
- 为类型导出增加稳定 public API。

达成结果：调用方可构造并序列化 Agent request context。

#### 1.2 实现 span 和 scope 校验

- 覆盖空 prompt、缺口、重叠、越界、空 domain 和 scope 重新放宽。
- 错误消息包含 Agent/Session 和出错 span 位置。

达成结果：非法 sharing 边界在任何 GPU/page 分配前被拒绝。

#### 1.3 打通可选 metadata 传递

- `LLM` → `PendingReq` → `Req` 传递 Agent context。
- 不传 context 的旧 API 调用保持不变。

达成结果：Scheduler debug/trace 可看到 Agent metadata，但 KV 行为仍与 baseline 一致。

### Phase 2：物理分配与缓存控制解耦

#### 2.1 提取 `PageAllocator`

- 从当前 `CacheManager` 提取 free slot 所有权。
- 增加重复释放、越界 slot 和容量不变式检查。

达成结果：开关关闭路径通过 Phase 0 全部回归测试。

#### 2.2 建立 `CacheCoordinator` facade

- Scheduler 只依赖 coordinator。
- 初始 coordinator 使用 `NaiveCacheManager` 语义，不保留 prefix。

达成结果：完成接口迁移但无功能变化，为后续 A/B 开关建立稳定边界。

### Phase 3：全局内容寻址 Prefix Cache

#### 3.1 实现 block hash chain

- 实现 namespace、parent hash、token IDs 和 sharing barrier 的确定性 hash。
- 不同 model/layout/adapter 不能命中。

达成结果：相同输入稳定生成相同 hash chain；任一 namespace 变化产生 cache miss。

#### 3.2 实现 longest-prefix lookup

- 支持完全命中、部分命中、无命中和 sharing barrier 命中终止。
- 只返回从 token 0 开始的连续前缀。

达成结果：CPU 单元测试可精确断言 hit length 和 physical slots。

#### 3.3 实现 insert、duplicate merge 和 lease

- 插入 request-computed KV。
- 相同 hash 只保留 canonical physical block。
- acquire/release 对称修改 `ref_count`。

达成结果：重复插入不增加长期物理 slot 占用；活跃 block 不可淘汰。

#### 3.4 实现基线 LRU eviction

- 只对 `ref_count == 0` block 排序。
- 验证释放 block 同时更新 hash map 和 allocator。

达成结果：容量压力下可持续运行，无 slot 泄漏和无悬空 hash 映射。

### Phase 4：Scheduler 与跨 `generate()` 集成

#### 4.1 Prefill lookup 与 page table attach

- admission 前计算 hit length。
- 将命中 slot 写入新请求的 page table row。
- 设置 `cached_len` 并只构造 miss tail 的 positions/input mapping。

达成结果：第二次相同 prompt 的 effective prefill token 数降低，输出 token 与 baseline 一致。

#### 4.2 修正 admission 容量预算

- Prompt 预算使用 miss tokens。
- Decode reservation 继续计入最大输出。
- free + evictable 作为可用 cache 容量，protected 不计入。

达成结果：Prefix hit 能实际改善 admission，不会因旧的完整 prompt 保留计算被误拒绝。

#### 4.3 请求完成与取消集成

- 缓存已计算 prefix。
- 释放 lease 和未缓存尾部。
- 所有异常路径使用同一 cleanup API。

达成结果：正常完成、EOS、max token、取消和异常后 `check_integrity()` 均通过。

#### 4.4 保留 cache 的 reset 语义

- 区分 request table reset 和 prefix cache reset。
- `LLM.generate()` 不再间接释放共享 prefix slot。
- 提供显式 `reset_prefix_cache()` 用于测试和运维。

达成结果：两次独立 `generate()` 调用之间可命中 KV；显式 reset 后恢复 cold-cache 行为。

### Phase 5：受控跨 Agent 共享

#### 5.1 实现 sharing barrier

- 在 scope/domain 收紧处注入 barrier hash。
- 验证 System/Tools 可命中，Session-private 尾部不可跨 Session 命中。

达成结果：两个 Agent 可共享显式授权的 prefix，且不会共享私有尾部。

#### 5.2 实现确定性 Prompt 构造指南和 helper

- Tool Definition 按稳定 key 排序。
- JSON 使用稳定 separators 和 key order。
- System/Toolset 版本进入 domain fingerprint。

达成结果：语义相同且被授权共享的 System/Tools 产生完全相同 token prefix。

#### 5.3 安全与隔离测试

- 不同 tenant/repository/session domain 的请求不命中私有 block。
- 测试不同 adapter/model/layout 不共享。
- 指标不输出原始 token 或 prompt 内容。

达成结果：自动化隔离矩阵全部通过。

### Phase 6：Agent-aware 保留策略

#### 6.1 采集 block policy metadata

- 更新 context access counts、access count、last access 和 accessing agents。
- 维护 Session hotness。
- 计算可说明的 recompute-cost proxy。

达成结果：每个候选 block 可输出不含敏感内容的分数明细。

各分项的 MVP 定义固定为：

```text
recency_score
    = exp(-(now - last_access_at) / recency_tau)

semantic_score
    = sum(context_access_counts[type] * semantic_prior[type])
      / max(1, access_count)

frequency_score
    = log1p(access_count) / max_candidate_log1p_access_count

session_hotness
    = max(tracker.hotness(session_id) for session_id in accessing_sessions)
      or 0 when the set is empty

recompute_cost
    = 1 + maximum cached descendant depth below this block

recompute_cost_score
    = recompute_cost / max_candidate_recompute_cost

cross_agent_score
    = log1p(len(accessing_agents)) / max_candidate_log1p_agent_count
```

`SharedPrefixIndex` 为此维护 parent→children hash 关系。当分母为 0 时，对应分项取 0。`semantic_prior` 是配置化表，不进入 cache identity。

#### 6.2 实现 `AgentAwareEvictionPolicy`

- 实现归一化、权重校验和稳定 tie-breaker。
- 为 System、Tool Definition、Repository Context、Reasoning 和 Unknown 定义初始 semantic prior。
- 不使用 hard pin 表达语义价值；只有活跃引用可 hard protect。

达成结果：在确定性单元测试中，高共享 System/Tools 比 cold Reasoning 更晚被淘汰，但在极端容量压力下仍可淘汰。

#### 6.3 LRU/Agent-aware A/B 切换

- 同一 trace 在两个 policy 下重放。
- 记录每次 victim 选择原因。

达成结果：关闭 Agent-aware policy 即恢复标准 LRU，无需更改 Scheduler 代码。

### Phase 7：端到端验收与文档

#### 7.1 正确性矩阵

覆盖：

- Cache 关 / LRU / Agent-aware。
- Cold / exact hit / partial hit / full-prompt hit。
- 单 Agent 多 Step / 多 Agent 共享 / 不同 domain 隔离。
- EOS / max tokens / cancellation / capacity exhaustion / explicit reset。
- CUDA Graph 关闭与开启（若当前测试 GPU 支持）。

达成结果：所有 greedy 输出与 Cache 关闭基线一致，所有生命周期结束后 integrity check 通过。

#### 7.2 性能报告

必须报告：

```text
Prefix hit tokens / query tokens
Effective prefill tokens
Recomputed prefill tokens
TTFT
Prefill latency
Agent task completion time
Prefix lookup CPU time
Eviction policy CPU time
GPU KV utilization
CPU metadata bytes
Cross-agent hit tokens
```

达成结果：在预定义 Agent trace 上，Agent-aware policy 相对 LRU 减少 recomputed prefill tokens；若没有减少，报告必须保留负结果和原因，不调整口径。

#### 7.3 使用文档

- 给出普通 prompt、AgentPrompt、sharing domain 和 policy 配置示例。
- 说明精确 token prefix 限制。
- 说明安全隔离和指标隐私。
- 说明如何 reset cache 和诊断命中率。

达成结果：不阅读实现内部代码也可以正确启用、隔离和评估该功能。

## 12. 测试策略

### 12.1 CPU 单元测试

- AgentPrompt/span/scope 校验。
- Hash determinism 和 namespace 隔离。
- Prefix exact/partial/miss。
- Lease/ref-count 生命周期。
- Duplicate insertion。
- LRU 和 Agent-aware victim ranking。
- Session hotness 时间衰减，使用 fake clock 避免 sleep。
- PageAllocator 所有权不变式。

### 12.2 Scheduler 集成测试

- `cached_len`、positions、input mapping 和 page table。
- Hit tokens 不进入 Prefill input。
- 全 Prompt 命中回退最后一 token。
- admission 计算 free/evictable/protected 容量。
- 容量不足时不出现部分分配。
- 完成和取消后无 slot 泄漏。

### 12.3 GPU 端到端测试

- Cache 关闭与开启时 greedy token 序列完全一致。
- 跨两次 `generate()` 命中并跳过已缓存 Prefill。
- 多 Agent 共享 System/Tools，私有尾部不共享。
- 小 cache 容量下触发可重复的 eviction。

GPU 测试是最终功能验收项，在无 CUDA 环境中明确 skip，不阻塞前置的 CPU contract、trace、index 和 policy 阶段；CPU 测试不得因 GPU 缺失而 skip。

## 13. 风险与缓解

### 13.1 语义相同但 token 不同

风险：Tool Definition 顺序、JSON 格式和 chat template 差异导致无法命中。

缓解：确定性 Prompt canonicalization；只报告 token-exact 命中，不宣称语义级复用。

### 13.2 私有内容跨 Agent 泄露

风险：不当的全局 hash namespace 可造成时序侧信道或跨租户共享。

缓解：显式 sharing domain、单调收紧 barrier、默认私有、不在 metrics/log 输出 token 内容。

### 13.3 Slot 所有权泄漏

风险：Request、Prefix Cache 和 free list 同时认为自己拥有某个 slot。

缓解：单一 PageAllocator、明确 commit 所有权转移、每个生命周期测试后调用 `check_integrity()`。

### 13.4 策略 CPU 开销

风险：遍历所有 block 计算分数导致 Scheduler overhead。

缓解：首版先测量；仅在需要回收时计算；后续可用 heap/bucket 优化但不改变 policy API。

### 13.5 语义 prior 与真实负载不符

风险：Reasoning 或 Tool Result 在某些 Agent 中比默认认知更常复用。

缓解：semantic prior 只占总分数的一部分；同时使用真实访问频率和 Session hotness；权重配置化并与 LRU A/B。

## 14. 可观测性与实验报告要求

每份性能报告必须记录：

- Git commit、模型、tokenizer/chat template 版本。
- GPU 型号、KV dtype、cache 容量、并发 Agent 数。
- System/Tools/Repo/User/Reasoning/Tool Result 的 token 分布。
- Session 步数、Prompt overlap 分布和跨 Agent 共享比例。
- Cache 关闭、LRU 和 Agent-aware 三组数据。
- Prefix lookup 和 policy 本身的 CPU 开销。

主指标：

```text
Recomputed Prefill Tokens
Agent Task Completion Time
```

次指标：

```text
Prefix Hit Rate
Cross-Agent Hit Tokens
TTFT
Prefill Latency
GPU KV Utilization
Eviction Count
CPU Metadata Bytes
Scheduler Policy Overhead
```

## 15. 亮点表达

### 15.1 KV Cache 从 token-aware 升级为 Agent-aware

```text
传统：哪个 block 最久没用？
本方案：哪个 block 未来复用价值最低，丢弃后重算代价最小？
```

### 15.2 内容身份与 Agent 策略解耦

内容 hash 决定 block 是否相同；Agent metadata 只决定共享边界和保留优先级。这使系统既能跨 Agent 共享，又不会将 Session 身份污染所有 cache identity。

### 15.3 受控共享而非默认全局共享

通过 sharing scope 的单调收紧，System/Tools 可以广泛共享，而 User/Reasoning 尾部自动进入私有 hash chain。

### 15.4 以 Agent Task 而非单请求为评估单元

评估一个 Agent 完成 20～40 轮任务的累计 Prefill 和总时间，而不只是报告单轮 tokens/s。

## 16. 最终完成定义

只有同时满足下列条件，本项目才算完成：

1. 同一 `LLM` 实例中，Prefix KV 可跨 `generate()` 调用复用。
2. 两个 Agent 可共享相同且授权的 System/Tool prefix。
3. Session-private 尾部不能跨 Session 命中。
4. LRU 和 Agent-aware policy 可通过配置切换。
5. 活跃 block 不可淘汰，完成/取消/错误后无 slot 泄漏。
6. Cache 开关前后 greedy 输出 token 完全一致。
7. CPU 单元测试、Scheduler 集成测试和可用环境下的 GPU 端到端测试通过。
8. Benchmark 同时报告正向结果、负向结果和 policy 自身开销。
9. 用户文档清楚说明精确 prefix、sharing domain、隔离和 reset 语义。

## 17. 后续项目边界

本项目完成后，可另立项目实现 Lifecycle-aware Tiered KV Memory：

```text
tool_start
    → KEEP / OFFLOAD / EVICT

tool_end
    → CPU→GPU prefetch
```

后续项目可直接复用本文档建立的 Agent contract、SessionActivityTracker、SharedKVBlock 价值统计和 CacheCoordinator 边界，但不得在本项目实现期间提前引入 CPU pool 或迁移状态机。
