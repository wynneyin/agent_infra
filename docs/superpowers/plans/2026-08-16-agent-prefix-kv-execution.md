# Agent Prefix KV Execution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在单个长期存活的 LLM/Engine 实例中真实保留 Prefix KV slot，使 AgentPrompt 可跨 `generate()` 复用 KV、Prefill 只计算 miss tail，并可切换 LRU 与 Agent-aware eviction。

**Architecture:** `agent_infra` 提供与 GPU 无关的 hash chain、共享 Prefix Index、lease、metrics 和 eviction policy；`aios.scheduler.CacheManager` 组合 CPU PageAllocator 与该 index，拥有物理 slot 生命周期。Scheduler 在 admission 时获取 lease 并挂载命中 slot，请求完成时把已实际 forward 的 token/slot 提交到 index；LLM 只负责让 CacheManager 跨多次 `generate()` 存活并提供显式 reset。

**Tech Stack:** Python 3.10+、PyTorch 2.x、pytest、SHA-256、现有 Scheduler/Page Table/FlashInfer 执行路径。

## Global Constraints

- 严格 TDD：每项行为先出现预期失败，再写最小实现。
- Prefix Cache MVP 仅支持 `page_size == 1`；cache-off 路径继续兼容现有 page size。
- 只复用从 token 0 开始的连续 exact-token prefix。
- 完全命中时最多复用 `prompt_len - 1` 个 token，最后一个 prompt token 必须重新 forward 以产生 logits。
- `ref_count > 0` 的 block 绝不能被淘汰。
- 普通 `str`/token-list prompt 默认不进入共享 Prefix Cache；只有通过校验的 `AgentPrompt` 才可缓存。
- `PRIVATE` span 及其后续 token 不进入共享 index；SESSION/AGENT barrier 必须包含真实 metadata identity。
- 请求结束只缓存已经真正 forward 的 token；最后一个刚采样但未 forward 的 token不能进入 cache。
- `Engine.reset_page_table()` 只清 request row，不清 Prefix Index 或其物理 KV slot。
- 本机 CPU 测试必须全部运行；无 CUDA/FlashInfer 时 GPU logits 一致性测试明确保留为环境验收，不伪造通过。

---

## Task 1: 建立可导入的 cache-off 回归测试边界

**Files:**

- Modify: `python/aios/__init__.py`
- Modify: `python/aios/llm/__init__.py`
- Modify: `python/aios/scheduler/scheduler.py`
- Modify: `python/aios/scheduler/prefill.py`
- Create: `tests/aios/test_import_boundaries.py`
- Create: `tests/aios/test_scheduler_baseline.py`

**Interfaces:**

- Produces: CPU 环境可导入的 `aios.core`、`aios.scheduler.cache`、`aios.scheduler.scheduler`。
- Preserves: `from aios import LLM, Sampler, SamplingParams, clear_global_ctx` public names，通过 module `__getattr__` 延迟加载。

- [x] 写失败测试：无 `flashinfer` 时 `import aios.core` 和 `import aios.scheduler.scheduler` 成功。
- [x] 写失败测试：cache-off 的单请求 prefill 初始 `cached_len == 0`，positions 覆盖完整 prompt，请求完成后所有 page 回到 allocator。
- [x] 运行：

  ```bash
  PYTHONPATH=python /opt/anaconda3/bin/python3 -m pytest tests/aios/test_import_boundaries.py tests/aios/test_scheduler_baseline.py -q
  ```

  预期：导入因现有 eager FlashInfer 路径失败，CPU Scheduler tensor helper 也可能因无 pinned-memory allocator 失败。

- [x] 将 `aios.__init__` 与 `aios.llm.__init__` 改为 lazy public export；仅类型注解使用的 Attention/Sampler/GraphRunner import 移入 `TYPE_CHECKING`。
- [x] 仅当目标 device 为 CUDA 时创建 pinned CPU tensor；CUDA 行为保持不变。
- [x] 实现测试用 FakeAttention/FakeSampler，直接验证真实 Scheduler/Page Table 行为，不 mock CacheManager。
- [x] 重跑定向测试，预期通过；再跑现有 `tests/agent_infra`，预期无回归。

**Acceptance:** 无 FlashInfer 的 CPU Python 可以导入并执行 Scheduler cache-off 路径；现有资源回收语义被测试固定。

**Commit:** `test: establish cache-off scheduler baseline`

## Task 2: 实现内容寻址 SharedPrefixIndex 与 lease

**Files:**

- Create: `python/agent_infra/cache.py`
- Modify: `python/agent_infra/__init__.py`
- Create: `tests/agent_infra/test_prefix_index.py`

**Interfaces:**

- Produces:

  ```python
  @dataclass(frozen=True)
  class CacheNamespace:
      model_fingerprint: str
      adapter_id: str | None
      kv_dtype: str
      rope_fingerprint: str
      layout_version: int = 1

  @dataclass(frozen=True)
  class CacheLease:
      block_hashes: tuple[bytes, ...]
      physical_slots: tuple[int, ...]
      cached_len: int

  @dataclass(frozen=True)
  class InsertResult:
      inserted_tokens: int
      duplicate_slots: tuple[int, ...]

  class SharedPrefixIndex:
      def acquire(self, prompt: AgentPrompt) -> CacheLease: ...
      def release(self, lease: CacheLease) -> None: ...
      def insert(self, prompt: AgentPrompt, slots: Sequence[int], cacheable_len: int) -> InsertResult: ...
      def evict(self, size: int) -> tuple[int, ...]: ...
      def reset(self) -> tuple[int, ...]: ...
      def cacheable_length(self, prompt: AgentPrompt) -> int: ...
      def check_integrity(self) -> None: ...
  ```

- [x] 写失败测试：相同 namespace/token/barrier 生成稳定 hash；model/layout/domain 任一变化均 miss。
- [x] 写失败测试：exact、partial、none 三种 lookup；full prompt hit 只返回 `len(tokens)-1`。
- [x] 写失败测试：SESSION barrier 自动包含 `agent_id/session_id`；两个 Agent 即使手写相同 domain 也不能命中 SESSION tail。
- [x] 写失败测试：PRIVATE span 起点截断 cacheable length，后续 token 不插入 index。
- [x] 写失败测试：acquire/release 对称修改 ref count；重复 insert 返回 duplicate slot 且保留 canonical slot。
- [x] 写失败测试：父子 hash 关系、slot 唯一所有权与错误 lease 均由 `check_integrity()`/`release()` 检测。
- [x] 运行定向测试，确认因模块不存在而失败。
- [x] 使用规范化 namespace + parent hash + token id + scope barrier 的 SHA-256 hash chain 实现最小 index。
- [x] block 保存 token/key 用于 hash collision 防御；slot metadata 只使用 CPU int。
- [x] 重跑定向测试，预期通过。

**Acceptance:** 纯 CPU index 能安全识别共享前缀、保护活跃引用、合并重复物理 slot，并严格执行 Agent/Session/Private 隔离。

**Commit:** `feat: add shared prefix index and cache leases`

## Task 3: 实现 LRU 与 Agent-aware eviction

**Files:**

- Create: `python/agent_infra/session.py`
- Create: `python/agent_infra/eviction.py`
- Create: `python/agent_infra/metrics.py`
- Modify: `python/agent_infra/cache.py`
- Modify: `python/agent_infra/__init__.py`
- Create: `tests/agent_infra/test_eviction.py`
- Create: `tests/agent_infra/test_cache_metrics.py`

**Interfaces:**

- Produces:

  ```python
  class LRUEvictionPolicy:
      def rank(self, blocks: Sequence[SharedKVBlock], now: float) -> list[bytes]: ...

  @dataclass(frozen=True)
  class AgentAwareEvictionConfig:
      recency_weight: float = 0.25
      semantic_weight: float = 0.25
      frequency_weight: float = 0.15
      session_weight: float = 0.15
      recompute_weight: float = 0.10
      cross_agent_weight: float = 0.10

  class AgentAwareEvictionPolicy:
      def rank(self, blocks: Sequence[SharedKVBlock], now: float) -> list[bytes]: ...

  class SessionActivityTracker:
      def touch(self, agent_id: str, session_id: str, now: float) -> None: ...
      def hotness(self, agent_id: str, session_id: str, now: float) -> float: ...

  class CacheMetrics:
      def snapshot(self) -> dict[str, int | float]: ...
  ```

- [x] 使用 fake clock 写失败测试：LRU 按最旧访问优先，并以 physical slot 稳定 tie-break。
- [x] 写失败测试：任何 `ref_count > 0` block 不进入 victim；index 只从无活跃引用的 leaf 开始回收，避免 orphan prefix。
- [x] 写失败测试：权重和不为 1 时 fail fast；各归一化分项处于 `[0, 1]`。
- [x] 写失败测试：在相同 recency 下，多 Agent 共享 System/Tool block 的 keep score 高于 cold Reasoning block；极端容量下两者最终都可淘汰。
- [x] 写失败测试：Session hotness 按 `exp(-age/tau)` 衰减，不使用 sleep。
- [x] 写失败测试：query/hit/miss/insert/evict/cross-agent counters 使用 snapshot 输出稳定字段。
- [x] 运行定向测试，确认红灯。
- [x] 实现 LRU、AgentAware config/policy、SessionActivityTracker 和 CacheMetrics，并注入 SharedPrefixIndex。
- [x] `SharedPrefixIndex.evict(size)` 每轮只对 `ref_count == 0` leaf 排序，释放后再重新计算新 leaf。
- [x] 重跑定向测试，预期通过。

**Acceptance:** 同一 Prefix Index 可无 Scheduler 改动切换 LRU/Agent-aware，活跃 block 永不淘汰，victim 选择确定且可测试。

**Commit:** `feat: add lru and agent-aware cache eviction`

## Task 4: 解耦 PageAllocator 并组合物理 CacheManager

**Files:**

- Modify: `python/aios/scheduler/cache.py`
- Create: `tests/aios/test_page_allocator.py`
- Create: `tests/aios/test_cache_manager.py`

**Interfaces:**

- Produces:

  ```python
  class PageAllocator:
      def allocate(self, page_count: int) -> tuple[int, ...]: ...
      def free(self, physical_slots: Sequence[int]) -> None: ...
      @property
      def available_size(self) -> int: ...
      def check_integrity(self) -> None: ...

  class CacheManager:
      def match_prefix(self, prompt: AgentPrompt | None) -> CacheLease: ...
      def release_prefix(self, lease: CacheLease) -> None: ...
      def attach_prefix(self, table_idx: int, lease: CacheLease) -> None: ...
      def allocate_paged(self, reqs: list[Req]) -> None: ...
      def finish_request(self, req: Req) -> None: ...
      def abort_request(self, req: Req) -> None: ...
      def reset_prefix_cache(self) -> None: ...
      def metrics_snapshot(self) -> dict[str, int | float]: ...
  ```

- [x] 写失败测试：PageAllocator 分配/释放守恒，并拒绝重复释放、越界和非 page-aligned slot。
- [x] 写失败测试：cache disabled 时 `finish_request` 归还全部 request-owned slots，行为与旧 CacheManager 一致。
- [x] 写失败测试：cache enabled 时 attach 将 canonical slots 写入新 table row；allocator 不把 prefix-owned slot 视为 free。
- [x] 写失败测试：free slot 不足时先通过 policy evict；protected prefix 导致容量不足时原子失败且无部分分配。
- [x] 写失败测试：`reset_prefix_cache()` 归还所有无引用 block；存在活跃 lease 时拒绝 reset。
- [x] 运行定向测试，确认红灯。
- [x] 用 CPU heap/set 实现单一 PageAllocator 所有权；GPU page table 写入仍使用现有 tensor path。
- [x] CacheManager 在 `page_size == 1` 时组合 SharedPrefixIndex；cache-off 使用同一 allocator 但不建 index。
- [x] allocation 先确保足够 page，再一次提交；失败时 allocator/page table/index 均不变化。
- [x] 重跑定向测试，预期通过。

**Acceptance:** Prefix Index 持有的 slot 跨请求保留，free list、request 与 index 三方不会同时拥有同一 slot；LRU/Agent-aware 能真实释放 page。

**Commit:** `refactor: coordinate page allocation with prefix cache`

## Task 5: 将 Agent metadata、lease 与 miss-tail 接入 Prefill

**Files:**

- Modify: `python/aios/core.py`
- Modify: `python/aios/scheduler/common.py`
- Modify: `python/aios/scheduler/prefill.py`
- Modify: `python/aios/scheduler/scheduler.py`
- Create: `tests/aios/test_prefix_prefill.py`

**Interfaces:**

- `Scheduler.add_request(input_ids, sampling_params, agent_prompt=None) -> int`。
- `PendingReq` 增加 `agent_prompt`、`cache_lease`；`Req` 增加 `agent_prompt`、`cache_lease`、`allocated_len`、`prompt_len`。
- Prefill admission 使用 `miss_tokens + output_len`，其中 `miss_tokens = input_len - lease.cached_len`。

- [x] 写失败测试：cache hit admission 后 `Req.cached_len` 等于 lease length，page table prefix 等于 canonical slots。
- [x] 写失败测试：`_make_positions`/input mapping 只包含 miss tail；full hit 回退最后一个 prompt token。
- [x] 写失败测试：prefill budget 使用 miss token 数，不再使用完整 prompt 长度。
- [x] 写失败测试：容量不足或 budget 未选中时 lease 被释放，不遗留 ref count。
- [x] 写失败测试：两个同时 admission 的请求对共享 prefix 各持有 lease，完成前 victim 不可淘汰。
- [x] 运行定向测试，确认红灯。
- [x] admission 对候选先 acquire lease，再以锁定后的 free+evictable 容量判断；失败立即 release。
- [x] 创建 Req 时 attach prefix，复制完整 token 到 token_pool，但 forward mapping 只选 `[cached_len:device_len)`。
- [x] 每次物理 allocation 更新 `req.allocated_len`，为异常清理提供精确所有权边界。
- [x] 重跑定向测试，预期通过。

**Acceptance:** Scheduler 真正跳过命中 prefix 的 Prefill，只对 miss tail 构造 positions/input/out_loc；admission 与 lease 生命周期一致。

**Commit:** `feat: prefill only uncached agent prompt tail`

## Task 6: 实现请求完成、异常和 reset 生命周期

**Files:**

- Modify: `python/agent_infra/cache.py`
- Modify: `python/aios/scheduler/cache.py`
- Modify: `python/aios/scheduler/scheduler.py`
- Create: `tests/aios/test_prefix_lifecycle.py`

**Interfaces:**

- `CacheManager.finish_request(req)` 提交 `input_ids[:req.cached_len]` 对应 slot；生成 token 默认追加为 SESSION/ASSISTANT span。
- `Scheduler.abort_all()` 对 pending/active/running 请求执行幂等清理。

- [x] 写失败测试：max token/EOS 完成后，已 forward token 进入 index，最后一个未 forward token 不进入。
- [x] 写失败测试：重复 request 完成时 canonical slot 保留、duplicate slot 归还 allocator。
- [x] 写失败测试：生成 token 在同 Session 下作为 ASSISTANT/SESSION 继续组成 hash chain；PRIVATE 输入之后不缓存生成尾部。
- [x] 写失败测试：prefill forward 前异常、decode 中异常和显式 abort 均释放 lease/request-owned slot/table row，integrity 通过。
- [x] 写失败测试：请求完成后 page table row 可被复用，但 prefix physical slot 仍不在 free list。
- [x] 运行定向测试，确认红灯。
- [x] 实现 runtime prompt 扩展和 cacheable-length 截断；commit 成功后释放 lease，未缓存尾部归还 allocator。
- [x] Scheduler 跟踪 active req，并提供统一、幂等的 `abort_all()` 清理入口。
- [x] 重跑定向测试，预期通过。

**Acceptance:** 正常完成、EOS、max-token、重复插入和异常路径均无 slot/ref 泄漏；跨调用所需物理 KV slot 继续驻留。

**Commit:** `feat: persist completed request kv prefixes`

## Task 7: 接入 LLM.generate 跨调用命中与配置

**Files:**

- Create: `python/aios/llm/input.py`
- Modify: `python/aios/llm/llm.py`
- Modify: `python/aios/llm/__init__.py`
- Create: `tests/aios/test_llm_input.py`
- Create: `tests/aios/test_cross_generate_prefix.py`

**Interfaces:**

- `LLM.generate()` 接受 `list[str] | list[list[int]] | list[AgentPrompt]`，同一个 batch 不混用类型。
- 新配置：

  ```text
  enable_agent_prefix_cache: bool = False
  agent_cache_policy: "lru" | "agent_aware" = "lru"
  agent_cache_session_tau_seconds: float = 300.0
  ```

- 新 API：

  ```python
  def reset_prefix_cache(self) -> None: ...
  def prefix_cache_metrics(self) -> dict[str, int | float]: ...
  ```

- [x] 写失败测试：AgentPrompt 转成 CPU torch tensor且保留 contract；普通 prompt 产生 `agent_prompt=None`。
- [x] 写失败测试：混合 prompt 类型、数量不匹配的 sampling params、未知 policy 均 fail fast。
- [x] 使用两个连续 Scheduler 实例模拟两次 `generate()`：第一次完成后第二次 exact prompt 命中 `len(prompt)-1`，CacheManager 对象和 physical slot 相同。
- [x] 写失败测试：显式 reset 后第三次调用恢复 cold miss；metrics 记录 query/hit/miss/insert/evict。
- [x] 写失败测试：cache 开关关闭时相同输入两次仍然 cold，并且请求结束后 allocator 全部空闲。
- [x] 运行定向测试，确认红灯。
- [x] LLM 初始化一次持久 CacheManager；每次 generate 仅重建 request TableManager/Scheduler。
- [x] `Engine.reset_page_table()` 保留，明确它只清 request mapping；不要重建 CacheManager 或 Prefix Index。
- [x] LLM loop 使用 `try/except`，异常时 `scheduler.abort_all()` 后原样抛出。
- [x] 重跑全部 CPU 测试，预期通过。

**Acceptance:** 同一长期 LLM/CacheManager 的两个请求周期可真实复用同一组物理 KV slot；显式 reset 和 cache-off 均恢复 cold 行为。

**Commit:** `feat: reuse agent prefix kv across generate calls`

## Task 8: 文档、完整验证与 GPU 验收入口

**Files:**

- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-08-16-agent-aware-shared-prefix-cache-design.md`
- Modify: `docs/superpowers/plans/2026-08-16-agent-prefix-kv-execution.md`
- Create: `tests/aios/test_gpu_prefix_cache.py`

**Interfaces:** GPU test 仅在 `torch.cuda.is_available()` 且 FlashInfer 可导入、测试模型路径由 `AGENT_INFRA_TEST_MODEL` 提供时运行，否则带明确原因 skip。

- [x] README 添加 AgentPrompt + cache 配置、metrics、reset 的可运行示例，并更新状态表为真实能力。
- [x] 总纲记录实际文件边界、MVP page-size 限制和“普通 prompt 默认不共享”。
- [x] GPU 测试定义：cache off/LRU/agent-aware 三组 greedy token 完全一致；第二次调用 hit tokens 增加且 effective prefill 减少。
- [x] 运行完整 CPU 测试（95 passed，1 个 GPU 环境测试按条件 skip）：

  ```bash
  PYTHONPATH=python /opt/anaconda3/bin/python3 -m pytest tests/agent_infra tests/aios -q
  ```

- [x] 运行 smoke analyzer：

  ```bash
  PYTHONPATH=python /opt/anaconda3/bin/python3 -m agent_infra.trace_cli benchmark/traces/agent_prefix_smoke.jsonl --json
  ```

- [x] 运行真实源码编译（显式文件列表，排除 macOS `._*` metadata）。
- [x] 运行 `git diff --check`、`git status` 和逐项 plan/spec 对照。
- [x] 若存在 GPU/model 环境则运行 GPU test；否则报告未验证项，不能宣称 logits 端到端已通过。当前环境无 CUDA、FlashInfer 和 `AGENT_INFRA_TEST_MODEL`，测试明确 skip。

**Acceptance:** CPU control plane、物理 slot 生命周期、Scheduler miss-tail、跨请求命中、两种 eviction 与 reset 全部自动化通过；GPU 输出一致性有可执行入口并诚实记录当前环境状态。

**Commit:** `docs: document executable agent prefix cache`
