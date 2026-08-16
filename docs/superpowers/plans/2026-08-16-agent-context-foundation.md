# Agent Context Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立可在无 GPU 环境测试的 Agent 请求语义层和 trace 基线，为后续 Prefix KV 共享、隔离与淘汰策略提供稳定输入。

**Architecture:** 新增独立的 `agent_infra` 纯 Python 控制面包，使用不可变 token tuple 表达 prompt，不依赖 `torch`、Scheduler 或 CUDA。现有 `aios` 推理引擎保持不变；后续阶段通过 adapter 将 `AgentPrompt` 转换成 CPU tensor，并把 metadata 传入 Scheduler。这样可以先验证共享边界与实验口径，再触碰 KV 生命周期。

**Tech Stack:** Python 3.10+、标准库 `dataclasses`/`enum`/`json`/`argparse`、pytest（测试）、setuptools 自动包发现。

## Global Constraints

- 严格遵循 TDD：每个行为先写失败测试，确认失败原因正确，再写最小实现。
- 本阶段不修改 Attention、CUDA kernel、PageAllocator 或当前 CacheManager 行为。
- `AgentPrompt` 不持有 `torch.Tensor`；GPU/engine 类型只能出现在后续 adapter 层。
- span 使用左闭右开区间 `[start_token, end_token)`，必须连续覆盖整个 prompt。
- sharing scope 只能保持或收紧；同 rank domain 变化视为新的 barrier，不视为放宽。
- trace 和指标不得输出原始 prompt 文本，只使用 token IDs 和不含内容的 metadata。
- 每个任务完成后运行其定向测试；本批次结束运行完整 CPU 测试。

---

## Task 1: 修正长期设计文档的架构边界

**Files:**

- Modify: `docs/superpowers/specs/2026-08-16-agent-aware-shared-prefix-cache-design.md`

- [x] 将文档标题和项目描述改为 Agent Infra，并把现有 `aios` 明确标成 legacy inference adapter，而不是控制面包名。
- [x] 将 `AgentPrompt.token_ids` 从 `torch.Tensor` 改为 `tuple[int, ...]`，说明 adapter 负责 tensor 转换。
- [x] 将纯控制面模块位置改为 `python/agent_infra/`；保留需要接触 GPU 的模块位于 `python/aios/`。
- [x] 将文档状态改为“已批准，分阶段实现中”，更新适用基线为当前 `main`。
- [x] 审查文档中的 GPU 测试要求：GPU 测试仍保留为最终验收项，但不得阻塞本阶段 CPU contract 验收。

**Acceptance:** 长期设计和实现计划对包边界、token 表示、GPU 依赖的描述一致。

**Commit:** `docs: decouple agent control plane from inference engine`

## Task 2: 建立不可变 Agent Contract

**Files:**

- Create: `python/agent_infra/__init__.py`
- Create: `python/agent_infra/contracts.py`
- Create: `tests/agent_infra/test_contracts.py`

- [x] 写失败测试，断言 `ContextType` 和 `SharingScope` 的稳定字符串值。
- [x] 写失败测试，断言 `AgentMetadata`、`ContextSpan`、`AgentPrompt` 均不可变，且 prompt 使用 tuple 保存 token。
- [x] 运行：

  ```bash
  PYTHONPATH=python /opt/anaconda3/bin/python3 -m pytest tests/agent_infra/test_contracts.py -q
  ```

  预期：因 `agent_infra` 尚不存在而失败。

- [x] 最小实现以下 public contract：

  ```python
  class ContextType(str, Enum): ...
  class SharingScope(str, Enum): ...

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

- [x] 从 `agent_infra.__init__` 导出上述类型，并定义显式 `__all__`。
- [x] 重跑定向测试，预期全部通过。

**Acceptance:** 不安装或导入 `torch` 也能构造、比较和序列化 Agent 请求的基础数据。

**Commit:** `feat: add engine-neutral agent request contracts`

## Task 3: 实现 Prompt 与共享边界校验

**Files:**

- Create: `python/agent_infra/prompt.py`
- Modify: `python/agent_infra/__init__.py`
- Create: `tests/agent_infra/test_prompt.py`

- [x] 参数化写失败测试，覆盖：空 prompt、非法 token、无 span、首部缺口、中间缺口、重叠、越界、零长度 span、空 domain、scope 重新放宽。
- [x] 写失败测试，覆盖合法的 `GLOBAL → TOOLSET → SESSION`，以及相同 rank 下 `TOOLSET → REPOSITORY` 的 domain barrier。
- [x] 写失败测试，断言错误消息包含 `agent_id`、`session_id` 和 span index/位置。
- [x] 写失败测试，断言 `normalize_agent_prompt()` 将 priority clamp 到 `[-10, 10]`，但不修改原始对象。
- [x] 运行定向测试，确认失败来自缺少校验实现。
- [x] 实现：

  ```python
  class AgentPromptValidationError(ValueError): ...
  def validate_agent_prompt(prompt: AgentPrompt) -> None: ...
  def normalize_agent_prompt(prompt: AgentPrompt) -> AgentPrompt: ...
  def scope_rank(scope: SharingScope) -> int: ...
  def barrier_positions(prompt: AgentPrompt) -> tuple[int, ...]: ...
  ```

- [x] validator 按单次线性扫描完成所有校验，不在校验期间复制 token 内容。
- [x] 重跑定向测试，预期全部通过。

**Acceptance:** 所有非法 sharing 边界均可在进入 Scheduler/GPU 前被拒绝；合法 prompt 可生成确定性的 barrier 位置。

**Commit:** `feat: validate agent prompt sharing boundaries`

## Task 4: 定义 trace JSONL 与严格序列化

**Files:**

- Create: `python/agent_infra/trace.py`
- Modify: `python/agent_infra/__init__.py`
- Create: `tests/agent_infra/test_trace_io.py`

- [x] 写失败测试：`AgentPrompt → dict → AgentPrompt` round trip 后完全相等。
- [x] 写失败测试：多个 prompt 写入 JSONL 后按原顺序读回。
- [x] 写失败测试：未知 enum、缺字段、额外字段、非法 span 在 load 阶段 fail fast，并包含 JSONL 行号。
- [x] 运行定向测试，确认红灯。
- [x] 实现严格 codec：

  ```python
  def prompt_to_dict(prompt: AgentPrompt) -> dict[str, object]: ...
  def prompt_from_dict(value: Mapping[str, object]) -> AgentPrompt: ...
  def write_trace(path: Path, prompts: Iterable[AgentPrompt]) -> None: ...
  def read_trace(path: Path) -> tuple[AgentPrompt, ...]: ...
  ```

- [x] `prompt_from_dict` 调用 `normalize_agent_prompt`，拒绝 schema 漂移，不静默丢弃未知字段。
- [x] 重跑定向测试，预期全部通过。

**Acceptance:** benchmark 输入格式可版本控制、可 round trip、错误可定位，且不依赖推理引擎。

**Commit:** `feat: add validated agent trace jsonl format`

## Task 5: 实现 Prefix 复用潜力分析器

**Files:**

- Create: `python/agent_infra/analysis.py`
- Create: `python/agent_infra/trace_cli.py`
- Create: `tests/agent_infra/test_analysis.py`
- Create: `tests/agent_infra/test_trace_cli.py`
- Create: `benchmark/traces/agent_prefix_smoke.jsonl`

- [ ] 写失败测试，构造两步同 Session trace，断言 exact common prefix 被计入 `ideal_session_reuse_tokens`。
- [ ] 写失败测试，构造两个 Agent：相同 GLOBAL/TOOLSET prefix 可计入 `ideal_cross_agent_reuse_tokens`，SESSION/PRIVATE 尾部不可计入。
- [ ] 写失败测试，断言 token 相同但 sharing domain 不同不能跨 Agent 复用。
- [ ] 写失败测试，断言分析结果至少包含：

  ```text
  request_count
  query_tokens
  baseline_effective_prefill_tokens
  ideal_session_reuse_tokens
  ideal_cross_agent_reuse_tokens
  ```

- [ ] 写 CLI 失败测试，执行：

  ```bash
  PYTHONPATH=python /opt/anaconda3/bin/python3 -m agent_infra.trace_cli benchmark/traces/agent_prefix_smoke.jsonl --json
  ```

  并断言 stdout 是稳定 JSON。

- [ ] 实现 `longest_common_prefix()`、共享边界检查、`analyze_trace()` 和 CLI。
- [ ] 分析器只报告“理论可复用上界”，不得把它表述为真实 KV cache hit。
- [ ] 添加最小 smoke trace：两个 Agent 共享 system/tools，各自包含 session-private 尾部。
- [ ] 重跑分析器和 CLI 测试，预期全部通过。

**Acceptance:** 在尚未实现 Prefix Cache 时，项目已经能量化 Agent trace 的 baseline prefill 成本、Session 内复用潜力和跨 Agent 授权共享潜力。

**Commit:** `feat: analyze agent prefix reuse potential`

## Task 6: 更新阶段状态与完成 CPU 验收

**Files:**

- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-08-16-agent-aware-shared-prefix-cache-design.md`

- [ ] README 增加“当前实现进度”，标明已完成 Agent Contract/trace baseline，Prefix KV 尚未接入，避免把规划写成已实现能力。
- [ ] 总纲中勾勒下一批工作：engine adapter metadata propagation、PageAllocator 解耦、cache-off 回归测试。
- [ ] 运行完整 CPU 测试：

  ```bash
  PYTHONPATH=python /opt/anaconda3/bin/python3 -m pytest tests/agent_infra -q
  ```

- [ ] 运行 smoke trace：

  ```bash
  PYTHONPATH=python /opt/anaconda3/bin/python3 -m agent_infra.trace_cli benchmark/traces/agent_prefix_smoke.jsonl --json
  ```

- [ ] 检查包不依赖 GPU：

  ```bash
  PYTHONPATH=python /usr/bin/python3 -c "import agent_infra; print(agent_infra.AgentPrompt)"
  ```

- [ ] 检查只修改本计划范围内文件，未带入根工作区现有的用户改动。

**Acceptance:** 全部 CPU 测试通过；smoke trace 输出稳定指标；`agent_infra` 可在无 torch 的系统 Python 中导入；README 对已实现与规划的表述准确。

**Commit:** `docs: record agent context foundation milestone`

## 本批次完成后的下一步

下一批严格从 cache-off 路径开始：为 `LLM → PendingReq → Req` 增加可选 Agent metadata adapter，并建立 PageAllocator/Prefill admission 回归测试。只有 metadata 传递和现有行为基线稳定后，才进入内容寻址 Prefix Index。
