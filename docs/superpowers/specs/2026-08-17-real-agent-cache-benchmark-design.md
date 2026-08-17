# Real Coding Agent KV Cache Benchmark Design

## 1. 目标

本 Benchmark 用真实 Coding Agent 数据验证共享 Prefix KV Cache，而不是用随机 token 或手写的短 Prompt 证明功能。它需要回答四个问题：

1. 真实 Coding Agent 逐轮调用中，跨 `generate()` 的 Prefix KV 复用能减少多少实际 Prefill token？
2. 多个 Agent 共享相同 System Prompt 和 Tool Definitions 时，TTFT 能获得多少收益？
3. Tool Definition 顺序变化会造成多少 Prefix Cache Miss？
4. Prefix Cache 的查找和策略开销是否显著抵消 GPU Prefill 收益？

默认运行目标是单张 24 GB NVIDIA GPU 和 `Qwen/Qwen3-0.6B`。模型可以通过 `MODEL_PATH` 覆盖，数据构建始终使用实际运行模型的 tokenizer，避免离线 token IDs 与模型不匹配。

## 2. 非目标

第一版不评测代码修复正确率，不执行 SWE-bench Docker Harness，也不声称 Agent-aware 淘汰一定优于 LRU。第一版关注单进程、单 GPU、单个长期存活 `LLM` 实例中的 Prefix KV 执行收益。

第一版不实现非前缀 KV 融合、跨 GPU KV 传输、CPU/NVMe Offload 或 Tool Schema 的运行时自动重排。Benchmark 会构造稳定顺序和乱序负对照，但不会静默改变用户请求中的工具顺序。

## 3. 数据来源与可复现性

### 3.1 SWE-agent 真实轨迹

使用 SWE-agent 官方仓库中的 `marshmallow-code__marshmallow-1867.traj`。该文件记录了真实的 Coding Agent thought、action、observation 和环境状态，适合构造同一 Session 内逐轮增长的 Prompt。

- 仓库：`https://github.com/SWE-agent/SWE-agent.git`
- 固定提交：`3ea751c087f32b16e039a2233dd6eefecef325d5`
- 仓库内路径：`trajectories/demonstrations/replay__marshmallow-code__marshmallow-1867__default__t-0.20__p-0.95__c-2.00__install-1___install_from_source/marshmallow-code__marshmallow-1867.traj`
- 文件大小：`81519` bytes
- SHA-256：`8856076ec31832f20aefa7f0a2714e3ad6bc752f14815d94d2e852e50213a459`

下载器直接访问固定提交的 raw URL。下载后必须先校验大小和 SHA-256，再解析 JSON。校验失败时删除本次未完成的临时文件并退出，不允许把不确定内容写入数据缓存。

### 3.2 SWE-bench Verified 真实任务

使用 SWE-bench Verified 的 500 个真实 GitHub Issue。默认从不同仓库中确定性选择任务，使用 `instance_id`、`repo`、`base_commit`、`problem_statement` 和 `hints_text` 构造多 Agent 工作负载，不使用 gold patch 作为模型输入。

- 数据集：`SWE-bench/SWE-bench_Verified`
- 固定提交：`78f471bf655a3137b2e8a75af1501690ec009ec3`
- 文件：`data/test-00000-of-00001.parquet`
- 文件大小：`6304616` bytes
- SHA-256：`030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25`

默认只读取前述字段，并按照 `repo`、`instance_id` 排序后做跨仓库 round-robin 选择，避免下载数据的物理行顺序影响结果。Parquet 解析使用 `pyarrow`；一键脚本在缺少依赖时通过 `pip --target` 安装到 `.cache/agent-cache-benchmark/deps/`，再把该目录加入本次进程的 `PYTHONPATH`，不修改当前 Python 环境或推理引擎核心依赖。

### 3.3 本地缓存和来源清单

原始数据写入 `.cache/agent-cache-benchmark/raw/`，派生数据写入 `.cache/agent-cache-benchmark/derived/`。两个目录均加入 `.gitignore`，仓库只提交数据来源清单、下载器和构建逻辑。

每份派生工作负载包含 `provenance.json`，记录：

- 数据源 URL、提交和 SHA-256；
- 模型与 tokenizer 标识；
- 构建参数；
- 选中的 SWE-bench instance IDs；
- 公共 System、Tool 和动态上下文的 token 数；
- 工作负载文件自身的 SHA-256。

已有文件必须重新校验 SHA-256。`--refresh` 才允许重新下载，但固定提交和预期 SHA-256 不变。

## 4. 工作负载

### 4.1 `real` Profile

`real` Profile 直接把 SWE-agent 轨迹转换成逐轮 Prompt：

```text
固定 Coding Agent System Prompt
+ 固定 Coding Tool Definitions
+ SWE-bench issue / task instruction
+ 历史 thought、action、observation
+ 当前步骤请求
```

每个后续步骤包含之前步骤的完整历史，因此反映真实 Coding Agent 的上下文增长模式。轨迹字段原文保留，只做聊天模板渲染、长度限制和非法控制字符清理。

长度超过模型上限时只保留完整的最近步骤，不能从单个 action 或 observation 中间截断。System Prompt、Tool Definitions 和 Issue 必须始终保留。派生文件记录被移除的历史步骤数。

### 4.2 `amplified` Profile

`amplified` Profile 使用真实 SWE-bench Issue 构造 Planner、Explorer、Fixer、Reviewer 四个 Agent。它不是行为质量评测，而是基于真实任务的缓存压力回放。

四个 Agent 使用同一套公共前缀：

```text
公共 Coding Agent 操作规范
+ 公共安全与代码修改规则
+ 公共 shell / read_file / search / apply_patch / run_tests Tool Definitions
```

公共前缀之后追加 Agent role、真实仓库、真实 base commit、真实 problem statement 和阶段指令。公共 Tool Bundle 使用 OpenAI 风格 JSON Schema，字段按确定性 JSON 序列化，工具按照固定 registry rank 排序。

默认参数：

- `4` 个 Agent；
- `8` 个来自不同仓库的 SWE-bench Verified Issue；
- 每个 Agent 对每个任务执行 `2` 个步骤；
- 公共 System + Tool 目标长度为 `2048` token；
- 每次生成 `1` token 的 TTFT 模式；
- 另跑每次生成 `16` token 的短 Decode 模式；
- 总输入不超过 `min(model_max_length - output_tokens, 8192)` token。

公共前缀只使用真实 Coding Agent 操作规则和完整 Tool Schema 扩展，不重复无意义字符串。若原始内容不足目标长度，依次加入真实的仓库操作、补丁、测试、错误恢复和输出规范；达到目标后停止，不切断一个规则段或 Tool Schema。

### 4.3 `tool_order_negative` Profile

该 Profile 与 `amplified` 使用相同任务和工具，但根据 `agent_id` 对 Tool Definitions 做固定循环移位。System Prompt 保持相同，因此第一次工具顺序差异处之后不能继续命中。

它只作为负对照，用来量化不稳定 Tool 顺序带来的 Cache Miss，不进入默认加速比结论。输出必须同时报告各 Profile 的公共 token 数，防止因为输入长度不同造成误判。

### 4.4 Sharing Scope

派生 `AgentPrompt` 使用以下 span：

| 区域 | Context Type | Sharing Scope | Sharing Domain |
| --- | --- | --- | --- |
| 公共操作规范 | `SYSTEM` | `GLOBAL` | `swe-agent-system:v1` |
| 公共工具 | `TOOL_DEFINITION` | `TOOLSET` | Tool Bundle SHA-256 |
| 仓库和 Issue | `REPOSITORY_CONTEXT` | `REPOSITORY` | `repo:<owner/name>@<base_commit>` |
| Agent role | `SYSTEM` | `AGENT` | `agent:<agent_id>` |
| 历史交互 | 对应语义类型 | `SESSION` | `session:<session_id>` |

Span 按共享范围从宽到窄排列。Private 区域之后不得再出现可共享区域。

## 5. Benchmark 协议

### 5.1 公平对照

Benchmark 只加载一次模型，并在同一个长期存活的 `LLM` 实例上运行两种路径：

- `cache_off`：传入普通 token list，保持原有请求级 KV 生命周期；
- `cache_on_lru`：传入语义标注后的 `AgentPrompt`，启用共享 Prefix Cache 和 LRU。

两种路径使用完全相同的 token IDs、请求顺序、Sampling Parameters 和输出长度。`temperature=0`、`ignore_eos=True`，避免随机采样和提前 EOS 改变迭代次数。

模型加载、数据下载、tokenization 和首次 kernel 初始化不计入结果。正式测量前使用不属于工作负载的独立 Prompt 做两次 warm-up，并在每个测量边界执行 CUDA synchronize。

正式重复 `5` 轮，顺序为：

```text
off → on → on → off → off/on 交替补齐
```

每轮 `cache_on_lru` 开始前调用 `reset_prefix_cache()`，确保每轮都从冷 Prefix Cache 开始；但一轮内部允许逐请求累积缓存，这正是 Agent 工作流需要测量的行为。指标使用中位数，P95 从所有单请求样本计算。

### 5.2 TTFT

Agent 工作负载按请求串行回放，符合 Agent 等待一次模型响应后再执行工具的调用方式。TTFT 模式对每次 `generate()` 设置 `max_tokens=1`，因此一次调用的同步墙钟时间就是该请求从提交到首 token 可用的时间。

报告：

- TTFT P50；
- TTFT P95；
- 平均 TTFT；
- `cache_off_ttft / cache_on_ttft` 加速比。

该定义不冒充在线服务排队延迟，也不包含模型加载和网络延迟。

### 5.3 短 Decode

短 Decode 模式设置 `max_tokens=16`，报告完整工作负载墙钟时间、请求每秒和生成 token 每秒。该模式用于展示当 Decode 占比增加后 Prefix Cache 收益的变化。

### 5.4 Cache 指标

每轮通过 metrics snapshot 的前后差值计算：

- `prefix_cache_query_tokens`；
- `prefix_cache_hit_tokens`；
- `prefix_cache_miss_tokens`；
- `prefix_cache_cross_agent_hit_tokens`；
- `prefix_cache_insert_tokens`；
- `prefix_cache_evict_tokens`；
- `prefix_cache_lookup_seconds`；
- `prefix_cache_policy_seconds`。

定义：

```text
hit_ratio = hit_tokens / query_tokens
effective_prefill_reduction = 1 - on_miss_tokens / off_prompt_tokens
ttft_speedup = off_ttft_p50 / on_ttft_p50
end_to_end_speedup = off_total_seconds / on_total_seconds
policy_overhead_ratio = (lookup_seconds + policy_seconds) / on_total_seconds
```

完全命中仍重算最后一个 Prompt token，以产生 next-token logits；该 token 计入 miss，不能从结果中人为扣除。

## 6. 输出

一键入口为：

```bash
./benchmark/run_agent_cache_benchmark.sh
```

可覆盖参数：

```bash
MODEL_PATH=/models/Qwen3-0.6B \
PROFILE=amplified \
NUM_TASKS=8 \
REPETITIONS=5 \
./benchmark/run_agent_cache_benchmark.sh
```

脚本启动时检查 Python、NVIDIA GPU、PyTorch CUDA、FlashInfer 和模型可用性。缺少 GPU 或核心推理依赖时输出精确的安装/运行错误并退出，不回退到 CPU 假装完成性能测试。

终端输出一个紧凑表格，并写入：

```text
benchmark/results/agent-cache-<UTC timestamp>.json
```

JSON 包含环境、模型、数据 provenance、每轮原始样本和聚合指标。`benchmark/results/` 加入 `.gitignore`。

## 7. 代码边界

计划新增：

- `benchmark/agent_cache/sources.py`：固定来源、下载、大小与 SHA-256 校验；
- `benchmark/agent_cache/tools.py`：真实 Coding Tool Schemas 和确定性序列化；
- `benchmark/agent_cache/workload.py`：`real`、`amplified`、负对照 Profile 构建；
- `benchmark/agent_cache/runner.py`：公平回放、同步计时、metrics delta 和 JSON 输出；
- `benchmark/agent_cache/cli.py`：命令行入口；
- `benchmark/agent_cache/requirements.txt`：仅 Benchmark 数据处理依赖；
- `benchmark/run_agent_cache_benchmark.sh`：一键运行；
- `tests/benchmark/`：下载校验、数据转换、span、排序、指标和 CLI 测试。

下载和工作负载构建保持在 `benchmark/`，不让网络、Parquet 或数据集依赖进入 `python/agent_infra`。推理引擎只消费已构造的 `AgentPrompt`。

## 8. 错误处理

- 网络失败：保留已验证缓存；没有缓存则输出来源 URL 和失败原因。
- 下载中断：只写临时文件，校验通过后原子重命名。
- SHA-256 不一致：拒绝使用并报告 expected/actual hash。
- Parquet schema 不兼容：列出缺失字段并退出。
- tokenizer 无 chat template：使用 Benchmark 自带的明确文本协议，但仍记录 tokenizer 名称和协议版本。
- Prompt 超长：按完整历史步骤裁剪；公共前缀自身超限则退出并提示降低 `TARGET_PREFIX_TOKENS`。
- GPU OOM：记录运行参数并退出，不自动缩短 Prompt，因为自动缩短会改变对照条件。
- 输出文件已存在：使用带 UTC 时间和 workload hash 的新文件名，不覆盖已有结果。

## 9. 测试

CPU 测试不访问公网，使用测试目录中的小型真实格式 fixture 和本地 HTTP/file source：

- 正确文件通过大小和 SHA-256 校验；
- 截断或篡改文件被拒绝；
- SWE-agent trajectory 转换后每轮 Prompt 严格增长；
- Tool Bundle 序列化在不同 Python dict 插入顺序下保持相同；
- `amplified` 的四个 Agent 具有完全相同的公共 System + Tool token；
- 负对照只改变 Tool 顺序，不改变 Tool 内容集合；
- Span 完整覆盖且共享范围单调收紧；
- cache-off/on 的 token IDs 和 Sampling Parameters 完全相同；
- metrics 使用 snapshot delta，不受前一轮累计值影响；
- 聚合结果正确计算 P50、P95 和 speedup；
- CLI 在缺少 CUDA 时给出明确失败，不生成伪 Benchmark 结果。

GPU 验收使用真实下载数据和真实模型：

1. `real` Profile cache-off/on 输出首 token 一致；
2. `amplified` Profile 出现大于零的跨 Agent hit token；
3. cache-on 的实际 Prefill miss token 少于 cache-off；
4. 结果 JSON 包含完整 provenance 和所有原始轮次；
5. 性能数字只按实测报告，不在测试中硬编码必须达到的加速倍数。

## 10. 结果解释边界

默认 `amplified` Profile 有意放大公共 System 和 Tool Prefix，以便在单卡小模型上隔离 Prefill Cache 收益。报告必须同时展示 `real` Profile，且不能把 amplified 数字描述成所有 Coding Agent 工作负载的普遍收益。

如果真实 Profile 没有加速，仍然保留并报告结果。可能原因包括公共前缀太短、Decode 占比过高、页级管理开销、模型太小或请求数量不足。Benchmark 的目标是产生可复现证据，而不是保证某个预设加速比。
