# 《LLM 推理引擎优化》专项深挖 —— 答卷

> **状态说明（2026-08-20）**：这份答卷保留的是实现前的面试分析快照，正文中
> “没有 prefix caching / FP8 KV”的描述不再代表当前仓库状态。Prefix Cache
> 已落地；物理 FP8 E4M3 KV V1、真实 GPU 数据与边界见
> [FP8 KV Cache V1 README](../benchmark/FP8_KV_README.md)。这里不批量改写旧答案，
> 以免把历史分析脚本的 vLLM/fake-quant 数据和新的 AIOS 端到端数据混为一谈。

## 怎么读这份答卷

全文只有三种标记，含义严格区分：

| 标记 | 含义 | 纪律 |
|---|---|---|
| **[实测]** | 必须由 `interview/scripts/` 下某个脚本在真实 GPU 上跑出来的数字 | 正文里只写成引用块占位，**不填猜的值**。跑完 `merge_report.py` 生成 `RESULTS.md`，第一张表就是「题号 → 数字」，逐行对填 |
| **[估算]** | 由明确写出的假设做的算术推导 | 假设必须写在同一行，别人能复算 |
| **[代码]** | 本仓库 `aios` 的代码事实，附文件行号 | 点开就能验 |

`[实测]` 的行内格式统一如下，题号字符串与 `merge_report.py` 逐字一致，方便直接对填：

> **[实测]** 一 #1 prefill 峰值 MFU / decode 峰值 MFU ← `01_roofline.py`

**跑法**：

```bash
cd interview/scripts
./run_all.sh                                    # 小模型跑通全流程，约 20-40 分钟
MODEL=/models/Qwen2.5-7B-Instruct ./run_all.sh  # 换成真正上线的模型
SKIP_HEAVY=1 ./run_all.sh                       # 跳过 lm_eval(10) 和 needle(11)，省 1-2 小时
./run_all.sh 04 06                              # 只跑指定阶段
python interview/merge_report.py                # 汇总成 interview/RESULTS.md
```

环境变量：`MODEL` `BIG_MODEL` `MAX_BS` `DECODE_REQS` `LONG_PROMPT` `CTX_LEN` `SKIP_HEAVY`。
日志在 `interview/results/logs/`，结果 JSON 在 `interview/results/`，某阶段挂掉不影响其他阶段。

**原答卷写作时的边界**（细节见 [附录 A](#附录-a诚实清单本仓库还没有的东西)）：当时 `aios` 已实现 continuous batching、paged KV（`page_size=1`）、分桶 decode CUDA graph；尚未实现 chunked prefill、prefix caching 和 FP8 KV。凡是问到后三者的题，原文答的是设计与代价分析。当前状态以仓库根 README 和上方状态说明为准。

---

# 第一部分 · 10 道快问

### #1 prefill 和 decode 的 SM 占用率 / MFU 差多少，为什么？（送分）

**答**：prefill 的 MFU 通常是 decode 的十倍以上量级。

- **prefill**：一次前向处理 N 个 token（N 上千），每个线性层是 `[N, hidden] × [hidden, out]` 的大 GEMM，M 维足够填满 tensor core 的 tile，SM 全部有活干。MFU 常见 40%~70%。
- **decode**：一步只处理 `batch_size` 个 token，`M = bs`。bs=32 时 GEMM 退化成瘦长的 GEMV 形状，tile 数远小于 SM 数，大量 SM 空转；attention 那部分虽然能按 (batch × head × KV 分片) 铺开到多个 SM，但每个 SM 干的是「读一段 KV 做一次加权和」，是纯带宽活。MFU 常见 1%~5%。

**关键补一句**（这题真正想听的）：decode 的 MFU 低不是优化目标没达成，而是**指标选错了**。decode 是带宽受限，正确的效率指标是 **MBU**（实测带宽 / 峰值带宽）。一个 MFU 3% 但 MBU 85% 的 decode 已经接近硬件极限，再优化算子是白费力气。

> **[实测]** 一 #1 prefill 峰值 MFU / decode 峰值 MFU ← `01_roofline.py`
> **[实测]** 一 #1 decode 峰值 MBU（带宽利用率） ← `01_roofline.py`

---

### #2 continuous batching 和 static batching 的本质区别是什么？（送分）

**答**：**批的粒度不同**——static batching 的批粒度是「请求」，continuous batching 的批粒度是「迭代步」。

static batching：一批请求在准入时固定，直到批里**最后一个**请求生成完才整批退出。后果是三重浪费：
1. 短请求算完了还占着 slot 陪跑，输出长度被拉平到批内最大值（padding 浪费）；
2. 中途来的请求进不来，只能排队等整批结束（排队延迟 = 前一批的完整生成时间）；
3. KV 显存按批内最大长度占着不放。

continuous batching：**每一步前向都重新组批**，完成的请求当步就离开、资源当步就归还，等待的请求下一步就能进来。

**[代码]** `aios` 就是这个形状：`DecodeManager.schedule_next_batch()` 每次从 `running_reqs` 现场构造一个新 `Batch`（[decode.py:29-32](../python/aios/scheduler/decode.py#L29-L32)），`process_batch_output` 一发现请求结束就立刻 `remove_req` + `_free_req_resources` 把 page 和 table slot 还回去（[scheduler.py:130-135](../python/aios/scheduler/scheduler.py#L130-L135)），下一步的 `_can_admit` 马上就能看到这些空间（[prefill.py:33-45](../python/aios/scheduler/prefill.py#L33-L45)）。

**再深一层**：真正的收益不是「省掉了 padding」，而是**资源以 token 粒度归还**，所以运行集能一直保持满，decode 的 batch 能一直保持大——而 decode 每步都要把全部权重从 HBM 读一遍，batch 越大这次读取被摊薄得越狠。continuous batching 的本质是**提高权重读取的摊薄率**。

> **[实测]** 二 Q9 static batching -> continuous batching ← `03_throughput_ablation.py`
> **[实测]** 二 Q9 static batching 的输出 padding 浪费 ← `03_throughput_ablation.py`

---

### #3 算术强度（arithmetic intensity）的定义是什么？decode 阶段大概是多少？（常规）

**定义**：AI = 完成一次计算所需的 FLOPs ÷ 为此从 HBM 搬运的字节数，单位 FLOP/byte。注意分母是**片外访存**，不是总访存——L2/共享内存的命中不计入。

**decode 的值**，设参数量 P、batch B、权重 bf16：

```
FLOPs  ≈ 2·P·B                                （每个参数一次乘一次加，B 个 token）
Bytes  ≈ 2·P            （权重读一遍，与 B 无关）
        + 2·2·B·S·L·H_kv·d   （KV 读一遍，K 和 V，随 B 和上下文 S 线性增长）
```

权重主导时 **AI ≈ 2·P·B / 2·P = B**——也就是说 **decode 的算术强度数值上约等于 batch size**。bs=1 时 AI ≈ 1 FLOP/byte，bs=32 时 ≈ 30。

**[估算]** 这个「AI ≈ B」是最值得记住的结论，因为它直接推出两个判断：
- 想让 decode 进入计算受限区，H100 上需要 B ≈ 300（见 #4 的拐点）；
- 但 B 越大 KV 项越大，长上下文下分母的 KV 项会超过权重项，AI 就不再随 B 线性增长而是饱和。**所以「加大 batch」这条路有天花板，而且上下文越长天花板越低。**

prefill 的 AI ≈ 每个 chunk 的 token 数（同样的权重读取被 N 个 token 摊薄），N=2048 时就已经远在拐点右侧。

> **[实测]** 一 #3 decode 算术强度 AI（bs=1 / bs=max） ← `01_roofline.py`
> **[实测]** 一 #3 prefill 算术强度 AI（最长 chunk） ← `01_roofline.py`

---

### #4 decode 落在 roofline 的哪个区间？（送分）

**答**：**带宽受限区（memory-bound）**，在拐点左侧，而且离拐点很远。性能上限 = HBM 带宽 × AI，与算力峰值无关。

拐点（ridge point）= 算力峰值 ÷ 带宽峰值：

**[估算]** H100 SXM：990 TFLOP/s (bf16 dense) ÷ 3.35 TB/s ≈ **296 FLOP/byte**；A100 80G：312 ÷ 2.039 ≈ **153 FLOP/byte**。对照 #3 的 AI ≈ B：decode 要 B≈300（H100）才够到拐点，而实际服务里 B 通常 8~64 → **AI 比拐点低一个数量级**。

推论：任何「优化 decode 算子的 FLOPs」的努力收益都接近零；有收益的只有三类——**少读字节**（量化、GQA/MLA）、**一次读取多算几个 token**（投机解码）、**别让 GPU 空等**（CUDA graph、overlap）。

> **[实测]** 一 #4 roofline 拐点（实测 GEMM 上限 / 实测 HBM 带宽） ← `00_env_peak.py`
> **[实测]** 一 #4 实测 HBM 带宽 ← `00_env_peak.py`
> **[实测]** 一 #4 实测 bf16 GEMM 上限 ← `00_env_peak.py`

---

### #5 写出 KV cache 的显存公式。（送分）

```
bytes = 2 × num_layers × num_kv_heads × head_dim × seq_len × batch × sizeof(dtype)
        ↑ K 和 V
```

**[代码]** `aios` 的分配就是这个式子逐项落地：KV 池 shape 为 `(2, num_layers, num_pages, page_size, kv_heads, head_dim)`（[mha_pool.py:28-32](../python/aios/kvcache/mha_pool.py#L28-L32)），每页字节数算作 `2 * head_dim * num_kv_heads * itemsize * num_layers`（[engine.py:118-124](../python/aios/engine/engine.py#L118-L124)）。

**[估算]** 记一个锚点数字（Llama-3-8B 形状：32 层、8 个 KV head、head_dim 128、fp16）：

```
每层每 token = 2 × 8 × 128 × 2B = 4 KiB
每 token     = 4 KiB × 32 = 128 KiB
8K 上下文    = 8192 × 128 KiB = 1 GiB / 请求
```

**每 token 128 KiB、8K 上下文 1 GiB/请求**——这个锚点足够在白板上估算任何容量问题。fp8 减半到 64 KiB/token。若是 MHA（32 个 KV head，无 GQA）则 ×4 = 512 KiB/token。

容易漏的两项固定开销（面试时主动补上会显得账算得干净）：**[代码]** `aios` 额外多分配一页 dummy page 给 padding lane 用（`num_pages + 1`，[engine.py:59](../python/aios/engine/engine.py#L59)），并且 `page_table` 和 `token_pool` 各占 `(max_running_reqs+1) × aligned_max_seq_len × 4B`（[engine.py:64-68](../python/aios/engine/engine.py#L64-L68)、[table.py:12](../python/aios/scheduler/table.py#L12)）——**是两份，不是一份**，这在高并发下不可忽略，见二 Q5。

> **[实测]** 一 #5 KV 每 token 字节数（fp16 / fp8） ← `09_mem_accounting.py`

---

### #6 为什么 KV cache 随 batch 和 seqlen 增长，而权重不增长？（送分，但有深挖空间）

**答**：权重是**模型的静态函数**，与请求无关，所有请求、所有位置共享同一份只读副本，所以是 O(1)。KV 是**每 (请求, 位置, 层, head) 的状态**——它本质上是「这个 token 在这一层算出来的 K/V 的备忘录」，存在的唯一理由是避免重算，所以必然是 O(batch × seqlen)。

**深一层**（这句才是区分度）：这个不对称直接决定了 decode 的性能形态。回到 #3 的分母：权重项 `2P` 不随 B 增长，所以**权重的读取成本可以被 batch 摊薄**；KV 项 `4·B·S·L·H_kv·d` 随 B 线性增长，**完全无法摊薄**。于是：

- 短上下文 / 小 batch：权重项主导 → 加大 batch 收益巨大（AI ≈ B）；
- 长上下文 / 大 batch：KV 项主导 → 加大 batch 时 AI 趋于饱和，每 token 时延反而变差。

所以「KV 省一半 ⇒ 并发翻倍 ⇒ 吞吐翻倍」这条链在第二个箭头就断了（四 Q9 详述）。同时也解释了为什么业界在 KV 上使用了这么多手段（GQA → MQA → MLA → 量化 → 卸载/驱逐）：**这是唯一随负载增长的那一项**。

---

### #7 TTFT / TPOT 和吞吐是什么关系？（常规）

**答**：它们是**通过 batch size 和调度策略耦合的取舍关系**，不是同向指标。

- **TTFT**（首 token 时延）由排队时间 + prefill 时间决定 → 受 prefill 调度策略和准入策略支配；
- **TPOT**（每输出 token 时延）由 decode 每步时间决定 → 受 batch size、上下文长度、是否被 prefill 打断支配；
- **吞吐** = 并发 × (1/TPOT)，是饱和态的系统指标。

三对典型冲突：

| 动作 | 吞吐 | TTFT | TPOT |
|---|---|---|---|
| 加大 batch | ↑ | ↑（排队变长） | ↑（每步变慢） |
| prefill 优先 | ↑（GPU 不空转） | ↓ 好 | **↑↑ p99 爆掉**（见二 Q1） |
| chunked prefill | ≈ | ↑ 略差 | ↓↓ p99 好 |

**关键补充**：TTFT/TPOT 是**分位数**指标，吞吐是**均值**指标，二者不能直接换算。工程上真正该优化的是 **goodput**——「满足 SLO 前提下的吞吐」。一个 TPOT p99 超标 30% 的系统，哪怕吞吐数字翻倍，goodput 可能是零，因为超标的请求对业务等于失败。我在 `03_throughput_ablation.py` 里报的是 `goodput_tok_s` 而不是裸吞吐，就是这个原因。

---

### #8 GQA 对 KV cache 的影响是什么？能和量化叠加吗？（常规）

**答**：GQA 让 KV 的规模由 `num_kv_heads` 决定而不是 `num_qo_heads`，直接按 `num_qo_heads / num_kv_heads` 倍缩小 KV。32 个 Q head 共享 8 个 KV head → KV 减到 1/4；MQA（1 个 KV head）→ 1/32。

**能叠加，而且是乘性的**：GQA 减少的是 head 的**个数**，量化减少的是每个元素的**字节数**，两个维度正交。4× × 2× = **8×**。

**但必须补一个反直觉的点**（这题的深挖点）：GQA 会**削弱 fp8 KV 的加速收益**，虽然不影响它的容量收益。原因是 GQA 让每个 KV 元素被 G 个 query 复用，attention 部分的算术强度提高了 G 倍，attention 从带宽受限往计算受限方向移动。于是：
- **容量收益**（能塞多少并发）：full 8×，一分不少；
- **速度收益**（每步快多少）：被 GQA 吃掉一部分，因为 attention 本来就不那么带宽受限了。

**[代码]** GQA 还会改变走哪个 kernel：`aios` 用 `num_qo_heads // num_kv_heads >= 4` 决定 decode 是否走 tensor core 路径（[fi.py:223-225](../python/aios/attention/fi.py#L223-L225)）。所以「换了 GQA 比例」不只是显存问题，是**换 kernel**，性能要重测。

---

### #9 CUDA kernel launch 的 host 端开销大概是什么量级？（常规）

**答**：**单次 launch 的 host 成本在 µs 量级（约 2~10 µs，取决于是否走 PyTorch dispatch）**，其中驱动提交本身约 1~2 µs，其余是框架开销（dispatch、shape 推导、allocator）。CUDA graph replay 把整个图变成一次 launch，**每节点摊到约 0.3~0.5 µs**。

**[估算]** 为什么这对 decode 是致命的：一个 28 层模型，每层大约 rmsnorm / qkv proj / q-norm / k-norm / rope / store_kv / attention / o_proj / rmsnorm / gate_up / silu_mul / down ≈ 12 个 kernel，加上 embedding、final norm、lm_head，一步约 **340+ 个 kernel**。按 3 µs/launch → **约 1 ms 的 host 时间**。而 bs=1 的 decode 一步 device 时间也就 1 ms 上下 → **host launch 时间 ≈ device 时间，GPU 有一半时间在等 CPU 喂**。

这就是 CUDA graph 的全部理由：它不加速任何一个 kernel，它消除的是「CPU 逐个提交 340 次」这件事。判据是 `host_launch_to_device_ratio`：> 0.5 就该上 graph，< 0.1 上了也没用。

> **[实测]** 一 #9 单次 kernel launch 的 host 开销 ← `02_launch_overhead.py`
> **[实测]** 一 #9 graph replay 每节点开销 ← `02_launch_overhead.py`
> **[实测]** 一 #9 一个 decode step 的 kernel 数 / host launch 时间 ← `02_launch_overhead.py`
> **[实测]** 一 #9 host launch / device 时间比（decode bs=1 / bs=max） ← `02_launch_overhead.py`

---

### #10 FP8 的 E4M3 和 E5M2 有什么区别？KV cache 应该用哪个？（常规）

| | E4M3 | E5M2 |
|---|---|---|
| 位分配 | 1 符号 / 4 指数 / 3 尾数 | 1 符号 / 5 指数 / 2 尾数 |
| 最大值 | **448** (=1.75×2⁸) | **57344** (=1.75×2¹⁵) |
| 最小正规数 | 2⁻⁶ ≈ 0.0156 | 2⁻¹⁴ ≈ 6.1e-5 |
| 动态范围 | 约 2¹⁵ ≈ 4.5 个十进制数量级 | 约 2³⁰ ≈ 9 个数量级 |
| 有效位 | 4 位（含隐含位） | 3 位 |
| 最大相对误差 | 2⁻⁴ = **6.25%** | 2⁻³ = **12.5%** |
| 特殊值 | 无 Inf，仅 NaN | 有 Inf 和 NaN（IEEE 风格） |

**KV cache 用 E4M3**。理由要说到点子上：

1. **有 scale 之后，动态范围不再是约束条件**。我们本来就要给 KV 配 per-layer/per-head 的 scale 把数值搬进格式的窗口里，所以 E5M2 那 9 个数量级的范围是浪费的。
2. **真正的约束是尾数位**。误差由相对精度决定，E4M3 多一位有效位 → SNR 大约好 **6 dB**（一位 ≈ 6.02 dB）。
3. E5M2 的用途是**训练反向的梯度**——梯度的动态范围会横跨很多数量级且难以预先标定，那里范围比精度重要。推理的 KV 是前向激活，分布窄且可标定，精度比范围重要。

> **[实测]** 一 #10 E4M3 vs E5M2 在 KV 上的 SNR（K，per-head） ← `07_kv_distribution.py`
> 预期这一行会显示约 6 dB 的差距。**如果实测差距远大于 6 dB，说明 E5M2 那组发生了下溢/denormal 损失；如果远小于 6 dB，说明 E4M3 那组在 clip**——两种情况都要回去看 clip 率再下结论，不能只报 SNR。

---

# 第二部分 · 项目一：prefill-first 调度 + paged KV

### Q1 32 个请求正在 decode，此时来了一个 8K prompt，会发生什么？（暗坑）

**答：那一步会变成一个纯 prefill 的批，32 个正在 decode 的请求当步一个 token 都吐不出来，全部同时吃到一个等于整个 prefill 时长的 TPOT 尖峰。**

**[代码]** 这是 prefill-first 策略的直接后果，`aios` 里就是一个 `or`：

```python
batch = (self.prefill_manager.schedule_next_batch(self.prefill_budget)
         or self.decode_manager.schedule_next_batch())
```
（[scheduler.py:91-97](../python/aios/scheduler/scheduler.py#L91-L97)）

只要 pending 队列非空且能准入，prefill 就赢；`Batch.phase` 是单一字面量（[core.py:73-77](../python/aios/core.py#L73-L77)），一个批要么全 prefill 要么全 decode，**没有混合批这种表示**，所以 decode 只能等。

**[估算]** 8K prefill 在 A100/H100 上 7B 模型约 200~600 ms，decode 一步（bs=32）约 10~25 ms → **相当于连续丢掉 20~50 个 decode step**。

**坑在哪（三层，逐层都要说）**：

1. **爆的不是均值是分位数**。吞吐几乎不掉——GPU 一直在满负荷干活，prefill 还是最高效的那种活。掉的是 TPOT p99，而且是 **32 个请求同时**各吃一个尖峰，p99 一次性被打穿。**只看吞吐的监控完全看不到这次事故。**
2. **受害者和受益者是反的**。那个 8K 请求的 TTFT 非常好（它插队了），代价被 32 个无关请求平摊。这是一种「延迟不公平」，而且长 prompt 越多越严重，尾部会互相叠加。
3. **另一个失败模式是饿死，不是停顿**。**[代码]** 准入检查要求 `prompt_len + output_len + 在飞 token` 全部装得下才准入（[prefill.py:43-45](../python/aios/scheduler/prefill.py#L43-L45)），而 `aios` **没有抢占/换出路径**。所以 KV 不够时这个 8K 请求不是「慢」，是**一直等到有请求自然结束**——高负载下可能永远等不到，表现为个别长请求 TTFT 无界。

> **[实测]** 二 Q1 注入 8K prompt 造成的 decode 停顿 ← `05_prefill_stall.py`
> **[实测]** 二 Q1 = 相当于丢掉多少个 decode step ← `05_prefill_stall.py`
> **[实测]** 二 Q1 稳态 TPOT / 窗口内 TPOT p99 ← `05_prefill_stall.py`

---

### Q2 设计 chunked prefill，画出时间线。（常规）

**先声明：本仓库没有实现 chunked prefill**（[scheduler.py:40-45](../python/aios/scheduler/scheduler.py#L40-L45) 的类文档里把它列为「刻意推迟的简化」第 1 条）。下面是设计 + 落到本仓库需要改什么。

**核心思路**：把「一次 prefill 8192 token」拆成「每步 prefill C 个 token，同时带上全部 decode」，让每一步的时长都接近一个正常 decode step。

**时间线对比**（C=2048，32 个 decode 请求）：

```
prefill-first（现状）:
step:  |D|D|D|————————— P 8192 tok ——————————|D|D|D|
时长:   15 15 15 |<--------- 420 ms --------->| 15 15 15
                 ↑ 32 个请求在这 420ms 内产出 0 token，TPOT p99 = 435ms

chunked prefill（目标）:
step:  |D|D|D| P2048+D32 | P2048+D32 | P2048+D32 | P2048+D32 |D|D|
时长:   15 15 15    120        120         120         120     15 15
                 ↑ 每步都产出 32 个 decode token，TPOT p99 = 120ms（3.5x 改善）
                 ↑ 该长请求 TTFT 从 420ms 变成 480ms（4 步 × 120，付 +60ms）
```

**一步混合批内部的形状**：这一步的 q 长度是 varlen——正在 prefill 的请求 `q_len = 2048`，32 个 decode 请求各 `q_len = 1`，总 q = 2080；KV 长度各自是自己的 `device_len`。attention 必须用 varlen + causal，并且 prefilling 那个请求的 causal mask 要相对 `cached_len` 偏移（它这一 chunk 的第 0 个 token 能看见前面已缓存的 6144 个）。

**落到本仓库要改三处**：

1. **`Batch.phase` 要能表示混合批**——增加 `"mixed"`，或者干脆统一按 extend 走（decode 只是 `extend_len == 1` 的特例）。
2. **`PrefillManager` 要能吐出「半个请求」**：把 `Req.cached_len` 推进 C 而不是一次推到 `device_len`，未完成的请求留在一个 `chunking` 集合里，下一步继续；只有 `cached_len == len(prompt)` 时才转入 decode 的 running set。
3. **attention 侧几乎不用改**——这是好消息。**[代码]** `prepare_metadata` 已经有第三个分支专门处理「`q_len > 1` 且 `cached_len > 0`」的情形，单独 cumsum 出 `cu_seqlens_q`（[fi.py:189-194](../python/aios/attention/fi.py#L189-L194)），`Req.extend_len = device_len - cached_len` 本来就是「这一步要算多少 token」（[core.py:47-49](../python/aios/core.py#L47-L49)）。**kernel 路径是通的，缺的是调度器。**

**代价**：该长请求的 TTFT 变差（多了 chunk 数 × 每步的 decode 陪跑开销），而且 chunk 切小之后 prefill 的 GEMM 效率下降，总 prefill 计算时间会略微上升。这是拿 TTFT 换 TPOT p99 的显式交易。

> **[实测]** 二 Q2 chunked prefill 投影：TPOT p99 改善 ← `05_prefill_stall.py`
> **[实测]** 二 Q2 chunked prefill 代价：该长请求 TTFT 增加 ← `05_prefill_stall.py`
> 注意脚本里这两行是**投影（projection）**而不是端到端实测——因为本仓库还没实现 chunked prefill，脚本用「实测的混合步时长 × chunk 数」推出来的。`RESULTS.md` 里会标明。这个区别我在面试里会主动说。

---

### Q3 token budget 怎么决定 chunk 大小？（常规）

**上界由 SLO 定，下界由 GEMM 效率定，两边夹出一个区间。**

**上界**（TPOT 约束）：

```
一步混合批时长 ≈ C / prefill_吞吐 + decode_step时长
要求 ≤ TPOT_SLO
⟹ C ≤ (TPOT_SLO − decode_step) × prefill_吞吐
```
**[估算]** TPOT SLO=50ms、decode step=15ms、prefill 吞吐=20K token/s → C ≤ 0.035 × 20000 = **700 token**。

**下界**（效率约束）：C 太小则 prefill 的 `M` 维填不满 tensor core，MFU 下降，总 prefill 时间反而变长；同时 chunk 数变多 → 每个 chunk 都要重新读一遍全部权重和已有 KV，**总访存量随 chunk 数上升**。经验上 C ≥ 512。

所以典型取值 **512~2048**。而且它不该是常数：负载轻时（decode 批小）可以把 C 开大，负载重时收小。工业实现（vLLM 的 `max_num_batched_tokens`）就是一个总预算，decode 先占 `bs` 个名额，剩下的全给 prefill chunk——这样 chunk 大小自动随 decode 批大小反向调节，比固定 C 更好。

**必须指出的坑**：**[代码]** 本仓库的 `prefill_token_budget` **不是** chunk 大小，它只控制「一批准入几个完整请求」：

```python
if selected and scheduled_tokens + prompt_len > prefill_budget: break
if prompt_len > prefill_budget and selected: break
```
（[prefill.py:56-58](../python/aios/scheduler/prefill.py#L56-L58)）

两个条件都带 `and selected` / `if selected`，意思是**只有在已经选中了别的请求时才因为超预算而停手；一个单独的超大 prompt 依然会被整个准入**。所以调小 `--prefill-budget` **不能**缓解 Q1 的停顿——`05_prefill_stall.py` 的 B 组实验就是专门去证伪这一点的。**token budget ≠ chunking**，这是很容易在简历上写错的一句话。

---

### Q4 block_size=16 时，一个 100 token 的请求浪费多少？（暗坑）

**直接算**：`ceil(100/16) = 7` 个 block = 112 个 slot → 浪费 12 个 → **12%**。

**坑在于这个 12% 基本没有意义，有三处要修正**：

1. **浪费只发生在最后一个 block**，与请求长度无关而与 block_size 有关。均摊期望浪费 = `(block_size−1)/2 ÷ 平均长度` ≈ `7.5/100` = **7.5%**；请求越长占比越小（8K 请求只浪费 0.09%）。所以「block_size 的内部碎片」是个**只对短请求成立**的问题。
2. **decode 会把它填掉**。一个 100 token prompt 若要生成 400 token，最终占 500 token → 碎片摊到 1.5%。真正持续浪费的是「prompt 长、输出短」的请求。
3. **真正的代价不是这 12% 显存，而是它挡住了 prefix 共享**。半满的 block 不能被别的请求共享（要共享就得 CoW，见 Q8），所以 block_size 越大，prefix cache 的**共享粒度越粗**、命中率越低。这才是选 block_size 时真正在权衡的东西，而不是那点碎片。

**[代码] 本仓库的情况反过来**：`aios` 把 `page_size` 钉死在 1（[mha_pool.py:25](../python/aios/kvcache/mha_pool.py#L25) 的 assert、[fi.py:54](../python/aios/attention/fi.py#L54) 的 assert），所以：

| | page_size=1（aios） | block_size=16（vLLM 默认） |
|---|---|---|
| 内部碎片 | **0** | 平均 ~7.5%（短请求） |
| page table 大小 | ×16 | ×1 |
| 间接寻址频次 | 每 token 一次 | 每 16 token 一次 |
| 每次连续读 | 2 KiB（8×128×2B） | 32 KiB |
| CoW | 不需要（见 Q8） | 需要 |

`page_size=1` 是「用元数据开销换零碎片 + 零 CoW」的极端选择。它的账在 Q5 和 Q6 里付。

---

### Q5 1000 并发时 block table 占多少显存？（常规）

**公式**：`rows × ceil(max_seq_len / block_size) × sizeof(int32)`。

**[估算]** 1000 并发、32K 上下文、int32：

| 配置 | 每行条目 | 总量 |
|---|---|---|
| page_size=1 | 32768 | 1000 × 32768 × 4B = **125 MiB** |
| block_size=16 | 2048 | 1000 × 2048 × 4B = **7.8 MiB** |

**[代码] 但 `aios` 的真实账是这个数字的两倍**：`TableManager` 除了 `page_table` 还分配了一个同样 shape 的 `token_pool`（`torch.zeros_like(page_table)`，[table.py:12](../python/aios/scheduler/table.py#L12)），用来存 token id 以便下一步组 batch。所以 page_size=1、1000 并发、32K 上下文下是 **约 250 MiB**。

对照 KV 本体：**[估算]** 1000 并发 × 平均 2K 上下文 × 128 KiB/token = 250 GiB——显然 1000 并发在 32K 上下文下根本不可能，table 的 125 MiB 相比之下是 0.05% 量级。**所以结论是：block table 的显存本身不是问题**（这是这题的正确答案，别被 125 MiB 这个数吓到）。

**真正是问题的两件事**：
1. **它是按 `max_running_reqs × max_seq_len` 预分配的**，不管实际用多少。**[代码]** `aios` 还把 `max_seq_len` 上对齐到 32（[engine.py:52,158-159](../python/aios/engine/engine.py#L158-L159)）。这是纯固定开销，会直接吃掉四 Q9 里 fp8 省出来的额度。
2. **`page_size=1` 下每步要现场拼一个 indices 张量**：**[代码]** `torch.cat([page_table[req.table_idx, :req.device_len] for req in reqs])`（[fi.py:201-203](../python/aios/attention/fi.py#L201-L203)）——长度是**批内全部 token 数**（1000 并发 × 2K = 200 万个 int32 = 8 MB），**每一步都要重新拼一次**，而且是 Python 循环 + cat。这个 host 开销和这块临时显存才是 `page_size=1` 的真实账单，远比 table 本身重要。

> **[实测]** 二 Q5 page/block table 开销 @1000 并发（page_size=1 / 16） ← `09_mem_accounting.py`
> **[实测]** 二 Q5 block_size=16 的 table 占 KV 的比例 ← `09_mem_accounting.py`

---

### Q6 分散的 block 会不会破坏访存合并？vLLM 的 kernel 怎么解决？（致命）

**答：不会破坏合并。这题的陷阱是把「地址不连续」直接等同于「访存不合并」——这两件事的尺度差了三个数量级。**

**为什么不破坏**：合并（coalescing）是**warp 内 32 个线程的访问能否落进同一批 cache line** 这个尺度的事情，粒度是 32~128 字节。而 block 内部是完全连续的：一个 block_size=16 的 block 装着 `16 × n_kv_heads × head_dim × 2B`，**[估算]** = 16×8×128×2 = **32 KiB 连续内存**。warp 在这 32 KiB 内部的访问是完美合并的。block 之间地址跳跃，损失的是**跨 block 的 L2 局部性和硬件预取器的连续性猜测**，不是合并。一次 32 KiB 的连续读足够把 DRAM burst 打满，所以带宽利用率几乎不受影响。

即使 `page_size=1`（本仓库），每个「块」仍是 `8 × 128 × 2B = 2 KiB` 连续——依然远大于 128B 的 cache line。所以连 page_size=1 都不破坏合并，只是间接寻址的**频次**变高了。

**vLLM 的 paged attention kernel 具体做了什么**（五点，按重要性）：

1. **block table 常驻 GPU，索引在 kernel 内做**。kernel 外层循环 block，每个 block 只需一次 int32 加载算出物理基址，这一次整数加载被后面 32 KiB 的数据读取完全摊薄 → 间接寻址的开销约 1/8000，可忽略。
2. **一个 CTA 负责一个 (sequence, head, block 分片)**，gather 被摊到全部 SM 上并行发生，不存在「一个线程去追指针」的串行。
3. **layout 让 head_dim 在最内维连续**（NHD / HND），于是可以用 `float4/uint4` 做 128-bit 向量化加载 —— 每线程一条指令搬 16 字节，这是打满带宽的必要条件。**[代码]** `aios` 的 KV 池同样把 `head_dim` 放在最内维（[mha_pool.py:28-32](../python/aios/kvcache/mha_pool.py#L28-L32)），存 KV 的 triton kernel 也是按 `width = n_heads × head_dim` 一次性连续读写（[store.py:48-49](../python/aios/kernel/store.py#L48-L49)）。
4. **FlashAttention 式 online softmax**：KV 只流过一遍，不materialize 注意力矩阵 → 访存量是 O(S) 而不是 O(S²)，也不需要回头再读一次 KV。
5. **flash-decoding 的 KV 分片**：decode 时 batch 小、head 数有限，CTA 数不够填满 SM，于是把 KV 沿序列维切成多段并行算，各段各自维护 local max 和 sum，最后用 log-sum-exp 合并。**这才是 decode attention 真正的并行度来源**，也是为什么「地址分散」这件事完全不在瓶颈路径上。

**反过来说，真正会被 paged 破坏的是什么**（说出这个才算答透）：不是合并，是**大 tile 的 GEMM 化 attention**。如果想把 attention 写成 KV 连续的大矩阵乘（比如某些 fp8 tensor-core 路径要求 KV 在内存中连续且对齐），paged 布局就得先 gather 到连续缓冲区，那才是真代价。这也是为什么有些高性能 fp8 attention kernel 会要求 `page_size ≥ 16` 甚至 `≥ 64`——**约束来自 kernel 的 tile 形状，不是来自合并**。本仓库 `page_size=1` 就把自己排除在这类 kernel 之外了，这是它的隐性成本。

---

### Q7 prefix caching 的 block 共享 + 引用计数怎么设计？什么时候释放？（常规）

**先声明：本仓库没有实现**（[scheduler.py:40-45](../python/aios/scheduler/scheduler.py#L40-L45) 简化项第 2 条，`NaiveCacheManager` 是全 no-op —— [naive_manager.py](../python/aios/kvcache/naive_manager.py)）。**但接口已经按这个设计留好了**，**[代码]** `BaseCacheManager` 声明的正是 `match_prefix` / `lock_handle` / `insert_prefix` / `evict` / `size_info`，其中 `SizeInfo` 明确分成 `evictable_size` 和 `protected_size`（[kvcache/base.py:45-75](../python/aios/kvcache/base.py#L45-L75)）——这个二分就是下面整套设计的核心。

**数据结构：radix tree（前缀树），边上挂 token 序列，节点上挂 block id 列表。**

```
root
 └── "You are a helpful assistant."      [blocks 0-2]  ref=3, last_used=t7
      ├── "Summarize: ..."               [blocks 3-9]  ref=1, last_used=t7
      └── "Translate: ..."               [blocks 10-12] ref=0, last_used=t3  ← 可驱逐
```

**四个操作**：

1. **`match_prefix(tokens)`**：从 root 沿 token 逐段匹配，返回最长匹配前缀的 block 列表和长度。**只能匹配到 block 边界**（`page_size` 的整数倍），半个 block 不能共享。
2. **`lock_handle(handle)`**：把匹配路径上**所有节点**的 ref count +1（不只是叶子——祖先节点的 block 也在被这个请求使用）。加锁后这些 block 进入 `protected_size`，绝不能被驱逐。
3. **`insert_prefix(tokens, blocks)`**：请求结束时把它新算出来的 KV 插进树，供后来者复用。
4. **`evict(size)`**：从 `evictable`（ref=0）集合里按 **LRU + 叶子优先**驱逐。必须叶子优先，因为驱逐一个内部节点会让它所有子孙失效。

**释放时机——这是这题的考点，答案是「解锁 ≠ 释放」，分两个阶段**：

| 时刻 | 动作 | 为什么 |
|---|---|---|
| 请求结束 | ref−1；若归零，节点进入 evictable **LRU 队列，但 block 不归还 allocator** | 这些 KV 还有复用价值。立刻释放等于把 prefix cache 变成没有 cache |
| allocator 分不出页时 | 才从 evictable 队列按 LRU 驱逐，直到凑够需要的页数 | 惰性驱逐 = 在「留着可能命中」和「现在就要用」之间做延迟决策 |

**[代码]** 对照本仓库现在的行为：`process_batch_output` 一发现请求结束就 `_free_req_resources` → `cache_manager.free_req(req)` 立刻把页拼回 `free_slots`（[scheduler.py:130-135](../python/aios/scheduler/scheduler.py#L130-L135)、[cache.py:56-58,70-74](../python/aios/scheduler/cache.py#L56-L74)）——**这就是「立即释放」**，对没有 prefix cache 的实现是正确且最简的，但它是引入 prefix caching 时第一个要改掉的地方。

**两个必须主动提的实现细节**：

1. **哈希必须是链式的**：block 的 key 不能只是它自己那 16 个 token 的 hash，必须是 `hash(前缀所有 token)` 或 `hash(父 block hash + 本 block token)`。否则「不同前缀 + 相同 16 个 token」会误命中 —— 这是**静默的正确性 bug**，输出会看起来合理但用了错的 KV。
2. **`protected_size` 要参与准入判断**：被锁住的 block 不可驱逐，所以准入一个新请求时可用容量是 `total − protected`，不是 `total − used`。忘了这条会在高命中率场景下死锁（所有页都被锁住，谁也进不来，谁也出不去）。

---

### Q8 共享 block 需要 append 时怎么办？（Copy-on-Write）（常规）

**答**：写前先拷贝。完整流程：

```
请求 B 要往 block X 追加一个 token，而 X.refcount = 2（A 也在用）：
  1. 从 allocator 拿一个新 block Y
  2. 把 X 的内容整块拷到 Y（device-to-device，一次 memcpy）
  3. X.refcount −= 1
  4. B 的 block table 里指向 X 的那一项改成指向 Y
  5. 在 Y 里追加新 token 的 KV
  ⟹ A 继续看 X（内容没被动过），B 看 Y
```

**关键约束：只有「最后一个半满的 block」才可能需要 CoW。** 已经满的 block 永远不会再被写（KV 是 append-only，历史 token 的 K/V 算完就不变了），所以 CoW 的发生频率上界是**每个请求最多 1 次**，而且只在「共享前缀恰好停在 block 中间」时发生。这是 CoW 在这里代价可控的根本原因——和文件系统/内存管理里的 CoW 完全不是一个量级。

**[代码] 本仓库的情况：`page_size=1` 让 CoW 彻底消失。** 因为每个 page 只装一个 token，不存在「半满的 page」，所以任何被共享的 page 都是「已完成、永不再写」的；append 一定是分配一个全新的 page（[cache.py:40-54](../python/aios/scheduler/cache.py#L40-L54) 的 `allocate_paged` 就是按 `first_page/last_page` 差值只为新 token 申请）。

这给出了 `page_size` 的完整取舍图，正好把 Q4/Q5/Q6/Q8 串起来：

| page_size | 内部碎片 | table 开销 | 共享粒度 | CoW | 适配高性能 kernel |
|---|---|---|---|---|---|
| 1 | 0 | 最大（×16） | 最细（逐 token） | **不需要** | 差（tile 约束） |
| 16 | ~7.5% | 基准 | 16 token 对齐 | 需要，≤1 次/请求 | 好 |
| 64+ | ~30%（短请求） | 最小 | 粗，命中率下降 | 需要 | 最好 |

---

### Q9 把「吞吐提升 20×」拆解到每一项优化。（致命）

**先说一句必须先说的话：这个数字在没有声明 baseline 之前是无意义的，而且它极可能主要不是我三项优化的功劳。** 我在简历上写这个数字如果没带 baseline，那是我的问题。

**声明 baseline 需要六个要素**，缺一个这个倍数就不可复现：

1. 模型 + dtype（Qwen3-0.6B / bf16？7B？差别巨大）
2. GPU 型号和显存（决定拐点和能塞多大 batch）
3. 输入/输出长度分布（`bench.py` 默认是 `randint(32,1024)` 输入 / `randint(64,1024)` 输出 —— [bench.py:57-63](../benchmark/bench.py)）
4. 并发数与请求到达方式（离线一次性灌 256 条 vs 在线泊松到达）
5. **baseline 的实现**（HuggingFace `generate` 单请求串行？static batching？）
6. 指标定义（裸吞吐 or 满足 SLO 的 goodput）

**最坏情况的诚实版本**：如果 baseline 是「HF `generate`，batch=1，串行」，那 20× 里**绝大部分来自 batching 本身**，和 paged KV / CUDA graph 关系不大——因为串行 baseline 的 GPU 利用率本来就在个位数百分比。**用这个 baseline 报 20× 是在夸大自己的工作。**

**所以我的拆解方法是：固定同一个 workload，只换一个变量，测四个配置 + 一个容量指标**（`03_throughput_ablation.py` 就是干这个的）：

| # | 配置 | 隔离出的因子 | 预期量级 |
|---|---|---|---|
| a | 单请求串行（bs=1） | —（基线 0） | 1× |
| b | static batching | 纯批处理收益 | 大 |
| c | continuous batching | 调度收益（去掉 padding + 资源即时归还） | 中 |
| d | c + CUDA graph | 去掉 host launch 开销 | 小而稳定 |
| e | paged KV vs 按 max_seq_len 预留 | **容量**收益（不是速度） | 中 |

> **[实测]** 二 Q9 单请求串行 -> continuous batching ← `03_throughput_ablation.py`
> **[实测]** 二 Q9 static batching -> continuous batching ← `03_throughput_ablation.py`
> **[实测]** 二 Q9 + CUDA graph（同一 workload） ← `03_throughput_ablation.py`
> **[实测]** 二 Q9 paged KV 的容量增益（vs 按 max_seq_len 预留） ← `03_throughput_ablation.py`
> **[实测]** 二 Q9 static batching 的输出 padding 浪费 ← `03_throughput_ablation.py`

**还必须说清楚：这些因子不能简单相乘，会重复计数。** 三个具体的耦合：

1. **paged KV 的容量收益和 continuous batching 的调度收益重叠**。paged 让你能开更大的批，而「更大的批」正是 continuous batching 那一项收益的来源。分开报「容量倍数」和「同容量下的调度倍数」，不要相乘。
2. **CUDA graph 的收益随 batch 增大而缩小**。graph 省的是固定的 host 时间（约 1 ms/步），batch 越大 device 时间越长，这 1ms 占比越小。所以「小 batch 下 graph 给 1.8×」和「大 batch 下 continuous batching 给 3×」不能乘。
3. **容量收益不等于吞吐收益**，效率 < 1（四 Q9 有实测）。

**我会怎么报**：「在 <模型/GPU/长度分布/并发> 下，相对 static batching 的 baseline，continuous batching 带来 X×，再叠加 decode CUDA graph 带来 Y×，合计 Z×；同时 paged KV 使可容纳并发提高 W×。相对单请求串行的总倍数是 N×，其中大部分来自批处理本身。」——**把 baseline 和归因一起给出去，而不是给一个 20×。**

---

# 第三部分 · 项目二：分桶 CUDA graph 捕获 / 重放

### Q1 capture / instantiate / launch 分别对应什么 API？（送分）

三个阶段，PyTorch 把中间一步藏起来了：

| 阶段 | CUDA Runtime API | PyTorch |
|---|---|---|
| **capture** | `cudaStreamBeginCapture` / `cudaStreamEndCapture` → 得到 `cudaGraph_t`（拓扑，未可执行） | `with torch.cuda.graph(g, pool=..., stream=...)` 的进入/退出 |
| **instantiate** | `cudaGraphInstantiate` → `cudaGraphExec_t`（可执行体，此时才做资源绑定/参数固化） | 同上，退出 `with` 时自动做 |
| **launch** | `cudaGraphLaunch(exec, stream)` | `g.replay()` |

**[代码]** `aios` 的捕获现场（[graph.py:122-136](../python/aios/engine/graph.py#L122-L136)）：

```python
pool = None
for bs in sorted(self.graph_bs_list, reverse=True):      # ← 从大到小捕获
    graph = torch.cuda.CUDAGraph()
    ...
    with get_global_ctx().forward_batch(batch):
        self.buffer.logits[:bs] = model.forward()          # ← 预热，在捕获之外
        with torch.cuda.graph(graph, pool=pool, stream=self.stream):
            self.buffer.logits[:bs] = model.forward()      # ← 真正被捕获的那一次
    if pool is None:
        pool = graph.pool()                                # ← 首个（最大的）图的池被后续复用
    self.graph_map[bs] = graph
```

**三个细节值得主动说**，因为它们是「照抄 API 能跑」和「知道为什么」的分界：

1. **捕获前必须先跑一次一样的前向**（第 131 行那次不在 `with` 里）。理由：cuBLAS/cuDNN 的 handle 与 workspace 惰性初始化、算子 autotune、allocator 首次扩容——这些第一次执行才发生的事情如果落在捕获里，要么直接失败（捕获期不允许 `cudaMalloc`），要么把一次性的初始化 kernel 固化进图。
2. **必须在非默认流上捕获**（`stream=self.stream`）。默认流有隐式同步语义，无法捕获。**[代码]** `aios` 在 Engine 构造时就把整个引擎切到自建流上（[engine.py:36-37](../python/aios/engine/engine.py#L36-L37)），并在 `forward_batch` 里 assert 当前流就是它（[engine.py:136](../python/aios/engine/engine.py#L136)）。
3. **还有第四个 API 家族容易被忽略**：`cudaGraphExecUpdate` / `cudaGraphExecKernelNodeSetParams`，可以在不重新 instantiate 的情况下改节点参数。用不上是因为我们用「固定地址 + 改内容」的方式解决了变化量（见 Q3、六(3)），这比更新图参数简单得多。

---

### Q2 捕获期为什么不能做 host-device 同步？`.item()` 会怎样？（致命）

**根因一句话：捕获期 kernel 并没有真的执行，只是被记录下来。** `cudaStreamBeginCapture` 之后，往这条流上提交的操作全部被拦下来变成图的节点，**不产生任何结果**。所以任何要求 host 读到 device 结果的操作，等的是一件永远不会在这条流上发生的事——CUDA 直接把它判为非法，返回 `cudaErrorStreamCaptureUnsupported` / `cudaErrorStreamCaptureInvalidated`。

**`.item()` 具体会怎样**：它隐含「D2H 拷贝 + 同步等待」，于是

1. 当场抛错（PyTorch 表现为 `RuntimeError`，信息里带 "operation not permitted during stream capture" 或 "captured graph is invalidated"）；
2. **更麻烦的是它会污染这条流的捕获状态**。流进入 `invalidated` 状态后，后续所有捕获操作都失败，直到 `cudaStreamEndCapture` 把这个坏图收回来。所以「捕获失败」往往不是失败一次，而是**整个 CUDA context 后面全是错**——这也是我为什么把 `06_graph_capture_pitfalls.py` 的每个用例都 fork 到独立子进程去跑（[06:374-386](scripts/06_graph_capture_pitfalls.py)），否则一个用例挂掉会带崩后面十一个。

**因此捕获期的禁区清单**：

| 禁止 | 为什么 |
|---|---|
| `.item()` / `.cpu()` / `.tolist()` / `float(t)` | D2H + 同步 |
| `if tensor > 0:` / `while not converged:` | Python 分支要读 device 值 → 隐含同步；而且**控制流不可能被记录进图**，图是静态 DAG |
| `torch.cuda.synchronize()` / `event.synchronize()` | 显式同步 |
| `nonzero()` / `unique()` / `masked_select()` | 输出 shape 数据相关，PyTorch 内部要同步才能定 shape |
| 原生 `cudaMalloc` / 非捕获流上的分配 | 捕获期不允许，必须走图专属内存池 |
| 依赖 host 变量决定 shape/grid | host 值在 replay 时不会重新读 |

> **[实测]** 三 Q9 采样能否进 graph（softmax+topk+multinomial） ← `06_graph_capture_pitfalls.py`
> **[实测]** 三 Q9 graph 内 RNG 每次 replay 是否变化 ← `06_graph_capture_pitfalls.py`
> `06` 里 `item_in_capture` / `bool_branch` / `sync_in_capture` 三个用例的期望值就是 **FAIL**（[06:340-353](scripts/06_graph_capture_pitfalls.py)）。脚本会把「期望」和「实测」并排打出来，实测和期望不一致时打 `!! DIFFERS FROM EXPECTATION` —— **我要的是被证伪的机会，不是确认偏误。**

---

### Q3 KV 长度是动态的，怎么和静态 shape / 静态地址共存？（致命）

**核心答案一句话：CUDA graph 固定的是「kernel 集合 + launch 参数 + 指针」，它不固定「指针指向的内容」。所以一切会变的东西都必须编码成固定地址缓冲区里的内容。**

三层落实：

**第一层：长度变成数据，而不是参数。**
attention kernel 不能从 host 的 `int seq_len` 拿长度，必须从一个常驻 device 张量里读；kernel 按「捕获时的 max_seq_len」编译，用 mask/循环上界处理短序列。**[代码]** `aios` 在 `init_capture_graph` 时一次性分配好这些常驻缓冲区（[fi.py:215-221](../python/aios/attention/fi.py#L215-L221) → [utils.py:14-25](../python/aios/attention/utils.py#L14-L25)）：

```python
seq_lens     = torch.ones (max_bs,)                 # 每个 lane 的 KV 长度
positions    = torch.zeros(max_bs,)                 # RoPE 位置
cu_seqlens_k = torch.arange(max_bs+1,)              # KV 前缀和
cu_seqlens_q = torch.arange(max_bs+1,)              # Q 前缀和
page_table   = torch.zeros(max_bs, max_seq_len)     # block table，随后 .view(-1) 拉平
```

**第二层：kernel 拿到的必须是这些缓冲区的地址，而不是每步新建的张量。**
**[代码]** 这就是 `CUDAGraphBatchDecodeWithPagedKVCacheWrapper` 要在**构造时**就吃下 `indptr_buffer` / `indices_buffer` / `last_page_len_buffer` 的原因（[fi.py:233-240](../python/aios/attention/fi.py#L233-L240)）——FlashInfer 需要在捕获前就知道这些指针，才能把它们固化进图。replay 前 `prepare_for_replay` 重新 plan 到**同一批缓冲区**里（[fi.py:250-255](../python/aios/attention/fi.py#L250-L255)）。

**第三层：padding lane 必须指向合法内存，而不是被跳过。**
图里所有 lane 都会执行，没法「只算前 bs 个」。**[代码]** `aios` 的办法是给 dummy 请求一个专属 table 行和专属 page：`dummy_req.table_idx = max_running_reqs`、`dummy_page = num_pages`，并且 `page_table` 多分配一行、KV 池多分配一页，然后 `page_table[dummy].fill_(dummy_page)`（[engine.py:59,64-68,74-83,100-102](../python/aios/engine/engine.py#L100-L102)）。dummy 的 `device_len=1`，所以它读一个 token 的 KV 就完事——**开销近似为零，且绝不碰真实请求的显存**。

**必须补的一个坑（这是 Q3 真正的难点）**：**plan 本身也依赖长度。** FlashInfer 的 `plan()` 会根据各请求长度决定「怎么切分 KV、启多少个 CTA、每个 CTA 负责哪段」——**这是 grid 配置，而 grid 是被图固化的**。所以 graph 模式下的 plan 不能自由改 grid，它只能把调度结果写进那个固定的 int workspace，用一个**对所有 ≤ max_seq_len 都合法的 launch 配置**。这就是为什么 graph 版 wrapper 和普通 wrapper 是两个类、而且 graph 版必须预先绑定 buffer。**[代码]** `aios` 还把 int workspace 在两个 wrapper 间共享以避免重复分配（[fi.py:93-96](../python/aios/attention/fi.py#L93-L96)、[fi.py:242](../python/aios/attention/fi.py#L242)）。

一句话总结这题：**动态的东西有三种去处——变成缓冲区内容（长度、位置、索引）、变成分桶（batch size）、留在图外（plan、采样、调度）。没有第四种。**

---

### Q4 replay 前的 `copy_` 是不是把 launch 省下的又抵消了？什么在图内什么在图外？（暗坑）

**答：不抵消，量级差约两个数量级。**

**[代码]** `aios` 每步 replay 前只有 **3 个 H2D copy**（[graph.py:43-47](../python/aios/engine/graph.py#L43-L47)）：

```python
def copy_from(self, batch):
    self.input_ids[s].copy_(batch.input_ids)
    self.out_loc[s].copy_(batch.out_loc)
    self.positions[s].copy_(batch.positions)
```

**[估算]** 每个 copy 的数据量是 `bs × 4B`（bs=256 也只有 1 KiB），成本 = 3 次 launch + 3 次异步 pinned 拷贝 ≈ **几 µs host 时间**。对照 #9 里省掉的 340 次 launch ≈ **1 ms host 时间**。**比例约 1:100。**

而且这里有个反直觉的点值得说：**这 3 个 copy 不是 graph 的「代价」，而是 graph 得以成立的「机制」**。正是因为把变化量写进固定地址，图才能保持地址稳定。`06_graph_capture_pitfalls.py` 里那条 note 就是这么写的：*"3 H2D copies replace ~hundreds of kernel launches; the copies are also what lets the graph itself stay address-stable"*（[06:335-336](scripts/06_graph_capture_pitfalls.py)）。

**图内 / 图外的划分**（`aios` 实际情况）：

| 图内（被捕获） | 图外（每步 host 侧重做） |
|---|---|
| embedding | 调度：选批、选桶、padding（[scheduler.py:91-104](../python/aios/scheduler/scheduler.py#L91-L104)） |
| 每层 rmsnorm / qkv proj / q-k norm / rope | page 分配 + 写 page_table（[cache.py:40-54](../python/aios/scheduler/cache.py#L40-L54)） |
| `store_kv`（写 KV cache 的 triton kernel） | `positions` / `input_mapping` / `write_mapping` 的构造（[scheduler.py:172-210](../python/aios/scheduler/scheduler.py#L172-L210)） |
| attention `wrapper.run` | `prepare_metadata` + FlashInfer `plan`（[fi.py:178-213](../python/aios/attention/fi.py#L178-L213)、[fi.py:250-255](../python/aios/attention/fi.py#L250-L255)） |
| o_proj / mlp / final norm / lm_head | **3 个 `copy_`** |
| 写入 `buffer.logits[:bs]` | **采样**（`sampler.sample`，[engine.py:149](../python/aios/engine/engine.py#L149)） |
| | next_tokens 的 D2H + EOS 判断（[scheduler.py:127-135](../python/aios/scheduler/scheduler.py#L127-L135)） |

**由此得出一条重要判断**（也是五 Q4 的伏笔）：图外那一列**不会因为上了 CUDA graph 而变快**。metadata 构造里有 Python 循环、`torch.cat` 拼 indices、还有一次同步的 `.to("cpu")`。**CUDA graph 消灭的是 launch 开销，不是 host 开销**——所以上了 graph 之后瓶颈往往从「launch-bound」变成「host-metadata-bound」，而不是直接变成「bandwidth-bound」。

> **[实测]** 三 Q4 每 step 3 个 H2D copy 的 host 成本 ← `06_graph_capture_pitfalls.py`
> **[实测]** 三 Q4 graph replay 后 decode step 的 launch 调用数 ← `02_launch_overhead.py`

---

### Q5 分桶策略是什么？（常规）

**[代码]** `aios` 的默认桶列表（[graph.py:50-62](../python/aios/engine/graph.py#L50-L62)）：

```python
if cuda_graph_max_bs is None:
    cuda_graph_max_bs = 256 if free_memory_gb > 80 else 160
return [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
# → [1, 2, 4, 8, 16, 24, 32, 40, ..., 256]
```

**三条设计原则**：

1. **小 batch 处密、大 batch 处疏**（1,2,4 逐个，之后步长 8）。因为 padding 的**相对**浪费 = `(桶−bs)/桶`，bs 小时分母小、相对浪费大；同时 graph 的收益在小 batch 处最大（device 时间短，host 占比高）。两个理由都指向「小 batch 要密」。
2. **上限随显存决定**（>80GB 用 256，否则 160），并且被 `max_running_reqs` 再夹一次（[llm.py:43-46](../python/aios/llm/llm.py#L43-L46)）——**捕获比运行时能达到的批还大的桶是纯浪费显存**。
3. **从大到小捕获**（`sorted(..., reverse=True)`，[graph.py:123](../python/aios/engine/graph.py#L123)）。**这条是实现要点，不是风格问题**：第一个图的私有内存池要容纳最大 batch 的中间激活，先捕获最大的，后面所有桶都能复用这个池（`pool=graph.pool()`）。反过来先捕获小的，池会不够大，后面要么扩容要么每个桶各占一份池。

**成本模型**（桶数 = K）：
- 捕获时间 ≈ K × 单桶捕获时间（线性，直接体现为**启动时间**变长）；
- 显存 ≈ 每图的 exec 结构（几十~几百 KB）× K + **一份**共享池（由最大桶决定）+ 静态输入输出缓冲区（由最大桶决定）。

**所以桶数只线性影响 exec 结构那一小项，显存大头由 max_bs 单独决定**——这个区分很重要，见 Q7。

> **[实测]** 三 Q5 aios 默认桶列表 ← `04_graph_buckets.py`
> `04` 会跑四种预设（`aios` / `pow2` / `coarse` / `dense`，[04:43,79](scripts/04_graph_buckets.py)）横向对比捕获耗时、显存、padding 浪费。

---

### Q6 bs=17 落到 32 的桶（本仓库是 24），padding 浪费值得吗 vs launch 节省？（暗坑）

**先纠正桶**：按 `[1,2,4,8,16,24,32,...]`，bs=17 落到 **24**，不是 32（[graph.py:62,143](../python/aios/engine/graph.py#L143)）。padding 浪费 = `(24−17)/24` = **29% 的 FLOPs**。

**答：值得，而且这 29% 里绝大部分根本不会变成时间。三个理由。**

1. **decode 是带宽受限的，权重读取与 bs 无关。** 那 29% 只作用在「per-token 的那部分工作」上——而每步最大的一笔访存（把全部权重从 HBM 读一遍）是 7 个 dummy lane 完全不影响的。所以 **29% 的 FLOP 浪费只翻译成远小于 29% 的时间损失**。
2. **dummy lane 的 attention 开销近似为零。** **[代码]** `aios` 的 dummy req `device_len=1` 且指向 dummy page（[engine.py:74-83](../python/aios/engine/engine.py#L74-L83)），它的 KV 读取是 1 个 token，而真实请求可能是几千个。**如果 padding 用的是「长序列」，这题的答案就会反过来**——所以「用什么去 padding」比「padding 多少个」重要得多。这是我认为这题真正的考点。
3. **launch 节省是固定的 ~1 ms（#9），与 bs 无关。** 只要 device 时间没超过 1 ms 太多，graph 就是净赚。

**但要说清楚边界条件——什么时候不值得**：
- **bs 很大时**：device 时间长，1ms 的 host 节省占比变小；同时 padding 的**绝对** FLOP 浪费变大。这就是桶列表要有上限、超过上限走 eager 的原因（[graph.py:138-139](../python/aios/engine/graph.py#L138-L139) 的 `can_use_cuda_graph`）。
- **流量恰好卡在桶的上沿时**（比如稳定在 bs=17）：29% 的浪费是**持续**的。这种情况该做的是**按实际流量调桶列表**（`cuda_graph_bs` 支持显式传入，[llm.py:38-42](../python/aios/llm/llm.py#L38-L42)），而不是接受浪费。所以线上应该统计 batch size 的直方图去反推桶列表——这是一个可以做但本仓库没做的事。

> **[实测]** 三 Q6 bs=17 落到的桶 / FLOP 浪费 / 实际时间损失 ← `04_graph_buckets.py`
> 这一行会把「29% 的 FLOP 浪费」和「graph_p50_ms vs eager_p50_ms」并排给出。**我预期时间损失显著小于 29%，但这正是必须实测的地方**——如果实测时间损失接近 29%，说明我对 decode 带宽受限的判断在这个模型上不成立。
> **[实测]** 三 Q6 CUDA graph 最大加速（某 bs） ← `04_graph_buckets.py`

---

### Q7 每个桶的显存开销 vs KV cache，怎么权衡？（常规）

**先把账拆对——这是这题的关键，很多人只算「图结构」那一项，而它恰好是最小的一项。**

**[代码]** `aios` 捕获相关的显存有四笔：

| # | 项 | 大小 | 随什么增长 |
|---|---|---|---|
| 1 | **`logits` 静态缓冲区** | `max_bs × vocab_size × 4B`（fp32） | **max_bs** |
| 2 | 捕获用 `page_table` | `max_bs × max_seq_len × 4B` | max_bs × 上下文 |
| 3 | 共享内存池（中间激活） | 由最大桶的前向决定 | max_bs |
| 4 | 每图的 exec 结构 | 几十~几百 KB | **桶数 K** |

（1 出自 [graph.py:34](../python/aios/engine/graph.py#L34)，2 出自 [utils.py:21-23](../python/aios/attention/utils.py#L21-L23)，3 出自 [graph.py:132-135](../python/aios/engine/graph.py#L132-L135)，4 是 CUDA 侧结构）

**[估算]** max_bs=256、vocab=151936（Qwen 系）、max_seq_len=32768：

```
logits:      256 × 151936 × 4B = 155 MiB   ← 最大的一笔！
page_table:  256 × 32768  × 4B =  32 MiB
exec 结构:   35 个桶 × ~100 KB ≈ 3.5 MiB   ← 最小的一笔
```

**结论：显存大头是 `max_bs`（尤其是 fp32 的 logits 缓冲区），不是桶数。** 155 MiB 的 logits 缓冲区换算成 KV：**[估算]** 按 128 KiB/token，= 1240 个 token 的 KV ≈ **一个请求的一小段上下文**。所以：

- **要省显存，先降 `max_bs` 或把 logits 存成 bf16（省一半 = 77 MiB），而不是删桶**；删桶只省几 MB 却损失覆盖率，是错误的优化方向。
- **桶数的真实代价是启动时间**，不是显存。

**权衡的判据**：把捕获显存换算成 KV token 数，再对比它能多带来的并发。如果 155 MiB 换来的是「decode 批从 160 提到 256」，而 256 的批在你的流量里从来不出现，那这 155 MiB 是纯亏——**capture 的显存是无条件预付的，而收益是有条件的**。

> **[实测]** 三 Q7 捕获显存总量 / 每桶（aios 预设） ← `04_graph_buckets.py`
> **[实测]** 三 Q7 捕获耗时（aios 预设 / dense 预设） ← `04_graph_buckets.py`
> **[实测]** 三 Q7 捕获显存换算成 KV tokens ← `04_graph_buckets.py`
> **[实测]** 五 Q3 graph 静态显存 eager vs graph 配置下的引擎占用差 ← `09_mem_accounting.py`

---

### Q8 为什么不捕获 prefill？（常规）

四条理由，按强度排序：

1. **没有收益。** prefill 是计算受限的（一 #3：AI ≈ chunk token 数），一步的 device 时间几百 ms，而 host launch 时间还是那 ~1 ms → **占比 < 1%**。CUDA graph 消除的那部分开销在 prefill 里本来就不存在。
2. **形状空间无界。** decode 的形状只有 `bs` 一个自由度且上界明确（≤ max_running_reqs），可以枚举成几十个桶。prefill 的形状是 `(总 token 数, 各请求长度的划分)`——即使只按总 token 数分桶，从 1 到 8192 也需要大量桶，而且**变长划分会改变 attention 的 grid**（见 Q3 第三层），不是只改内容。
3. **padding 的代价在 prefill 里是真代价。** decode padding 只多算几个 lane 的 GEMV（Q6），prefill padding 多算的是真实的大 GEMM，而 attention 部分还是超线性的。把 5000 token 的 prefill padding 到 8192 桶，浪费的是几十 GFLOP 的真实算力。
4. **实现上还得处理变长 causal mask 的偏移**，收益为零而复杂度不低。

**[代码]** 所以 `aios` 的门禁写得很干净：`can_use_cuda_graph` 要求 `batch.is_decode and batch.size <= max_graph_bs`（[graph.py:138-139](../python/aios/engine/graph.py#L138-L139)），prefill 一律走 eager；`pad_batch` 对不能用 graph 的批直接 `padded_reqs = reqs`，不做任何 padding（[graph.py:141-146](../python/aios/engine/graph.py#L141-L146)）。

**判据要给数字**：用 `host_launch_to_device_ratio` 决定要不要捕获某个阶段。decode 这个比值接近或超过 0.5 → 值得；prefill 这个比值应该在 0.01 量级 → 不值得。

> **[实测]** 三 Q8 prefill 的 host launch / device 比（对比 decode） ← `02_launch_overhead.py`

---

### Q9 采样能不能被捕获？（sort + RNG）（暗坑）

**分三件事回答，因为「能不能捕获」对这三件事的答案不同。**

**1. sort / topk：能。** 形状固定（`bs × vocab`）、不读 host、不依赖数据决定 shape。cumsum、mask、除法都同理。**top-p 的「找截断点」也能**——只要实现成「算 cumsum 再 mask」而不是「在 host 上找 index」。FlashInfer 的 top-p 用的是 device 端拒绝采样循环，**循环在 kernel 内部**，对图来说仍是一个节点，所以也能捕获。

**2. RNG：能，但必须用 capturable 的 philox 状态。** 关键点：如果 RNG 的 seed/offset 是作为**标量 launch 参数**传进 kernel 的，那它会被固化进图 → **每次 replay 生成完全一样的随机数**，采样退化成确定性的，这是**静默的正确性问题**（输出看着正常，只是所有请求的随机性坏了）。PyTorch 的做法是把 generator 的 offset 放在 device 内存里，捕获时注册进图，每次 replay 自动推进 offset → 各次 replay 的随机数不同。所以答案是「能」，但必须验证。

> **[实测]** 三 Q9 graph 内 RNG 每次 replay 是否变化 ← `06_graph_capture_pitfalls.py`
> `06` 的 `rng_in_capture` 用例期望 PASS 且 `values_differ_between_replays == true`。**这一行如果是 false，就是上面说的那个静默 bug。这是我最想在机器上确认的一行。**

**3. 不能捕获的是什么：** 任何要把结果拿回 host 的收尾动作。比如「检查是否所有请求都采到合法 token」「统计有多少个请求命中 EOS」——这些是 host 侧的 count，必然同步。

**[代码] 但在本仓库里，真正的阻碍不是「算子能不能捕获」，而是「参数地址不稳定」**，这个区别很重要：

```python
def make_device_tensor(data, dtype, device):
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)
```
（[sample.py:20-25](../python/aios/engine/sample.py#L20-L25)）

`Sampler.prepare` 每一步都用它**新建** `temperatures` / `top_k` / `top_p` 三个张量（[sample.py:89-97](../python/aios/engine/sample.py#L89-L97)）——**每步都是新地址**。图记住的是捕获那一步的旧地址，replay 时读到的是过期内容（甚至已被 allocator 回收复用的内存）。

所以要把采样纳入图，需要做的**不是**换算子，而是和 `GraphCaptureBuffer` 一样给采样参数也建静态缓冲区，每步 `copy_` 进去。**[代码]** `aios` 目前把采样留在图外（`engine.forward_batch` 里 replay 之后才 `sampler.sample`，[engine.py:142-149](../python/aios/engine/engine.py#L142-L149)），这是合理的取舍：采样只有几个 kernel，收益小；而且贪心路径直接走 `torch.argmax` 更省（[sample.py:106-107](../python/aios/engine/sample.py#L106-L107)）。

> **[实测]** 三 Q9 采样能否进 graph（softmax+topk+multinomial） ← `06_graph_capture_pitfalls.py`
> 对应 `sampling_in_capture` 和 `flashinfer_sampling` 两个用例，期望都是 PASS。

---

### Q10 EOS / 提前退出怎么和固定 shape 共存？（暗坑）

**答：图的 shape 一步之内不可能变，所以 EOS 只能在「步与步之间」生效，而不是「步之内」。三件事分开处理。**

**① 本步：不缩批，让它算完。** 已经命中 EOS 的请求这一步照样参与前向（它多算一个没人要的 token），代价是一个 lane 的 GEMV，可忽略。

**② 步末：在 host 侧判 EOS——这是允许的，因为已经出了图。**
**[代码]**（[scheduler.py:127-135](../python/aios/scheduler/scheduler.py#L127-L135)）

```python
next_tokens_cpu = next_tokens.to("cpu")          # ← D2H 同步，图外，合法
for req, next_token in zip(batch.reqs, next_tokens_cpu):
    req.append_host(next_token.unsqueeze(0))
    if self._is_finished(req, int(next_token.item())):
        self.decode_manager.remove_req(req)
        self._free_req_resources(req)
```

**③ 下一步：批变小，`pad_batch` 重新选桶。** 形状变化只发生在步边界，图的静态性完全不受影响。**[代码]** `filter_reqs` 重建 running set（[decode.py:16-19](../python/aios/scheduler/decode.py#L16-L19)），下一步 `pad_batch` 按新的 `batch.size` 选桶（[graph.py:141-146](../python/aios/engine/graph.py#L141-L146)）。

**坑在两个地方，都是「垃圾输出往哪里去」：**

**坑一：dummy lane 的 logits 必须被切掉。** **[代码]** `aios` 切了两次（防御性重复）：`replay` 返回 `self.buffer.logits[: batch.size]`（[graph.py:154](../python/aios/engine/graph.py#L154)），`forward_batch` 又切一次 `logits[: batch.size]`（[engine.py:149](../python/aios/engine/engine.py#L149)）。不切的后果：对 dummy lane 采样（浪费），更糟的是把它的 token 写回 `token_pool`，而如果 padding 复用了某个**活着的** `table_idx`，就会**污染真实请求的历史**——这是最难查的一类 bug，输出会「偶尔变得奇怪」。`aios` 用「dummy 独占 table 行 + 独占 page」从结构上排除了这个可能（[engine.py:74-83,100-102](../python/aios/engine/engine.py#L100-L102)）。

**坑二：本步刚结束的请求，它的 token 要写到哪？** **[代码]** `_make_write_tuple` 对不能再 decode 的请求写位置 `-1`（[scheduler.py:198-206](../python/aios/scheduler/scheduler.py#L198-L206)）：

```python
positions_host = torch.tensor([req.device_len if req.can_decode else -1 for req in batch.reqs], ...)
```

`-1` 在 `token_pool[table_idx, -1]` 落到该请求那一行的最后一列——**这是一个真实的格子，但这个请求已经结束了，它的行马上要被回收，所以无害**。这是一个「把无效写导向一个确定的垃圾桶」的技巧，比加分支便宜（分支会破坏向量化，而且 host 侧分支也要钱）。

**③ 的真实代价，必须主动说**：每步都有一次 `.to("cpu")` 的**同步**。这意味着 GPU 每步末尾都要等 host 消化完才能提交下一步——**CUDA graph 省掉的 1ms launch，可能被这一次同步的气泡部分吃回去**。工业做法是把 EOS 判定**延后一步**（overlap scheduler：本步提交后立刻组下一步的批，上一步的 token 下一步再消化，多生成一个 token 就丢掉），`aios` 明确把它列为未做的简化项（[scheduler.py:40-45](../python/aios/scheduler/scheduler.py#L40-L45) 第 3 条「Single CUDA stream, no overlap_loop」）。**这也是五 Q4 我认为的下一个瓶颈。**

---

# 第四部分 · 项目三：KV cache FP8

> **[代码] 先声明边界**：本仓库的 KV dtype 直接跟随模型 dtype（`MHAKVCache(dtype=dtype)`，[engine.py:55-63](../python/aios/engine/engine.py#L55-L63)），**没有 FP8 KV 实现**。第四部分我答的是设计、数值分析和验证方法；所有数值结论由 `07`（分布/SNR，纯 torch + transformers）、`08`（真实前向的 PPL/ΔNLL）、`10`（lm_eval）、`11`（needle）提供，其中 `10`/`11` 走 vLLM 的 fp8 KV 实现。**我不会把 aios 里不存在的东西说成做过的。**

### Q1 写出量化 / 反量化公式。（送分）

```
标定（离线，一次）：   scale = absmax(x) / 448          # 448 = E4M3 的最大可表示值
量化（写 KV 时）：     q = cast_e4m3( clamp(x / scale, -448, +448) )
反量化（读 KV 时）：   x̂ = float(q) × scale
```

**必须声明约定**：我这里 `scale` 是**除数**（`q = x/scale`），也有实现把它定义成**乘数**（`q = x·s`，`s = 448/absmax`）。这两种约定在代码里长得几乎一样，**搞反了会得到一个「数值看起来还行、长上下文突然崩」的 bug**——因为搞反后小值全部下溢成 0。所以我在 review 别人的量化 kernel 时，第一件事就是确认 scale 的方向和单测里有没有 round-trip 断言。

**FP8 和 INT8 的关键差异（这是这题的深挖点）**：INT8 是均匀网格，scale 直接决定分辨率 → scale 粒度对精度影响巨大。FP8 是浮点，**每个 binade 内部的相对精度由 3 位尾数固定（最大相对误差 2⁻⁴ = 6.25%），与 scale 无关**。scale 在 FP8 里只做两件事：**避免上溢（clip）和避免下溢（denormal）**。

**推论（后面 Q3 全靠它）**：对 FP8 而言，把 scale 从 per-tensor 细化到 per-head，**并不会**像 INT8 那样显著提高 SNR——只要两种粒度都不 clip，SNR 应该接近。精度收益是「消灭 clip」带来的，不是「提高分辨率」带来的。

> **[实测]** 四 Q1 K per-head E4M3 的 SNR / clip 率 / 相对 L2 ← `07_kv_distribution.py`

---

### Q2 静态 scale 怎么标定？英文标定 → 中文流量有什么风险，怎么监控？（致命）

**标定流程**：

1. 取 N 条**代表线上分布**的样本（长度分布、语言比例、任务类型都要对齐），N 通常几百条足够——absmax 类统计量收敛很快，但**尾部不收敛**，这正是风险来源。
2. 跑前向，对每层每个 KV head 收集 `|K_post_rope|` 和 `|V|` 的直方图（不只是 absmax，**要直方图**，否则做不了第 3 步）。
3. 取分位数而非绝对最大值：`scale = percentile(|x|, 99.9) / 448 × margin`。用 absmax 会被单个离群点绑架（见 Q6），用 p99.9 则主动接受 0.1% 的 clip 换取全体分辨率。
4. **K 和 V 分开，逐层分开**（见 Q3、Q4）。
5. 落盘成可热更新的表，附带标定语料的指纹（语言比例、平均长度、样本数）——**scale 表必须自带出处**，否则半年后没人知道它是在什么分布上标的。

**跨域风险（EN → ZH）具体是什么**：

不同语言的 token 化粒度不同（中文一个 token 承载的信息量更大）、激活幅度分布不同，尤其是 **massive activation / attention sink 现象**——序列首 token、BOS、分隔符的 K 范数可以比普通 token 大一到两个数量级，而**哪些 token 成为 sink 是与语言和格式相关的**。于是：

```
如果 absmax(ZH) > absmax(EN) → 用 EN 标的 scale 在 ZH 流量上静默 clip
```

**为什么特别危险**：被 clip 的往好巧不巧是 sink token 的 K。sink 的作用是给 softmax 提供一个「什么都不关注」的泄压口；把它的 K 压小 → softmax 分布被迫摊到真实 token 上 → **注意力被系统性地污染**。表现是 PPL 只涨一点点，但长上下文检索、指令遵循这类任务明显退化——**用 PPL 守门会漏掉它**（这条直接连到 Q7 和 Q8）。

**监控（四层，从便宜到贵）**：

| 层 | 指标 | 实现 | 告警 |
|---|---|---|---|
| 1 | **clip 率** | 量化 kernel 里顺手数一下饱和元素个数（原子加，几乎免费） | 逐层 clip 率 > 阈值（如 0.1%）立即告警 |
| 2 | **absmax 漂移** | 每 N 步做一次 device 端 max reduction，与标定值比 | `absmax_运行时 / scale×448 > 1` 说明标定过期 |
| 3 | **canary 对照** | 固定 prompt 集，与 bf16 影子输出比 top-1 一致率 | 一致率跌破阈值 |
| 4 | **输出侧行为** | 重复率、平均长度、拒答率、任务成功率 | 分布漂移 |

第 1 层是必须有的，因为它**直接测量了失效机理本身**，而不是它的下游后果。

**回退阶梯**（一定要说，因为「监控到了然后呢」是这题的下半问）：热更新 scale 表 → 该层改用 per-head scale → 前 K 个 token 的 KV 保持 bf16（sink cache，只有几个 token，几乎不花钱）→ 该层整层退回 bf16 → 全局关闭 fp8 KV。**这个阶梯要在上线前就跑通，不能等出事再写。**

> **[实测]** 四 Q2 EN 标定 -> ZH / code 的 clip 率（per-layer, K） ← `07_kv_distribution.py`
> **[实测]** 四 Q2 absmax(域)/absmax(EN)（K，ZH / code） ← `07_kv_distribution.py`
> `07` 用 EN 语料标 scale，然后拿 ZH 和 code 语料去评，直接量化「跨域到底掉多少」。**比值 > 1 就是这题描述的风险成真了。**

---

### Q3 per-tensor / per-head / per-channel 怎么选？（常规）

| 粒度 | scale 数量 | kernel 代价 | 能否消掉 clip | 备注 |
|---|---|---|---|---|
| per-tensor（全局一个） | 1 | 标量，零成本 | 最差 | 层间幅度差异大，通常不够 |
| **per-layer** | L | 标量，零成本 | 好很多 | **最低配置，性价比最高** |
| **per-head** | L × H_kv | 每 head 一个标量，可放常量内存/寄存器 | 好 | **推荐默认**；head 是天然边界，点积不跨 head |
| per-channel（沿 head_dim） | L × H_kv × d | 需要向量加载 scale | 最好 | 见下面的分析，比想象中可行但收益小 |
| per-token（动态） | 每 token 一个 | 需要额外 scale 数组 + 逐 token 反量化 | 上界 | **KV cache 上不可行**，见 Q5 |

**per-channel 值得单独说清楚，因为大多数人答「K 不能 per-channel」，这个说法不准确：**

- **对 V：per-channel 天然可行。** 输出 `o = Σ_j p_j · v_j`，channel 是**输出维**，scale 沿 channel 是常数因子，直接从求和里提出来 → 免费。
- **对 K：per-channel 也可行，但要把 scale 折进 q。** `q·k = Σ_i q_i · (s_i k̂_i) = Σ_i (q_i s_i) · k̂_i` —— 把 `q` 逐元素乘上 scale 向量就等价了，而 q 每步只有 bs 个，成本可忽略。**所以「K 不能 per-channel」是错的，正确的说法是「K 的 per-channel scale 必须折叠到 q 上，否则不能从点积里提出来」。**
- **真正的阻碍是 kernel**：fp8 tensor-core 路径通常假设标量 scale（作用在累加器上），per-channel 会让你走不了那条路，损失的速度比换来的精度值钱。

**我的选择：per-layer-per-head（K 和 V 各一套）。** 理由不是精度，而是 Q1 的推论——**FP8 下细化 scale 主要买的是「不 clip」，per-head 已经足够消掉绝大部分 clip，再细化的 SNR 收益很小而 kernel 代价上升。**

> **[实测]** 四 Q3 per-tensor / per-layer / per-head / per-channel 的 SNR（K） ← `07_kv_distribution.py`
> **[实测]** 四 Q3 动态 per-token 的 SNR（上界参照） ← `07_kv_distribution.py`
> **我的预测：这四个数会比较接近（几 dB 内），而 per-tensor 那一档的 clip 率明显更高。** 如果实测显示 per-head 比 per-tensor 高出十几 dB，说明我关于「FP8 的精度与 scale 粒度弱相关」的判断在这个模型上不成立，得回去看是不是层间幅度差异大到 per-tensor 在大面积 clip。

**还有一个系统层面的约束，比精度更硬**：scale 必须在**写入时**就确定，因为 KV cache 是 append-only 的历史。想换 scale 就得把整个 cache 重新量化一遍（读 + 反量化 + 重量化 + 写，几十 GB 的搬运）。**这才是「为什么用静态 scale」的真正答案**——不是因为动态的精度不够，而是因为动态的 scale 和 append-only 的存储结构不兼容。

---

### Q4 K 和 V 能不能共用一个 scale？（常规）

**答：不能，而且这是一个近乎零成本就能避免的错误（多存一个标量）。三个理由，强度递增。**

**1. 幅度不同。** K 要过 RoPE，V 不过。RoPE 是旋转，逐对保范数，所以它不改变 `|K|` 的整体量级，但**它把幅度在 channel 之间重新分配**了——低频 channel 在长距离上被旋转到很不同的相位，高频 channel 变化剧烈。实测上 `|K|max` 通常大于 `|V|max`。

**2. 误差的传播路径不同——这是最重要的理由。**

```
K 的误差 → q·k 的 logit 偏移 → 过 exp() → 注意力权重的乘性偏差 → 非线性放大
V 的误差 → Σ p_j v_j → 被注意力权重加权平均 → 线性，且多个位置的独立误差互相抵消（~1/√S）
```

**K 的误差被 softmax 指数放大，V 的误差被平均抹平。** 所以 K 需要更好的相对精度，而共用 scale 会强迫 V 使用 K 的（更大的）scale——**牺牲 V 的精度换不到 K 的任何好处，是纯亏**。

**3. 可验证性。** 分开之后可以做归因实验：只量化 K、只量化 V，分别看 PPL 上升多少。共用 scale 就没法把问题定位到某一侧。`08` 就跑了这个归因（`fp8_k_only` / `fp8_v_only`）。

> **[实测]** 四 Q4 \|K\|max / \|V\|max（全局，逐层见 07 表） ← `07_kv_distribution.py`
> **[实测]** 四 Q4 RoPE 对 K 幅度的放大（首层） ← `07_kv_distribution.py`
> **[实测]** 四 Q4 V per-head E4M3 SNR（与 K 对比） ← `07_kv_distribution.py`
> **[实测]** 四 Q8 只量化 K vs 只量化 V 的 PPL 上升 ← `08_fp8_error_vs_ctx.py`
> **我的预测：K-only 的 PPL 上升明显大于 V-only。** 如果实测反过来，理由 2 就站不住，我得重新解释——很可能是 V 的分布更长尾导致 clip 更严重，那结论会变成「V 更需要细粒度 scale」。这个反向结果对上线策略的影响很大，所以必须实测。

---

### Q5 动态量化的哪一步破坏了 CUDA graph 捕获？（暗坑）

**逐步拆开看，就会发现「动态量化不能捕获」这个说法不准确——真正断的是特定的一步：**

| 步骤 | 能否捕获 | 说明 |
|---|---|---|
| ① device 上算 `absmax = x.abs().max()` | **✅ 能** | 就是一个 reduction kernel，形状固定，不读 host |
| ② `scale = absmax / 448` 留在 device 张量里 | **✅ 能** | 一个 elementwise kernel |
| ③ `scale.item()` 把值拿到 host | **❌ 断在这里** | D2H + 同步 → 捕获失效（三 Q2） |
| ④ 把 scale 作为**标量 launch 参数**传给量化 kernel | **⚠️ 假通过** | 能捕获，但值在捕获时被**固化**，replay 永远用捕获那步的旧 scale —— **静默错误** |
| ⑤ 把 scale 作为**指针**传给 kernel，kernel 自己去读 | **✅ 能** | 这才是正确写法 |

**所以答案是：断在「把 scale 读回 host」这一步（③），以及一个更隐蔽的陷阱（④）——scale 作为标量参数会被图固化，跑得通但结果是错的。** ④ 比 ③ 危险得多，因为 ③ 会当场报错，④ 会静静地用错的 scale 跑上线。

> **[实测]** 四 Q5 device 端 absmax 能否被捕获 / host 端 .item() 能否 ← `06_graph_capture_pitfalls.py`
> `06` 的 `dynamic_scale_gpu` 期望 **PASS**、`dynamic_scale_host` 期望 **FAIL**（[06:344-345](scripts/06_graph_capture_pitfalls.py)）—— 这一对用例存在的目的就是证明「动态量化不能进 graph」这个流行说法只对了一半。

**但即使解决了捕获问题，动态量化在 KV cache 上依然不可行**，理由回到 Q3 末尾：per-token 动态 scale 意味着 cache 里每个 token 各有自己的 scale，于是
1. 要额外存一个 scale 数组（每 token 每层每 head 一个 fp16/fp32，**吃掉一部分 fp8 省下的显存**）；
2. attention kernel 读 KV 时要**逐 token 查 scale 再反量化**，破坏了「一个标量作用在累加器上」的快路径；
3. 历史 token 的 scale 无法随分布变化更新（append-only 约束）。

**所以静态 scale 不是妥协，是这个数据结构的必然选择。** 动态量化的正确用途在**激活/权重的 GEMM**上（per-token 动态，用完即弃，没有历史）。

> **[实测]** 四 Q5 静态 scale vs 设备端动态 scale 的开销 ← `06_graph_capture_pitfalls.py`

---

### Q6 离群点导致 clip 怎么检测、怎么回退？（常规）

**检测——离线两个比值，线上一个计数器。**

**离线（`07` 做的）**：
1. **`absmax / p99.9`** —— 这个比值直接量化「为了迁就最大的那 0.1% 元素，全体损失了多少档位」。**[估算]** 若该比值 = 8，意味着用 absmax 标定时，99.9% 的元素只用到了 E4M3 动态范围的 1/8，白扔掉 3 位有效范围。
2. **`per-head absmax 的 max / median`** —— 量化「离群集中在个别 head 上还是普遍现象」。若 max/median 很大，说明少数 head 拖累全局 scale → **该用 per-head 而不是 per-tensor**，这个数就是选粒度的直接依据。

**线上**：量化 kernel 里数饱和元素（Q2 的第 1 层监控）。这是唯一能在生产中直接观测失效机理的信号。

**离群点长在哪（要能说出具体位置，否则显得没真看过分布）**：
- **position 0 / BOS**：attention sink，K 范数常大一个数量级；
- **分隔符、换行、格式 token**：充当次级 sink；
- **特定层的特定 channel**：massive activations，通常集中在网络中段的少数几层；
- **长上下文下的高频 RoPE channel**：相位快速变化，幅度包络更宽。

**回退阶梯（五级，按代价从小到大）**：

1. **调大该层 scale**，接受更低分辨率（clip 换 SNR，通常是对的交易，因为 clip 的伤害是非线性的而 SNR 下降是线性的）；
2. **只把出问题的层改成 per-head**（不必全局细化）；
3. **sink cache：前 K 个 token（K=4~8）的 KV 保持 bf16**。这是性价比最高的一招——只有几个 token，显存几乎不增加，却精确地覆盖了最主要的离群来源；
4. **该层整层退回 bf16**（逐层混合精度，scale 表里加一个 dtype 字段就能实现）；
5. **全局开关关闭 fp8 KV**（必须有，且必须能热切换）。

**关键的一句**：1~4 都需要 scale 表是**可热更新的数据**而不是编译期常量。这个设计决定要在写第一行 kernel 之前就做对。

> **[实测]** 四 Q6 absmax / p99.9 （被离群点浪费的量化档位） ← `07_kv_distribution.py`
> **[实测]** 四 Q6 per-head absmax 的 max/median ← `07_kv_distribution.py`

---

### Q7 「精度损失 < 0.3%」是哪个指标支撑的？（致命）

**这题我要先说一句不太好听的话：「< 0.3%」如果没说是什么的 0.3%、在什么数据上、样本量多少、误差棒多大，那它不是一个结论，是一个感觉。`interview/scripts/README.md` 里我把这条写成了纪律：** *「用了 `--limit` 的 eval 结果必须连同 limit 一起报；小样本下『差异小于 stderr』不等于『没有退化』，只等于『样本量不足以判断』。」*

**候选指标各自能支撑什么、不能支撑什么**：

| 指标 | 测的是 | 能否支撑 0.3% 这个精度 | 局限 |
|---|---|---|---|
| **相对 PPL 上升** | 语言建模分布的整体偏移 | **能**（PPL 是连续量，几千 token 就很稳） | 对「长上下文检索坏了」不敏感（Q2 的 sink 场景） |
| **ΔNLL（逐位置）** | 误差随位置的走向 | 能，且是唯一能回答 Q8 的 | 同上 |
| **top-1 一致率** | 与 bf16 的逐 token 决策一致性 | **能**，而且最贴近「行为是否变了」 | 一致率 99% 也可能在关键 token 上不一致 |
| **task accuracy（MMLU/GSM8K）** | 端到端能力 | **不能报到 0.3%** | n=1000 时 stderr 约 1.5% → 0.3% 完全淹没在噪声里 |
| **needle 检索准确率** | 长上下文的检索能力 | 能（作为通过/不通过的门） | 粒度粗，是二值任务 |

**所以我的答案是**：「< 0.3%」应当是**在服务真实分布的固定语料上测得的相对 PPL 上升**，并且必须同时报 **top-1 一致率**（行为指标）和**长上下文检索准确率**（覆盖 PPL 的盲区）；**任务级 benchmark 只能作为「没有明显退化」的粗筛，不能用来支撑 0.3% 这个量级的声明**。

**我给自己定的守门条件（上线 checklist）**：

```
1. 相对 PPL 上升 < 0.5%   （在真实分布语料上，报语料来源和 token 数）
2. top-1 一致率 > 99%     （同样语料，贪心解码）
3. needle 准确率与 bf16 的差 ≤ 1 个格子   （必须做，PPL 覆盖不到）
4. 逐层 clip 率 < 0.1%    （在线监控，长期有效）
5. lm_eval 抽样无显著退化 （报 limit + stderr，明确说明这只是粗筛）
```

> **[实测]** 四 Q7 fp8 KV 的 PPL 相对上升（真实前向，不是估计） ← `08_fp8_error_vs_ctx.py`
> **[实测]** 四 Q7 fp8 KV 的 top-1 一致率 ← `08_fp8_error_vs_ctx.py`
> **[实测]** 四 Q7 needle 检索准确率 fp16 / fp8 ← `11_needle.py`
> 另有 `10_fp8_eval.sh` 跑完整 lm_eval 的 fp16 / fp8_e4m3 / fp8_e5m2 三组对照。
> **两个诚实提示（`RESULTS.md` 会自动带上）**：① `08` 如果拿不到 `datasets`，会退化成用本仓库源码当语料——**重复性强的代码语料会让长上下文结论偏乐观**，报告里必须写明；② 没跑到的条目显示 `—`，**不用估计值补**。`README.md` 里写了这套脚本存在的直接原因：*上一版 FP8 报告把「预期值」写成了「实测值」。*

---

### Q8 32K / 128K 长上下文下，误差会累积吗？（致命）

**答：要分「单次前向内」和「自回归跨步」两种机制，它们的方向相反——这是这题的核心。**

**机制 A：单次前向内，误差不累积，反而部分抵消。**
每个 KV 在写入时被量化**一次**，之后只读不改——**没有递归**。attention 输出是 `Σ_j p_j v̂_j`，各位置的量化误差近似独立同分布，加权求和后误差按 **~1/√S** 收缩。所以从这个机制看，**上下文越长，单步 attention 输出的相对误差越小**。

**机制 B：自回归反馈，误差会放大。**
1. 一个 token 采样翻转 → 它的 KV 进入 cache → 后续所有步都基于这个错误的历史 → **误差通过生成循环放大**，这是真正的累积；
2. 上下文越长，softmax 要在越多 logit 上竞争，**top-1 与 top-2 的间隔变小** → 同样大小的 logit 扰动更容易造成 argmax 翻转；
3. **clip 的伤害随长度上升**：sink token 的 K 被 clip 后，它压制 softmax 的能力变弱，而需要被压制的「无关 token」随长度线性增多 → 32K 下能忍，128K 下可能崩（Q2 的机理在这里兑现）。

**所以结论是：不是「误差随位置累积」，而是「翻转概率随长度上升 + clip 的伤害随长度放大」。** 前者是数值问题，后者是标定问题，**后者严重得多且可修**（sink cache）。

**怎么验证——这题必须给方法而不是给判断**：把 ΔNLL 按**位置桶**分组统计（`08` 就是这么做的）：

```
如果 ΔNLL(最后一个位置桶) ≈ ΔNLL(第一个位置桶)  → 无位置相关累积（符合机制 A）
如果 ΔNLL 随位置桶单调上升                      → 存在累积，去查 clip 率是不是也随长度上升
```

再加两个：needle-in-a-haystack 网格（长度 × 深度，`11`）看**检索**能力是否随长度衰减——这是 PPL 看不到的；以及逐长度的 clip 率。

> **[实测]** 四 Q8 ΔNLL 首个位置桶 -> 最后位置桶（是否累积） ← `08_fp8_error_vs_ctx.py`
> **[实测]** 四 Q8 只量化 K vs 只量化 V 的 PPL 上升 ← `08_fp8_error_vs_ctx.py`
> **[实测]** 四 Q7 needle 检索准确率 fp16 / fp8 ← `11_needle.py`
> **我的预测：ΔNLL 逐桶基本平坦（机制 A 主导），但 needle 在最长长度 × 中间深度的格子上 fp8 会先出现掉点。** 这个预测是可以被证伪的，而且两个脚本会分别给出证据。

---

### Q9 「KV 省 50% ⇒ 并发 2×」为什么不精确？（暗坑）

**答：因为分母里不只有 KV，而且并发不等于吞吐。五个断点，每个都能独立把 2× 打下来。**

**断点 1：显存预算里有大量与 KV 无关的固定开销。**

```
并发 ≈ (显存预算 − 固定开销) / 每请求 KV
KV 减半 ⟹ 并发倍数 = 1 / (0.5 + 固定开销占比 ×(...))  < 2
```

**[代码]** `aios` 里的固定开销清单（每一项都是真实存在的、不随 KV dtype 变化的）：

| 项 | 大小 | 出处 |
|---|---|---|
| 模型权重 | 由模型定 | [engine.py:116-117](../python/aios/engine/engine.py#L116-L117) |
| FlashInfer float workspace | **固定 128 MiB** | [fi.py:78-80](../python/aios/attention/fi.py#L78-L80) |
| `page_table` + `token_pool` | 2 × (max_reqs+1) × aligned_max_seq × 4B | [engine.py:64-68](../python/aios/engine/engine.py#L64-L68)、[table.py:12](../python/aios/scheduler/table.py#L12) |
| CUDA graph `logits` 缓冲 | max_bs × vocab × 4B（**[估算]** 可达 155 MiB） | [graph.py:34](../python/aios/engine/graph.py#L34) |
| CUDA graph 捕获 page_table + 共享池 | max_bs × max_seq × 4B + 激活 | [utils.py:21-23](../python/aios/attention/utils.py#L21-L23) |
| 每步临时的 indices 张量 | 批内总 token 数 × 4B（page_size=1 的代价，二 Q5） | [fi.py:201-203](../python/aios/attention/fi.py#L201-L203) |

**注意 `memory_ratio` 默认 0.9**（[llm.py:53](../python/aios/llm/llm.py#L53)），也就是本来就只用 90%，剩下 10% 是给碎片和临时分配的缓冲——这部分也不会因为 KV 变小而变小。

**断点 2：别的上限会先撞到。** `max_running_reqs`（默认 16，[llm.py:29](../python/aios/llm/llm.py#L29)）、`page_table` 的行数、CUDA graph 的最大桶（超过就走 eager，[graph.py:138-139](../python/aios/engine/graph.py#L138-L139)）。**KV 省出来的空间如果撞在这些上限上，一点并发都换不到。**

**断点 3：并发 ≠ 吞吐。** batch 翻倍，每步 device 时间不会不变：权重读取被摊薄得更好（好事），但 KV 访存量随 batch 线性增长（坏事），而且长上下文下 KV 项主导（一 #6）。**吞吐效率 = (吞吐倍数)/(batch 倍数) < 1。**

**断点 4：fp8 KV 自己也要花钱。** 读 KV 时要反量化（或走 fp8 attention kernel），写时要 clamp + cast。如果没有原生 fp8 attention，反量化可能让每步变慢——**省了显存，赔了时延**。

**断点 5：SLO。** 就算真拿到 2× 并发，TPOT 涨 60% 可能已经出了 SLO 门限，**goodput 一点没涨甚至下降**（一 #7）。

> **[实测]** 四 Q9 KV 减半后的容量倍数（精确） ← `09_mem_accounting.py`
> **[实测]** 四 Q9 固定开销 / KV 预算（决定 2x 能不能落地） ← `09_mem_accounting.py`
> **[实测]** 四 Q9 batch 翻倍带来的吞吐效率（<1 说明容量≠吞吐） ← `09_mem_accounting.py`
> `09` 的注释直接写了正确的提问方式：不要问「KV 省一半并发是不是翻倍」，要问「**这块 GPU 总共能多容纳多少并发**」——后者才是把固定开销算进去的问法。

---

# 第五部分 · 三项优化串联

### Q1 三项优化的上线顺序，为什么？（常规）

**顺序：paged KV + continuous batching → CUDA graph → FP8 KV。排序的第一原则是「按是否改变数值输出排序」，第二原则是「按依赖关系排序」。**

| 序 | 优化 | 是否改变输出 | 依赖 | 收益量级 | 回滚成本 |
|---|---|---|---|---|---|
| 1 | paged KV + continuous batching | **不改**（逐位一致） | 无 | **最大** | 中（改了调度和内存结构） |
| 2 | decode CUDA graph | **不改**（同 kernel 同顺序） | 依赖 1 确定显存预算 | 中 | **极低**（一个开关） |
| 3 | FP8 KV | **改** | 依赖 1 才能兑现容量收益 | 容量大、速度不定 | 低（开关）但需质量守门 |

**为什么 1 在最前**：收益最大且是**基础设施**——没有 paged 分配和 per-step 组批，后面两项都无处安放（graph 需要稳定的 batch 形态和确定的显存预算；fp8 省出来的显存如果不是 paged 管理的，省了也用不上）。而且它输出逐位一致，可以用「同 seed 同输入，逐 token 比对旧实现」做强验证。

**为什么 2 在中间**：它同样不改数值，所以验证便宜（A/B 时延 + 显存，输出必须完全一致）；但它要预付静态显存（三 Q7 的 155 MiB 量级），所以必须先有 1 的显存账本才知道付不付得起。**[代码]** `aios` 把它做成纯开关（`enable_cuda_graph`，[llm.py:30-32](../python/aios/llm/llm.py#L30-L32)），这正是它能排在中间的原因——**随时可关**。

**为什么 3 在最后**：它是**唯一改变数值**的一项，需要一整套东西才敢上：标定语料、scale 表、逐层 clip 率监控、canary 对照、PPL/top-1/needle 三道门、五级回退阶梯（四 Q2、Q6、Q7）。这些前置工作比 kernel 本身贵。而且它的主要收益是**容量**，容量要能变成并发才有意义，这依赖 1 已经就位。

**每一步的守门方式（这是「上线顺序」这题的下半问）**：

```
1 → 影子比对：同 seed 逐 token 对比旧实现，要求逐位一致；压测看 goodput 和 TPOT p99
2 → 输出必须与关掉 graph 时完全一致；A/B 时延 + 显存；确认桶覆盖率（线上 batch 直方图 vs 桶列表）
3 → 灰度：先 1% 流量 + bf16 影子对照；clip 率告警先上线一周再开量化
```

**一句总结**：**先做不改变输出的，再做改变输出的；先做可秒回滚的，再做需要守门的。** 三项混在一起上线，出问题时无法归因——而 fp8 的问题恰恰是「静默、依赖分布、长上下文才显现」这种最难归因的类型。

---

### Q2 FP8 之后 block_size 需要改吗？（暗坑）

**答：不需要改，但如果要改，方向是「调大」而不是调小——这和大多数人的第一反应相反。**

逐条分析 fp8 对 block_size 各个约束的影响：

| 约束 | fp16 | fp8 | 结论 |
|---|---|---|---|
| **一个 block 的连续字节** | **[估算]** 16×8×128×2B = 32 KiB | 16 KiB | 仍远大于 cache line，合并不受影响（二 Q6） |
| **内部碎片（按字节）** | 每请求浪费 ≤ 15 token × 4 KiB | ≤ 15 token × 2 KiB | **字节浪费自动减半** |
| **共享粒度** | 16 token | 16 token | 不变（与 dtype 无关） |
| **table 开销 / KV 占比** | 基准 | **相对占比翻倍**（KV 变小了，table 没变） | **调大 block_size 可以对冲** |
| **kernel tile 约束** | — | fp8 tensor-core 路径常要求 ≥16 甚至 ≥64 且对齐 | **可能被迫调大** |
| **scale 粒度**（若做 per-block scale） | — | block 越大 scale 越粗 | 调大的唯一反向压力 |

**所以推理链是**：fp8 让每 token 的字节数减半 → 同样的 block_size 下字节级碎片减半 → **可以把 block_size 翻倍来换回「更小的 block table + 更低的间接寻址频次 + 更好的 kernel tile 适配」，而字节级碎片只是回到 fp16 时的水平**。这是一笔白赚的交易。

**两个真正需要注意的点（比 block_size 本身重要）**：

1. **对齐**。fp8 是 1 字节元素，`head_dim=128` 的一行只有 128 字节。要用 128-bit 向量化加载（`uint4` = 16 字节 = 16 个 fp8 元素），要求每个 block 的起始地址 16 字节对齐——`page_size × head_dim` 天然满足，但如果 KV 和 scale 交错存储（AoS 布局）就会破坏对齐。**结论：scale 必须单独存成数组，不能和 KV 交错。**
2. **[代码] 在本仓库这不是一个可调的旋钮**：`page_size` 被两处 assert 钉死为 1（[mha_pool.py:25](../python/aios/kvcache/mha_pool.py#L25)、[fi.py:54](../python/aios/attention/fi.py#L54)）。所以对 `aios` 来说，「上 fp8 之前先把 page_size 做成可配」反而是更优先的工作——**因为 fp8 attention 的高性能 kernel 大概率不接受 page_size=1**（二 Q6 末尾）。这是我从这道题反推出的一个真实的工程结论。

---

### Q3 FP8 之后应该提高 CUDA graph 的桶上限吗？捕获显存有什么风险？（暗坑）

**答：原则上应该，但这是一笔容易亏的交易，必须先看流量直方图再决定。**

**支持提高的理由**：fp8 让 KV 容量翻倍 → 能同时跑更多请求 → decode batch 能达到更大的值 → 原来 max_bs=160 的桶上限现在会被越过，越过就走 eager（[graph.py:138-139](../python/aios/engine/graph.py#L138-L139)），**恰好在最需要吞吐的高负载时段失去 graph 加速**。

**风险——而且风险恰好落在刚省出来的那块显存上**：

**[估算]** max_bs 从 160 提到 256（vocab=151936, max_seq_len=32768）：

```
logits 缓冲:      160→256:  97 MiB → 155 MiB    (+58 MiB)
捕获 page_table:  160→256:  20 MiB →  32 MiB    (+12 MiB)
共享池（激活）:    随 max_bs 增长                 (+若干 MiB)
新增桶数:         (256−160)/8 = 12 个 → exec 结构 +~1 MiB，捕获时间 +12 单位
────────────────────────────────────────────────
合计约 +70~90 MiB，换算成 KV ≈ 560~720 token（按 fp8 64 KiB/token 约 1100~1400 token）
```

**三条风险，第一条最关键**：

1. **这笔显存是无条件预付的，收益是有条件的。** 桶捕获的显存在启动时就占掉，不管线上有没有真的跑到 bs=256。如果流量的 batch 直方图 p99 只有 90，那提高上限是纯亏——**把 fp8 省下来的 KV 又交回去一部分，换来一个用不到的桶**。
2. **启动时间线性变长**（三 Q5），12 个新桶要逐个捕获 + instantiate。
3. **`logits` 是 fp32 的**（[graph.py:34](../python/aios/engine/graph.py#L34)），这是最贵的一项。**如果真要提上限，第一件事应该是把 logits 缓冲改成 bf16 —— 直接省一半（155→77 MiB），比调桶列表划算得多**，而且采样前本来就要 `.float()`（[sample.py:109](../python/aios/engine/sample.py#L109)）。

**我的决策流程**：① 先采集线上 decode batch size 直方图；② 只把桶上限提到 p99 的 batch size，不是理论最大值；③ 同时把 max_bs 之上的桶步长放粗（大 batch 处 padding 相对浪费小，三 Q6）；④ 用 `04_graph_buckets.py` 实测每个候选预设的显存和捕获时间，用 `09_mem_accounting.py` 换算成 KV token 数，两边一起看再拍。

> **[实测]** 三 Q7 捕获显存总量 / 每桶（aios 预设） ← `04_graph_buckets.py`
> **[实测]** 三 Q7 捕获显存换算成 KV tokens ← `04_graph_buckets.py`
> **[实测]** 五 Q3 graph 静态显存 eager vs graph 配置下的引擎占用差 ← `09_mem_accounting.py`

---

### Q4 三项都做完，下一个瓶颈是什么？（致命）

**答：我不打算直接给一个名字，我给一个判据 + 两个候选，因为答案取决于实测的 MBU。**

**判据：看 graph 打开后 decode 的 MBU。**

> **[实测]** 五 Q4 graph 打开后 decode 的 MBU（下一个瓶颈判据） ← `01_roofline.py`

| MBU | 说明 | 下一步该做什么 |
|---|---|---|
| **> 70%** | 已经接近硬件带宽极限，内存系统这条路走完了 | **只能减少字节数或提高每字节的产出**：权重量化（fp8/int4）、MLA / KV 压缩、**投机解码**（一次权重读取产出多个 token，直接抬高 AI，是唯一不靠量化就能突破 roofline 的手段）、MTP |
| **< 50%** | 带宽没打满，说明还有别的东西在挡路 | 见下面「我的实际判断」 |

**我对本仓库的实际判断：MBU 大概率不高，下一个瓶颈是 host 侧的每步开销和缺乏 overlap，而不是带宽。** 三条依据都在代码里：

1. **每步都要重建 attention metadata，其中有 Python 循环和一次 `torch.cat`**。**[代码]** `prepare_metadata` 每步构造 5 个 CPU 张量并做 `torch.cat([page_table[req.table_idx, :req.device_len] for req in reqs])`（[fi.py:178-213](../python/aios/attention/fi.py#L201-L203)）——长度是**批内全部 token 数**，1000 并发 × 2K 上下文时是 200 万个元素，**每步一次**。`page_size=1` 让这个开销达到最坏情况（二 Q5）。
2. **每步一次同步 D2H**。**[代码]** `next_tokens.to("cpu")` 后立刻 `.item()` 逐个判 EOS（[scheduler.py:127-135](../python/aios/scheduler/scheduler.py#L127-L135)）——GPU 每步末尾都要等 host 消化完。**CUDA graph 省下的 ~1 ms launch 会被这个气泡部分吃回去**（三 Q10）。
3. **[代码] 单流、无 overlap**，这是仓库自己承认的简化项（[scheduler.py:40-45](../python/aios/scheduler/scheduler.py#L40-L45) 第 3 条 "Single CUDA stream, no overlap_loop"）。

**所以典型的瓶颈迁移路径是三段，而不是两段**：

```
launch-bound  ──CUDA graph──→  host-metadata-bound  ──overlap scheduler──→  bandwidth-bound
                                        ↑                                          ↑
                              aios 现在大概在这里              到这里才轮到投机解码/权重量化
```

**中间那一段最容易被跳过**，因为大家上完 CUDA graph 就宣布「现在是带宽瓶颈了」，但 CUDA graph 只消除了 launch 开销，没有消除 Python/metadata 开销和同步气泡。**所以我的答案是：先测 MBU，如果 < 50%，下一个工作是 overlap scheduler（把第 N 步的调度/metadata 构造和第 N−1 步的 GPU 执行重叠）+ 把 metadata 构造搬到 GPU 上或做增量更新；只有 MBU 上去了，投机解码和权重量化才是正确的下一步。**

补一个更前面的选项：如果线上是长 prompt 为主的流量，**chunked prefill 的收益（二 Q1/Q2 的 TPOT p99）可能比上面任何一项都大**，因为它修的是一个数量级的尾延迟问题，而不是百分之几十的吞吐问题。**瓶颈是相对于 SLO 定义的，不是相对于硬件定义的。**

---

# 第六部分 · 白板题

**题目**：写出 `decode_step(batch, block_tables, kv_cache_fp8, kv_scale, graph_pool)` 的伪代码，填 8 个空。

```python
def decode_step(batch, block_tables, kv_cache_fp8, kv_scale, graph_pool):
    bs = batch.size

    # ───────────────────────────── (1) 选桶 ─────────────────────────────
    if not batch.is_decode or bs > MAX_GRAPH_BS:
        return eager_forward(batch)                      # 出了桶范围就走 eager
    bucket = next(b for b in GRAPH_BS_ASC if b >= bs)     # 升序列表里第一个 >= bs 的桶

    # ──────────────────────────── (2) padding ───────────────────────────
    padded = batch.reqs + [DUMMY_REQ] * (bucket - bs)     # 用 dummy req，不是用零
                                                          # DUMMY_REQ 有独占的 table 行
                                                          # 和独占的 dummy page，len=1

    # ──────── (3) 用 copy_ 把变化量写进静态缓冲区，而不是重新绑定 ────────
    S = STATIC_BUFFERS                                    # 捕获时就固定下来的那批地址
    S.input_ids [:bucket].copy_(host_input_ids,  non_blocking=True)
    S.positions [:bucket].copy_(host_positions,  non_blocking=True)
    S.out_loc   [:bucket].copy_(host_out_loc,    non_blocking=True)
    S.seq_lens  [:bucket].copy_(host_seq_lens,   non_blocking=True)
    S.page_indices.copy_(gather_block_table(block_tables, padded))

    # plan 在图外做，但必须 plan 到上面这些同一批缓冲区里
    attn.plan_for_replay(indptr=S.cu_seqlens_k, indices=S.page_indices,
                         last_page_len=S.ones, seq_lens=S.seq_lens)

    # ──────────────────── (4) graph_pool 的生命周期 ─────────────────────
    graph = GRAPHS[bucket]        # 启动时按 bucket 从大到小捕获，共享同一个 graph_pool
    graph.replay()                # pool 必须活得比所有 graph 长；关引擎时才整体释放

    # ──────────────────────── (8) 切片输出 ──────────────────────────────
    logits = S.logits[:bs]        # 丢掉 bucket-bs 个 dummy lane 的行
    next_tokens = sample(logits, sampling_args)           # 采样在图外
    return next_tokens


# ══════════ 图内部，每层做的事（(5)(6)(7) 在这里） ══════════
def attention_layer(layer_id, q, k_new, v_new, S, kv_cache_fp8, kv_scale):
    # ─────────────────── (7) 写回时的重量化 ───────────────────
    k_new = rope(k_new, S.positions)                       # 先 RoPE，缓存的是 post-RoPE K
    sk, sv = kv_scale.k[layer_id], kv_scale.v[layer_id]     # 静态 scale，per-layer-per-head
    store_kv_fp8(                                          # clamp + cast + scatter，一个融合 kernel
        cache_k=kv_cache_fp8.k[layer_id], cache_v=kv_cache_fp8.v[layer_id],
        indices=S.out_loc,                                 # ← (5) 间接寻址：物理 slot
        k=to_e4m3(clamp(k_new / sk, -448, 448)),
        v=to_e4m3(clamp(v_new / sv, -448, 448)),
    )

    # ─────────── (5) 间接寻址 + (6) 反量化位置（都在 kernel 内） ───────────
    # for each block b of this sequence:
    #     page  = S.page_indices[req_offset + b]            # ← (5) 一次 int32 加载
    #     k_q   = load_fp8(cache_k + page * page_stride)    #     连续读一整块
    #     k     = float(k_q) * sk                           # ← (6) 在寄存器里反量化
    #     acc  += dot(q, k)                                 #     绝不把反量化结果写回 HBM
    return paged_attention_fp8(q, kv_cache_fp8, S.page_indices, S.seq_lens, sk, sv)
```

### 8 个填空的答案

**(1) 选桶：升序桶列表里第一个 ≥ bs 的桶；越界则走 eager。**
**[代码]** `next(bs for bs in self.graph_bs_list if bs >= batch.size)`（[graph.py:143](../python/aios/engine/graph.py#L143)），门禁是 `batch.is_decode and batch.size <= self.max_graph_bs`（[graph.py:138-139](../python/aios/engine/graph.py#L138-L139)）。**必须向上取整**——向下取整会漏掉请求。必须有 eager 兜底，否则超过最大桶就崩。

**(2) padding：追加 dummy 请求，不是补零。**
dummy 必须满足三个条件，否则 kernel 会读到非法内存或除零：**① `seq_len ≥ 1`**（长度 0 的序列在 softmax 里是 0/0）；**② block table 指向合法页**；**③ 独占 table 行和独占 page**，绝不能复用活跃请求的 `table_idx`。**[代码]** `aios` 为此把 `page_table` 多分配一行、KV 池多分配一页：`dummy_req.table_idx = max_running_reqs`、`dummy_page = num_pages`、`page_table[dummy].fill_(dummy_page)`（[engine.py:59,64-68,74-83,100-102](../python/aios/engine/engine.py#L100-L102)）。**而且 dummy 的 `device_len=1`，所以 padding 的 attention 开销近似为零**——用长序列 padding 会让三 Q6 的结论反转。

**(3) 为什么用 `copy_` 而不是重新绑定：图记住的是指针，不是张量对象。**
`batch.input_ids = new_tensor` 只改了 Python 变量的指向，**图里那些 kernel 的参数仍然是捕获时那块显存的地址**，replay 时它们会去读那块旧内存——里面是上一步的陈旧数据，甚至可能已被 allocator 回收给别人用了（**读到别的张量的内容，静默错误**）。`copy_` 是往图认识的那个地址里**写新内容**。
**[代码]** `aios` 把这件事做成了结构性保证：捕获时 `set_batch` 让 `Batch` 的字段**指向**静态缓冲区的切片（[graph.py:37-41](../python/aios/engine/graph.py#L37-L41)），replay 时 `copy_from` 往同一批地址灌数据（[graph.py:43-47](../python/aios/engine/graph.py#L43-L47)）。
> **[实测]** `06` 的 `rebind_vs_copy` 用例（期望 PASS）直接验证「rebind 读到旧内容 / copy_ 读到新内容」这个对比。

**(4) `graph_pool` 的生命周期：一个私有内存池，所有桶共享，必须活得比所有图长，只能整体释放。**
**[代码]** 首个（最大的）图创建池，之后所有桶复用：`pool = graph.pool()` 传给后续 `torch.cuda.graph(graph, pool=pool, ...)`（[graph.py:122-136](../python/aios/engine/graph.py#L122-L136)）。四个要点：
- **必须从大到小捕获**（[graph.py:123](../python/aios/engine/graph.py#L123)），池按最大桶的激活需求一次性定型；
- 池里放的是**图内中间激活**，这些内存对普通 allocator 是隐形的，**`torch.cuda.empty_cache()` 收不回来**；
- **不能只释放一个桶的图**——共享池意味着生命周期是绑在一起的；
- **[代码]** 释放只发生在 shutdown：`graph_map.clear()` + `buffer = None` + `gc.collect()`（[graph.py:156-159](../python/aios/engine/graph.py#L156-L159)），由 `Engine.shutdown` 调用（[engine.py:151-155](../python/aios/engine/engine.py#L151-L155)）。

**(5) 间接寻址：block table 在 GPU 上，kernel 每个 block 做一次整数加载算出物理基址。**
成本被摊薄：一次 int32 加载 → 换来一整个 block 的连续数据（**[估算]** block_size=16 时 32 KiB，比例约 1:8000）。**[代码]** `aios` 因为 `page_size=1`，`page_table` 里直接存 token 级 slot id，`out_loc = page_table[input_mapping]`（[scheduler.py:108](../python/aios/scheduler/scheduler.py#L108)），kernel 侧拿到的是每步现拼的扁平 `indices`（[fi.py:201-203](../python/aios/attention/fi.py#L201-L203)）——**间接寻址频次达到最坏情况，每 token 一次**（二 Q5、五 Q4）。

**(6) 反量化的位置：在 kernel 内、加载之后、点积之前，在寄存器/共享内存里做。**
**绝不能反量化到 HBM 里再读**——那样就变成「读 1 字节 + 写 2 字节 + 再读 2 字节」，比不量化还慢，**fp8 的全部意义就是少读字节，把中间结果落回 HBM 等于自我否定**。
更优的形式：如果硬件有 fp8 MMA，**直接把 fp8 喂给 tensor core，scale 作用在累加器上**——因为 per-tensor/per-head 的 scale 是标量，可以从点积里提出来（`Σ q_i·(s·k̂_i) = s·Σ q_i·k̂_i`）。这也是四 Q3 里「per-channel 会让你走不了这条快路」的原因。

**(7) 写回时的重量化：用同一套静态 scale，在 RoPE 之后、scatter 之前，融合进存 KV 的 kernel。**
三个要点：
- **顺序必须是 rope → quantize → store**。缓存的是 post-RoPE 的 K（**[代码]** `aios` 里 `store_kv` 收到的就是已经过 RoPE 的 k，`apply_rotary_pos_emb` 在 [qwen3.py:61-62](../python/aios/models/qwen3.py#L61-L62)，之后才 `attn_backend.forward` → [fi.py:173](../python/aios/attention/fi.py#L173) 的 `store_kv`），所以 scale 也必须是在 post-RoPE 分布上标定的——**`07` 里的张量名就叫 `k_post`，就是这个原因**。
- **必须用与读取时相同的静态 scale**。若用每步的动态 scale，cache 里就混着不同 scale 的历史，每次读都得查逐 token 的 scale 表（四 Q3、Q5）。
- **要融合**：clamp + cast + scatter 一个 kernel 做完，让 K/V 永远不以 bf16 形态落进 HBM。**[代码]** `aios` 现在的 `store_cache` triton kernel 已经是「一次连续读 + 一次连续写」的形状（[store.py:23-29](../python/aios/kernel/store.py#L23-L29)），加 fp8 只需在中间插 clamp/cast，**这是本仓库上 fp8 时改动最小的一处**。

**(8) 为什么要切片输出：后面 `bucket − bs` 行是 dummy lane 的垃圾。**
两个后果，第二个是真 bug：① 对它们采样纯属浪费；② **把它们的 token 写回 `token_pool` 会污染显存**——如果 padding 复用了某个活跃请求的 `table_idx`，就会改写真实请求的历史，表现为「输出偶尔变得奇怪」，是最难查的一类问题。
**[代码]** `aios` 切了两次（防御性冗余）：`replay` 返回 `self.buffer.logits[: batch.size]`（[graph.py:154](../python/aios/engine/graph.py#L154)），`forward_batch` 再切一次 `logits[: batch.size]`（[engine.py:149](../python/aios/engine/engine.py#L149)）；并且用「dummy 独占 table 行 + 独占 page」从结构上排除了 ② 的可能性。另外 `_make_write_tuple` 给本步刚结束的请求写位置 `-1`，把无效写导向该行最后一列这个确定的垃圾桶（[scheduler.py:198-206](../python/aios/scheduler/scheduler.py#L198-L206)）——**比加分支便宜**。

> **[实测]** 六(3) / 六(8) 对应 `06` 的 `rebind_vs_copy` 和 `stale_tail` 两个用例（都期望 PASS）。`stale_tail` 验证的正是「不切片会读到 dummy lane 的陈旧内容」。

---

# 第七部分 · 建议的反问

按「问了能改变我判断的程度」排序，不是按客气程度排序。**面试反问的价值在于暴露我知道哪些变量重要**，所以每个问题我都附上「为什么问」和「不同答案会怎么改变我的做法」。

### 1. 你们的流量长度分布是什么样的？SLO 是 TTFT 主导还是 TPOT 主导？

**为什么问**：这一个问题决定了我上面所有答案的优先级排序。
- 若 **prompt 长、SLO 卡 TPOT p99** → chunked prefill 是第一优先（二 Q1/Q2），比 fp8 和 graph 都重要；
- 若 **prompt 短、输出长、SLO 卡吞吐** → CUDA graph 桶策略和 batch 上限是第一优先（三 Q5/Q6）；
- 若 **上下文长、并发受限** → fp8 KV / MLA 是第一优先（四）；
- 若是**离线批处理没有 SLO** → 上面全部让位于「最大 batch + 最大 KV 池」。

顺带想知道：p50 / p99 的 prompt 长度差多少倍？**这个比值直接决定 padding 浪费和调度公平性**。

### 2. 线上有在持续观测 MBU / MFU 吗？还是只看 QPS 和时延？

**为什么问**：这是判断团队优化成熟度的问题，也是判断「我提的建议有没有落地基础」的问题。没有 MBU 就无法回答五 Q4——不知道离带宽上限多远，就只能凭感觉挑下一个优化，而挑错的代价是几人月。如果没有，我会把「把 MBU 做进监控」当作入职后的第一件事，成本低、决策价值高。

### 3. 现在的 prefix cache 命中率是多少？系统 prompt 有多长、有多稳定？

**为什么问**：这是**收益最容易被低估**的一项。如果是多轮对话或长系统 prompt 场景，命中率可能有 50%+，那么 prefix caching 的收益（直接砍掉重复 prefill）**可能超过 fp8 + graph 之和**，而且它不改变数值输出（二 Q7）。我想知道现在是没做、做了没量化、还是做了命中率就是低。

### 4. 单卡还是 TP/PP？有 P/D 分离的计划吗？

**为什么问**：TP 会改变很多结论——KV 按 head 切分后每卡的 KV 只有 1/TP，容量压力下降但每步多了 all-reduce，**decode 可能从带宽瓶颈变成通信瓶颈**，那 fp8 KV 的优先级就要降。而 **P/D 分离本质上是对二 Q1（prefill 打断 decode）的架构级解法**——如果已经在做，chunked prefill 的收益就被吸收了，我会把注意力挪到 KV 的跨节点传输上。

### 5. FP8 KV 上线时的质量守门是怎么做的？有影子/灰度流量吗？

**为什么问**：这决定了四 Q7 那个「<0.3%」能不能被验证。我想知道有没有 ①固定的回归集 ②影子流量比对 ③可以按请求粒度切 dtype 的开关。如果三者都没有，我的建议是**先把守门建起来再上量化**——否则「掉了 0.3% 还是 3%」根本无法回答，只能等用户投诉（四 Q2）。

### 6. 团队怎么看投机解码的投入产出？

**为什么问**：这是 MBU 打满之后唯一不靠量化就能突破 roofline 的手段（五 Q4），但它的收益强依赖**接受率**，而接受率强依赖流量分布。我想知道试过没有、接受率多少、是被 draft 模型的维护成本挡住还是被验证阶段的实现复杂度挡住。这个答案能告诉我团队的技术投入曲线在哪个位置。

### 7. 未来 6 个月，团队最想解决但一直没解决的那个问题是什么？

**为什么问**：这是唯一一个我真正想听答案的问题。前面六个是在确认技术上下文，这个是在问「我进来能不能真的帮上」。而且**一直没解决的问题通常不是技术不会，而是有约束**——可能是显存、成本、上游依赖、或者不敢改的历史代码。我想知道那个约束是什么。

---

# 自评评分表

按试卷的难度标记自评。**「需要机器」列是这份答卷的核心诚实项——凡是我给了推理但没给数字的地方，都在这一列里标出来了。**

| 部分 | 我的把握 | 强的地方 | 弱的地方 / 需要机器 |
|---|---|---|---|
| **一 · 基础十问** | **高** | roofline / AI / MBU 的推导，`AI ≈ batch_size`，KV 公式和 128 KiB/token 锚点，E4M3 vs E5M2 的位数论证 | #1 #3 #4 的具体 MFU/MBU 数字、#9 的 launch 开销、#10 的 SNR 全部待 `00/01/02/07` |
| **二 · paged KV + 调度** | **高**（设计）/ **中**（数字） | 停顿的量级推导、chunked prefill 的时间线、`token budget ≠ chunking` 这个暗坑、block_size 权衡矩阵、refcount + CoW | **本仓库没有 chunked prefill 和 prefix caching**（附录 A），Q2/Q7/Q8 是设计答案；Q9 的 20× 拆解必须先跑 `03` 定基线 |
| **三 · CUDA graph** | **最高** | 这是仓库里真实实现的部分，每条都有行号；捕获禁忌清单、「动态量只有三个去处」、共享池 largest-first、`copy_` vs rebind 的机制 | Q5/Q6/Q7 的桶显存和加速比待 `04`；Q6 的 padding 浪费 vs launch 节省需要实测才能定结论方向 |
| **四 · FP8 KV** | **中高**（数值分析）/ **低**（工程实现） | 量化/反量化公式、per-channel K 可折进 q 的证明、静态 scale 是被 append-only 存储逼出来的、K/V 误差不对称、误差累积的两种机制 | **本仓库没有 FP8 KV 实现**（附录 A）。Q1–Q4 Q6 待 `07`，Q7 待 `08/10/11`，Q8 待 `08/11`，Q9 待 `09`。Q7 的「<0.3%」在跑完 `10` 之前**我不会声称** |
| **五 · 串联** | **高** | 「先不改输出的、再改输出的」这条排序原则；fp8 之后 block_size 应该**调大**不是调小；「桶显存是无条件预付、收益是有条件的」 | Q4 的下一个瓶颈判断依赖 `01` 的 MBU；我给的是判据+两个候选，不是单一答案 |
| **六 · 白板题** | **最高** | 8 个空全部对应到仓库真实代码；dummy req 的三个必要条件；反量化必须留在寄存器里 | 无需机器（`06` 的 `rebind_vs_copy` / `stale_tail` 是加分验证，不是前提） |
| **七 · 反问** | — | — | — |

**我最想让面试官注意的三点**：

1. **凡是我说「实现过」的，都有行号**；凡是仓库里没有的（chunked prefill、prefix caching、可配 page_size、fp8 KV），我在对应部分开头就声明了边界，答的是设计和验证方法。
2. **凡是需要数字的，我写了脚本而不是编数字**。这套脚本存在的直接原因写在 [scripts/README.md](scripts/README.md) 的「关于诚实」一节里：上一版 FP8 报告把「预期值」写成了「实测值」。
3. **我给的每个 `[实测]` 项都附了预期方向和「如果实测相反说明什么」**——因为一个不可能被否证的预测没有信息量。

---

# 附录 A：诚实清单（本仓库还没有的东西）

试卷问的是「你项目里做的三件事」，但我答的是 `aios` 这个教学向引擎。为了避免任何含糊，这里把**试卷涉及、而本仓库确实没有**的东西一次列清。上面正文里凡涉及这些，都在该题开头做了 **[代码] 先声明边界**。

| 缺的东西 | 证据 | 影响哪些题 | 我在正文里怎么处理 |
|---|---|---|---|
| **chunked prefill** | [scheduler.py:40-45](../python/aios/scheduler/scheduler.py#L40-L45) 明写第 1 条简化项；`prefill_token_budget` 的两个 break 都门控在 `selected` 上（[prefill.py:56-58](../python/aios/scheduler/prefill.py#L56-L58)），所以**单个超大 prompt 会被整条放行** | 二 Q1 Q2 Q3、五 Q4 | 停顿是**真实存在且可测的**（`05`）；chunk 化后的收益是**投影**（`05` 里字段名就叫 `chunked_projection`），不是端到端实测 |
| **prefix caching** | 接口在（`BaseCacheManager.match_prefix/lock_handle/insert_prefix/evict/size_info`，[base.py:45-75](../python/aios/kvcache/base.py#L45-L75)），实现是全 no-op（[naive_manager.py](../python/aios/kvcache/naive_manager.py)） | 二 Q7 Q8 | 答的是设计。**`SizeInfo(evictable_size, protected_size)` 这个切分本身就是为 refcount 预留的**，所以设计答案和仓库的抽象是对齐的 |
| **可配 page_size** | 两处 assert 钉死为 1：[mha_pool.py:25](../python/aios/kvcache/mha_pool.py#L25)、[fi.py:54](../python/aios/attention/fi.py#L54) | 二 Q4 Q5 Q6 Q8、五 Q2 | block_size 相关的都是设计讨论。**CoW 在 page_size=1 下退化为不存在**（一个 page 一个 token，永远不会出现「共享 block 需要 append」）。二 Q5 的 table 开销是**最坏情况的真实测量**，不是假设 |
| **FP8 KV** | KV dtype 直接跟随模型 dtype（[engine.py:55-63](../python/aios/engine/engine.py#L55-L63)） | 第四部分全部、五 Q2 Q3、六 (6)(7) | 答的是设计 + 数值分析 + 验证方法。**数值部分用 `07/08` 在真实权重和真实前向上测**（不依赖 fp8 kernel）；端到端质量用 vLLM 跑（`10/11`） |
| **overlap 调度 / 多流** | [scheduler.py:40-45](../python/aios/scheduler/scheduler.py#L40-L45) 第 3 条；每步一次同步 `.to("cpu")`（[scheduler.py:127-135](../python/aios/scheduler/scheduler.py#L127-L135)） | 三 Q10、五 Q4 | 这恰好是五 Q4 的答案本身——**它是缺失项，也是我判断的下一个瓶颈** |
| **TP / PP** | 单卡实现 | 七 Q4 | 只在反问里出现 |
| **mixed batch** | `Batch.phase: Literal["prefill","decode"]`（[core.py:73-77](../python/aios/core.py#L73-L77)），结构上排除了 prefill+decode 同批 | 二 Q2 | chunked prefill 需要先把这个 `Literal` 打开——**这是二 Q2 里「改动最大的一处」** |

**一句话**：**真正在这个仓库里实现并能逐行指认的是 continuous batching、paged KV（page_size=1）和分桶 decode CUDA graph——也就是第三部分和第六部分。其余部分我答的是设计、数值分析和验证方法，并且都标注了。**

---

# 附录 B：不跑就不能声称的数字

这一节是给我自己的 checklist。**下面每一条，在 `RESULTS.md` 里对应的格子填上之前，我在面试里只会说「量级」和「方向」，不会说具体数值。**

| 数字 | 为什么不能估 | 来源 |
|---|---|---|
| decode 的 MFU / MBU | 依赖具体卡、模型、batch、上下文长度；估错会导致下一个优化方向选错（五 Q4） | `01` |
| roofline 拐点 | 标称带宽和实测带宽差 10–30%，拐点跟着偏 | `00` |
| 每 step kernel 数 / host launch 时间 | 强依赖模型层数、算子融合程度、PyTorch 版本 | `02` |
| 「吞吐 +20×」的分解因子 | **基线未声明的加速比没有意义**——串行 vs static batching vs continuous batching 是三个不同的分母（二 Q9） | `03` |
| 每桶捕获显存、捕获总耗时 | 依赖 vocab、max_seq_len、激活大小；这是五 Q3 决策的输入 | `04` |
| bs=17→32 的 padding 浪费 vs launch 节省 | **两个方向相反的效应，谁大谁小必须实测**（三 Q6） | `04` |
| 长 prompt 打断 decode 的实际停顿 | 依赖 prompt 长度、并发数、卡的算力 | `05` |
| chunked prefill 的 TTFT 代价 | `05` 给的是**投影**（本仓库没实现），必须注明 | `05` |
| 12 个「能不能进 graph」的结论 | 依赖 PyTorch / flashinfer 版本，尤其是采样能否捕获（三 Q9） | `06` |
| KV 的真实分布、outlier 位置、clip 率 | 强依赖模型和层号；**attention sink 的具体位置和幅度只能实测** | `07` |
| 各 scale 粒度 × 格式的 SNR | 四 Q3 的结论（粒度收益平坦）是**预测**，要靠这个证伪 | `07` |
| 跨域标定的退化幅度 | 四 Q2 的核心风险，估不出来 | `07` |
| ΔNLL 随位置的曲线、K vs V 归因 | 四 Q8 两种误差机制的判据 | `08` |
| 显存账本、固定开销占比、容量倍数 | 四 Q9、五 Q3 都靠它；固定开销随部署配置变化很大 | `09` |
| 「精度掉 < 0.3%」 | **必须是跑到底的 eval，用 `--limit` 就要连 limit 一起报**；小样本下「差异 < stderr」只等于「样本不足以判断」（四 Q7） | `10` |
| needle 网格 fp16 vs fp8 | 平均指标看不出的长上下文退化只能靠它（四 Q8） | `11` |

---

# 附录 C：脚本 → 题号对照

跑完之后 `merge_report.py` 会生成 `interview/RESULTS.md`，第一张表就是「题号 → 实测数字」，照着往正文的 `[实测]` 位置填。

| 阶段 | 脚本 | 回答的题 |
|---|---|---|
| 00 | [00_env_peak.py](scripts/00_env_peak.py) | 一 #4 |
| 01 | [01_roofline.py](scripts/01_roofline.py) | 一 #1 #3 #4、**五 Q4** |
| 02 | [02_launch_overhead.py](scripts/02_launch_overhead.py) | 一 #9、三 Q1 Q4 Q8 |
| 03 | [03_throughput_ablation.py](scripts/03_throughput_ablation.py) | 二 Q9 |
| 04 | [04_graph_buckets.py](scripts/04_graph_buckets.py) | 三 Q5 Q6 Q7（五 Q3 的桶显存输入） |
| 05 | [05_prefill_stall.py](scripts/05_prefill_stall.py) | 二 Q1 Q2 Q3 |
| 06 | [06_graph_capture_pitfalls.py](scripts/06_graph_capture_pitfalls.py) | 三 Q2 Q3 Q4 Q9、四 Q5、**六 (3)(8)** |
| 07 | [07_kv_distribution.py](scripts/07_kv_distribution.py) | 一 #10、四 Q1 Q2 Q3 Q4 Q6 |
| 08 | [08_fp8_error_vs_ctx.py](scripts/08_fp8_error_vs_ctx.py) | 四 Q7 Q8 |
| 09 | [09_mem_accounting.py](scripts/09_mem_accounting.py) | 二 Q5、四 Q9、五 Q3 |
| 10 | [10_fp8_eval.sh](scripts/10_fp8_eval.sh) | 四 Q7 |
| 11 | [11_needle.py](scripts/11_needle.py) | 四 Q7 Q8 |

## 为什么有些脚本必须分进程跑

不是为了整洁，是三个硬约束：

1. **`aios.core.set_global_ctx` 是进程级单例**（[core.py:129-132](../python/aios/core.py#L129-L132) 有 assert）——一个进程里不能有两个引擎配置。
2. **`FlashInferBackend.init_capture_graph` 里 `assert self.capture is None`**（[fi.py:216](../python/aios/attention/fi.py#L216)）——**一个进程只能有一套桶配置**，所以 `04` 的四个预设必须各跑一个进程。
3. **失败的 stream capture 会污染 CUDA context**，后续捕获全部不可靠——所以 `06` 的 12 个用例每个都单独 fork（[06:374-386](scripts/06_graph_capture_pitfalls.py#L374-L386)）。这一条尤其重要，因为 `06` 里有 4 个用例是**期望失败**的。

因此：**01 / 02 / 03 / 09 各跑 eager 与 graph 两次，04 每个预设一次，11 每个 kv dtype 一次**。`run_all.sh` 已经安排好了顺序和环境变量，`merge_report.py` 负责把同一题的 eager/graph 两列横向对齐。

## 跑法

```bash
cd interview/scripts
./run_all.sh                                        # 小模型跑通全流程（约 20–40 分钟）
MODEL=/models/Qwen2.5-7B-Instruct ./run_all.sh       # 换成真正上线的模型
SKIP_HEAVY=1 ./run_all.sh                           # 跳过 lm_eval 和 needle（省 1–2 小时）
./run_all.sh 04 06                                  # 只跑指定阶段
python ../merge_report.py                           # 汇总成 interview/RESULTS.md
```

环境变量：`MODEL` `BIG_MODEL` `MAX_BS` `DECODE_REQS` `LONG_PROMPT` `CTX_LEN` `SKIP_HEAVY`。
单个阶段失败不影响其他阶段，最后的 summary 会列出各阶段退出码。**没跑到的条目在 `RESULTS.md` 里显示 `—`，不要用估计值补上。**
