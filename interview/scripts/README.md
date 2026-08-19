# 面试实测脚本

`ANSWERS_CN.md` 里每一个带 `[实测]` 标记的数字，都来自这里的某个脚本。
在有 GPU 的机器上跑完，`merge_report.py` 会把结果收拢成 `interview/RESULTS.md`，
里面第一张表就是「题号 → 实测数字」，直接往答卷的空里填。

## 一键跑

```bash
cd interview/scripts
./run_all.sh                                  # 小模型跑通全流程（约 20-40 分钟）
MODEL=/models/Qwen2.5-7B-Instruct ./run_all.sh # 换成你真正上线的模型
SKIP_HEAVY=1 ./run_all.sh                     # 跳过 lm_eval 和 needle（省 1-2 小时）
./run_all.sh 04 06                            # 只跑指定阶段
```

环境变量：`MODEL` `BIG_MODEL` `MAX_BS` `DECODE_REQS` `LONG_PROMPT` `CTX_LEN` `SKIP_HEAVY`。
每个阶段的日志落在 `interview/results/logs/`，结果 JSON 落在 `interview/results/`。
某个阶段挂了不影响别的阶段，最后的 summary 会列出各阶段退出码。

## 依赖

| 脚本 | 需要 |
|---|---|
| 00–06, 09 | 本仓库的 `aios` + flashinfer（`python/` 已自动加入 `sys.path`，不必 `pip install -e .`） |
| 07, 08 | `transformers`（可选 `datasets`，没有就用本仓库源码当语料） |
| 10 | `pip install 'lm-eval[vllm]'` + `vllm` |
| 11 | `vllm` |

## 阶段一览

| 阶段 | 脚本 | 回答的题 | 关键产出 |
|---|---|---|---|
| 00 | `00_env_peak.py` | 一 #4 | 实测 HBM 带宽、GEMM 上限、roofline 拐点 |
| 01 | `01_roofline.py` | 一 #1 #3 #4，五 Q4 | 各 (phase, bs, ctx) 的 AI / MFU / MBU |
| 02 | `02_launch_overhead.py` | 一 #9，三 Q1 Q4 Q8 | 每 step kernel 数、host launch 时间、host/device 比 |
| 03 | `03_throughput_ablation.py` | 二 Q9 | 串行 → static → continuous → +graph 的阶梯因子 |
| 04 | `04_graph_buckets.py` | 三 Q5 Q6 Q7 | 四种桶预设的捕获耗时/显存、padding 浪费 vs 实际加速 |
| 05 | `05_prefill_stall.py` | 二 Q1 Q2 Q3 | 长 prompt 打断 decode 的停顿、chunked prefill 投影 |
| 06 | `06_graph_capture_pitfalls.py` | 三 Q2 Q3 Q4 Q9，四 Q5，六(3)(8) | 12 个「能不能进 graph」的子进程实验 |
| 07 | `07_kv_distribution.py` | 一 #10，四 Q1–Q4 Q6 | KV 真实分布、scale 粒度 × 格式的 SNR/clip、跨域标定 |
| 08 | `08_fp8_error_vs_ctx.py` | 四 Q7 Q8 | 真实前向下 fp8 KV 的 PPL/ΔNLL 随位置变化、K vs V 归因 |
| 09 | `09_mem_accounting.py` | 二 Q5，四 Q9，五 Q3 | 显存账本、block table 开销、容量倍数 vs 吞吐倍数 |
| 10 | `10_fp8_eval.sh` | 四 Q7 | lm_eval 跑到底的 fp16 / fp8_e4m3 / fp8_e5m2 对比 |
| 11 | `11_needle.py` | 四 Q7 Q8 | needle-in-a-haystack 网格，fp16 vs fp8 |

## 为什么有些脚本必须分进程跑

* `aios.core.set_global_ctx` 是进程级单例；
* `FlashInferBackend.init_capture_graph` 里 `assert self.capture is None`
  （[fi.py](../../python/aios/attention/fi.py)），一个进程只能有一套桶配置；
* stream capture 失败会污染 CUDA context，所以 `06` 的每个用例都单独 fork。

所以 01/02/03/09 各跑 eager 与 graph 两次，04 每个预设一次，11 每个 kv dtype 一次，
`run_all.sh` 已经安排好，`merge_report.py` 负责横向对齐。

## 关于诚实

* 没跑到的条目在 `RESULTS.md` 里显示 `—`。**不要**用估计值补上——
  这套脚本存在的原因，就是上一版 FP8 报告把「预期值」写成了「实测值」。
* 用了 `--limit` 的 eval 结果必须连同 limit 一起报；小样本下
  「差异小于 stderr」不等于「没有退化」，只等于「样本量不足以判断」。
* `08` 的语料如果退化成本仓库源码，报告里会写明；重复文本会让长上下文结论偏乐观。
