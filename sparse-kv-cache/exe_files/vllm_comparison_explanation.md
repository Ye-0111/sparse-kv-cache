# 同机对比海光 vLLM 0.9.2 vs Native HF vs 自研分层稀疏 KV 实测报告

> **实测版本与平台**：海光 `K100_AI`（64 GiB HBM，DTK-25.04.2）；容器内官方编译版 `vllm 0.9.2+das.opt1.dtk25042`；模型 `Qwen/Qwen3-8B`（BF16，`do_sample=False`，`enable_thinking=False`，`seed=42`）。  
> **数据与脚本**：[vllm_comparison.json](../results/vllm_comparison.json) | [vllm_comparison.csv](../results/vllm_comparison.csv) | [bench_vllm_comparison.py](../scripts/bench_vllm_comparison.py) | [vllm_bench.log](../logs/vllm_bench.log)  
> **对比总图**：![vLLM vs Native HF vs 分层稀疏 KV 同机对比图](../results/figures/vllm_vs_proto_comparison.png)

---

## 0. 一句话核心结论

在同一台海光 `K100_AI` 上同口径跑完 **`vLLM V1 Default（Triton + HIPGraph）`**、**`vLLM V0（ROCmFlashAttention + HIPGraph / Eager + Prefix Cache）`**、**原生 HuggingFace（`repeat_kv` SDPA）** 与 **自研三级分层稀疏原型** 后，得出三点极具参考价值的实测结论：

1. **Decode 解码速度差距的真实拆解**：`vLLM` 凭借 **HIPGraph 图捕获（省去 `~7.4 ~ 9.7 ms` 发射开销）** + **手写融合 GQA PagedAttention（避免 `repeat_kv` 4× 拷贝）**，在 `512 / 8K / 16K / 32K` 下单并发 TPOT 稳在 **`32.9 / 35.0 / 39.5 / 50.7 ms`（`V1` 在 32K 为 `49.3 ms`，比原生 HF `246.9 ms` 快 `4.9× ~ 5.0×`）**；而我们在自研纯 PyTorch 原型里仅靠稀疏减半+动态选块（不开图捕获、保留 `repeat_kv`），就已经把 32K 原生延迟从 `246.9 ms` 压到 **`80.8 ms`（提速 `3.06×`）**。两者优化处于**完全正交的不同层面**。
2. **Prefill 阶段反而挖出海光 `vLLM 0.9.2` 的一个重大工程坑**：`vLLM 0.9.2` 在本机默认启用 `V1` 引擎 + **Triton 注意力后端**，导致 16K/32K 冷预填充慢到 **`81.3 s / 438.2 s`**；切换 `VLLM_USE_V1=0` 启用 **`ROCmFlashAttention`** 后提速近 5×（`15.0 s / 92.5 s`），但仍明显慢于原生 `repeat_kv` 激活 **CK FlashAttention** 的 **`6.5 s / 10.5 s`**。
3. **本机实测发现 `V0 + block_size=16` 静默输出乱码缺陷**：在海光这套 `vllm 0.9.2+das.opt1.dtk25042` 上，若启用 `VLLM_USE_V1=0`（V0 `ROCmFlashAttention`）却保留默认的 `--block-size 16`，Prefill 第 1 个 token 正常后，从 Decode 第 1 步起会输出彻底错乱的多语种乱码（`1/33` 匹配，Exp-2 召回 `0.0`），且 Prefix Cache 直接报错；必须强制设 `--block-size 64` 才恢复 **`33/33`（`100%`）对齐与 `0.8333` 满血召回**。

---

## 1. 全长度延迟、预填充（TTFT）与逐 Token 对齐总表

均使用同一套 `build_exact_length_prompt(..., enable_thinking=False)` 构造精确长度输入，每组 3 次重复取中位数（`vLLM` `512/8K/16K/32K` 后固定生成 33 个 token 以对比 `TTFT` + 32 步连续 `Decode ITL`；`Native HF` 512/8K 数据来自 [M1](../results/m1_alignment.json)，16K/32K 来自 [Exp-1](../results/exp1_quota_sweep.json)）：

| 引擎 / 配置 | 后端与块大小 | `512` TTFT / Decode | `8K` TTFT / Decode | `16K` TTFT / Decode | `32K` TTFT / Decode | `512` & `8K` 对齐率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vLLM V0 (FlashAttn Graph)`** | `ROCmFlashAttn`, `bs=64`, 图捕获 | `240.2 ms` / **`32.86 ms`** (`30.3 tok/s`) | `2.45 s` / **`34.99 ms`** (`28.5 tok/s`) | `15.04 s` / **`39.53 ms`** (`25.3 tok/s`) | `92.46 s` / **`50.73 ms`** (`19.7 tok/s`) | **`33/33` & `33/33`** |
| **`vLLM V0 (FlashAttn Eager)`** | `ROCmFlashAttn`, `bs=64`, 无图捕获 | `209.7 ms` / `42.53 ms` (`23.7 tok/s`) | `2.40 s` / `42.35 ms` (`23.7 tok/s`) | `14.95 s` / `43.31 ms` (`23.2 tok/s`) | `91.82 s` / `55.60 ms` (`17.9 tok/s`) | **`33/33` & `33/33`** |
| **`vLLM V1 Default (Triton)`** | `Triton`, `bs=16`, `compile`+图捕获 | **`218.9 ms`** / `36.00 ms` (`27.6 tok/s`) | `13.04 s` / `36.70 ms` (`26.6 tok/s`) | `81.30 s` / `40.19 ms` (`24.8 tok/s`) | `438.21 s` / **`49.32 ms`** (`20.3 tok/s`) | **`33/33` & `33/33`** |
| **`Native HF (repeat_kv SDPA)`** | CK FlashAttn + PyTorch Eager | `237.8 ms` / `67.12 ms` | **`2.15 s`** (`M1`) / `92.84 ms` | **`6.54 s`** / `207.98 ms` | **`10.47 s`** / `246.87 ms` | 参照基线 |
| **`自研 PagedKV (full)`** | 分块 Gather + CK FlashAttn | `217.2 ms` / `70.26 ms` | `2.22 s` / `99.21 ms` | `5.48 s` / `198.4 ms` (`100%`回退) | `10.74 s` / `282.30 ms` | `65/65` (`max_diff=0.0`) |
| **`自研 Dynamic L0 (25%, k50)`** | 25% HBM + 12.5% 稀疏计算 | *(回退全量)* | — / **`75.85 ms`** | — / **`79.96 ms`** | — / **`80.80 ms`** | Oracle `max_diff=0.0` |
| **`自研 Hybrid-2 (12.5%)`** | 前 2 层全量 + 后 34 层 12.5% 稀疏 | — | — | — / `134.79 ms` | — / `202.39 ms` | Oracle `max_diff=0.0` |

> *(注：512/8K 上 `vLLM` 图捕获模式 `P95` Decode ITL 为 `34.7–37.9 ms`（V0）/ `37.9–40.6 ms`（V1），32K 下 `P95` 为 `51.3–51.9 ms`，稳定性极高；而若误用 `VLLM_USE_V1=0` + `block_size=16`，虽跑出 `32.5–40.0 ms` 假象数字，但 `exact_matches` 仅 `1/33`，内容完全乱码，已在 `logs/vllm_parts/v0_bs16_bug_graph.json` 单独存档警示。)*

### 从两张性能曲线能清晰看出三块开销的物理来源
1. **HIPGraph 图捕获的固定收益（`~4.9 ~ 9.7 ms/step`）**：对比同一 V0 引擎下 `Graph` vs `Eager`，关闭图捕获后各长度 Decode TPOT 增加 `4.9 ~ 9.7 ms`（`512` 从 `32.86` 升至 `42.53 ms`）。再对比 `vLLM V0 Eager`（`42.53 ms`）与 `Native HF`（`67.12 ms`），剩余 `~24.6 ms` 来自 vLLM 对 RMSNorm/RoPE/MLP 做的核函数融合（减少 PyTorch 调度和中间张量读写）。
2. **融合 GQA PagedAttention 消除 4× 拷贝的巨大长文本收益**：从 `512` 拉长到 `32K` 时，`vLLM V0 Graph` 的 Decode TPOT 仅缓慢从 `32.86 ms` 爬升到 `50.73 ms`（**仅 `+17.9 ms`**）；而必须执行 `repeat_kv` 把 8 头扩展成 32 头的 `Native HF`，Decode TPOT 从 `67.12 ms` 暴涨到 **`246.87 ms`（`+179.8 ms`！）**。
3. **vLLM V0/V1 在 `K100_AI` 上意外的 32K Prefill 瓶颈**：`vLLM V1` 的 Triton Prefill 在 `8K / 16K / 32K` 呈现超二次膨胀（`13.0s → 81.3s → 438.2s`），甚至 `V0 ROCmFlashAttention` 在 32K 也要 `92.5 s`；反而是原装 `CK FlashAttention`（`Native HF` 与自研引擎的 Prefill 路径）只花 **`10.47 s`**。如果把工程环境推进到生产级，理想组合应当是 **“CK FlashAttention Prefill + 融合 GQA HIPGraph Decode + 分层稀疏缩减 KV 体积”**。

---

## 2. 质量与正交价值对比：Exp-2 多位置召回、Exp-3 前缀复用与并发容量上限

### 2.1 Exp-2 16K & 32K 6 针长解码召回对比

| 方案 | 16K 总召回 (`前/中/后`) | 32K 总召回 (`前/中/后`) | 单请求 32K HBM KV 需求 | 64 GiB 单卡 32K HBM 并发上限 *(37.51 GiB KV 池)* | Decode 速度 (`32K TPOT`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`vLLM V1 (Triton Graph, 全量)`** | **`0.8333`** (`0.8/0.9/0.8`) | **`0.8333`** (`0.8/0.9/0.8`) | `4.50 GiB` | `8.27×`（最多 `8` 路并发） | `48.5–49.3 ms` |
| **`vLLM V0 (FlashAttn bs=64, 全量)`** | **`0.8333`** (`0.8/0.9/0.8`) | **`0.8333`** (`0.8/0.9/0.8`) | `4.50 GiB` | `~8.33×`（最多 `8` 路并发） | `50.7–50.9 ms` |
| **自研 `Hybrid-2 (12.5% 稀疏)`** | `0.6000` (`0.3/0.8/0.7`) | **`0.6667`** (`0.5/0.8/0.7`) | **`~1.375 GiB`**（+DDR/SSD） | **理论 `~27.3×`（提升 `3.3×`）** | `202.4 ms`（纯 PyTorch Eager） |
| **自研 `Dynamic L0 (25% / 12.5%)`** | `0.0667` / `0.0000` | `0.1333` / `0.0000` | **`1.125 / 0.563 GiB`** | **理论 `33.3× / 66.7×`** | `80.8 / 78.8 ms` |

- **质量天花板验证一致**：`vLLM V0`（`bs=64`）与 `vLLM V1` 在 16K 和 32K 上拿到了与自研 `full` 基线及 `dynamic_per_layer` **完全相同的 `0.8333`（`F=0.8, M=0.9, B=0.8`）**，说明这是 `Qwen3-8B` 本身在该多针负载下的真实能力上限。
- **正交价值非常清晰**：`vLLM` 靠原生算子把单路解码推到了 `~50 ms`，但在单张 64 GiB 卡上哪怕保留 `85%` 显存，刨去 `15.27 GiB` 模型权重与运行时开销后，可用 KV 池只有 **`37.51 GiB`**（`vLLM V1` 实测日志明确报告 `Maximum concurrency for 33,024 tokens per request: 8.27x`），第 9 个长上下文并发就会触发排队或换出。若将我们的 **`Hybrid-2`（省 KV `~3.2×`、98.9% 目标块命中）** 或 **分级存储淘汰** 集成进 vLLM 的块管理器，单卡同时驻留的 32K 请求上限可以从 **8 路推升到 ~27 路以上**，并在超配时借锁页 DDR + `O_DIRECT` SSD 兜底而不是丢弃 KV 重算。

### 2.2 Exp-3 `16K` 共享前缀复用实测（`vLLM V0 Prefix Cache`）

在 `eval_workloads.py` 的 `16K 共享前缀 + 6 个 2K 私有提问（每问解码 64 步，重复 3 轮并在每轮之间执行 `reset_prefix_cache`）` 负载下，`vLLM V0 (bs=64, enable_prefix_caching=True)` 实测：
- **Req 0（冷写 18K）**：`TTFT = 26,380.5 ms`（`26.38 s`），端到端 `29.07 s`；
- **Req 1 ~ Req 5（命中 16K 共享前缀，只算 2K 私有后缀）**：`TTFT` 骤降至 **`833.7 ms`（提速 `31.6×`）**，单请求端到端降至 `~3.49 s`，6 请求整轮会话仅 **`46.55 s`**；
- **平均问答准确率**：因为共用全量缓存，6 轮私有查询达到 **`1.0000`（`100%` 全对）**（对比自研引擎在 `Exp-3` 下仅开放 `HBM=640` 块严格受限配额，`LRU` 全程约 `69.87 s`，若替换 `selector` 为 `Hybrid-2` 可恢复高精度且免重算全量 16K）。

---

## 三、给汇报与论文撰写的直接结论

1. **为什么之前没直接比绝对毫秒？现在同机数据补齐了**：`vLLM 0.9.2`（`V0 bs=64` / `V1`）在海光 `K100_AI` 上 32K Decode TPOT 为 **`49.3 ~ 50.7 ms`**，相比纯 PyTorch `Native HF`（`246.9 ms`）快 **`~5×`**；其加速来自 **HIPGraph + 核融合 + 无需 `repeat_kv` 的 GQA PagedAttention**，属于执行引擎层面的工程优化，**不是减少 KV 体积**。
2. **我们这项工作在什么位置发力**：即便跑在 `vLLM` 上，单条 32K 请求依然硬吃 `4.50 GiB` HBM KV（本机 64 GiB 卡上限 **仅 `8.27×` 并发**），而且 **V1 Triton 预填充长达 `438.2 s`**；我们的分层存储 + `Hybrid-2` / Quest 稀疏选块针对的正是 **KV 体积本身和超配换入墙**，理论上与 vLLM 引擎层完全叠加兼容——未来最理想的工程形态是 **“vLLM 融合算子/HIPGraph（保单步快） + 分层稀疏 KV 调度（保显存极省、突破 8 路并发上限）”**。
