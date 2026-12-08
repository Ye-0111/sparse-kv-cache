# M1 实验结果详细解读与工程记录

> **对应实验阶段**：阶段 M1（分块物理池、全量无驱逐 `PagedKVEngine (full)` 与原生 HuggingFace `100%` 严格对齐验证）  
> **数据真值来源**：[m1_alignment.json](../results/m1_alignment.json)、[m1_align.yaml](../configs/m1_align.yaml)  
> **运行脚本与单测**：[m1_verify_alignment.py](../scripts/m1_verify_alignment.py)、[test_m1_core.py](../tests/test_m1_core.py)  
> **结果对比图表**：![M1 对齐与性能对比图](../results/figures/m1_alignment_comparison.png)

---

## 0. 一句话全局结论

M1 完成了自研核心骨架（[block_meta.py](../src/tiered_kv/block_meta.py)、[storage_tiers.py](../src/tiered_kv/storage_tiers.py)、[qwen3_adapter.py](../src/tiered_kv/qwen3_adapter.py)、[engine.py](../src/tiered_kv/engine.py)），并在 `505`（非整块半截尾块）、`512`（整块边界）、`8192`（8K 长上下文）三组严格对照实验下**实现了对原生 `Qwen3-8B` BF16 贪心解码的逐位完全一致对齐（`65/65` 全中、`max_abs_diff = 0.0`、`pass_gate_m1 = true`）**。

---

## 1. 准确性与对齐验证结果（Native HF vs PagedKVEngine `full`）

三组用例均使用同一批 `Qwen3-8B`（BF16、`do_sample=false`、`enable_thinking=false`、`seed=42`），对比 Prefill 第 1 个输出 token 与后续 64 步 Decode（共 65 个输出 token）及全部词表 logits：

| 测试用例 | Prompt 长度 (`seq_len`) | 预留 HBM 块数 (`池大小 MiB`) | 精确 Token 匹配率 | Logits 最大绝对误差 (`max_abs_diff`) | 原生正 Margin 最小值 / 中位数 | 跨块边界次数 (`Opened` / `Sealed`) | 是否含 `<think>` | 结论 (`pass_case`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short_512` | `512`（整 32 块） | `64` (`144.0`) | **`65 / 65` (`100%`)** | **`0.0`** | `0.25` / `7.125` | `4` / `4` | `false` | **PASS** |
| `short_505_partial_tail` | `505`（31 整块 + 7 tok 尾块） | `64` (`144.0`) | **`65 / 65` (`100%`)** | **`0.0`** | `0.125` / `7.25` | `4` / `4` | `false` | **PASS** |
| `long_8k` | `8192`（整 512 块） | `544` (`1224.0`) | **`65 / 65` (`100%`)** | **`0.0`** | `0.25` / `6.0` | `4` / `4` | `false` | **PASS** |

### 关键对齐细节解读
1. **半截尾块（`short_505_partial_tail`）与跨块生命周期零误差**：
   - `505 = 31 × 16 + 7`，Prefill 结束后第 31 号物理块（总第 32 个逻辑块）处于未封口状态（`WRITING_TAIL`，有效长度 `7`）；
   - Decode 在第 `7, 23, 39, 55` 步写满当前尾块并触发 **Seal（封口）**，紧接着在第 `8, 24, 40, 56` 步**新开（Open）**物理块，全流程最终累计 `36` 块（`569` tokens，其中 `35` 个 `SEALED`、`1` 个 `WRITING_TAIL`）；
   - 每一步 Gather 严格裁去未写满槽位的无效 padding，确保注意力分母不含任何脏槽位数据，从而实现与连续张量原生实现的 **`0.0` 比特级一致**。
2. **原生 `top1-top2 margin = 0.0` 并列步（Tie）判据修正**：
   - 在 BF16 离散概率量化下，原生模型在 `short_512`（步 `20, 44, 55`）、`short_505_partial_tail`（步 `37, 51`）与 `long_8k`（步 `20`）上偶尔出现 Top-1 与 Top-2 logit 恰好相等（`margin = 0.0`）；
   - 通过采用逐步检查 `(max_abs_diff == 0.0) or (max_abs_diff < native_top1_top2_margin)`，既避免了除零误判，也确认了在这些极敏感步上 `PagedKVEngine` 同样保持 `max_abs_diff = 0.0`。

---

## 2. 性能与显存开销基准（M1 仅使用 `full` 全量模式）

| 用例 | 引擎类型 | Prefill 耗时 (ms) | Decode TPOT 中位数 / 均值 / P95 (ms) | E2E Peak Alloc (MiB) | E2E Peak Reserved (MiB) | Decode Peak Alloc (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `short_512` | Native HF (`repeat_kv` SDPA) | `237.80` | `67.123` / `68.022` / `73.065` | `15,748.86` (`15.38 GiB`) | `15,890.0` (`15.52 GiB`) | `15,729.66` |
| `short_512` | `PagedKVEngine (full)` | `217.15` | `70.257` / `70.729` / `73.455` | `15,838.86` (`15.47 GiB`) | `15,978.0` (`15.60 GiB`) | `15,781.18` |
| `short_505_partial_tail` | Native HF (`repeat_kv` SDPA) | `237.10` | `66.427` / `66.712` / `68.700` | `15,747.71` (`15.38 GiB`) | `15,892.0` (`15.52 GiB`) | `15,729.55` |
| `short_505_partial_tail` | `PagedKVEngine (full)` | `222.16` | `70.653` / `70.909` / `73.523` | `15,838.67` (`15.47 GiB`) | `15,966.0` (`15.59 GiB`) | `15,781.08` |
| `long_8k` | Native HF (`repeat_kv` SDPA) | `2,145.89` | `92.841` / `93.152` / `95.634` | `17,612.73` (`17.20 GiB`) | `17,884.0` (`17.46 GiB`) | `16,914.71` |
| `long_8k` | `PagedKVEngine (full)` | `2,221.43` | `99.210` / `99.593` / `101.997` | `17,972.73` (`17.55 GiB`) | `18,468.0` (`18.04 GiB`) | `17,010.56` |

### 工程观察与与下一阶段衔接
1. **分块 Gather 的轻量固定代价**：在 `full` 模式下，由于每步解码需从非连续 `HBMFixedPool` 槽位 `index_select` 拼接回连续 K/V 再传入 CK FlashAttention，TPOT 相比原生连续 `DynamicCache` 增加约 `+3.1 ~ +6.4 ms/token`（如 8K 下 `92.84 ms -> 99.21 ms`），且两者显存峰值接近（差额主要来自固定 144 / 1224 MiB 预分配池）。
2. **引入稀疏淘汰的动机已非常清晰**：`8K Full` 单靠 HBM 池就占用了 `1,224.0 MiB`（Decode 峰 `17,010.56 MiB`），且 TPOT 从短序列 ~70 ms 膨胀至 `99.21 ms`。下一步 **M2 阶段**将开启 **三层卸载 + `sliding_window` 块选择 + `Archive & Switch`**，用稀疏 KV 在保持精度与对齐的同时把 8K 显存峰值与 TPOT 双双打下来。
