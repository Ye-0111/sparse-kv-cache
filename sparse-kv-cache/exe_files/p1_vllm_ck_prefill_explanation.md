# Stage P1 实测验收报告：海光 DCU `vLLM V1` 连续 `HND` CK-Prefill + 直通 PagedAttention Decode 算子破局

> **实测平台与配置**：海光 `K100_AI`（64 GiB HBM，DTK-25.04.2）；镜像内置 `vllm 0.9.2+das.opt1.dtk25042`、`flash_attn 2.6.1+das.opt1.dtk2504`；模型 `Qwen/Qwen3-8B`（BF16，`do_sample=False`，`enable_thinking=False`，`seed=42`，`gpu_memory_utilization=0.85`）；方案一工作区非侵入扩展（`HYGON_VLLM_EXT_ENABLE=1`）。  
> **数据、脚本与图表**：[p1_vllm_ck_optimization.json](../results/p1_vllm_ck_optimization.json) | [p1_vllm_ck_optimization.csv](../results/p1_vllm_ck_optimization.csv) | [bench_p1_vllm_ck.py](../scripts/bench_p1_vllm_ck.py) | [p1_vllm_ck_bench.log](../logs/p1_vllm_ck_bench.log)  
> **对比总图**：![Stage P1 海光 DCU vLLM V1 CK-Prefill 与 Decode 对比图](../results/figures/p1_vllm_ck_prefill_speedup.png)

---

## 0. 一句话核心结论

在不修改容器镜像和公共 `site-packages`、不手写 C++/HIP 算子的前提下，通过工作区动态插件（[src/sitecustomize.py](../src/sitecustomize.py) + [src/tiered_kv/vllm_ext/](../src/tiered_kv/vllm_ext/)）完成 Stage P1 全部 **11 项 Pass Gate（`11/11 PASS`）** 与 **23 项单元测试（`23 passed, 0 failed`）**：

1. **32K 冷预填充（TTFT）最高提速 `46.83×`**：
   - `vLLM V1` + `HygonCKFlashAttentionBackend`（`Full-Prefill`, `max_num_batched_tokens=33024`, `block_size=64`）将 32K TTFT 从原生 `V1 Default (Triton)` 的 **`438.21 s`** 与 `V0 (ROCmFlashAttn)` 的 **`92.46 s`** 压低到 **`9,357.73 ms`（`9.36 s`）**，分别提速 **`46.83×`** 与 **`9.88×`**（甚至快于 `Native HF` 的 `10.47 s`）。
   - `Chunked-2048`（`max_num_batched_tokens=2048`, `block_size=64`）将 32K TTFT 压低到 **`12,103.08 ms`（`12.10 s`）**，相对 `V1 Triton` 提速 **`36.21×`**、相对 `V0 FlashAttn` 提速 **`7.64×`**。
2. **Decode 延迟达标且消除 `V1` 32K 调度回退**：
   - 在定位到 `FlashAttentionImpl.forward -> vllm_flash_attn_varlen_func` 在分段图模式（piecewise HIPGraph）下存在 36 层 Python eager 包装开销及 `max_seqlen_k=32768` 切分代价（初测 32K ITL 为 `54.35–54.83 ms`）后，增加**纯解码直通 `flash_attn_2_cuda.paged_attention` 快速路径（`> 8K` 自动采用 `max_seqlen_k=0`）**，将 32K Decode ITL 中位数降至 **`52.172 ms`（Full-Prefill）** 与 **`52.534 ms`（Chunked-2048）**，均满足 **`≤ 53.0 ms`** 门禁。
3. **精度、长程召回与前缀缓存 100% 达标**：
   - `512` 与 `8192` 长度下两种模式与 Native HF（[m1_alignment.json](../results/m1_alignment.json)）均达 **`33/33`（`100%`）逐 Token 完全一致**；
   - Exp-2（16K / 32K 6 针 120 步）召回率 **`0.8333`**（`F=0.8, M=0.9, B=0.8`）；
   - Exp-3（16K 共享前缀 + 6 路 2K 提问）V1 Prefix Cache 冷写 TTFT 从 V0 的 `26.38 s` 降至 **`4.81 s`（提速 `5.48×`）**，命中后 **`755.71 ms`**，整轮 6 请求耗时从 `46.55 s` 降至 **`24.91 s`（提速 `1.87×`）**，平均召回率 **`1.0000`**；
   - `block_size=16` 安全门卫拦截 V0 静默乱码与 V1 Triton 回退，且未设 `HYGON_VLLM_EXT_ENABLE=1` 时 `sitecustomize` 对原生环境 **零侵入、零导入**。

---

## 1. 工程实现与关键问题根因

### 1.1 非侵入式激活与 `block_size=64` 安全护栏
- **按需注入（[src/sitecustomize.py](../src/sitecustomize.py) + [src/tiered_kv/vllm_ext/__init__.py](../src/tiered_kv/vllm_ext/__init__.py)）**：仅当 `HYGON_VLLM_EXT_ENABLE=1` 且 `PYTHONPATH` 包含工作区 `src/` 时挂钩 `RocmPlatform.check_and_update_config`、`CacheConfig` 与 `RocmPlatform.get_attn_backend_cls`，并自动覆盖 `vLLM V1` 的 `multiprocessing.spawn` Worker 子进程；未设置环境变量时，连 `vllm` 与 `tiered_kv` 模块都不会被导入。
- **门卫保护（`validate_or_default_hygon_block_size`）**：缺省 `block_size=None` 时自动设 `64`；若在 V0 (`VLLM_USE_FLASH_ATTN_PA=1`) 传入 `block_size=16` 则直接抛出 `ValueError` 阻断静默乱码；在 V1 下默认拒绝 `block_size=16` 以免回退到 `438.2 s` 的 Triton 路径（仅显式设 `HYGON_ALLOW_TRITON_BS16=1` 时放行对照测试）。

### 1.2 Prefill 破局：4D ROCm Paged KV 到连续 HND CK FlashAttention
容器内 `ops.reshape_and_cache_cuda` 写入的 4D 分页缓存物理形状为：
- `key_cache`: `[num_blocks, num_kv_heads, 64, head_dim]`
- `value_cache`: `[num_blocks, num_kv_heads, head_dim, 64]`

[hygon_ck_attn_backend.py](../src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py) 的 `HygonCKFlashAttentionImpl` 按请求长短与缓存状态在 `forward` 中分三路执行（配合 `HygonCKFlashAttentionMetadataBuilder` 利用 CPU NumPy 数组零同步构建 `hygon_req_plans`）：
- **Case A（无前缀冷预填充 / Chunk-0）**：直接对当步 NHD `key`/`value` 做 `transpose(0, 1).unsqueeze(0)` + GQA `repeat_interleave(4)`，送入 PyTorch `SDPBackend.FLASH_ATTENTION`（CK FlashAttention），同时按常规路径写入分页 KV 缓存。
- **Case B（Chunked-2048 后续 Chunk 或 Prefix Cache 后缀）**：调用 `gather_paged_kv_to_hnd` 通过 4D `permute` 还原为连续 HND（单测验证与原生布局误差 **`0.0`**），再走 `run_ck_hnd_attention`（使用 `causal_lower_right(q_len, s_len)` 处理后缀因果掩码）。
- **Case C（混合批次中的短请求 / Decode 请求）**：对 `q_len == 1` 直接走 `flash_attn_2_cuda.paged_attention`，其余短请求走 `vllm_flash_attn_varlen_func`。

### 1.3 Decode 优化定位：为何初测 32K 为 `54.35–54.83 ms`，优化后降至 `52.17–52.53 ms`
在首次实测 P1 全量基准时，9/11 项 Pass Gate 全部通过，仅 32K Decode ITL 为 **`54.350 ms`（Full）** / **`54.825 ms`（Chunked）**，略高于 `53.0 ms` 门禁。通过容器内 36 层独立微基准与源码排查确认两项根因：
1. **分段 HIPGraph 下的 36 层 Python 包装开销**：`vLLM V1` 默认 `full_cuda_graph=False`（`splitting_ops=["vllm.unified_attention_with_output"]`），Attention 在 Python Eager 中每步被调用 36 次。原路径经由 `FlashAttentionImpl.forward -> vllm_flash_attn_varlen_func`，每层都执行环境变量读取、未使用的 GPU 张量分配 `torch.empty_like(cu_seqlens_q)` 及切片拷贝；在 `seq_len=512` 下仅这一层 Python/调度包装就使 36 层 Attention 耗时从 `1.391 ms` 涨到 `6.006 ms`。
2. **`max_seqlen_k=32768` vs `0` 的内核切分启发式差异**：`V0 ROCmFlashAttentionImpl` 在 CUDA Graph 下向 `flash_attn_2_cuda.paged_attention` 传入 `max_seqlen_k=0`，而 `V1` 的 `vllm_flash_attn_varlen_func` 传入了 `max_seqlen_k=32768`。容器内实测 36 层 `paged_attention` 显示：
   - `seq_len <= 8192` 时 `max_seqlen_k=seq_len` 更快（如 `512`: `1.205 ms` vs `1.647 ms`；`8192`: `2.925 ms` vs `3.820 ms`）；
   - `seq_len >= 16384` 时 `max_seqlen_k=0` 明显更快（`16384`: `8.196 ms` vs `9.305 ms`；`32768`: **`18.884 ms` vs `21.402 ms`**，快 **`2.518 ms/step`**），且两者在 `277..32768` 与 `B=4` 混合长度批上输出 **逐比特完全一致（`max_abs_diff = 0.0`）**。

因此在 `HygonCKFlashAttentionImpl` 中加入纯解码直通快速路径（`max_query_len == 1` 且无 Cascade/Local/FP8 等特殊标志时，跳过 `super().forward` 与 `varlen` 包装，按 `max_seqlen_k > 8192` 自适应传 `0` 直调 `_fa2_cuda.paged_attention`），实测将 32K Decode ITL 从 `54.35–54.83 ms` 降回 **`52.172–52.534 ms`**，顺利压入 `≤ 53.0 ms` 门禁。

---

## 2. 端到端实测对比数据

### 2.1 `512` / `8K` / `16K` / `32K` Prefill TTFT、Decode ITL 与精度总表

以下均在同机 `K100_AI`（`Qwen3-8B` BF16，贪心解码 `33` tokens 统计 TTFT 与 32 步连续 ITL，每组 3 次重复取中位数）上测得：

| 引擎 / 配置 | 后端与块大小 | `512` TTFT / ITL | `8K` TTFT / ITL | `16K` TTFT / ITL | `32K` TTFT / ITL (P95) | `32K` 吞吐 / 峰值显存 | `512 & 8K` 对齐 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vLLM V1 Default`** | `Triton`, `bs=16`, `Chunked-2048` | `218.9 ms` / `36.00 ms` | `13.04 s` / `36.70 ms` | `81.30 s` / `40.19 ms` | `438.21 s` / `49.32 ms` (`51.33 ms`) | `20.25 tok/s` / `56,161 MiB` | `33/33` & `33/33` |
| **`vLLM V0 (FlashAttn Graph)`** | `ROCmFlashAttn`, `bs=64`, 全图 | `240.2 ms` / `32.86 ms` | `2.45 s` / `34.99 ms` | `15.04 s` / `39.53 ms` | `92.46 s` / `50.73 ms` (`51.89 ms`) | `19.73 tok/s` / `54,153 MiB` | `33/33` & `33/33` |
| **`Native HF (repeat_kv SDPA)`** | CK FlashAttn + PyTorch Eager | `237.8 ms` / `67.12 ms` | `2.15 s` / `92.84 ms` | `6.54 s` / `207.98 ms` | `10.47 s` / `246.87 ms` | ~`4.05 tok/s` / — | 参照基线 |
| **`P1: V1 Hygon CK (Chunked-2048)`** | `HygonCK`, `bs=64`, `Chunked-2048` | `211.4 ms` / `32.62 ms` | `2.02 s` / `36.36 ms` | `4.71 s` / `41.76 ms` | **`12.10 s`** / **`52.53 ms`** (`54.47 ms`) | `18.93 tok/s` / `58,438 MiB` | **`33/33` & `33/33`** |
| **`P1: V1 Hygon CK (Full-Prefill)`** | `HygonCK`, `bs=64`, `batched=33024` | **`209.4 ms`** / `33.05 ms` | **`1.76 s`** / `36.41 ms` | **`3.81 s`** / `40.87 ms` | **`9.36 s`** / **`52.17 ms`** (`54.89 ms`) | `19.02 tok/s` / `58,544 MiB` | **`33/33` & `33/33`** |

- **32K Prefill 加速倍数**（来源 [p1_vllm_ck_optimization.json](../results/p1_vllm_ck_optimization.json) `baseline_speedups_32k`）：
  - `Full-Prefill`：`9,357.727 ms`，相比 `V1 Triton`（`438,206.277 ms`）快 **`46.83×`**，相比 `V0 ROCmFlashAttn`（`92,462.093 ms`）快 **`9.88×`**；
  - `Chunked-2048`：`12,103.078 ms`，相比 `V1 Triton` 快 **`36.21×`**，相比 `V0 ROCmFlashAttn` 快 **`7.64×`**。
- **KV 池与并发容量口径**：在 `gpu_memory_utilization=0.85` 下，`Chunked-2048` 分配 `4,267` blocks，`Full-Prefill` 与 `Prefix Cache` 分配 `3,975` blocks（`block_size=64`，每块 `9.00 MiB`；32K 上下文含 512 blocks = `4.50 GiB`，纯 HBM 全量并发壁垒仍约为 7–8 路，正是后续 Stage P2/P3 分级卸载与稀疏缩容的着力点）。

### 2.2 Exp-2 多位置 6 针长解码召回（120 步）与 Exp-3 `16K+2K` 共享前缀复用

**Exp-2（每组 5 个样本 × 6 针，生成 120 tokens）**：

| 引擎 / 配置 | 16K 总召回 (`前 / 中 / 后`) | 16K TTFT / ITL | 32K 总召回 (`前 / 中 / 后`) | 32K TTFT / ITL |
| :--- | :---: | :---: | :---: | :---: |
| `V0 bs=16 (被 P1 门卫阻断)` | `0.0000` (`0.0 / 0.0 / 0.0`) | `14.95 s` / `34.15 ms` | `0.0000` (`0.0 / 0.0 / 0.0`) | `91.67 s` / `40.18 ms` |
| `vLLM V1 Default (Triton, bs=16)` | `0.8333` (`0.8 / 0.9 / 0.8`) | `81.92 s` / `40.16 ms` | `0.8333` (`0.8 / 0.9 / 0.8`) | `439.47 s` / `48.53 ms` |
| `vLLM V0 (ROCmFlashAttn, bs=64)` | `0.8333` (`0.8 / 0.9 / 0.8`) | `15.01 s` / `39.90 ms` | `0.8333` (`0.8 / 0.9 / 0.8`) | `92.43 s` / `50.95 ms` |
| **`P1: V1 Hygon CK (Full-Prefill, bs=64)`** | **`0.8333`** (`0.8 / 0.9 / 0.8`) | **`3.75 s`** / `40.27 ms` | **`0.8333`** (`0.8 / 0.9 / 0.8`) | **`9.27 s`** / `52.68 ms` |

**Exp-3（`16K` 共享前缀 + 6 路 `2K` 私有提问 × 64 步，重复 3 轮，轮间 `reset_prefix_cache`）**：

| 引擎 / 配置 | Req 0 冷写 TTFT | Req 1..5 命中 TTFT 中位数 | 6 请求整轮耗时 | 平均召回率 |
| :--- | :---: | :---: | :---: | :---: |
| `vLLM V0 (ROCmFlashAttn, bs=64)` | `26,380.50 ms` (`26.38 s`) | `833.75 ms` | `46,546.96 ms` (`46.55 s`) | `1.0000` |
| **`P1: V1 Hygon CK (bs=64)`** | **`4,812.00 ms` (`4.81 s`, `5.48×` 加速)** | **`755.71 ms`** | **`24,913.18 ms` (`24.91 s`, `1.87×` 加速)** | **`1.0000`** |

---

## 3. Stage P1 全部 11 项 Pass Gate 与测试验收清单

### 3.1 Pass Gate P1（11/11 全部通过）

| 门禁检查项 (`evaluate_pass_gate_p1`) | 判定门槛 | 实测结果 | 状态 |
| :--- | :---: | :---: | :---: |
| `chunked_512_match_33_33` | `== 33` | `33 / 33` | **PASS** |
| `chunked_8k_match_33_33` | `== 33` | `33 / 33` | **PASS** |
| `full_512_match_33_33` | `== 33` | `33 / 33` | **PASS** |
| `full_8k_match_33_33` | `== 33` | `33 / 33` | **PASS** |
| `chunked_32k_ttft_under_18s` | `< 18,000.0 ms` | `12,103.078 ms` | **PASS** |
| `full_32k_ttft_under_14s` | `< 14,000.0 ms` | `9,357.727 ms` | **PASS** |
| `chunked_32k_decode_le_53ms` | `<= 53.0 ms` | `52.534 ms` | **PASS** |
| `full_32k_decode_le_53ms` | `<= 53.0 ms` | `52.172 ms` | **PASS** |
| `exp2_16k_recall_ge_08333` | `>= 0.8333` | `0.8333` | **PASS** |
| `exp2_32k_recall_ge_08333` | `>= 0.8333` | `0.8333` | **PASS** |
| `exp3_prefix_recall_100` | `== 1.0` | `1.0` | **PASS** |

### 3.2 离线单测与隔离性验证
- 命令：`./scripts/run_in_dcu.sh pytest -v tests/`（外层未设 `HYGON_VLLM_EXT_ENABLE`）。
- 结果：**`23 passed, 3 warnings, 0 skipped, 0 failed`**（含 M1–M4 原有 18 项单测，以及 [tests/test_p1_hygon_vllm_ck.py](../tests/test_p1_hygon_vllm_ck.py) 的 5 项测试：`test_sitecustomize_isolation`、`test_block_size_64_guard_and_auto_default`、`test_4d_paged_kv_gather_bitwise_exact`、`test_hygon_ck_v1_impl_full_chunked_and_mixed_batches`、`test_direct_paged_decode_short_and_long_bitwise_exact`）。

---

## 4. 下一步演进接口（通往 Stage P2 & Stage P3）

Stage P1 已在 `vLLM V1` 引擎内彻底扫除 32K Prefill 算子墙并锁定安全高效的 `block_size=64`（单层块刚好 `256 KiB = 64 × 4K` 页）：
1. **Stage P2（[VLLM_OPTIMIZATION_PLAN.md](../VLLM_OPTIMIZATION_PLAN.md)）**：基于 `vLLM V1` 的 `KVConnectorBase_V1` 构建 `flat_ssd_io.py`（4 KiB 页对齐单文件扁平 SSD 池 + 高 QD 批量 `O_DIRECT` 冷读）与 `vllm_tiered_connector.py`（Clean-Evict 异步写回 + `issue/finish` 两阶段非阻塞加载，打通 `HBM ↔ Pinned DDR ↔ SSD` 三级卸载）。
2. **Stage P3**：在 `block_size=64` 物理槽位不变的前提下，构建 `subblock_summary.py`（每块 `4×16` INT8 子块摘要常驻 HBM）与 `global_lru_planner.py`（前 2 层全量 + 第 2..35 层全局单层 Exact-LRU + Prefill 尾部预热），突破单卡 64 GiB 仅 8 路 32K 并发的硬上限。
