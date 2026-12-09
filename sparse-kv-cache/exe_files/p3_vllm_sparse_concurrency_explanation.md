# Stage P3 实测验收报告：`Hybrid-2` 全局单层 Exact-LRU + `4×16` INT8 子块索引突破 32K 高并发墙

> **实测平台与配置**：海光 `K100_AI`（64 GiB HBM，DTK-25.04.2）；镜像内置 `vllm 0.9.2+das.opt1.dtk25042`、`flash_attn 2.6.1+das.opt1.dtk2504`；物理 NVMe 数据盘 `/workspace`（`ext4`）；模型 `Qwen/Qwen3-8B`（BF16，`do_sample=False`，`enable_thinking=False`，`seed=42`，`gpu_memory_utilization=0.85`）；方案一工作区非侵入扩展（`HYGON_VLLM_EXT_ENABLE=1` + `HYGON_P3_SPARSE_ENABLE=1`）。  
> **数据、脚本与图表**：[p3_vllm_sparse_concurrency.json](../results/p3_vllm_sparse_concurrency.json) | [p3_vllm_sparse_concurrency.csv](../results/p3_vllm_sparse_concurrency.csv) | [bench_p3_full_system.py](../scripts/bench_p3_full_system.py) | [p3_sparse_concurrency_bench.log](../logs/p3_sparse_concurrency_bench.log)  
> **对比总图**：![Stage P3 全局单层稀疏缓存高并发与带宽优化图](../results/figures/p3_vllm_sparse_concurrency.png)

---

## 0. 一句话核心结论

在不修改容器镜像、不改动 `site-packages` 源码、严格保留单卡 64 GiB 硬件与 `gpu_memory_utilization=0.85` 基准的前提下，Stage P3 将 **`Hybrid-2` 非对称 KV 架构 + `4×16` 仿射 INT8 子块摘要索引 + 全局单层 Exact-LRU 热池 + Prefill 尾部 Query 预热 + 1 层确定性零损前瞻 + 4 KiB 页对齐 Pinned DDR ↔ 扁平 `O_DIRECT` SSD 独享后端**（[subblock_summary.py](../src/tiered_kv/vllm_ext/subblock_summary.py) + [global_lru_planner.py](../src/tiered_kv/vllm_ext/global_lru_planner.py) + [__init__.py](../src/tiered_kv/vllm_ext/__init__.py)）正交接入 Stage P1/P2 `vLLM V1` 引擎，通过 Stage P3 全部 **9 项 Pass Gate（`9/9 PASS`）** 与离线/DCU 全量单元测试回归（**`31 passed, 0 failed, 0 skipped`**）：

1. **打破单卡 32K `7–8` 路并发硬天花板，实现 `16` 路与 `20` 路（总原始 KV `90.0 GiB`）零崩溃并发推理且召回率零损失**：
   - 同配置下原生 `vLLM V1` / Stage P1 全量 HBM 引擎面对 `16` 条独立 32K 请求时，峰值同时在线解码仅 **`7` 路**（其余 `9` 路排队等待换出）；
   - 开启 Stage P3（`V = 11,264` 虚拟块、`P_hot = 95,820` 单层槽位 = `23.3936 GiB`、`DDR = 26.0 GiB`、`Flat O_DIRECT SSD = 62.0 GiB`）后，**`16` 路同时在线 `16/16`（提升 `2.29×`）**，**`20` 路同时在线 `20/20`（提升 `2.86×`）**；
   - `20` 路压测期间主动触发 **`242,432` 个槽位（`59.1875 GiB`）** 独享 SSD 写盘溢出与 **`666,011` 次（`162.6003 GiB`）** `O_DIRECT` 读盘恢复，而全部 `20` 条 32K 请求的 Exp-2 多针事实提取均值召回率仍保持 **`0.8333`（`min=0.8333`，即 `20/20` 请求均无损）**，与 P1 全量注意力基准 **`0.8333`** 完全一致。
2. **彻底根治 M4 单层动态捆绑搬运膨胀，单请求解码 H2D 搬运量最高降低 `34.00×`**：
   - 将早期 M4 `dynamic_per_layer` 跨层整块捆绑的 `308,522.25 MiB/req`（`301.29 GiB/req`）拆解为按 `(layer_id, vblk_id)` 独立管理；
   - `16` 路并发均值为 **`9,074.109 MiB/req`（`8.86 GiB`，减少 `34.00×`，稳态 HBM 命中率 `88.94%`）**；`20` 路并发均值为 **`12,811.337 MiB/req`（`12.51 GiB`，减少 `24.08×`，稳态 HBM 命中率 `84.28%`）**。
3. **极轻 HBM 子块摘要开销 + 64-token 尾部预热消除冷启动尖峰 + `O(1)` 零残留释放**：
   - `4×16` 仿射 INT8 摘要在 `block_size=64` 物理核上实现 `1.0000`（`6/6`）针块召回（对比 `bs=64` 粗粒度 `0.8333`），32K 34 稀疏层全索引仅占 **`140.27 MiB`**（占稀疏 KV `3.22%`、全模型 36L KV `3.04%`）；
   - `64` token 尾部 Query 预热将解码 Step-1 HBM 命中率从无预热 **`21.84%`** 抬升至 **`68.31%`**（质量阶段全样本 **`71.06%`**，16/20 路并发 **`70.81%`**），Step-1 ITL 缩短 **`1.30×`**（`1,284.496 ms -> 985.228 ms`）；
   - 全程通过世代计数器 `O(1)` 释放完成请求（Quality `gen_releases=4,375`、Concurrency `18,506`），结束时活跃尾块 `hot_pool_tail_slots=0`、HBM/DDR/SSD 已用槽位全部清零。

---

## 1. 核心架构与工程机制

### 1.1 `Hybrid-2` 非对称布局与跨模块协同

Stage P3 通过 [src/tiered_kv/vllm_ext/__init__.py](../src/tiered_kv/vllm_ext/__init__.py) 中的 `_hygon_p3_get_kv_cache_config` 拦截 `vLLM V1` 显存规划（仅当 `HYGON_P3_SPARSE_ENABLE=1` 时激活）：

- **第 `0..1` 层全量密集常驻 HBM（`V = 11,264` blocks）**：保障底层特征融合精度，沿用 Stage P1 的 `HygonCKFlashAttentionBackend` 连续 HND CK Prefill 与直通 `paged_attention` Decode。
- **第 `2..35` 层（`34` 个稀疏层）共享单一全局单层 Exact-LRU 热池 `P_hot`**：
  - 将虚拟逻辑块容量与物理常驻显存解耦，为全模型分配 **`V = 11,264` 虚拟块**，同时把全部剩余可用 KV 显存合并为所有 `34` 稀疏层与所有并发请求共享的全局单层槽位池 **`P_hot`（并发实测 `95,820` 槽位 = `23.3936 GiB`）**。
- **`4×16` 仿射 INT8 子块摘要索引（[subblock_summary.py](../src/tiered_kv/vllm_ext/subblock_summary.py)）**：
  - 每个 `64`-token 物理块切分为 `4` 组 `16`-token 子块并量化保存 `[k_min, k_max]`（INT8 权重 + FP16 `scale/offset`），使用 `select_blocks_for_batch()` 批量向量化打分（无 `.item()` 隐式 CPU-GPU 同步点，强制保留前 `2` 个 Sink 块与后 `16` 个 Recent 块，`k_budget=80`）；
  - 当总已封口块数 `<= k_budget` 时自动退化为全量注意力，保持与原生 PagedAttention 逐比特误差 `0.0`。
- **Prefill 尾部 Query 预热与 1 层确定性前瞻**：
  - 每个请求最后一段 Prefill 完成时，使用最后 `64` 个 Prompt Token 的 Query 经 `select_tail_warmup_blocks()` 计算高置信块并直接从 GPU 暂存区写入 `P_hot`；
  - Decode 期间每层注意力计算前，异步流提前向下一层 `s_idx + 1` 预取必然访问的 `sink + recent` DDR 块，并配合 **2-layer 最坏工作集热端保护**（`min_keep_epoch`）防止跨层刚需块被过早换出。
- **惰性 4 KiB Pinned DDR ↔ 扁平 `O_DIRECT` SSD 独享后端（`SingleLayerBackingStore`）**：
  - 每个 64-token 单层块（`256 KiB` = `64` 个连续 `4 KiB` 页）一旦在 Prefill 或 Decode 封口即触发 Clean-Evict D2H 归档到按需延迟分配的 `2 GiB` 锁页 DDR Slab；DDR 满后将最冷块通过合并 `O_DIRECT` 批量异步写盘至单一扁平 NVMe 文件，从 `P_hot` 驱逐时直接覆写、关键路径零 D2H 等待；
  - 每次请求结束通过 `release_request()` 递增 `vblk_gen` 世代计数器，**O(1)** 完成 HBM/DDR/SSD 三层槽位与索引掩码回收。

### 1.2 本阶段定位并修复的两项关键底层系统隐患

1. **海光 ROCm `flash_attn_2_cuda.paged_attention` 要求 `block_table` 严格行连续**：
   - 在实机并行调试中发现，多请求并发下第 `1` 个请求总能正常输出，而第 `2..19` 个请求在首个 batched decode 步起立即退化（仅 0 题或极低召回）；
   - 底层单算子复现实验证实：海光 `flash_attn 2.6.1+das.opt1.dtk2504` 的 `paged_attention` Kernel 在索引二维 `block_table` 时使用列宽 `size(1)` 而非行步长 `stride(0)`，当传入非连续切片 `self._dec_bt_gpu[:bsz, :81]`（`stride=(82, 1)`）时，`row 0` 最大误差 `0.0`，而 `row 1` 误差高达 `1.171875` 且末列正在生成的尾块物理 ID 错位；
   - 修复为在 [global_lru_planner.py](../src/tiered_kv/vllm_ext/global_lru_planner.py) 中直接构造严格连续的 `(bsz, k_out + 1)` 页表（并在 [hygon_ck_attn_backend.py](../src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py) 加连续性保护），配合新增 `B=3` 混合长度 batched sparse decode 单测验证与 `B=1` 参照逐比特误差 `0.0`。
2. **避免 PyTorch `CachingHostAllocator` 对 2 GiB + 4 KiB 锁页内存的 2 次幂翻倍分配**：
   - `SingleLayerBackingStore` 原先调用 `allocate_aligned_pinned_bytes(2 GiB)` 时，旧实现无条件申请 `2 GiB + 4096` 字节，触发 PyTorch 固定内存分配器向上对齐到下一个 2 的幂桶（`4.00 GiB`），导致 `13` 个 slab 实际消耗超 `52 GiB` 主机 RAM；
   - 修改 [flat_ssd_io.py](../src/tiered_kv/vllm_ext/flat_ssd_io.py) 的 `allocate_aligned_pinned_bytes` 先尝试精确大小申请并校验 `4 KiB` 对齐（ROCm 大页锁页内存天然 4K 对齐），将宿主实际 RSS 占用精确减半，使 `16`/`20` 路并发全流程峰值均保留充足主机可用内存、全程零 OOM。

---

## 2. Stage P3 实测结果全览

### 2.1 `4×16` 仿射 INT8 子块摘要微基准（`index_microbench`）

| 指标 | 实测数值 | 说明与对照 |
| :--- | :---: | :--- |
| 32K（`512` 块 × 34 稀疏层）HBM 索引体积 | **`140.27 MiB`** | 占 34L 稀疏 KV（`4,352.0 MiB`）**`3.22%`**；占 36L 全量 KV（`4,608.0 MiB`）**`3.04%`**（`< 160 MiB`） |
| 21×32K（`10,752` 块 × 34 层）全虚拟容量索引 | **`2,945.6 MiB`** | 随虚拟槽位线性可控缩放（`< 3 GiB` 支撑 `20+` 路并发索引） |
| 6 针亚块检索召回（`k_budget=80`） | **`1.0000`（`6/6`）** | 显著高于传统 `bs=64` 粗粒度块摘要的 **`0.8333`（`5/6`）** |
| 全量 512 块单层打分中位耗时（`B=1` / `B=20`） | **`0.864 ms/L` / `1.116 ms/L`** | 折算 34 稀疏层分别仅 **`29.376 ms`** 与 **`37.944 ms`** |

### 2.2 Prefill 尾部 Query 预热消融实验（32K 单请求，`P_hot=4,096` / `1.0 GiB`）

| 测试配置 | 冷预填充 TTFT | Step-1 HBM 命中率 | Step-1 Decode ITL | 稳态 Decode ITL | 解码总 H2D | Step-1 提速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `warmup_0`（关闭尾部预热） | `16,942.906 ms` | `21.84%`（`594 / 2,720`） | `1,284.496 ms` | `785.359 ms` | `5,297.75 MiB` | `1.00×` |
| **`warmup_64`（64-token 预热）** | `18,716.576 ms` | **`68.31%`（`1,858 / 2,720`）** | **`985.228 ms`** | `786.785 ms` | `4,936.00 MiB` | **`1.30×`** |

> 说明：尾部 64-token 预热在 `warmup_and_quality` 全阶段综合使 `step1_hbm_hit_rate` 达到 **`71.06%`**（并在 `16K` 达 **`71.91%`**、`32K` 达 **`70.68%`**），彻底消除 Decode 第一步大规模冷页表缺页卡顿。

### 2.3 Exp-2 多位置大海捞针长程推理精度（`P_hot=4,096` = `1.0 GiB`，5 样本 × 120 步）

| 上下文长度 | 综合事实召回率 (`fact_recall`) | 分段召回 (`Front / Middle / Back`) | TTFT 中位数 | Step-1 HIT | 稳态 HBM HIT | 稳态 ITL 中位数 | 单请求 H2D |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`16,384`** | **`0.8333`** | `0.80 / 0.90 / 0.80` | `8,809.930 ms` | `71.91%` | `84.98%` | `770.779 ms` | `12,246.35 MiB` |
| **`32,768`** | **`0.8333`** | `0.80 / 0.90 / 0.80` | `14,282.372 ms` | `70.68%` | `77.52%` | `789.334 ms` | `18,237.35 MiB` |

- 当物理 GPU 热池被压紧到仅 `1.0 GiB`（尚不足单个 32K 请求全量稀疏 KV `4.25 GiB` 的四分之一）时，Stage P3 仍复现与 Stage P1 全量注意力完全相同的 **`0.8333`** 多针提取准确率。

### 2.4 单卡 32K 高并发墙突破与三级卸载统计（`V=11,264`、`P_hot=95,820`、`DDR=26 GiB`、`SSD=62 GiB`）

| 测试引擎与并发规模 | 峰值同时在线解码数 | 整轮 Wall Time | 总输出与聚合吞吐 | TTFT 中位数 (`ms`) | Step-1 HBM 命中率 | 稳态 HBM 命中率 | Exp-2 平均/最小召回 | 单请求 H2D (`MiB`) | 相对 M4 搬运削减 | 独享 `O_DIRECT` SSD 写入/读取 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`native_p1_16req`**（全量对比，16 并发） | **`7 / 16`**（受限于 38 GiB 池） | `169.627 s` | `768 tok` / `4.53 tok/s` | `85,794.664` | - | - | `-`（P1 基准 `0.8333`） | - | - | `0 / 0` |
| **`stage_p3_16way`**（16 路同时 32K） | **`16 / 16`**（**`2.29×`**） | `619.618 s` | `1,920 tok` / `3.10 tok/s` | `155,184.868` | **`70.81%`** | **`88.94%`** | **`0.8333`** / **`0.8333`** | **`9,074.109`** | **`34.00×`** | **`42.1875 GiB` 写 / `79.6794 GiB` 读** |
| **`stage_p3_20way`**（20 路同时 32K，总需求 `90.0 GiB`） | **`20 / 20`**（**`2.86×`**） | `913.343 s` | `2,400 tok` / `2.63 tok/s` | `251,852.166` | **`70.81%`** | **`84.28%`** | **`0.8333`** / **`0.8333`** | **`12,811.337`** | **`24.08×`** | **`59.1875 GiB` 写 / `162.6003 GiB` 读** |

- **全链路释放核验（`concurrency_wall.final_stats`）**：全部并发任务退出后，累积执行 `gen_releases=18,506` 次，结束快照 `hot_pool_used_slots=0`、`hot_pool_tail_slots=0`、`backing_store.ddr_used_slots=0`、`backing_store.ssd_used_slots=0`、`backing_store.ssd_store.used_slots=0`，且物理 NVMe `/workspace/logs` 无任何 `.bin` 缓存残留。

---

## 3. Pass Gate 逐项核对（`9/9 PASS`）

| 序号 | Pass Gate 校验项 (`pass_gate.checks`) | 判据与实测值 | 状态 |
| :---: | :--- | :--- | :---: |
| 1 | `subblock_index_footprint_lt_3_5pct_and_recall_ge_bs64` | 32K 索引 `140.27 MiB`（`3.22% ≤ 3.5%`）且 4×16 召回 `1.0000 ≥ 0.8333` | **PASS** |
| 2 | `asymmetric_hybrid2_and_20x_virtual_capacity` | `dense_first_k=2`, `num_sparse_layers=34`, `P_hot=95,820 > 50,000`, `V=11,264 ≥ 10,752` | **PASS** |
| 3 | `tail_warmup_lifts_step1_hit_rate_ge_70pct` | `warmup_64` Step-1 命中率 `0.6831`（较 `0.2184` 提升 `+0.4647`），质量阶段总计 `0.7106 ≥ 0.70` | **PASS** |
| 4 | `exp2_16k_recall_ge_75pct` | 16K Exp-2 多针召回率 `0.8333 ≥ 0.75` | **PASS** |
| 5 | `exp2_32k_recall_ge_75pct` | 32K Exp-2 多针召回率 `0.8333 ≥ 0.75` | **PASS** |
| 6 | `gen_counter_o1_release_zero_tail_leak` | 质量 `gen_releases=4,375`、并发 `18,506`，两阶段末尾 `hot_pool_tail_slots == 0` | **PASS** |
| 7 | `concurrency_wall_broken_16way_and_recall_ge_75pct` | 原生 P1 峰值 `7 ≤ 8`，Stage P3 `16/16` 同时在线且 `mean_fact_recall = 0.8333 ≥ 0.75` | **PASS** |
| 8 | `concurrency_20way_simultaneous_and_ssd_spill_ge_20gib` | `20/20` 同时在线，`mean_fact_recall = 0.8333 ≥ 0.75`，`ssd_spills=242,432`（`59.1875 GiB ≥ 20 GiB`） | **PASS** |
| 9 | `decode_h2d_slashed_vs_m4_and_ssd_cleaned` | `16/20` 路 H2D 分别 `9,074.11` / `12,811.34 MiB/req`（削减 `34.00×` / `24.08×` vs M4 `308,522.25 MiB`），稳态命中率 `88.94%` / `84.28% ≥ 80%`，SSD 残留 `0` | **PASS** |

---

## 4. 复现命令与测试验证

```bash
# 1. 运行全套离线与模块单元测试（不启用扩展环境变量，确认 0 侵入与 M1-P3 全量 31 项通过）
env -u HYGON_VLLM_EXT_ENABLE ./scripts/run_in_dcu.sh pytest -v tests/

# 2. 在物理空闲 DCU（空闲显存 <= 512 MiB）下运行 Stage P3 全量实时基准（含 9 项 Pass Gate 判定）
./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p3_full_system.py --mode all 2>&1 | tee logs/p3_sparse_concurrency_bench.log'

# 3. 生成 Stage P3 直观中文总图
./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage p3
```
