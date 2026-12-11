# Stage P4 实测验收报告：跨请求前缀三级缓存与并发单层稀疏池深度融合

> **实测平台与配置**：海光 `K100_AI`（64 GiB HBM，DTK-25.04.2）；镜像内置 `vllm 0.9.2+das.opt1.dtk25042`、`flash_attn 2.6.1+das.opt1.dtk2504`；物理 NVMe 数据盘 `/workspace`（`ext4`）；模型 `Qwen/Qwen3-8B`（BF16，`do_sample=False`，`enable_thinking=False`，`seed=42`）；方案一工作区非侵入扩展（`HYGON_VLLM_EXT_ENABLE=1` + `HYGON_P4_UNIFIED_ENABLE=1`）。  
> **数据、脚本与图表**：[p4_unified_prefix_sparse.json](../results/p4_unified_prefix_sparse.json) | [p4_unified_prefix_sparse.csv](../results/p4_unified_prefix_sparse.csv) | [bench_p4_unified_prefix_sparse.py](../scripts/bench_p4_unified_prefix_sparse.py) | [p4_unified_prefix_sparse_bench.log](../logs/p4_unified_prefix_sparse_bench.log)  
> **对比总图**：![Stage P4 跨请求前缀稀疏复用与同低显存并发对比图](../results/figures/p4_unified_prefix_sparse.png)

---

## 0. 一句话核心结论

Stage P4 将 Stage P2（跨请求内容哈希前缀三级缓存 `HBM ↔ 4 KiB Pinned DDR ↔ 扁平 O_DIRECT SSD`）与 Stage P3（`Hybrid-2` 第 `0..1` 层密集常驻 + 第 `2..35` 层共享全局单层 `Exact-LRU` 热池 `P_hot` + `4×16` 仿射 INT8 子块摘要索引）合二为一，实现 **唯一连接器 `HygonUnifiedSparseKVConnector` + 唯一后端 `UnifiedTieredSparseHub` + 唯一显存规划器 `UnifiedPrefixSparsePlanner`**（[p4_unified_sparse_connector.py](../src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py)）。全量 `36` 项单元测试（**`36 passed, 0 failed`**）与全部 **10 项 Stage P4 Pass Gate 实机验收（`10/10 PASS`）** 通过：

1. **Mode 1（32K 跨请求语义等价复用 + 稀疏前缀按需读盘）**：
   - `8K` 精确匹配 `33 / 33` 块（DDR 与纯 `O_DIRECT SSD` 双路径）；
   - `32K` 多位置事实提取在无缓存冷算下首字等待 **`17,379.33 ms`**（`ssd_exact` 冷轮），全量 SSD 恢复降至 **`4,312.68 ms`**（读取 SSD **`4.4912 GiB`**），而开启 P4 **稀疏前缀恢复 (`ssd_sparse`)** 进一步将首字等待压低至 **`2,743.49 ms`（提速 `6.33×`）**、SSD 读盘量削减至 **`1.312 GiB`（减少 `3.42×`）**，同时保持事实提取准确率 **`0.8333`**（与全量基线完全持平）。
2. **Mode 2（4×13.5 GiB 多文档共享前缀并发 RAG，DDR 硬溢出压测）**：
   - 人为收窄主机锁页 DDR 至 **`1.5 GiB`**（迫使 `13.5 GiB` 共享前缀主动溢出落盘至 `O_DIRECT SSD`），`8` 路并发第二轮前缀复用首字等待中位数从冷轮 **`82,130.621 ms`** 骤降至 **`22,204.503 ms`（提速 `3.70×`）**，实际盘读 **`15.2397 GiB`**；
   - 共享前缀命中触发高阶 **`Ref-LRU` 保护与 `Clean-Evict` 零脏页回写（`clean_evict_drops = 263,338`、`dirty_evict_spills = 0`）**，Peak 并发维持 **`8 / 8` 同时在线**，事实召回率 **`1.0`（`8/8` 请求全中）**。
3. **Mode 3（同等任务与同等低显存配额对照：节省 `29.72 GiB` 显存且同低显存提速 `1.62×`）**：
   - 对统一负载 `8 × (24K 前缀 + 1K 后缀)，256 decode steps`：
     - **Config A（Dense P2 高显存 `gpu_memory_utilization = 0.85`）**：常驻 KV 池 **`37.7666 GiB`**，整卡峰值显存 **`59,264.44 MiB`（`57.875 GiB`）**，并发 `8/8`，完成耗时 **`54.253 s`**，准确率 `1.0`；
     - **Config B（Dense P2 同等低显存 `0.368`）**：KV 池仅 **`6.9258 GiB`**，峰值显存 **`26,294.28 MiB`（`25.678 GiB`）**，因显存不足同时在线并发被迫降为 **`1/8` 串行排队**，首字中位数恶化至 **`54,423.21 ms`**，总耗时 **`115.36 s`**，SSD 读盘 `16.1719 GiB`；
     - **Config C（本文 P4 融合方案，同低显存 `0.368`）**：KV 常驻池 **`5.5381 GiB`**（含 `894.2 MiB` 的 `4×16` 索引合计 **`6.4113 GiB`**，相对 Config A 分别压缩 **`6.82×`** / **`5.89×`**），整卡峰值 **`28,828.79 MiB`（`28.153 GiB`）**，**节省 `29.72 GiB` 峰值显存**；依然维持 **`8/8` 同时在线解码**，首字中位数 **`19,487.3 ms`（较 Config B 快 `2.79×`）**，总耗时 **`71.396 s`（较 Config B 快 `1.62×`）**，SSD 读盘仅 **`3.7229 GiB`（较 B 减少 `4.34×`）**，事实召回率保持 **`1.0`（`min = 1.0`）**。

---

## 1. 融合架构与核心机制

### 1.1 打破孤岛的单一统一数据通路

Stage P4 消除早期将前缀卸载视作离线外挂、将并发解码视作在线独立池的割裂设计，由 [src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py](../src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py) 提供统一运行时：

1. **三层单一命名空间（`HBM P_hot ↔ 4 KiB Pinned DDR ↔ Flat O_DIRECT SSD`）**：
   - 第 `0..1` 层保持密集全量常驻 HBM；第 `2..35` 层共享单一全局单层精确 LRU 热池 `P_hot`（物理槽位大小 `256 KiB`，对应单个 Sparse 层的 `64` token KV）；
   - 每个物理块封口时一次性完成 **GPU 原地 `4×16` 仿射 INT8 摘要计算**（含 Prefix 哈希持久化复用 `save_summary_slice` / `load_summary_slice`）与 **Clean-Evict D2H 异步归档**至 `UnifiedTieredSparseHub`；后续从 `P_hot` 驱逐直接零等待覆写。
2. **共享前缀稀疏按需取回与后缀尾部联合预热**：
   - 当请求命中磁盘/DDR 持久化前缀（如 24K 文档或 32K 上下文），不再无脑整前缀全层恢复：第 `0..1` 密集层全量加载，第 `2..35` 稀疏层仅使用请求**后缀首尾部 Query**通过 `_select_sparse_prefix_blocks`（兼顾精确尾 Query 与子序列多 Token 片段高分归一化）挑选高价值块回填到 `P_hot`（`sparse_prefix_prefill_k=68/128`），跳过大量冗余冷块（如 Mode 3 Config C 累计跳过 `96,696` 块次 Prefill H2D/读盘）；
   - Prefill 末尾继续保留 `64` token 尾部 Query 预热（`tail_warmup_tokens=64`），并在高命中前缀复用时跳过冗余首步前瞻，直接将解码 Step-1 HBM 命中率推高至 **`77.77%`（Mode 3 Config C）/ `81.33%`（Mode 2）**。
3. **虚拟块循环映射与多步解码连续页表优化**：
   - 引入 `unbind_virtual_blocks` / `rebind_virtual_blocks` 与 `_ddr_has_ssd` 向量化 DDR 淘汰位图，在连续请求间安全复用受限虚拟块槽位（如 `V = 3,264`）并确保零串扰（单测 `test_p4_virtual_block_recycling_zero_crosstalk` 验证）；
   - Decode 阶段采用长步距选择复用（`decode_select_stride`）与 **Off-stride `+1` 封口尾块滚动更新**，当第 64 token 新块就地封口时直接将其滚入 `recent_blocks` 窗口而不触发整前缀重选；配合全层 `_v2p_invalidate_gen` 零同步快路径（Mode 3 Config C 达 `8,059 / 8,738` 次零同步调用，稳态 HBM 命中率 **`99.94%`**、`hbm_evictions` 由优化前 `6,036` 压低至 `162`）。

---

## 2. 实测数据明细

### 2.1 Mode 1：32K 语义等价校验与稀疏前缀恢复消融

| 变体配置 (`gpu_util=0.85`, `Hot=1.0 GiB`) | 8K 精确匹配块数 | 32K 首轮冷算 TTFT | 32K 复用 TTFT | Prefill SSD 读盘量 | 多针提取准确率 (`recall`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ddr`**（`DDR=16 GiB`, 全量恢复） | **`33 / 33`** | `16,391.03 ms` | `2,957.20 ms`（`5.54×`） | `0.0000 GiB` | **`0.8333`** |
| **`ssd_exact`**（`DDR=0 GiB`, 纯 SSD 全量） | **`33 / 33`** | `17,379.33 ms` | `4,312.68 ms`（`4.03×`） | `4.4912 GiB` | **`0.8333`** |
| **`ssd_sparse`**（`DDR=0 GiB`, `K_pf=128` 稀疏） | - | `17,930.59 ms` | **`2,743.49 ms`（`6.33×` vs 冷算）** | **`1.3120 GiB`（减 `3.42×`）** | **`0.8333`** |

### 2.2 Mode 2：8 路共享前缀 RAG 溢出压测（`4 × 24K 文档 / 13.5 GiB 前缀`，`DDR=1.5 GiB`）

| 阶段 | 峰值同时在线 | 整轮 Wall Time | 首字等待中位数 (`TTFT med`) | 本轮 SSD 读盘 | Clean 零脏写淘汰 / Dirty 回写 | Step-1 / 稳态 HBM 命中 | 准确率 (`mean / min`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 1（冷写入溢出）** | `8 / 8` | `189.650 s` | `82,130.621 ms` | `47.4917 GiB` | `227,328` / `0` | - | **`1.0` / `1.0`** |
| **Round 2（跨请求稀疏复用）** | **`8 / 8`** | **`85.074 s`** | **`22,204.503 ms`（快 `3.70×`）** | **`15.2397 GiB`** | 累计 **`263,338` / `0`** | **`81.33%` / `95.49%`** | **`1.0` / `1.0`** |

### 2.3 Mode 3：同负载与同低显存配额横向对照（`8 × (24K+1K)`，`256` 步输出，`DDR=12 GiB` + `SSD=34 GiB`）

| 配置 | 显存上限 (`util`) | 分配 KV 池（含索引） | 整卡峰值显存 | 同时在线并发度 | 首字中位数 (`TTFT med`) | 整轮完成耗时 (`Wall`) | 本轮 SSD 读盘 | 准确率 (`recall`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A：Dense P2 高显存基线** | `0.85` | `37.7666 GiB` | `59,264.44 MiB` (`57.88 GiB`) | `8 / 8` | `14,708.26 ms` | `54.253 s` | `15.6973 GiB` | `1.0` |
| **B：Dense P2 同低显存** | `0.368` | `6.9258 GiB` | `26,294.28 MiB` (`25.68 GiB`) | **`1 / 8`**（排队） | `54,423.21 ms` | `115.360 s` | `16.1719 GiB` | `1.0` |
| **C：本文 P4 融合低显存** | `0.368` | **`6.4113 GiB`（KV `5.5381`）** | **`28,828.79 MiB`（省 `29.72 GiB`）** | **`8 / 8`**（同时） | **`19,487.30 ms`（快 `2.79×`）** | **`71.396 s`（快 `1.62×`）** | **`3.7229 GiB`（减 `4.34×`）** | **`1.0`（`8/8`）** |

---

## 3. Pass Gate 逐项核对（`10/10 PASS`）

| 序号 | Pass Gate 校验项 (`pass_gate.checks`) | 判据与实测值 | 状态 |
| :---: | :--- | :--- | :---: |
| 1 | `ddr_restore_8k_match_33_33` | DDR 8K 前缀复用 `restore_match = 33 / 33` | **PASS** |
| 2 | `ssd_odirect_restore_8k_match_33_33` | 纯 `O_DIRECT SSD` 8K 前缀复用 `restore_match = 33 / 33` | **PASS** |
| 3 | `p4_32k_exp2_recall_parity_ge_08333` | `ddr`、`ssd_exact`、`ssd_sparse` 32K 多针提取均达 `0.8333 ≥ 0.8333` | **PASS** |
| 4 | `sparse_prefix_ssd_read_reduction_ge_2_2x` | Prefill 读盘由 `4.4912 GiB` 降至 `1.3120 GiB`（削减 `3.42× ≥ 2.2×`） | **PASS** |
| 5 | `rag_overflow_zero_dirty_spills_and_odirect_io` | `1.5 GiB` DDR 下 `clean_evict_drops = 263,338`、`dirty_evict_spills = 0`，实盘读 `15.2397 GiB` | **PASS** |
| 6 | `rag_8way_reuse_ttft_speedup_ge_2_5x_and_recall_100` | 8 路并发 TTFT 中位数加速 `3.70× ≥ 2.5×`（`82.13s -> 22.20s`），`recall = 1.0` | **PASS** |
| 7 | `low_hbm_kv_pool_reduction_ge_3x_vs_dense_085` | KV+Index 总池从 `37.7666 GiB` 压至 `6.4113 GiB`（缩减 `5.89× ≥ 3.0×`） | **PASS** |
| 8 | `low_hbm_8way_simultaneous_online_vs_dense_queuing` | 同等 `0.368` 配额下 Config B `1/8` 排队 vs Config C `8/8` 同时在线 | **PASS** |
| 9 | `low_hbm_wall_time_beats_dense_low_hbm_1_5x_and_recall_100` | 整轮耗时 `115.360s -> 71.396s`（提速 `1.62× ≥ 1.5×`），`recall = 1.0` | **PASS** |
| 10 | `zero_tail_leak_and_ssd_dir_cleaned` | 全部子实验结束 `tail_slots_after == 0` 且 `logs/` 无 `.bin` 文件残留 | **PASS** |

---

## 4. 复现命令与测试验证

```bash
# 1. 运行全套离线与模块单元测试（不启用扩展环境变量，验证零侵入及 36/36 全量通过）
./scripts/run_in_dcu.sh bash -lc 'env -u HYGON_VLLM_EXT_ENABLE pytest -v tests/'

# 2. 在物理空闲 DCU 下运行 Stage P4 全量实时基准（Mode 1 + Mode 2 + Mode 3 + 10 项 Pass Gate）
./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p4_unified_prefix_sparse.py --mode all 2>&1 | tee logs/p4_unified_prefix_sparse_bench.log'

# 3. 生成 Stage P4 中文可视化对比图
./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage p4
```
