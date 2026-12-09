# Stage P2 实测验收报告：`vLLM V1` 三级分层卸载（`HBM <-> Pinned DDR <-> Flat O_DIRECT NVMe SSD`）

> **实测平台与配置**：海光 `K100_AI`（64 GiB HBM，DTK-25.04.2）；镜像内置 `vllm 0.9.2+das.opt1.dtk25042`、`flash_attn 2.6.1+das.opt1.dtk2504`；物理 NVMe 数据盘 `/workspace`（`QUANXING N200 1TB`，`ext4`）；模型 `Qwen/Qwen3-8B`（BF16，`do_sample=False`，`enable_thinking=False`，`seed=42`，`gpu_memory_utilization=0.85`）；方案一工作区非侵入扩展（`HYGON_VLLM_EXT_ENABLE=1`）。  
> **数据、脚本与图表**：[p2_vllm_tiered_connector.json](../results/p2_vllm_tiered_connector.json) | [p2_vllm_tiered_connector.csv](../results/p2_vllm_tiered_connector.csv) | [bench_p2_tiered_connector.py](../scripts/bench_p2_tiered_connector.py) | [p2_tiered_connector_bench.log](../logs/p2_tiered_connector_bench.log)  
> **对比总图**：![Stage P2 三级分层 KV 卸载连接器性能与溢出验证图](../results/figures/p2_vllm_tiered_connector.png)

---

## 0. 一句话核心结论

在不修改容器镜像、不改动 `site-packages` 源码的前提下，基于 `vLLM V1` 的 `KVConnectorBase_V1` 接口实现了**非侵入式三级异步流水线 KV 缓存卸载连接器**（[flat_ssd_io.py](../src/tiered_kv/vllm_ext/flat_ssd_io.py) + [vllm_tiered_connector.py](../src/tiered_kv/vllm_ext/vllm_tiered_connector.py)），通过 Stage P2 全部 **10 项 Pass Gate（`10/10 PASS`）** 与 **26 项单元测试（`26 passed, 0 failed`）**：

1. **单文件 Flat NVMe `O_DIRECT` + Extent 合并 + 高队列深度破局 I/O 瓶颈**：
   - 将多文件碎片读写改为单大文件 `FlatSSDBlockStore` + `4 KiB` 页对齐 Pinned DDR + 连续区间合并（`coalesce_slot_transfers`，上限 `4 MiB`）+ `libc.so.6` `preadv64`/`pwritev64` 高队列深度（`QD=8` 线程池）分散-聚集异步读取；
   - `144 MiB`（`576 × 256 KiB` 乱序槽位）冷态 `O_DIRECT` 读带宽从未合并串行 `QD=1` 的 **`731.00 MiB/s`（`576` 次系统调用）** 跃升至合并 `QD=8` 的 **`1,948.88 MiB/s`（`36` 次系统调用，系统调用减少 `16×`）**，提速 **`2.67×`**，并超越 [m0_microbench.json](../results/m0_microbench.json) 的 32 块连续基线峰值 **`1,785.89 MiB/s`**。
2. **`8K` / `32K` 零重算精准恢复（DDR 与纯 `O_DIRECT` SSD 均达成 `33/33` 贪心逐 Token 一致）**：
   - **Tier-1 Pinned DDR 恢复**：`8K` TTFT 从冷预填充 `1,745.243 ms` 降至 **`127.406 ms`（`13.70×`）**；`32K` TTFT 从 `7,936.352 ms` 降至 **`409.546 ms`（`19.38×`）**（相对原生 `vLLM V0` `92.46 s` 提速超 `225×`），两档均为 **`33/33` 逐 Token 完全匹配**；
   - **Tier-2 纯 `O_DIRECT` SSD 恢复（`ddr_max_blocks=0` 强制直穿透穿）**：`8K` TTFT 从 `1,876.338 ms` 降至 **`620.696 ms`（`3.02×`）**；`32K` TTFT 从 `8,088.685 ms` 降至 **`2,428.366 ms`（`3.33×`）**，累计实盘 `O_DIRECT` 读取 **`17.9385 GiB`**，同样达到 **`33/33` 精确匹配**。
3. **Exp-3 前缀缓存复用与 `4×24K` DDR 溢出至 SSD 全链路真实打通（100% 召回率）**：
   - **Exp-3（`16K+2K`，6 并发请求 × 3 轮，HBM `reset_prefix_cache()` 后跨 Tier 恢复）**：Req-0 冷 TTFT `4,875.113 ms` -> Req 1-5 命中恢复中位数 **`800.14 ms`（`6.09×`）**，均值召回率 **`1.0`**；
   - **DDR-Overflow 多文档会话（`4×24K + 512` = `13.5 GiB` 前缀，DDR 配额仅 `160` blocks / `1.406 GiB`，超出 `9.6×`）**：Round 1 冷预填充+异步 Clean-Evict 仅丢弃干净块 **`1,413` 个（`0` 次脏块突发回写）**；Round 2–3 复用中触发 **`24.7324 GiB`（`2,814` SSD 块 + `314` DDR 块）** `O_DIRECT` 读盘，TTFT 从 Round 1 中位数 **`7,494.242 ms`** 降至 **`1,980.188 ms`（`3.78×`）**（SSD 溢出文档 `1.87–2.02 s`，DDR 驻留的 `Doc 3` 仅 **`1.12 s`**），冷/热轮次事实召回率均为 **`1.0`（100%）**。

---

## 1. 核心架构与工程机制

### 1.1 非侵入式注册与模块组成
- **延迟挂钩注册（[src/tiered_kv/vllm_ext/__init__.py](../src/tiered_kv/vllm_ext/__init__.py)）**：`install_hygon_vllm_optimizations()` 在保持原有 Stage P1 注意力与 `block_size=64` 护栏的基础上，仅向 `vllm.distributed.kv_transfer.kv_connector.factory.KVConnectorFactory._registry` 注册 `"HygonTieredKVConnector"` 映射字符串；未设置 `HYGON_VLLM_EXT_ENABLE=1` 时不导入任何扩展逻辑。
- **Flat NVMe `O_DIRECT` 引擎（[flat_ssd_io.py](../src/tiered_kv/vllm_ext/flat_ssd_io.py)）**：
  - `allocate_aligned_pinned_bytes()` 分配 `4 KiB` 页对齐且固定（pinned）的主机内存缓冲区；
  - `FlatSSDBlockStore` 将全部层片 KV 数据映射至单一平铺文件（`slot_bytes=262144`，对应 `64` token × K/V × `8` KV heads × `128` dim × `2B` BF16 单个 Layer-Block 槽位），采用首次适应空闲区间合并分配器（`allocate_extent` / `free_slots`）；
  - `coalesce_slot_transfers()` 对相邻 LBA 槽位进行物理合并（默认单次融合上限 `4 MiB = 16 slots`），利用 `ctypes` 绑定 `libc.so.6` 的 `preadv64`/`pwritev64`（释放 GIL）配合 `ThreadPoolExecutor(max_workers=queue_depth)` 实现非连续 Pinned DDR 指针到连续 SSD Extent 的零用户态拷贝分散-聚集 I/O（`issue_read_batch` / `issue_write_batch` 返回 `AsyncIOHandle`）。
- **三层生命周期管理与两阶段流水线（[vllm_tiered_connector.py](../src/tiered_kv/vllm_ext/vllm_tiered_connector.py)）**：
  - `TieredCacheHub`：按 `KVTransferConfig` 在进程内维护全局 `TieredCacheHub`（支持 `SCHEDULER` 与 `WORKER` 共用），持有 Layer-Major 的 `4 KiB` 对齐 Pinned DDR 缓存池、双缓冲异步写回环 `save_ring` 与异步读盘加载环 `load_ring`，并在淘汰策略上实现 **`Ref-LRU`**（优先淘汰 `ref_count == 0` 的一次性块，保护共享前缀块）；
  - **Async Clean-Evict 后台零阻塞写盘**：Cold Prefill 阶段 GPU `save_kv_layer` 将块写入 `save_ring` 后即在后台线程异步落盘至 Flat SSD（`schedule_async_clean_ssd`）；当 DDR 配额满发生逐出时，已持久化到 SSD 的块直接**干净丢弃**（`clean_evict_drops`），无需同步写盘阻塞主路径（全程 `dirty_evict_spills = 0`）；
  - **两阶段逐层掩盖（`start_load_kv` / `wait_for_layer_load`）与 ROCm 事件护栏**：对需要从 Tier-2 SSD 恢复的块，提前逐层派发高队列深度 `O_DIRECT` 读盘到 `load_ring`，并在复用 `load_ring` 槽位前显式等待前序 `_load_done_events[layer_idx - 1].synchronize()`，杜绝高频流水线下的环缓冲区覆盖竞争。
  - **物理盘隔离与资源清理**：针对容器内 `/tmp` 为内存盘 `tmpfs` 的问题，所有 SSD 缓存文件显式放在物理 `ext4` NVMe 挂载目录 `/workspace/logs/p2_ssd_cache` 下，并通过 `atexit` 及测试/基准清理钩子在完成后自动删除 `.bin` 文件，防止占用物理磁盘空间。

---

## 2. Stage P2 实测结果全览

### 2.1 Flat NVMe `O_DIRECT` 微基准（`144 MiB` = `576 × 256 KiB` 乱序槽位，10 次重复）

| 测试模式 | 队列深度 (`QD`) | Extent 合并 | 系统调用次数 (`144 MiB`) | 冷读带宽中位数 (`MiB/s`) | 冷读耗时中位数 (`ms`) | P95 / Max (`MiB/s`) | 数据校验 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0 1-Blk Serial`（对照） | `1` | 否（`2.25 MiB`） | - | `1,584.32` | - | - | `True` |
| `M0 32-Blk Serial`（对照） | `1` | 连续（`72 MiB`） | - | `1,785.89` | - | - | `True` |
| `scattered_256k_qd1_uncoalesced` | `1` | 否 | `576` | `731.00` | `196.99` | `719.77 / 745.83` | `True` |
| `scattered_256k_qd8_uncoalesced` | `8` | 否 | `576` | `1,768.63` | `81.42` | `1,681.49 / 1,799.17` | `True` |
| `coalesced_extent_qd1` | `1` | 是（`≤4 MiB`） | **`36`** | `1,727.07` | `83.38` | `1,694.93 / 1,752.58` | `True` |
| `coalesced_extent_qd4` | `4` | 是（`≤4 MiB`） | **`36`** | `1,928.91` | `74.65` | `1,917.83 / 1,939.81` | `True` |
| **`coalesced_extent_qd8`** | **`8`** | **是（`≤4 MiB`）** | **`36`** | **`1,948.88`** | **`73.89`** | **`1,940.11 / 1,971.30`** | **`True`** |
| `coalesced_extent_qd16` | `16` | 是（`≤4 MiB`） | **`36`** | `1,936.90` | `74.35` | `1,929.18 / 1,947.79` | `True` |

> 小结：仅靠单块分散 `O_DIRECT` 串行读（`731.00 MiB/s`）无法喂饱 NVMe 控制器；结合连续 Extent 合并（`576 -> 36` 次系统调用）与 `QD=8` 异步并发，峰值稳定达到 **`1,948.88 MiB/s`**（相对 `QD=1` 分散提升 **`2.67×`**）。

---

### 2.2 零重算精准恢复（Tier-1 Pinned DDR 与 Tier-2 纯 `O_DIRECT` SSD）

以下均在 `HygonCKFlashAttentionBackend`（`block_size=64`、`max_num_batched_tokens=33024`、`enable_prefix_caching=True`）上测得；每组冷写后均调用 `engine.reset_prefix_cache()` 清空 HBM Tier-0 Prefix Cache，强制从目标层级恢复 KV（`3` 次重复取中位数）：

| 恢复场景 / 目标层 | 上下文长度 | 冷写+Clean-Evict TTFT | Tier 恢复 TTFT 中位数 | 恢复加速比 (`vs Cold`) | 解码 ITL 中位数 (`ms`) | 贪心 Token 对齐 | 峰值显存 (`MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tier-1 Pinned DDR`（`ddr=800`） | `8,192` | `1,745.243 ms` | **`127.406 ms`** | **`13.70×`** | `36.639` | **`33/33`** | `54,903.16` |
| `Tier-1 Pinned DDR`（`ddr=800`） | `32,768` | `7,936.352 ms` | **`409.546 ms`** | **`19.38×`** | `53.547` | **`33/33`** | `58,021.18` |
| `Tier-2 Pure O_DIRECT SSD`（`ddr=0`） | `8,192` | `1,876.338 ms` | **`620.696 ms`** | **`3.02×`** | `36.258` | **`33/33`** | `54,887.13` |
| `Tier-2 Pure O_DIRECT SSD`（`ddr=0`） | `32,768` | `8,088.685 ms` | **`2,428.366 ms`** | **`3.33×`** | `52.831` | **`33/33`** | `58,005.14` |

- **说明**：在 `ddr_and_exp3` 阶段末尾统计显示 `blocks_saved=1,876`、`clean_evict_drops=1,076`、`dirty_evict_spills=0`、`d2h_gib=16.4883`、`h2d_gib=51.6885`；在 `pure_ssd_restore`（强制 `ddr_max_blocks=0` 旁路 DDR 驻留池）下，`blocks_loaded_ddr=0`、`blocks_loaded_ssd=2,041`、实际完成 `O_DIRECT` 读盘 **`17.9385 GiB`**（`73,476` 个 256 KiB 槽位，经合并缩减至 `4,608` 次 `preadv64` 调用）。

---

### 2.3 Exp-3 前缀缓存分层恢复与 `4×24K` DDR 溢出实测

#### (1) Exp-3 共享前缀跨轮恢复（`16K + 2K`，6 请求 × 3 轮，每轮清空 HBM）
- **基线参照（[vllm_comparison.json](../results/vllm_comparison.json) / Stage P1）**：原生 `V0 Prefix Cache` 冷写 `26,380.504 ms`，整轮 `46,546.96 ms`；Stage P1 仅 HBM 前缀缓存冷写 `4,812.002 ms` -> HBM 命中 `755.711 ms`。
- **Stage P2 三级跨层恢复（HBM 重置后从 DDR+SSD 拉回）**：
  - Req-0 冷写 TTFT 中位数：**`4,875.113 ms`**；
  - Req 1–5 分层恢复 TTFT 中位数：**`800.14 ms`**（相对冷写提速 **`6.09×`**）；
  - 6 请求整轮耗时中位数：**`25,521.51 ms`**（与 Stage P1 纯 HBM 驻留的 `24.91 s` 基本持平）；
  - 本轮跨层加载：`blocks_loaded_ddr_delta = 3,830`、`blocks_loaded_ssd_delta = 10`；平均事实召回率：**`1.0000`（100%）**。

#### (2) `4×24K` 多文档 DDR 溢出至 `O_DIRECT` SSD 验证
配置 `ddr_max_blocks=160`（仅 **`1.406 GiB`**）承载 `4` 篇独立 `24,576 + 512 = 25,088` token 长文档（总唯一前缀容量 **`13.5 GiB`**，超出 DDR 上限 **`9.6×`**）：

| 文档与轮次 | 物理驻留位置（Reuse 阶段） | Round 1 冷写 TTFT | Round 2 复用 TTFT | Round 3 复用 TTFT | 事实召回率 (`R1 / R2 / R3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Doc 0` | **已被逐出 DDR -> SSD `O_DIRECT`** | `7,569.594 ms` | `2,020.400 ms` | `2,007.791 ms` | `1.0 / 1.0 / 1.0` |
| `Doc 1` | **已被逐出 DDR -> SSD `O_DIRECT`** | `7,526.055 ms` | `2,001.424 ms` | `1,998.976 ms` | `1.0 / 1.0 / 1.0` |
| `Doc 2` | **已被逐出 DDR -> SSD `O_DIRECT`** | `7,462.429 ms` | `1,868.324 ms` | `1,961.400 ms` | `1.0 / 1.0 / 1.0` |
| `Doc 3` | **MRU 保留于 Pinned DDR** | `7,397.662 ms` | **`1,121.510 ms`** | **`1,122.199 ms`** | `1.0 / 1.0 / 1.0` |
| **汇总中位数** | **DDR 160 blk 溢出 + SSD 兜底** | **`7,494.242 ms`** | **Round 2–3 总体中位数 `1,980.188 ms`（`3.78×`）** | | **`1.0`（100%）** |

- **内部统计核验**：
  - Round 1 结束后立即快照（`stats_after_round1`）：`blocks_saved=1,573`、`ddr_evictions=1,413`、`clean_evict_drops=1,413`、`dirty_evict_spills=0`、`ssd_used_blocks=1,573`、`ssd_store.write_gib=12.6211`；
  - 全流程结束快照（`final_hub_stats`）：`blocks_loaded_ssd=2,814`、`blocks_loaded_ddr=314`、`clean_evict_drops=1,414`、`dirty_evict_spills=0`，累计通过 `O_DIRECT` 从 Flat NVMe SSD 真实读取 **`24.7324 GiB`**（`101,304` 槽位 / `6,480` 次 `preadv64`），无一次脏写阻塞。

---

## 3. Pass Gate 逐项核对（`10/10 PASS`）

| 序号 | Pass Gate 校验项 (`pass_gate.checks`) | 判据与实测值 | 状态 |
| :---: | :--- | :--- | :---: |
| 1 | `flat_ssd_high_qd_beats_serial_256k_1_5x` | Coalesced `QD=8` `1,948.88` vs `1.5 × 731.00 = 1,096.50 MiB/s` (`2.67×`) | **PASS** |
| 2 | `flat_ssd_high_qd_beats_m0_serial_peak` | `1,948.88 MiB/s` > M0 32-blk 峰值 `1,785.89 MiB/s` | **PASS** |
| 3 | `clean_evict_32k_ttft_under_11_5s` | 32K Cold + Async Clean-Evict TTFT `7.936 s < 11.5 s` | **PASS** |
| 4 | `ddr_restore_8k_match_33_33` | 8K Pinned DDR 恢复 greedy token 匹配 `33/33`（`127.406 ms`） | **PASS** |
| 5 | `ddr_restore_32k_match_33_33` | 32K Pinned DDR 恢复 greedy token 匹配 `33/33`（`409.546 ms`） | **PASS** |
| 6 | `ssd_odirect_restore_32k_match_33_33` | 32K 纯 `O_DIRECT` SSD 恢复 greedy token 匹配 `33/33` | **PASS** |
| 7 | `ssd_odirect_32k_ttft_speedup_ge_2_2x` | 32K 纯 `O_DIRECT` SSD TTFT `2,428.366 ms` vs `8,088.685 ms` (`3.33× ≥ 2.2×`) | **PASS** |
| 8 | `exp3_tiered_restore_recall_100` | Exp-3 跨层恢复 `mean_fact_recall = 1.0` | **PASS** |
| 9 | `overflow_triggered_multi_gib_ssd_odirect_read` | `4×24K` DDR 溢出触发 `24.7324 GiB` `O_DIRECT` 读盘（`clean_drops=1,414`） | **PASS** |
| 10 | `overflow_ssd_hit_ttft_speedup_ge_2x_and_recall_parity` | Round 2–3 命中 TTFT `1,980.188 ms` vs `7,494.242 ms`（`3.78× ≥ 2.0×`，`recall=1.0`） | **PASS** |

---

## 4. 复现命令与测试验证

```bash
# 1. 运行全套离线与模块单元测试（不启用扩展环境变量，确认 0 侵入与 P0-P2 全部通过）
env -u HYGON_VLLM_EXT_ENABLE ./scripts/run_in_dcu.sh pytest -v tests/

# 2. 在物理空闲 DCU（空闲显存 <= 512 MiB）下运行 Stage P2 全量实时基准（含 Pass Gate 判定）
./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p2_tiered_connector.py --mode all 2>&1 | tee logs/p2_tiered_connector_bench.log'

# 3. 生成 Stage P2 对比总图
./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage p2
```
