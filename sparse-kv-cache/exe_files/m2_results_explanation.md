# M2 实验结果详细解读与工程记录

> **对应实验阶段**：阶段 M2（三层异构缓存 `HBM ↔ Pinned RAM ↔ NVMe O_DIRECT SSD`、`Archive & Switch` 显存回落、`sliding_window` + Anchor 块选择与四门控验收）  
> **数据真值来源**：[m2_verification.json](../results/m2_verification.json)、[m2_run.log](../logs/m2_run.log)、[m2_verify.yaml](../configs/m2_verify.yaml)  
> **验证与单测脚本**：[m2_verify_tiers_sw.py](../scripts/m2_verify_tiers_sw.py)、[test_m2_tiers.py](../tests/test_m2_tiers.py)  
> **结果对比图表**：![M2 三层缓存与门控验证总览](../results/figures/m2_verification_summary.png)

---

## 0. 一句话全局结论

M2 在真实海光 `K100_AI` + 本地 NVMe（`o_direct_cold` 无 OS Page Cache 作弊）上跑通了完整三层 KV 存储引擎：**四个 Pass Gate M2 检查点全部一次性通过（`pass_gate_m2 = true`），所有 4 个门控的稀疏 Oracle 对齐率均达 `100%` 且 `max_abs_diff = 0.0`，8K 序列经过 `Archive & Switch` 后 HBM 常驻瞬间回落 `-1,152 MiB`、Decode 峰值压至 `15,785.56 MiB`（比 M1 8K 全量Decode 降低 `1,225 MiB`），TPOT 中位数从 M1 8K Full 的 `99.21 ms` 降至 `72.46 ms`**。

---

## 1. Pass Gate M2 四门控实测总表

每组均对比独立的、未分块且无分层驱逐的 `DenseSparseOracleRunner`（对相同的 `selected_block_ids` 切片计算 Post-RoPE 注意力），采用 `Qwen3-8B` BF16（`enable_thinking=false`, `do_sample=false`, `block_size=16`）：

| 门控用例 | 序列配置（`seq_len + decode`） | Tier 配额 (`HBM / RAM / SSD` blocks) | Token 对齐 / `max_abs_diff` | HBM `PrefillPeak → PostPrefill → PostSwitch → DecodePeak` (MiB) | 命中分布 (`HBM / RAM / SSD`) | `HBM Slot Reuse` | TPOT 中位数 / P95 / 最大值 (ms) | 状态 (`pass_gate`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gate1_8k_skip_blocks`** | `8192 + 48` | `64 (144M) / 512 (1152M) / null` | **`49/49` (`0.0`)** | `18,017.23 → 16,925.52 → 15,773.52 → 15,785.56` | `1584 / 0 / 0` | `3` | **`72.456`** / `77.330` / `84.653` | **PASS** |
| **`gate2_partial_tail_cross_boundaries`** | `2055 + 48` | `32 (72M) / 128 (288M) / null` | **`49/49` (`0.0`)** | `16,264.06 → 15,990.41 → 15,701.43 → 15,708.37` | `1008 / 0 / 0` | `3` (`开3封3`) | **`71.325`** / `74.051` / `77.333` | **PASS** |
| **`gate3_constrained_hbm_slot_reuse`** | `8192 + 80` | `64 (144M) / 512 (1152M) / null` | **`81/81` (`0.0`)** | `18,017.23 → 16,925.52 → 15,773.52 → 15,793.81` | `5120 / 0 / 0` | **`5`** (`≥4`) | **`72.560`** / `75.223` / `81.582` | **PASS** |
| **`gate4_cold_ssd_and_ram_swapback`** | `4096 + 48` | `32 (72M) / 16 (36M) / o_direct_cold` | **`49/49` (`0.0`)** | `16,823.17 → 16,277.46 → 15,701.46 → 15,711.62` | **`1154 / 5 / 14`** | **`22`** | **`71.615`** / `75.867` / `109.183` | **PASS** |

---

## 2. 四项核心机制的实测解析

### 2.1 `Archive & Switch` 四阶段 HBM 显存回落与恒定解码显存
- 以 `gate1_8k_skip_blocks`（8K 序列，`HBM=64` 块即 `144 MiB`）为例，四阶段显存严格遵循：
  1. `init_allocated = 15,773.17 MiB`（静态权重 + 固定 64 块 `HBMFixedPool`）；
  2. `prefill_peak_allocated = 18,017.23 MiB`（原生因果 Prefill 临时动态 KV 与激活峰）；
  3. **`post_prefill → post_switch`**：在完成全部 `512` 块（共 `1,152 MiB`）向保留池 + Pinned RAM 归档（`d2h_blocks = 451`，`1,014.75 MiB`）并释放临时 `DynamicCache` 后，显存立刻从 `16,925.52 MiB` 回落至 **`15,773.52 MiB`（净释出 `1,152.00 MiB`）**；
  4. `decode_peak_allocated = 15,785.56 MiB`，远低于 Prefill 峰值 **`-2,231.67 MiB`**，且相比 M1 的 `long_8k` 全量 Decode 峰值（`17,010.56 MiB`）净省 `1,225.00 MiB`。

### 2.2 `gate2` 局部半截尾块与跨块生命周期验证
- `2055 = 128 × 16 + 7` tokens，48 步 Decode 精确跨越了 3 次封口（第 `9, 25, 41` 步）与 3 次新开块（第 `10, 26, 42` 步），并在受限 HBM 池（32 块）上产生 3 次实体槽位复用（替换已滑出窗口的块 `101, 102, 103`）。最终共 `132` 块（`131` 块 `SEALED`、`1` 块局部尾块）与稀疏 Oracle **`49/49`、`max_diff = 0.0` 完全对齐**。

### 2.3 `gate3` 高饱和紧约束 HBM 物理槽位持续复用
- `sink_blocks=4 + recent_window_blocks=59 + tail=1 = 64`，在 Decode 启动即 `100%` 占满 `hbm_max_blocks=64`。80 步 Decode 在第 `1, 17, 33, 49, 65` 步连续驱逐滑出窗口的 `452~456` 号块到 RAM 并复用槽位 `4~8`（共 **`5` 次 HBM 槽位复用**），`81/81` token 完全匹配且 TPOT 中位数稳定在 `72.560 ms`。

### 2.4 `gate4` 真冷 `O_DIRECT` SSD 读取 + `RAM ↔ HBM` 双向对称换入（以及为何出现 `109.18 ms` 长尾）
- **数据流量与生命周期完整闭环**：
  - Prefill 后（4K 序列共 256 块），Pinned RAM 仅允许常驻 `16` 块（`36 MiB`），共向 NVMe SSD 落盘溢出 **`ram_to_ssd_blocks = 225` 块（`506.25 MiB`）**，全过程总 `D2H = 246` 块（`553.50 MiB`）；
  - Decode 第 11 步触发 `2` 次 RAM 命中（块 `215, 220`）；第 19 步触发 `6` 次 `O_DIRECT` SSD 命中（块 `25, 40, 55, 70, 85, 100`）；第 27 步突发请求 `8` 个冷块（块 `115, 130, 145, 160, 175, 180, 195, 205`），直接命中 SSD 并把前面降温的块 `215, 220, 25` 等从 HBM 驱逐回 RAM；第 37 步再度召回 `[25, 215, 220]` 触发 **`3` 次 Tier-1 RAM 换回命中**；
  - 汇总：`ram_hits = 5`，`ssd_hits = 14`，`ssd_to_ram_blocks = 14`（`31.50 MiB`），`h2d_blocks = 19`（`42.75 MiB`），**单次测试内 `hbm_slot_reuse_count = 22` 次**，且硬锁定保证 Sink（`0..3`）与当前尾块一次也未误驱逐。结束时 `ssd_cache_m2` 清理验证通过（`ssd_dir_cleaned = true`）。
- **单步 I/O 延迟剖析（`latency_ms` 实测）**：
  - 常规步（纯 HBM 命中）`t_select = 0.027 ms`，`t_model_forward = 70.049 ms`，`t_step_total` 中位数 `70.563 ms`；
  - 突发回捞步（第 27 步同时 `8` 块冷 SSD 读 + `8` 块 HBM→RAM 驱逐 + RAM→SSD 落盘）使 `t_fetch_ssd_to_ram` P99 达 `11.458 ms`、`t_evict_d2h` P99 达 `17.034 ms`，推动 `t_step_total` P99 到 `106.874 ms`（含包装开销 `max TPOT = 109.183 ms`）；而无并发冷读突发的 **TPOT 中位数仅 `71.615 ms`**。

---

## 3. 本阶段关键工程修复与经验沉淀

1. **发现并修复 `RAM ↔ HBM` 满池同步交换死锁/覆盖缺陷**：
   - **现象**：当 HBM（如 `32` 块）与 Pinned RAM（`16` 块）同时满池时，若按“先调 `acquire_hbm_slot()`（触发 HBM→RAM 驱逐，又需 `select_ram_victim()` 空出一个 RAM 槽位）再从 RAM 读入 HBM”的顺序执行，可能会先驱逐/覆盖正待晋升的块，且单 Staging buffer `_io_stage` 会发生读写互相覆盖。
   - **修复方案**（[storage_tiers.py](../src/tiered_kv/storage_tiers.py)、[eviction.py](../src/tiered_kv/eviction.py)）：在 `HBMFixedPool` 中为晋升链路增加独立 `_promote_stage` 缓冲区，调整为“**先从 RAM 拷贝到 `_promote_stage` → 立即释放原 `ram_slot` → 再调用 `acquire_hbm_slot()` 将被驱逐的 HBM 块写入刚腾出的 `ram_slot` → 最后 `commit_promote_stage` 落入目标 HBM 槽位**”，并在 `select_ram_victim` 优先避开 `pinned_in_step` 块。修复后 `test_tiered_block_manager_hard_pins_and_swap_lifecycle` 与 Gate 4 全量通过。
2. **清理状态确认**：`ssd_cache_m2` 测试目录已在测试结束 `finally` 块自动卸载清理（`ssd_cache_m2_exists = False`）。
