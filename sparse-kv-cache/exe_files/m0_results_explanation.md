# M0 实验结果详细解读与工程记录

> **对应实验阶段**：阶段 M0（环境探查、硬件微基准与原生 `Qwen3-8B` 基线）  
> **数据真值来源**：[m0_env_report.json](../results/m0_env_report.json)、[m0_microbench.json](../results/m0_microbench.json)、[m0_run.log](../logs/m0_run.log)  
> **评测配置**：[m0_bench.yaml](../configs/m0_bench.yaml) | **运行脚本**：[m0_probe_and_bench.py](../scripts/m0_probe_and_bench.py)

---

## 0. 一句话先看全局结论

M0 跑通并量化了本机的全部物理边界，**不仅拿到了干净可信的硬件速率阶梯（HBM → Pinned RAM ~13 GiB/s → NVMe Cold Read ~1.74 GiB/s）和 `Qwen3-8B` 8K/32K 基线，还提前挖出了海光 DCU 上 PyTorch 2.5.1 + Transformers 4.57.1 的一个决定性隐藏陷阱（`enable_gqa=True` 导致原生 `sdpa` 在 32K OOM）**——这一发现直接为 M1–M4 的适配器实现扫清了最大障碍。

---

## 1. 实机软硬件环境画像

| 维度 | 实测配置与状态 | 工程意义 |
| :--- | :--- | :--- |
| **加速卡（Tier 0）** | 海光 `K100_AI`（`gfx928:sramecc+:xnack-`，120 CU，`65,520 MiB` = `63.984 GiB` HBM，支持 BF16） | 显存足够同时容纳 `15.26 GiB` 模型权重 + KV 池与激活 |
| **软件栈** | 驱动 `6.3.28-V1.3.0b`；宿主机 `DTK-25.04.4` / 容器 `DTK-25.04.2`（HIP `6.3.25405`）；`Python 3.10.12`、`PyTorch 2.5.1`、`transformers 4.57.1` | 容器内环境完全就绪，通过 [run_in_dcu.sh](../scripts/run_in_dcu.sh) 统一调度 |
| **CPU 与主机内存（Tier 1）** | Hygon C86 5380（16 核 / 32 线程，NUMA `0-1`）；`62.78 GiB` DDR（实测可用 `51.71 GiB`，无 Swap）；容器 `RLIMIT_MEMLOCK=unlimited` | **注意主机 RAM 上限 62.78 GiB**：Pinned RAM 锁页不参与交换，后续 M2–M4 配额需留足 OS 安全余量 |
| **本地 NVMe SSD（Tier 2）** | `QUANXING N200 1TB`（`ext4` 挂载在 `/`）；测试后清理干净，剩余空间 `86.56 GiB`（`df -h` 约 `87G`） | 足以承载冷块缓存，但后续大批量评测需控制并及时清理冷块文件 |
| **模型与思维链策略** | `Qwen/Qwen3-8B` BF16（36 层、32 Q 头、8 KV 头、`head_dim=128`、`max_position_embeddings=40960`）；`enable_thinking=False` 实测 `contains_think_tag: false` | 关闭 `<think>` 长思维链生效，保证后续对比组输出长度与行为可控 |

---

## 2. 核心发现一：为什么原生 `Qwen3-8B` 在 32K 会 OOM？以及 `sdpa_repeat_kv` 如何救活它

### 2.1 三种注意力路径实测对比（`Qwen3-8B` BF16, `do_sample=False`, `enable_thinking=False`, 32 步解码）

模型静态权重常驻：`15,624.61 MiB` allocated（`15.26 GiB`）/ `15,770.00 MiB` reserved（已启用 `logits_to_keep=1`）。

| 注意力路径 | 上下文长度 | 状态 | Prefill 耗时 (ms) | Prefill 吞吐 (tok/s) | Prefill 峰值 Alloc / Res (MiB) | Prefill 后常驻 Alloc (MiB) | Decode TPOT 中位数 / P95 (ms) | Decode 峰值 Alloc / Res (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `eager` | `8192` | **OK** | 9,438.95 | 867.9 | 37,772.73 / 49,180.0 | 16,776.67 | **89.792** / 91.518 | 16,912.23 / 49,180.0 |
| `eager` | `32768` | **OOM** | — | — | 尝试分配 `64.00 GiB` | — | — | — |
| `sdpa`（原生默认） | `8192` | **OK** | 12,164.41 | 673.4 | 42,444.98 / 49,884.0 | 16,776.67 | 137.233 / 139.468 | 17,231.99 / 49,884.0 |
| `sdpa`（原生默认） | `32768` | **OOM** | — | — | 尝试分配 `128.00 GiB` | — | — | — |
| `sdpa_repeat_kv`（CK Flash） | `8192` | **OK** | **2,144.12** | **3,820.7** | **17,612.73 / 17,884.0** | 16,776.67 | 92.486 / 93.750 | 16,909.71 / 17,884.0 |
| `sdpa_repeat_kv`（CK Flash） | **`32768`** | **OK** | **10,517.63** | **3,115.5** | **23,577.11 / 24,306.0** | **20,232.86** | **245.833** / 247.778 | **20,749.90 / 24,306.0** |

### 2.2 现象背后的根本原因（M0 最有价值的工程诊断）

在 8K 测试中可以看到一个反直觉的现象：**原生 `sdpa` 竟然比手写矩阵乘的 `eager` 还慢（12.16s vs 9.44s）且更吃显存（42.4 GiB vs 37.8 GiB）**，而在 32K 下甚至试图一次申请 `128.00 GiB` 显存（比 `eager` 的 `64.00 GiB` 还翻倍）。

原因在 `m0_env_report.json` 的 `sdpa_probe` 与 `gqa_32k_flash_diagnostic` 中已被 100% 定位：
1. **DTK PyTorch 2.5.1 的算子编译限制**：仅编译并启用了 `FLASH_ATTENTION`（基于 Composable Kernel 的 CK FlashAttention）和 `MATH`（纯数学算子回退），`EFFICIENT_ATTENTION` 未编译。
2. **GQA 与 `enable_gqa=True` 触发了算子回退**：`Qwen3-8B` 是 32 个 Q 头、8 个 KV 头的 GQA 架构。`transformers 4.57.1` 的 `sdpa_attention_forward` 在默认 `use_gqa_in_sdpa=True` 时，直接把 `Q=[1, 32, S, 128]` 和 `K,V=[1, 8, S, 128]` 连同 `enable_gqa=True` 传给 `F.scaled_dot_product_attention`。
3. **CK FlashAttention 拒绝头数不匹配的输入**：我们在 `K100_AI` 上实测得到明确报错——融合核要求 Q/K/V 头数相等，因此 `prefill_32k_enable_gqa` 直接失败，PyTorch 静默回退到 `MATH` 后端。
4. **`MATH` 后端的显存灾难**：`MATH` 会把 `[1, 32, S, S]` 的完整注意力得分矩阵在显存中物化并往往升精度为 FP32，在 `S=32768` 时单张矩阵就高达 `32 × 32768 × 32768 × 4 B = 128.00 GiB`（`eager` 在 BF16 下则是 `64.00 GiB`），导致瞬间 OOM。
5. **`repeat_kv` 解锁真正的 FlashAttention**：先通过 `repeat_kv` 将 K/V 从 8 头展开为 32 头，再关闭 `enable_gqa` 调用 `scaled_dot_product_attention`（即 `sdpa_repeat_kv`），CK FlashAttention 立刻激活：
   - 32K 单层诊断探针显存峰值从 `64~128 GiB` 骤降至 **`1,156.0 MiB`**；
   - `Qwen3-8B` 全模型 8K Prefill 耗时从 `12.16s` 降到 **`2.14s`（快 5.67 倍）**，峰值显存从 `42.4 GiB` 降到 **`17.6 GiB`**；
   - **`Qwen3-8B` 32K 单次 Prefill 成功跑通**，仅占 `23.58 GiB` allocated（`24.31 GiB` reserved），离 64 GiB 上限还有近 40 GiB 安全空间。

> **对后续阶段的指导**：计划书 §3.5 原计划在 `qwen3_adapter.py` 中“显式执行 `repeat_kv` 后调用标准 `scaled_dot_product_attention`”。M0 实测证明这不仅是兼容需要，更是**在海光 DCU 上解锁 FlashAttention、避免 32K OOM 的唯一正确写法**。

### 2.3 为什么 8K 下三种实现生成的 Token 序列在后面几步出现分叉？

实测 8K 连续贪心生成 33 个 token（Prefill 产出第 0 个 + 32 步 Decode）：
- `eager` vs `sdpa`：前 **8** 个 token 完全一致（`8/33`，`match_rate=0.2424`）
- `eager` vs `sdpa_repeat_kv`：前 **8** 个 token 完全一致（`8/33`，`match_rate=0.2424`）
- `sdpa` vs `sdpa_repeat_kv`：前 **25** 个 token 完全一致（`25/33`，`match_rate=0.7576`）

**原因解读**：三种路径在数学上完全等价，三者都生成了完全同义的英文总结文本且无任何 `<think>` 异常。分叉来自 **BF16（仅 7 位尾数）下的浮点累加归约顺序差异**：当某一步第 1 名与第 2 名候选词的 logits 差值（`top1_top2_margin`）非常接近（例如重复文本导致多个同义连接词得分几乎相等，如第 8 步从 `and` 分叉为 `**`）时，不同矩阵分块/累加顺序带来的微小 BF16 舍入误差就可能翻转 argmax。这也直接印证了计划书在 **M1 门禁** 中规定“必须使用一致内核路径（同为 `repeat_kv + SDPA` 或 `eager`），并同时检查 `max_abs_diff` 远小于 `top1_top2_margin`”的必要性。

---

## 3. 核心发现二：KV 显存账本实测核对与 8K → 32K Decode 瓶颈分析

### 3.1 理论账本 vs 实测显存占用（完美吻合）

根据模型规格，`Qwen3-8B` 每 Token 的 BF16 KV 字节数为 `36 × 2 × 8 × 128 × 2 = 147,456 B = 144 KiB/token`（每 16-token Block 为 `2.25 MiB`）。

| 上下文长度 | 理论纯 KV 体积 | 实测 Prefill 后增量 (`post_prefill_alloc - weights_alloc`) | 偏差 |
| :---: | :---: | :---: | :---: |
| `8192`（512 blocks） | `1,152.00 MiB`（`1.125 GiB`） | `16,776.67 - 15,624.61 = 1,152.06 MiB` | +0.06 MiB（输入 token 等零星张量） |
| `32768`（2,048 blocks） | `4,608.00 MiB`（`4.500 GiB`） | `20,232.86 - 15,624.61 = 4,608.25 MiB` | +0.25 MiB（输入 token 等零星张量） |

同时观察 `sdpa_repeat_kv` 在 32K 下的四阶段显存轮廓：
- **模型权重**：`15,624.61 MiB` allocated（`15,770 MiB` reserved）
- **Prefill 瞬时峰值**：`23,577.11 MiB` allocated（`24,306 MiB` reserved）——比稳态高出约 `3.34 GiB`（FFN/Attention 中间激活）
- **Decode 稳态峰值**：`20,749.90 MiB` allocated（`24,306 MiB` reserved）——可见单请求 32K 下全量常驻完全放得进 64 GiB HBM，但**如果要把显存压到受限预算（如 12.5%–50% KV 配额）或扩展到更大 batch / 更长上下文，就必须依靠分层换入换出与稀疏剪枝**；同时因为 Prefill 临时占用 + Caching Allocator `reserved` 惯性，M2 中设计“先全量 Prefill → 归档卸载 → 释放临时显存 `empty_cache()` → 切入定长 Decode 池”并拆开监控 `allocated` 与 `reserved` 非常必要。

### 3.2 Decode 延迟随上下文膨胀的变化

在 `sdpa_repeat_kv` 下，单步 Decode TPOT（Time Per Output Token）：
- **8K**：中位数 `92.486 ms`（P95 `93.750 ms`，约 `10.81 tok/s`）
- **32K**：中位数 `245.833 ms`（P95 `247.778 ms`，约 `4.07 tok/s`）

上下文长度扩大 4 倍（KV 从 `1.125 GiB` 增至 `4.50 GiB`），每步 Decode 耗时增加 **`+153.35 ms`（`2.66×`）**。Decode 是典型的 **HBM 访存带宽受限** 过程——绝大多数多出来的时间花在把 36 层 × 32K 的全量 K/V 反复从 HBM 读入计算单元并按 4:1 `repeat_kv`。这也说明：**如果动态稀疏每步只参与计算 12.5%–25% 的重要块，不仅能大幅压缩 HBM KV 显存池，本身还能显著降低 Attention 部分的计算与 HBM 读取耗时，从而为 Tier 1/Tier 2 的块换入留出充裕的延迟预算空间。**

---

## 4. 核心发现三：PCIe（HBM ↔ Host RAM）微基准与换入延迟账

测试单位按 `block_size=16`（`2.25 MiB/block`），连续重复 30 次并严格在起止点执行 `torch.cuda.synchronize()`，全部往返数据 `roundtrip_integrity_ok = true`。

| 内存类型 | 批量 | 数据量 | H2D 中位数 (ms) | H2D P95 (ms) | H2D 带宽 (GiB/s) | D2H 中位数 (ms) | D2H P95 (ms) | D2H 带宽 (GiB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pinned_ram`** | 1 块 | 2.25 MiB | 0.1877 | 0.1931 | **11.706** | 0.1823 | 0.1914 | **12.054** |
| **`pinned_ram`** | 8 块 | 18.0 MiB | 1.3899 | 1.4151 | **12.647** | 1.3923 | 1.4137 | **12.626** |
| **`pinned_ram`** | 16 块 | 36.0 MiB | 2.7228 | 2.7407 | **12.912** | 2.7391 | 2.7690 | **12.835** |
| **`pinned_ram`** | 32 块 | 72.0 MiB | 5.3919 | 5.4383 | **13.040** | 5.4993 | 6.0618 | **12.786** |
| `pageable_ram` | 1 块 | 2.25 MiB | 0.2567 | 0.2700 | 8.559 | 0.3150 | 0.3663 | 6.975 |
| `pageable_ram` | 8 块 | 18.0 MiB | 4.3518 | 4.7559 | 4.039 | 4.5468 | 4.8393 | 3.866 |
| `pageable_ram` | 16 块 | 36.0 MiB | 9.1248 | 10.6696 | 3.853 | 5.6427 | 5.7207 | 6.230 |
| `pageable_ram` | 32 块 | 72.0 MiB | 17.7463 | 19.4940 | 3.962 | 11.2273 | 11.5520 | 6.263 |

**关键结论与延迟账本**：
1. **锁页内存（Pinned RAM）不可替代**：在 8–32 块批量下，`pinned_ram` H2D 稳定跑在 **12.65–13.04 GiB/s**（接近 PCIe 3.0 x16 实测有效极限），比 `pageable_ram`（3.85–4.04 GiB/s）**快 3.3 倍**，且 P95 抖动极小（32 块仅相差 0.046 ms）。
2. **算一笔 Tier 1 换入的时间账**（对照 32K 原生 TPOT `245.8 ms`）：
   - 单步如果换入 **1 个缺失块（2.25 MiB）**：仅需 **`0.19 ms`**（占原生 TPOT 的 0.08%）；
   - 单步即使换入 **32 个块（512 tokens，72 MiB）**：也仅需 **`5.39 ms`**（仅占原生 TPOT 的 **2.2%**）；
   - 反观“不稀疏、全量从 RAM 流式搬回”（`2,048` 块 = `4.5 GiB`）：仅 H2D 就要 **`~345 ms/step`**（直接把原本 `245.8 ms` 的解码拖慢到近 600 ms）。这从物理带宽上证明了**稀疏选块 + Tier 1 缓存命中**的巨大收益。

---

## 5. 核心发现四：NVMe SSD 冷读基准与 Page Cache 剥离验证

测试同一批块规格（`1 / 8 / 16 / 32` blocks，均为 `4096 B` 的精确整数倍），每个模式重复 10 次并做逐字节 `integrity_ok = true` 校验。

| IO 模式 | 批量 | 写(含 fsync) 中位数 (ms / MiB/s) | 读中位数 (ms) | 读 P95 (ms) | 读带宽中位数 (MiB/s) | 真实性说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `buffered_os_cache` | 1 块 (2.25M) | 6.4781 / 347.32 | 0.3780 | 0.4548 | **5,951.97** | **失真**：直接读 Linux 内存页缓存 |
| `buffered_os_cache` | 32 块 (72M) | 128.2729 / 561.30 | 20.0322 | 21.3234 | **3,594.22** | **失真**：比真实冷读虚高 2.01×–2.50× |
| `posix_fadvise_cold` | 1 块 (2.25M) | 5.4746 / 410.99 | 1.7927 | 3.5785 | 1,255.12 | 剥离有效（`fsync + DONTNEED`） |
| `posix_fadvise_cold` | 32 块 (72M) | 113.9198 / 632.02 | 50.0340 | 71.9454 | **1,439.02** | 剥离有效，但 P95 尾延迟较大 |
| **`o_direct_cold`** | 1 块 (2.25M) | 3.0702 / 732.85 | **1.4202** | 2.7639 | **1,584.32** | 绕过内核缓存，直接 NVMe DMA |
| **`o_direct_cold`** | 8 块 (18M) | 13.6859 / 1,315.23 | 10.4988 | 12.2549 | **1,714.49** | 稳定线性扩展 |
| **`o_direct_cold`** | 16 块 (36M) | 25.4060 / 1,416.99 | 20.8058 | 23.2117 | **1,730.29** | 稳定线性扩展 |
| **`o_direct_cold`** | 32 块 (72M) | 50.5028 / 1,425.66 | **40.3160** | **42.9894** | **1,785.89** | **最优冷读基线**：速度稳、尾延迟低 |

**关键结论与工程突破**：
1. **OS Page Cache 剥离已验证生效**：不剥离缓存的 `buffered_os_cache` 读速（3,594–5,952 MiB/s）实际上测的是内核内存带宽；启用 `posix_fadvise` 或 `O_DIRECT` 后读速回落至 `1,439–1,786 MiB/s`（下降 **2.01×–2.50×**），确认为本机 `QUANXING N200` NVMe SSD 在 `ext4` 上的真实冷读性能。
2. **发现“零拷贝直读 Pinned RAM”捷径（`m2_o_direct_pinned_probe`）**：实测 PyTorch `torch.empty(..., pin_memory=True)` 返回的内存指针天然满足 4096B 页对齐（`pinned_data_ptr_mod_4096 = 0`），且 **`os.preadv` 在 `O_DIRECT` 模式下可以直接把磁盘块零拷贝读入 Pinned Tensor**（`o_direct_into_pinned_tensor_supported = true`, `integrity_ok = true`）！这意味着 M2 实现 `NVMeSSDStore` 时，**既能严格绕过 OS Page Cache，又不需要在用户态开辟额外的对齐中转缓冲拷贝一次内存**。
3. **算一笔 Tier 2 冷读的时间账**：
   - 1 块（2.25 MiB）NVMe 冷读（`1.42 ms`）大约是 Pinned H2D（`0.19 ms`）的 **`7.6×`**；
   - 32 块（72 MiB）NVMe 冷读（`40.32 ms`）大约是 Pinned H2D（`5.39 ms`）的 **`7.5×`**，再加上 H2D 总耗时约 `45.7 ms`（约占 32K 原生 TPOT 的 18.6%）。
   - 如果单步缺失 100+ 块都落到 SSD 冷读，就会成为明显瓶颈；而如果通过 **Tier 1 Pinned RAM 命中** 或 **Exp-3 中的 `ref_lru` 共享前缀保护** 把热块留在 RAM/HBM 中，就能把换入代价压回 `5 ms` 量级。

---

## 6. 三级存储物理阶梯总览与对 M1–M4 的直接锁定决策

| 存储层级 | 实测容量 / 上限 | 32 块 (72 MiB) 读取延迟 | 32 块 (72 MiB) 实测带宽 | 1 块 (2.25 MiB) 读取延迟 |
| :--- | :--- | :---: | :---: | :---: |
| **Tier 0: K100_AI HBM** | `63.984 GiB`（扣权重后约 `48.7 GiB` 可用） | — | HBM 内部访存 | — |
| **Tier 1: Host Pinned RAM** | `62.78 GiB` 总量（需给 OS 留余量） | `5.39 ms` (H2D) | **`13.04 GiB/s`** | `0.188 ms` |
| **Tier 2: Local NVMe (`O_DIRECT`)** | `/` 剩余约 `86.6 GiB` | `40.32 ms` (SSD→RAM) | **`1.74 GiB/s`** (`1,785.9 MiB/s`) | `1.420 ms` |

基于 M0 实测数据，直接锁定后续阶段的 4 项工程决策：
1. **M1 注意力适配器写法锁定**：在 `qwen3_adapter.py` 中，无论 `full` 还是稀疏切片路径，均显式做 `repeat_kv`（8→32 头）后调用 `F.scaled_dot_product_attention`（不传 4D mask 与 `enable_gqa=True`），以确保在 `K100_AI` 上稳定走 CK FlashAttention、避免回退 `MATH` 导致 OOM 与降速。
2. **M1 数值对齐策略锁定**：对比基线应采用同样走 `repeat_kv + SDPA` 的原生路径，并按计划书核查贪心 Token 一致率、logits `max_abs_diff` 及 `top1_top2_margin`。
3. **M2 SSD 冷读引擎锁定**：首选 `o_direct_cold`（直读进 `pin_memory=True` 页对齐槽位），兼顾零 Page Cache 失真、低 P95 抖动与零用户态中转拷贝；同时在 `storage_tiers.py` 中保留 `posix_fadvise_cold` 和 `buffered_os_cache` 作为可配置项。
4. **M4 实验预算锚点**：32K 下原生解码 TPOT 为 `245.8 ms`（P95 `247.8 ms`），后续在 Exp-1 和 Exp-4 中将重点观察当 HBM 配额降到 `50% / 25% / 12.5%`、引发 RAM 换入乃至 30%/60% SSD 冷读时，稀疏计算节省的 HBM 访存时间能否抵消或何时被跨层搬运延迟反超。
