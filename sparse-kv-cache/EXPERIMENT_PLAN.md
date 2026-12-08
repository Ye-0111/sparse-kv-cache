# 三级分层稀疏 KV Cache 原型设计与实验执行计划（EXPERIMENT_PLAN.md）

> **文档受众**：本文件面向部署在海光 DCU 远程服务器上的开发与实验 Agent，作为项目构建、原型实现、基准评测与结果归档的**单一工程真值源（Single Source of Truth）**。请通读全文并严格按阶段执行。

---

## 1. 项目定位与严格边界（Project Scope & Non-Goals）

### 1.1 核心目标
在单卡海光 DCU `K100_AI`（64 GiB HBM）上，面向纯文本 `Qwen3-8B`（BF16），基于 PyTorch + HuggingFace Transformers 搭建一套**算子解耦的独立三级分层稀疏 KV Cache 推理原型（HBM ↔ Host Pinned RAM ↔ Local NVMe SSD）**，系统验证该机制的：
1. **机制正确性**：稀疏跳块读取下原始逻辑位置编码（RoPE）与跨块写入槽位的数值正确性；
2. **显存配额收益**：受限显存池与三级分层换入换出下不同预算的真实显存占用与可运行边界；
3. **跨层搬运与延迟代价**：选块、H2D/D2H 拷贝、NVMe 冷读与同步等待在每 Token 延迟（TPOT）和端到端耗时中的拆解；
4. **长上下文多步解码召回质量权衡**：全量、滑动窗口与动态块稀疏策略在多位置证据召回与多步生成任务上的质量对比，以及共享前缀保护淘汰对跨请求复用流量的影响。

### 1.2 明确不做（Non-Goals）
- **不做**任何业务场景包装（星载、遥感、火情监测、多模态图像/MRoPE 等全部剥离）；
- **不做**容错与持久化恢复机制（不做 CRC32C 校验、不做增量检查点、不做副本修复、不做进程中断续跑）；
- **不做** `vLLM` / `SGLang` 源码魔改，也不手写底层 HIP / C++ Attention 融合算子；
- **不做**高并发线上多租户服务引擎（聚焦单进程单请求推理，外加面向共享前缀复用评估的顺序多请求执行）。

### 1.3 给远程 Agent 的执行铁律（Agent Operating Protocol）
1. **严格分阶段门禁推进**：必须按 `M0 → M1 → M2 → M3 → M4` 顺序推进。**每完成一个阶段，必须输出该阶段的实测验收报告并停下来向用户汇报，未通过当前阶段 Pass Gate 绝不允许跳过进入下一阶段。**
2. **禁止主观放行**：严禁以“生成文本看起来通顺”“语义差不多”代替数值对齐验收；所有正确性验证必须给出贪心 Token 一致率、pre-sampling logits `max_abs_diff` 及 `top1_top2_margin`。
3. **禁止隐瞒负结果或环境干扰**：遇到 OOM、数值偏差超限、性能退化、动态选块效果不及滑窗或平台兼容阻塞时，必须如实记录失败阶段、报错堆栈与真实数据，不得悄悄降配或篡改对照组。
4. **实验留痕与防失真**：所有运行配置、随机种子、原始输出日志与统计汇总统一落盘至 `results/` 目录；涉及 NVMe SSD 的测试必须显式控制并记录 OS Page Cache 策略，严禁将 Linux 内存页缓存误报为真实磁盘读写性能。

---

## 2. 目标平台、`Qwen3-8B` 模型参数与理论 KV 显存账本

### 2.1 目标硬件与软件环境（须在 M0 实测确认）
- **计算卡**：单卡海光 DCU `K100_AI`（64 GiB HBM），ROCm / DTK 软件栈（PyTorch 通过标准 `torch.cuda.*` 接口调度设备张量与同步）；
- **主机平台**：海光 C86 (`x86_64`) 多核处理器与主机 DDR 内存；
- **本地存储**：NVMe SSD（当前 `/home/cics` 分区可用约 145 GiB）；
- **基础软件栈**：Python + PyTorch（DTK 适配版）+ HuggingFace `transformers` + 基准绘图/数据处理库（M0 阶段实测版本并写入 `results/m0_env_report.json`）。

### 2.2 `Qwen3-8B` 模型核心规格（BF16）
| 参数项 | 数值 / 配置 | 说明 |
| :--- | :--- | :--- |
| 模型标识 | `Qwen/Qwen3-8B` | 纯文本因果语言模型，权重约 `~16.4 GiB`（BF16） |
| `num_hidden_layers` | `36` | Decoder 层数 |
| `num_attention_heads` | `32` | Query 头数 |
| `num_key_value_heads` | `8` | KV 头数（GQA 4:1 分组） |
| `head_dim` | `128` | 每个注意力头维度 |
| `max_position_embeddings` | `40960` | 原生支持 32K 上下文（留有缓冲）；64K+ 需显式启用 YaRN `rope_scaling` |

### 2.3 理论 KV Cache 容量账本（严格采用二进制单位 KiB / MiB / GiB）
- **单 Token 全 36 层 BF16 KV 字节数**：
  $$\text{Bytes/Token} = 36 \text{ (layers)} \times 2 \text{ (K,V)} \times 8 \text{ (kv\_heads)} \times 128 \text{ (head\_dim)} \times 2 \text{ (BF16 bytes)} = 147,456\text{ B} = 144\text{ KiB/token}$$
- **单 Block 容量**：
  - `block_size = 16`（默认）：`16 × 144 KiB = 2,304 KiB = 2.25 MiB/block`
  - `block_size = 32`：`4.50 MiB/block`
  - `block_size = 64`：`9.00 MiB/block`
- **单请求全量历史 KV 容量（`block_size = 16`）**：
  - **8K（8,192 tokens）**：`512` blocks ≈ `1.125 GiB`
  - **16K（16,384 tokens）**：`1,024` blocks ≈ `2.25 GiB`
  - **32K（32,768 tokens）**：`2,048` blocks ≈ `4.50 GiB`
  - **64K（65,536 tokens，YaRN 扩展）**：`4,096` blocks ≈ `9.00 GiB`

> **注意**：上表仅为纯 KV Cache 理论字节数，未计入模型权重、Prefill 阶段激活值（Activation）、Attention 临时缓冲与 PyTorch Caching Allocator 预留开销。实机实验必须拆开记录 `torch.cuda.memory_allocated()` 与 `torch.cuda.memory_reserved()`。

### 2.4 Qwen3 关键架构约束（实现前必读）
1. **QK-Norm 与 Post-RoPE 顺序**：`Qwen3Attention` 包含 `q_norm` 和 `k_norm`，真实计算链路为：
   `Q/K 线性投影 → q_norm / k_norm → RoPE(position_ids) → 写入 KV Cache`
   因此，写入三级缓存池中的 Key 张量**已经是 Post-RoPE 状态**。后续解码时：
   - 跳块读取历史 Key **绝不能**再次施加 RoPE；
   - 当前新生成的 Token 的 Query 与 Key 必须使用其**原始逻辑 `position_id`**（即累计序列绝对位置，而非稀疏拼接后的紧凑长度索引）完成旋转编码，再写入物理槽位。
2. **关闭思维链与确定性解码**：Qwen3 默认聊天模板可能触发 `<think>...</think>` 长思维过程。本课题所有系统与召回评测**统一关闭思维链**（如 `tokenizer.apply_chat_template(..., enable_thinking=False)` 或直接使用无思辨前缀的确定性纯文本提示词），且正确性与基准对比统一采用 `do_sample=False`（贪心解码）+ 固定随机种子（如 `seed=42`）。

---

## 3. 系统架构与核心模块设计

系统由**统一块元数据表（控制面）**串联**三级存储池**、**选块策略器**、**淘汰策略器**和 **Qwen3 动态图执行适配器**。

### 3.1 统一块元数据表（`BlockMeta` / `BlockTable`）
每个逻辑块（固定步长 `block_size`，默认 16 tokens）由唯一一条 `BlockMeta` 记录管理，杜绝多套状态表产生不一致：

| 类别 | 核心字段 | 说明与约束 |
| :--- | :--- | :--- |
| **逻辑标识** | `logical_block_id`, `seq_id`, `prefix_hash`, `state`, `num_valid_tokens` | `state` 分为 `WRITING_TAIL`（尾块可追加写入）和 `SEALED`（写满封口不可变）。仅 `SEALED` 块允许计算 `prefix_hash`（链式哈希，依赖前驱块哈希与本块 `token_ids`）并参与跨请求共享前缀复用。 |
| **三级物理映射** | `hbm_slot`, `ram_slot`, `ssd_offset`, `resident_tiers` | 记录当前块在 Tier 0/1/2 的物理槽位或偏移（未驻留为 `-1`/`None`），`resident_tiers` 标记驻留集合（如 `{"HBM", "RAM"}`）。 |
| **稀疏摘要** | `k_min`, `k_max` | 块变为 `SEALED` 时一次性基于 **第 0 层（或各层按配置）Post-RoPE Key** 在序列块内沿 token 维计算：`min/max`，形状 `[num_kv_heads, head_dim]`（BF16/FP16）。 |
| **调度元数据** | `last_access_step`, `ref_count`, `is_shared_prefix`, `pinned_in_step` | 记录最近访问解码步、共享前缀引用计数、是否属于共享前缀及当前步锁定标记。 |

### 3.2 三级存储池（Tiered Storage Engine）
1. **Tier 0：HBM Fixed Pool（定长显存块池）**
   - 根据配置配额 `hbm_max_blocks` 在初始化/切池时一次性 `torch.empty` 预分配连续物理槽位池，避免 Decode 期间反复显存分配导致碎片与分配器抖动；
   - 张量布局建议为 `[num_layers, max_hbm_blocks, 2, block_size, num_kv_heads, head_dim]`（或分层的 `[max_hbm_blocks, 2, block_size, num_kv_heads, head_dim]`，按实际 gather/scatter 开销在 M1 基准决定并在文档注明）。
   - **切池流程**：Prefill 阶段先按完整序列长度完成计算并写入逻辑块；Prefill 结束后，执行“归档与切池（Archive & Switch）”——将超出 `hbm_max_blocks` 的历史块按策略卸入 RAM/SSD，释放 Prefill 临时张量（`torch.cuda.empty_cache()`），之后全程在受限的定长 `HBM Fixed Pool` 内完成 Decode。**注意：必须在日志中拆开报告 Prefill 峰值、切池瞬时峰值、Decode 稳态峰值和端到端总峰值。**
2. **Tier 1：Host Pinned RAM Pool（主机锁页内存池）**
   - 按 `ram_max_blocks` 预分配 `pin_memory=True` 的主机内存槽位池；
   - 负责承接从 HBM 驱逐的温块（D2H），并在缓存命中时通过 DMA 快速换回 HBM（H2D）；当 RAM 槽位耗尽时，按淘汰策略将最冷的 RAM 块降级写入 Tier 2（并保留 `prefix_hash` 与摘要在逻辑块表中）。
3. **Tier 2：Local NVMe SSD Store（本地磁盘冷块池）**
   - 在可配置目录 `ssd_cache_dir` 下以**块对齐二进制文件**存储已封口冷块（含 K/V 原始 BF16 字节，可单文件偏移寻址或分块文件）；
   - **硬性防 OS Page Cache 失真要求**：
     - 在读回冷块基准和三级实验主路径中，必须提供可控的 Page Cache 剥离模式（例如：对写入后关闭/刷盘的文件调用 `os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)` 驱逐页缓存，或使用 4 KiB 对齐的 `os.O_DIRECT` + 对齐缓冲读写）；
     - 所有 SSD 实验结果必须显式记录当前 `ssd_io_mode`（`direct_or_fadvise_cold` vs `buffered_os_cache`），严禁拿命中 Linux 内存页缓存的读速冒充 NVMe SSD 性能。

### 3.3 选块策略（4 种可配置模式 + 自适应回退）
在每次 Decode Step，控制面按如下策略决定当前步参与计算的逻辑块集合 `selected_block_ids`（始终按逻辑顺序排列）：
1. `full`：选取全部历史块作为基线；若受限池放不下全部历史块且配置禁止步内流式加载，则显式记录容量受限状态（或按配置启用“全量换入基线”作明确标注的对照组）。
2. `sliding_window`：固定保留 `sink_blocks`（如前 `4` 个块）+ `recent_window_blocks`（如最近 `W` 个块）+ 当前 `tail_block` + 可选外部指定锚点块。作为零额外计算开销的稳定基线与机制正确性参照。
3. `dynamic_layer0`（主测动态方案）：
   - 先收集第 0 层的当前步 Post-RoPE `query`（形状 `[num_q_heads, head_dim]`）；
   - 将 Query 按 GQA 4:1 分组映射至对应的 `num_kv_heads`，针对每个候选历史块（排除已强制选中的 sink/recent/tail），利用块级摘要 `(k_min, k_max)` 计算区间内积上界得分（即对每个维度 $d$，当 $q_d \ge 0$ 时取 $q_d \cdot k_{\max, d}$，当 $q_d < 0$ 时取 $q_d \cdot k_{\min, d}$，求和得到该头该块上界分数，再对 Query 头/KV 头做聚合如 `max` 或 `mean`）；
   - 选取得分最高的 Top-K 块，与必选块合并至总预算 `K_budget`（`K_budget <= hbm_max_blocks`），**同一步内全 36 层共享这同一组逻辑块索引**。
4. `hybrid_dense_first_k` / `dynamic_per_layer`（消融扩展）：
   - 支持配置前 $k$ 层（如第 0–1 层）走全量（或更大预算）、或者每层独立用本层 `(k_min, k_max)` 选块，用于在 M4 诊断“第 0 层跨层共用选块”与“分层独立选块”在 Qwen3-8B 上的质量与换入带宽差异。
5. **自适应全量回退（Adaptive Full Fallback）**：
   - 当开关 `adaptive_full_fallback=True` 且当前总块数 `total_blocks <= hbm_max_blocks`（全部历史 KV 可完整驻留 HBM 且满足预算）时，自动旁路稀疏筛选，直接走全量读取，避免在短序列或显存充裕工况下发生无谓的质量损失和选块开销。

### 3.4 淘汰策略（2 种对比模式）
- **硬保护约束（Hard Pinning）**：当前步选中必读块、当前正在追加写入的 `WRITING_TAIL` 块、序列起始 `sink_blocks` 在当前步**严禁淘汰**。
- **对比策略**：
  1. `lru`（基线）：按 `last_access_step` 最久未使用顺序淘汰出 HBM（进而出 RAM）；
  2. `ref_lru`（共享前缀保护策略）：结合 `is_shared_prefix` 与 `ref_count` 施加优先级保护（或加权淘汰分数），在连续多查询顺序复用同一长前缀时，优先淘汰单次查询产生的私有冷块，尽量将高频共享前缀满块留在 HBM / RAM 高速层。
- **驱逐与换入流转**：
  - 淘汰仅改变物理映射（`HBM → RAM`，RAM 满时 `RAM → SSD`），`BlockMeta` 在逻辑块表中始终保持有效，`prefix_hash` 与 `(k_min, k_max)` 不断链；
  - 若某选中块不在 HBM 中：若在 RAM 则走 Pinned H2D 换入 HBM；若仅在 SSD 则先读入 RAM（或临时复用通道）再 H2D 换入 HBM，并同步更新层级命中/搬运字节统计。

### 3.5 Qwen3 适配器与参考计算（无算子改写）
- 通过包装/替换 `Qwen3Attention.forward`（或自定义轻量推理执行循环），在动态图模式（`eager`）下接管 KV Cache 读写：
  1. 正常完成 Q/K/V 投影、`q_norm`/`k_norm` 以及使用真实逻辑 `position_id` 的 RoPE；
  2. 将新生成的 K/V 写入当前 `tail_block` 对应的物理槽位（跨块边界时自动分配新块并将前块置为 `SEALED`、触发摘要计算）；
  3. 根据控制面给出的 `selected_block_ids`，在 HBM 中按逻辑顺序 gather 选中块的 K/V（含当前 `tail_block` 的有效长度切片，处理 GQA `repeat_kv`）；
  4. 调用标准 `scaled_dot_product_attention`（或原生等价注意力计算）完成本层输出。
- **注意掩码（Mask）与位置校验**：Decode 单 token 对筛选出的历史紧凑 K/V 切片做注意力时，由于只保留了历史选中块和当前 token（均可见），需确保不因传入全长 `attention_mask` 或错误的 `cache_position` 导致形状不匹配或屏蔽错位。

---

## 4. 建议代码仓库目录结构

请在服务器上按以下清晰结构组织项目代码（推荐目录名 `tiered-sparse-kv-cache/`）：

```text
tiered-sparse-kv-cache/
├── EXPERIMENT_PLAN.md              # 本执行计划书（只读基准）
├── configs/                        # 实验 YAML/JSON 配置（配额、策略、数据集参数）
│   ├── m0_bench.yaml
│   ├── m1_align.yaml
│   ├── exp1_quota_sweep.yaml
│   ├── exp2_recall_eval.yaml
│   ├── exp3_prefix_eviction.yaml
│   └── exp4_ablation.yaml
├── src/
│   └── tiered_kv/
│       ├── __init__.py
│       ├── config.py               # 数据类配置定义与参数校验
│       ├── block_meta.py           # BlockMeta、BlockTable 与链式 prefix_hash 管理
│       ├── storage_tiers.py        # HBM Fixed Pool / Pinned RAM Pool / NVMe SSD Store
│       ├── eviction.py             # LRU 与 Ref-LRU 淘汰器、换入换出调度
│       ├── selector.py             # full / sliding_window / dynamic_layer0 / hybrid 选块器
│       ├── qwen3_adapter.py        # Qwen3Attention 适配、Post-RoPE 写入与 gather 计算
│       ├── engine.py               # Prefill -> 归档切池 -> Decode 主循环与自适应回退
│       └── profiler.py             # 显存四阶段峰值、耗时拆解与层级流量统计
├── scripts/
│   ├── m0_probe_and_bench.py       # M0：环境探查 + 原生基线 + PCIe/SSD 微基准
│   ├── m1_verify_alignment.py      # M1：8K 原生全量对齐校验
│   ├── m2_verify_tiers_sw.py       # M2：三级池 + 滑动窗口 4 项正确性验收
│   ├── m3_verify_dynamic.py        # M3：动态选块一致性与 16K/32K 联调
│   ├── run_exp1_quota.py           # M4 Exp-1：显存配额扫描
│   ├── run_exp2_recall.py          # M4 Exp-2：多位置多步长上下文召回评测
│   ├── run_exp3_prefix.py          # M4 Exp-3：共享前缀 LRU vs Ref-LRU 对比
│   ├── run_exp4_ablation.py        # M4 Exp-4：block_size / 选块变体 / 延迟分解消融
│   └── plot_results.py             # 自动生成实验汇总表与论文级对比图
├── tests/                          # 单元测试（块表、摘要打分、淘汰约束、SSD O_DIRECT/fadvise）
└── results/                        # 原始 JSON/CSV 结果、日志、图表与 EXPERIMENT_SUMMARY.md
```

---

## 5. 分阶段实验进度计划与硬验收门禁（M0 → M4）

### 阶段 M0：环境探查、模型就绪与硬件微基准
- **目标**：摸清海光 DCU 实机软硬件版本、确认 `Qwen3-8B` 可离线贪心推理，并测出真实的内存与磁盘带宽上限，为后续分析提供物理锚点。
- **具体任务**：
  1. 探查硬件与软件栈：`hy-smi` / `rocm-smi`、CPU 型号与主机总内存、NVMe 可用空间、DTK 版本、Python/PyTorch/`transformers` 版本，以及 `torch.cuda.is_available()`、`torch.cuda.get_device_name(0)`、`bfloat16` 支持情况。
  2. 确认 `Qwen3-8B` 模型权重可用性并完成原生 HuggingFace `Qwen3ForCausalLM`（BF16, `eager` 与原生默认实现, `enable_thinking=False`, `do_sample=False`）在 **8K** 和 **32K** 上下文下的预填充与解码试跑，记录原生显存占用与基准 TPOT。
  3. 硬件传输微基准（使用 `torch.cuda.synchronize()` 精确计时，多次重复取中位数与 P95）：
     - **HBM ↔ Pinned RAM（H2D / D2H）**：测试单个块（`2.25 MiB`）及批量 `8 / 16 / 32` 块连续传输的带宽与单次同步延时，并与非锁页内存（Pageable RAM）做一次对比验证；
     - **RAM ↔ NVMe SSD**：测试单块及批量写入/读取速度，**必须分别测试“带 OS Page Cache（未清理）”与“清理 OS Page Cache（`POSIX_FADV_DONTNEED` / `O_DIRECT`）”两种情况**，验证 Page Cache 剥离工具在本机是否生效。
- **Pass Gate M0**：
  - `Qwen3-8B` 原生 8K 与 32K 成功跑通并记录基线；
  - 硬件微基准数据真实、Page Cache 剥离方式验证有效；
  - 产出 `results/m0_env_report.json` 与 `results/m0_microbench.json` 并向用户汇报，获批后进入 M1。

---

### 阶段 M1：分页全量 KV Cache 与原生数值对齐
- **目标**：在不引入稀疏跳块和下层换出的前提下，跑通基于 `BlockTable + 定长 HBM 池` 的分页全量注意力执行路径，确保底层注意力适配与 Post-RoPE 逻辑 100% 正确。
- **具体任务**：
  1. 实现 `config.py`、`block_meta.py`、`storage_tiers.py`（先启用 Tier 0 HBM Pool）和 `qwen3_adapter.py`。
  2. 实现 `engine.py` 的全量 Prefill 写入分页块与逐 Token 自回归 Decode（含写满一个 Block 封口后跨入下一个新块时的槽位分配与 `SEALED` 状态切换）。
  3. 编写参考比对脚本 `scripts/m1_verify_alignment.py`：用相同输入、关闭思维链、贪心解码，对比原型 `full` 模式与原生 HF `Qwen3ForCausalLM`。
- **Pass Gate M1**：
  - 在短序列（如 `512` tokens，特意跨越多块边界）和 **8K**（`8,192` tokens）长上下文下，连续贪心解码至少 `64` 步：
    - 与原生 HF `Qwen3ForCausalLM` 逐 Token **100% 完全一致**；
    - 记录每步 pre-sampling logits 的 `max_abs_diff` 及 `top1_top2_margin`（确认误差仅来自合法 BF16 归约序差异且远小于 `top1_top2_margin`）。
  - 产出 `results/m1_alignment.json`，汇报通过后进入 M2。

---

### 阶段 M2：三级存储闭环 + 滑动窗口正确性验证
- **目标**：打通 `HBM ↔ Pinned RAM ↔ NVMe SSD` 三级存储池、LRU 淘汰与“全量 Prefill → 归档切池至受限 HBM Decode Pool”，并用确定性 `sliding_window` 策略完成全部底层读写机制的硬核验收。
- **具体任务**：
  1. 完整实现 `PinnedRAMPool`、`NVMeSSDStore`（含可配置的 `POSIX_FADV_DONTNEED` / `O_DIRECT` 冷读控制）和 `LRUEvictor`。
  2. 实现 Prefill 后的归档与切池逻辑（`Archive & Switch`），严格隔离四阶段显存监控：`prefill_peak`、`switch_peak`、`decode_peak`、`e2e_peak`（均区分 `allocated` 与 `reserved`）。
  3. 实现 `sliding_window` 选块器（`sink_blocks + recent_window_blocks + tail_block`）。
  4. 编写 `scripts/m2_verify_tiers_sw.py` 对照参考计算（参考计算 = 在同等逻辑位置与 Mask 下，显式拼接相同逻辑 `selected_block_ids` 对应原始 K/V 的标准注意力前向输出）。
- **Pass Gate M2（以下 4 项必须全部通过）**：
  1. **跳块读取等价性**：在 8K 下跳过中间大量整块时，稀疏路径输出与“显式 gather 同一批选中历史 K/V”的参考计算贪心 Token 100% 一致（输出 logits `max_abs_diff` 报告）；
  2. **半满尾块与跨块写入正确性**：Prefill 结束出现非整块半满尾块，且 Decode 持续生成跨过至少 2 个块边界时，写槽偏移与新旧块封口拼接完全正确；
  3. **受限 HBM 物理槽换主正确性**：故意设置远小于历史块数的 `hbm_max_blocks`（如总块数 512，只给 HBM 64 槽），在日志中观测到同一物理 HBM 槽位被安全淘汰并重新分配给新块/换入块，且旧逻辑映射不会串台污染；
  4. **真实冷块换回正确性**：特意配置极小 `ram_max_blocks` 迫使早期块降级落盘至 NVMe SSD（开启 Page Cache 剥离），随后在某个 Decode 步触发目标块从 **RAM** 以及 **NVMe SSD** 换回 HBM，换回后该步及后续步输出与参考计算严格一致。
  - 产出 `results/m2_verification.json`，汇报通过后进入 M3。

---

### 阶段 M3：动态块稀疏 + 共享前缀保护 + 自适应回退
- **目标**：实现核心创新机制——第 0 层块级 Key 最值摘要动态选块、共享前缀识别与 `ref_lru` 淘汰、自适应全量回退，并在 16K/32K 跑通全链路与分阶段性能打点。
- **具体任务**：
  1. 在 `block_meta.py` 中实现块封口时一次性计算 `(k_min, k_max)` 摘要（同时支持可选存第 0 层或全 36 层，服务后续消融）。
  2. 在 `selector.py` 中实现 `dynamic_layer0` 打分选块逻辑（准确处理 GQA 4:1 头映射与必选块/预算 `K_budget` 去重合并）、`hybrid_dense_first_k`、`dynamic_per_layer` 以及 `adaptive_full_fallback`。
  3. 在 `block_meta.py` 和 `eviction.py` 中实现链式 `prefix_hash` 匹配与 `ref_lru` 淘汰器。
  4. 在 `profiler.py` 中接入细粒度耗时拆解：`t_prefill`、`t_archive_switch`、`t_select`、`t_evict_d2h`、`t_fetch_ssd_to_ram`、`t_fetch_ram_to_hbm`、`t_attention_and_mlp`、`t_sync_wait`，以及各层命中率（HBM hit / RAM hit / SSD hit）和搬运字节数。
- **Pass Gate M3**：
  1. **动态选块计算对齐**：在 8K 下运行 `dynamic_layer0`，逐解码步核对原型输出与“显式 gather 本步动态选中块子集”的参考 Attention 计算 100% 一致；
  2. **自适应回退验证**：验证当 `hbm_max_blocks` 足够容纳全部历史块时自动切回全量路径，输出与 `M1 full` 一致；
  3. **16K/32K 联调通过**：`full`、`sliding_window`、`dynamic_layer0` 在 16K 和 32K 下均能稳定跑通（受限配额下若全量未启用按需搬运出现 OOM，须明确记为容量受限点），并输出完整分阶段耗时拆解。
  - 产出 `results/m3_dynamic_check.json`，汇报通过后进入 M4。

---

### 阶段 M4：四组核心基准实验、消融与可视化报告
- **目标**：系统回答核心研究问题——“分层稀疏 KV Cache 在不同显存预算下省了多少显存、付出了多少换入与选块代价、在什么任务与预算下能保住多步召回质量、前缀保护能省多少重复搬运”，并产出完整图表与结论。
- **实验矩阵（所有主实验固定 `Qwen3-8B` BF16, `do_sample=False`, `enable_thinking=False`, 每组至少重复 3 次取中位数与波动范围，首轮预热不计入耗时）**：

  1. **Exp-1：32K 稳态显存配额扫描与系统性能对比（`run_exp1_quota.py`）**
     - **变量设计**：上下文长度 `32K`（加测 `8K`/`16K` 观察拐点），`HBM KV 配额` 按总 KV 需求的比例扫描：`100%`（足额，触发自适应回退）、`50%`、`25%`、`12.5%`（约 576 MiB KV 池）；同时设置受限 `RAM` 配额（如总 KV 的 `40%`）确保低预算下真实触发 Tier 2 NVMe SSD 落盘与换入。
     - **对比路径**：`native_hf`、`proto_full`（及显式命名的全量 HBM+RAM/SSD 逐层/整步换入基线）、`sliding_window`、`dynamic_layer0`（可加测不同稀疏读入预算 `K_budget`，如 HBM 配额的 100% vs 50%）。
     - **必报指标**：四阶段显存峰值（`allocated` & `reserved`）、HBM/RAM/SSD 命中率、H2D/D2H/SSD 读写字节数、TPOT（中位数 / P95 / P99 及有效步数 $N$）、分阶段延迟拆解、端到端耗时及自适应回退拐点位置。

  2. **Exp-2：长上下文多步解码召回质量评测（`run_exp2_recall.py`）**
     - **核心原则**：**严禁使用“只靠第一个生成 Token 就能答对”的单点 NIAH 样例**（因为 Prefill 是全量的，单 Token 答案会掩盖稀疏 Decode 选错块的致命缺陷）！
     - **负载构造**：在 `16K` 与 `32K` 干草堆文本的**前段（0–30%）、中段（30–70%）、后段（70–100%）**同时埋入 `4–8` 个彼此独立的加密事实/关键参数，要求模型在 Decode 阶段**连续生成 ≥ 64–128 tokens**，依次复述或跨位置综合计算所有埋入事实。
     - **必报指标**：按位置（前/中/后）分桶的事实召回率（Fact Recall）、完全匹配率（EM）、相对 `full` 基线的配对质量差值（单列 `full` 自身答错的样本不混算），以及与预算 `K_budget` 对应的**“显存/TPOT vs 召回率” Pareto 曲线**；同时对典型失真样例做 **teacher-forced 逐 Token NLL / logits 对比诊断**（定位究竟是哪一步选块漏掉了目标块）。

  3. **Exp-3：共享前缀多任务顺序复用下的淘汰策略对比（`run_exp3_prefix.py`）**
     - **负载构造**：固定一段 `16K` 或 `24K` 的共享长前缀（如长技术规范/长文档），随后连续发起 `6` 个不同私有问题（每个问题追加 `1K–2K` 私有上下文并解码 `64` tokens）。设置紧张的 `HBM` 配额（例如仅够容纳前缀的 60%–70%）和受限 `RAM` 配额（如总需量的 80%），制造真实淘汰竞争。
     - **对比路径**：`lru` vs `ref_lru`。
     - **必报指标**：共享前缀块在 HBM 与 RAM 的平均留存率、第 2–6 次请求时从 SSD/RAM 重复换入的总字节数、总推理耗时与质量得分变化。

  4. **Exp-4：关键机制消融与边界探索（`run_exp4_ablation.py`）**
     - **消融 A（块大小敏感性）**：在 `32K`、`25%` 预算下对比 `block_size = 16 / 32 / 64`，观察打分精度、选块粒度浪费与传输带宽权衡。
     - **消融 B（选块机制深度诊断）**：对比 `dynamic_layer0`（第 0 层共用）vs `hybrid_dense_first_2`（前 2 层全量保护，参考 Quest 思路）vs `dynamic_per_layer`（各层独立选块），验证第 0 层共享选块在 `Qwen3-8B` 上是否出现层间注意力漂移问题及每层独立选块带来的 H2D 换入倍数变化。
     - **消融 C（冷读介质影响）**：同等稀疏策略与配额下，对比“全命中 RAM”与“触发 30%/60% NVMe SSD 冷读（剥离 Page Cache）”的 TPOT 恶化幅度。
     - **可选扩展 D（若进度充裕）**：① 启用 YaRN 跑 `64K` 上下文验证；② 验证 Chunked Prefill 压低 `prefill_peak` 显存峰值的可行性。

- **Pass Gate M4**：
  - Exp-1 至 Exp-4（含 A/B/C 必做消融）全部产出结构化原始 JSON/CSV 结果；
  - `scripts/plot_results.py` 成功生成清晰对比图表（至少包括：① 显存配额 vs 四阶段显存峰值柱状图；② TPOT 分阶段耗时堆叠图；③ 召回率 vs 显存/延迟 Pareto 权衡曲线；④ `lru` vs `ref_lru` 重复换入流量对比图）；
  - 产出最终汇总报告 `results/EXPERIMENT_SUMMARY.md`（明确给出：想法在哪些维度成立、收益边界与退化拐点在哪里、建议默认配置是什么）。

---

## 6. 实机避坑清单（Known Pitfalls）

1. **海光 DCU 异步计时陷阱**：PyTorch 在 ROCm/DTK 下所有核函数与 DMA 传输均异步提交。测量任何 H2D/D2H 或 Attention 耗时前**必须**在起止边界调用 `torch.cuda.synchronize()`，否则测出的只是 Python 发射开销。
2. **Qwen3 Post-RoPE 与 `qk_norm` 顺序陷阱**：千万不要从 `q_proj`/`k_proj` 后直接截获未做 `q_norm`/`k_norm` 或未做 `RoPE` 的张量存入缓存；也不要在加载历史 Key 后让 HF 模型代码再次对其应用 `apply_rotary_pos_emb`。
3. **Qwen3 思维链导致步数失控与输出不可比**：`Qwen3-8B` 默认对话模板可能输出大段 `<think>`。必须在 M0 确认 `tokenizer.apply_chat_template(..., enable_thinking=False)` 或纯文本续写提示词的写法，确保对比组严格对齐输出长度和任务行为。
4. **`max_position_embeddings = 40960` 上限**：`Qwen3-8B` 原生支持到 32K（配置最大 40960）。超过 40K 的上下文若未在 `config` 中配置 YaRN `rope_scaling`，位置编码会严重外推崩溃；因此**主实验锁定 8K/16K/32K**，64K 仅在显式开启 YaRN 后作为扩展测试。
5. **Linux OS Page Cache 伪造 NVMe 性能**：普通文件读完立刻重读大概率直接命中内核内存，测出几 GB/s 的虚假“磁盘速度”。M0 必须先实测确认 `POSIX_FADV_DONTNEED` 或 `O_DIRECT` 能真实把读速打回 NVMe 物理带宽（或观测到显著冷读延时），并在后续实验中锁定该冷读模式。
6. **`allocated` vs `reserved` 与切池瞬时峰值**：Dense Prefill 完成后若先分配受限 Decode 池再释放 Prefill 缓存，会出现短时双倍峰值；同时 PyTorch Caching Allocator 的 `reserved` 远大于 `allocated` 时可能提前触发 OOM。日志中必须同时记录两者，并在切池时显式控制释放与 `empty_cache()` 顺序。
7. **HF `transformers` 自动掩码与 `cache_position` 陷阱**：不要直接把缩短拼接后的紧凑 KV 塞进未改造的 `DynamicCache` 并沿用 HF 原生 `create_causal_mask`，否则 `cache.get_seq_length()` 会返回缩短后的长度从而算错 `position_ids` 和下三角掩码。务必由 `qwen3_adapter.py` 显式传入正确的 `position_ids` 并手动执行标准 `scaled_dot_product_attention`。
