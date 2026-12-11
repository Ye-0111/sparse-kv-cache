# 项目交接文档（Handoff）

> **交接时点摘要**：项目已完成 M0–M4 原型验证、海光 DCU 基线 `vLLM` 对比、**Stage P1（`11/11` Pass Gate）**、**Stage P2（`10/10` Pass Gate）**、**Stage P3（`9/9` Pass Gate）**，以及 **Stage P4（跨请求前缀三级缓存 P2 + 并发单层稀疏池 P3 深度融合：`HygonUnifiedSparseKVConnector` / `UnifiedTieredSparseHub` / `UnifiedPrefixSparsePlanner`，`10/10` Pass Gate 全通过；32K 稀疏前缀恢复提速 `6.33×` 且 SSD 读盘降 `3.42×`；`1.5 GiB` DDR 硬溢出 8 路 RAG 复用提速 `3.70×` 且 `dirty_spills=0`；同负载 `0.368` 低显存对照节省 `29.72 GiB` 峰值显存、`8/8` 同时在线且完成耗时比低显存 Dense 快 `1.62×`、`recall=1.0`，全仓 `36/36` 单元测试通过、图表与中文报告归档）**。下一步规划为 **Stage P5**：在同海光 `K100_AI` 与同负载下与 **LMCache** 及 **vLLM 原生 KV Offloading** 开展严格横向对照（确保输出一致与 TTFT 接近前提下的显存效率优势）。继续工作仍严格遵循方案一（工作区非侵入式扩展）与方案 A（GPU 礼貌等待空闲）。

---

## 1. 项目目标与当前任务

### 1.1 项目最终目标
在 **海光 C86 + 海光 K100_AI DCU（64 GiB HBM）+ 主机 RAM（64 GiB 级）+ 本地 SSD** 硬件平台上，针对 `Qwen3-8B`（BF16）长上下文推理场景，构建“**HBM → Pinned CPU RAM → SSD（`O_DIRECT`）**”三层分级稀疏 KV-Cache 与异构搬运优化方案，使单卡或有限显存能够支撑长序列与高并发低时延推理，并与海光定制 `vLLM` 形成正交叠加。

### 1.2 当前工作阶段与范围（`VLLM_OPTIMIZATION_PLAN.md`：P1 → P5）
根据 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md) 与用户选定的**方案一（工作区非侵入式动态扩展）**，当前总路线演进为五个递进阶段：
1. **Stage P1（已完成并全部验收通过）**：解决海光 DCU 上 `vLLM` V1 引擎 Prefill 过慢（`438.21 s` @ 32K）及 V0 引擎 `block_size=16` 静默输出损坏与硬件利用率不足的问题——在工作区实现连续 HND 布局的 PyTorch CK FlashAttention Prefill 后端、纯解码直通 `flash_attn_2_cuda.paged_attention`（`>8K` 自适应 `max_seqlen_k=0`）快速路径，并强制/默认 `block_size=64`（详见 [src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py](./src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py) 与 [src/tiered_kv/vllm_ext/__init__.py](./src/tiered_kv/vllm_ext/__init__.py)）。
2. **Stage P2（已完成并全部验收通过）**：融合 MiniMax `MFlashKV` 核心搬运策略，围绕 `vLLM` V1 的 `KVConnectorBase_V1` 实现单文件扁平 `O_DIRECT` + Extent 合并分散-聚集 SSD 存储（[src/tiered_kv/vllm_ext/flat_ssd_io.py](./src/tiered_kv/vllm_ext/flat_ssd_io.py)）与两阶段异步流水线三层卸载连接器 `HygonTieredKVConnector`（[src/tiered_kv/vllm_ext/vllm_tiered_connector.py](./src/tiered_kv/vllm_ext/vllm_tiered_connector.py)）。
3. **Stage P3（已完成并全部验收通过）**：将 `Hybrid-2`（前 2 层密集常驻 HBM + 后 34 稀疏层共享全局单层 Exact-LRU 热池 `P_hot`）、`4×16` 仿射 INT8 子块摘要索引（[src/tiered_kv/vllm_ext/subblock_summary.py](./src/tiered_kv/vllm_ext/subblock_summary.py)）、Prefill 尾部 64-token Query 预热、1 层确定性前瞻与 4 KiB Pinned DDR ↔ 扁平 `O_DIRECT` SSD 独享溢出后端（[src/tiered_kv/vllm_ext/global_lru_planner.py](./src/tiered_kv/vllm_ext/global_lru_planner.py)）正交集成进 `vLLM` V1 调度执行链路（`HYGON_P3_SPARSE_ENABLE=1`），在单卡 64 GiB `K100_AI` 上将 32K 同时在线并发从 `7` 路突破至 **`16` 路与 `20` 路（总需求 `90.0 GiB`）** 且召回率保持 **`0.8333`**。
4. **Stage P4（已完成并全部验收通过）**：将 P2 跨请求内容哈希前缀缓存（延迟 Clean-Evict 三级卸载与 SSD 溢出）与 P3 `Hybrid-2` 全局单层稀疏池彻底融合为唯一运行时（[src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py](./src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py)，`HYGON_P4_UNIFIED_ENABLE=1`），消除“前缀全量恢复浪费”与“前缀/解码两套池割裂”。实测通过 **`10/10` Pass Gate**：32K SSD 稀疏前缀恢复较全量恢复减盘读 **`3.42×`**、TTFT 降为 **`2.74 s`**（`recall=0.8333`）；`1.5 GiB` DDR 硬溢出 `8` 路 RAG 首字加速 **`3.70×`**（`dirty_spills=0`）；同任务 `0.368` 低显存对比下 KV+索引池压缩 **`5.89×`**（**节省 `29.72 GiB` 峰值显存**），保持 **`8/8` 同时在线** 且总完成耗时较低显存 Dense 快 **`1.62×`**（首字快 **`2.79×`**、`recall=1.0`）。
5. **Stage P5（规划中 / 尚未实现与测试）**：在同等硬件、同等任务与保证输出精度/TTFT 接近的前提下，开展 **Stage P4 融合方案 vs `LMCache` vs `vLLM` 原生 KV Offloading** 的横向对比基准，实证显存效率优势（详见 `§3.2` 与 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md)）。

### 1.3 明确不在当前范围内的事项
- **不得**更换硬件资源、要求硬件升级或修改宿主机内核/驱动/系统级软件。
- **不得**从头编写或编译自定义 HIP / Composable Kernel（CK）C++ `.so` 算子（容器内 `/opt/dtk/include/ck` 不存在，仅允许 Python / PyTorch / `vLLM` 扩展层优化）。
- **不得**复制整套 `vLLM` 源码到工作区、修改容器镜像内部文件或修改全局 `site-packages` 中的 `vLLM` 包。
- **不得**在未经用户确认下于当前目录执行 `git init` 或清理/回退现有未受版本控制的工作成果。

---

## 2. 用户要求与不可擅自改变的约束

### 2.1 用户明确要求
1. **技术接入路线（已确认采用“方案一”）**：所有 `vLLM` 扩展与优化代码必须保留在当前项目工作区 `/home/cics/zmy/sparse-kv-cache` 下（通过 [src/sitecustomize.py](./src/sitecustomize.py) + [src/tiered_kv/vllm_ext/](./src/tiered_kv/vllm_ext/) + 环境变量开关实现），**严禁影响同服务器其他用户或容器内默认 `vLLM` 的正常使用**。
2. **借鉴 MiniMax `MFlashKV` 策略**：已明确要求结合 `MFlashKV` 的工程思路优化 HBM ↔ SSD 搬运与 `vLLM` 整合（具体映射见 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md)）。
3. **严禁擅自更改核心工作方法**：保持先实证测量、先对齐精度、后推进下一阶段的工作流；所有实验结果须可复现且可解释。
4. **实验对比图必须直观易懂（2026-12-08 用户新增，Stage P1/P2 已重绘、Stage P3 必须严格遵守）**：图表统一采用简体中文与直白用户视角指标（如“首字等待时间（秒，越短越好）”“生成速度（词/秒，越高越好）”“准确率（%）”“搬运量（MB，越少越好）”）；默认采用真实比例线性坐标轴（禁用对数轴压缩差距，极大离群柱用截断示意）；每张子图最多保留 `2–3` 个核心对比项并在柱顶直标`秒数 / 倍数 / 百分比`，严禁在图内堆砌底层队列深度、系统调用或块数等密集参数文本框（容器依赖中文字体已预置于 [logs/matplotlib/NotoSansCJK-Regular.ttc](./logs/matplotlib/NotoSansCJK-Regular.ttc)，经由 [scripts/plot_results.py](./scripts/plot_results.py) 的 `_configure_cjk_font()` 自动加载）。

### 2.2 已确认的技术决策（不可擅自推翻）
- **基线硬件与模型口径**：`Qwen3-8B` BF16（`36` layers、`32` Q heads、`8` KV heads、`head_dim=128`；KV cache 口径 `144 KiB/token`，`block_size=16` 为 `2.25 MiB/block`，`block_size=64` 为 `9.00 MiB/block`，32K 上下文共 `4.50 GiB`）。
- **确定性推理与精度口径**：评测严格固定 `do_sample=False`、`enable_thinking=False`、`seed=42`。
- **SSD 冷读测量纪律**：SSD 带宽与分级读回评测必须绕过 Linux OS Page Cache（`O_DIRECT`），禁止把 Page Cache 缓存速度当成 SSD 实测能力。
- **激活机制隔离**：工作区扩展仅在显式设置 `HYGON_VLLM_EXT_ENABLE=1` 且 `PYTHONPATH` 包含 `/workspace/src` 时触发；未设置该环境变量时，[src/sitecustomize.py](./src/sitecustomize.py) 必须保持完全无副作用（No-op）。
- **ROCm Paged KV Cache 真实物理布局**：容器内 `ops.reshape_and_cache_cuda` 写入的 `key_cache` 形状为 `[num_blocks, Hkv, 64, 128]`、`value_cache` 为 `[num_blocks, Hkv, 128, 64]`，需使用 4D `permute` 还原为连续 HND（此前测试 5D unshuffle 会产生 `diff 5d: 6.21875`，而 4D 转换与原生布局误差为 `0.0`）。

### 2.3 已核实定案与后续待推进项
- **显存利用率策略（`已由用户确认采用方案 A`）**：保持 `gpu_memory_utilization=0.85` 严格对齐基线 KV 池容量（`3,975`–`4,267` blocks，`block_size=64`），并在 [scripts/bench_p1_vllm_ck.py](./scripts/bench_p1_vllm_ck.py) 中采用礼貌空闲轮询 `_assert_gpu_idle(max_busy_mib=512.0, wait_timeout_s=300.0)`，与外部间歇性 `k3s` 任务安全避让运行。
- **Stage P1 性能/召回 Pass Gate 达成情况（`11/11 全部实测通过`）**：结果已固化在 [results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json) 与 [results/p1_vllm_ck_optimization.csv](./results/p1_vllm_ck_optimization.csv)（32K TTFT：`9.36 s` Full-Prefill / `12.10 s` Chunked-2048；32K Decode ITL：`52.17 ms` / `52.53 ms <= 53.0 ms`；512 & 8K 对齐 `33/33`；Exp-2 召回 `0.8333`；Exp-3 Prefix Cache `4.81 s -> 755.7 ms`，召回 `1.0`）。
- **Stage P2 性能/校验 Pass Gate 达成情况（`10/10 全部实测通过`）**：结果已固化在 [results/p2_vllm_tiered_connector.json](./results/p2_vllm_tiered_connector.json) 与 [results/p2_vllm_tiered_connector.csv](./results/p2_vllm_tiered_connector.csv)（Coalesced `QD=8` `O_DIRECT` 读 `1,948.88 MiB/s`；32K Tier-1 DDR 恢复 `409.55 ms` / `19.38×`、Tier-2 纯 SSD 恢复 `2,428.37 ms` / `3.33×`，均 `33/33` 一致；Exp-3 分层恢复 `800.14 ms` / 召回 `1.0`；`4×24K` DDR 溢出触发 `24.7324 GiB` `O_DIRECT` 读盘，`1,980.19 ms` 命中 / `3.78×` / 召回 `1.0`，`clean_evict_drops=1,414`、`dirty_evict_spills=0`）。
- **Stage P3 性能/召回/并发 Pass Gate 达成情况（`9/9 全部实测通过`）**：结果已固化在 [results/p3_vllm_sparse_concurrency.json](./results/p3_vllm_sparse_concurrency.json) 与 [results/p3_vllm_sparse_concurrency.csv](./results/p3_vllm_sparse_concurrency.csv)（`4×16` INT8 索引 32K `140.27 MiB` = `3.22%` 稀疏 KV / `3.04%` 36L KV、针块召回 `1.0` vs `bs=64` `0.8333`；64-token 尾预热将 Step-1 命中率从 `0.2184` 升至 `0.6831`、全质量阶段 `0.7106`、Step-1 ITL `1.30×`；`16K`/`32K` Exp-2 在 `1.0 GiB` 热池下均保持 `0.8333` 召回；并发压测打破原生 `7` 路天花板实现 **`16/16`（`mean_recall=0.8333`、`H2D=9,074.11 MiB/req` 较 M4 减 `34.00×`、稳态命中 `88.94%`、`SSD 写 42.19 GiB`）** 与 **`20/20`（`mean_recall=0.8333`、`H2D=12,811.34 MiB/req` 较 M4 减 `24.08×`、稳态命中 `84.28%`、`SSD 写 59.19 GiB` / `读 162.60 GiB`）**，`gen_releases=18,506`、`hot_pool_tail_slots=0`、SSD 残留 `0`）。
- **Stage P4 性能/融合/低显存对比 Pass Gate 达成情况（`10/10 全部实测通过`）**：结果已固化在 [results/p4_unified_prefix_sparse.json](./results/p4_unified_prefix_sparse.json) 与 [results/p4_unified_prefix_sparse.csv](./results/p4_unified_prefix_sparse.csv)（Mode 1：`ddr`/`ssd_exact` 8K 均 `33/33`，32K `ssd_sparse` 将 Prefill SSD 读盘 `4.4912 -> 1.3120 GiB` 减 `3.42×`、TTFT `17,379.33 -> 2,743.49 ms` 快 `6.33×`、`recall=0.8333`；Mode 2：`1.5 GiB` DDR 硬溢出 `8` 路 RAG 复用 TTFT `82,130.62 -> 22,204.50 ms` 快 `3.70×`、实盘读 `15.2397 GiB`、`clean_evict_drops=263,338`、`dirty_evict_spills=0`、`peak_sim=8/8`、`recall=1.0`；Mode 3：`8 × (24K+1K), 256 步` 下 Config C（`gpu_util=0.368`）KV+索引 `6.4113 GiB` vs Config A（`0.85`）`37.7666 GiB` 缩减 `5.89×`、峰值显存 `28,828.79 MiB` vs `59,264.44 MiB` 省 **`29.72 GiB`**、保持 `8/8` 在线 vs Config B（`0.368` Dense）`1/8` 排队、整轮耗时 `71.396 s` vs `115.360 s` 快 **`1.62×`**、TTFT 中位数 `19,487.30 ms` vs `54,423.21 ms` 快 **`2.79×`**、SSD 读盘 `3.7229 GiB` vs `16.1719 GiB` 减 **`4.34×`**、`steady_hbm_hit_rate=99.94%`、`recall=1.0`、`hbm_evictions=162`，收尾 `.bin` 与尾块泄漏均 `0`）。

---

## 3. 当前实际状态

> **重要目录状态**：`/home/cics/zmy/sparse-kv-cache` **不是 Git 仓库**（执行 `git status --short --branch` 返回 `fatal: not a git repository`）。根目录存在 [.gitignore](./.gitignore)，不存在 `pyproject.toml`。因此没有任何 `git diff` 或自动版本回退保障，**所有未受版本保护的文件绝对不可随意删除或覆盖**。

### 3.1 已完成的工作
1. **M0–M4 原型验证与报告体系（已完整收官）**：
   - 实验计划：[EXPERIMENT_PLAN.md](./EXPERIMENT_PLAN.md)；核心总结：[results/EXPERIMENT_SUMMARY.md](./results/EXPERIMENT_SUMMARY.md)。
   - 核心原型库位于 `src/tiered_kv/`（包含 `__init__.py`、`block_meta.py`、`config.py`、`engine.py`、`profiler.py`、`qwen3_adapter.py` 及 [storage_tiers.py](./src/tiered_kv/storage_tiers.py)、[eviction.py](./src/tiered_kv/eviction.py)、[selector.py](./src/tiered_kv/selector.py)）。
   - M0 环境与微基准报告：[results/m0_env_report.json](./results/m0_env_report.json)、[results/m0_microbench.json](./results/m0_microbench.json)；M1 对齐数据：[results/m1_alignment.json](./results/m1_alignment.json)。
   - `results/figures/` 目录下已生成 9 张可视化图表（含 `results/figures/vllm_vs_proto_comparison.png`）；`exe_files/` 下已生成 `m0`–`m4` 中文解释文档及 [vllm_comparison_explanation.md](./exe_files/vllm_comparison_explanation.md)。
   - 18 个 M1–M4 单元测试（`tests/` 目录下 `test_m1_*.py`–`test_m4_*.py`）全部通过。
2. **海光基线 `vLLM` 评测与根因定位（已完成）**：
   - 基线结果保存在 [results/vllm_comparison.json](./results/vllm_comparison.json)、[results/vllm_comparison.csv](./results/vllm_comparison.csv) 及 [exe_files/vllm_comparison_explanation.md](./exe_files/vllm_comparison_explanation.md)。
   - 确认容器内为曙光/海光官方发布镜像中的定制轮子（`vllm 0.9.2+das.opt1.dtk25042`，`flash_attn 2.6.1+das.opt1.dtk2504`，镜像 `k100-study-migraphx:5.1.0-dtk25.04.2-v1`）。
   - 单层 32K BF16 Causal 算子微基准揭示了性能瓶颈根源：`flash_attn_varlen_func` 为 `1583.49 ms`（×36 层 = `57.01 s`）、非连续 PyTorch CK SDPA 为 `1701.60 ms`（×36 = `61.26 s`），而连续 HND 布局 PyTorch CK SDPA 仅 `85.33 ms`（×36 = `3.07 s`；第二次复测 unchunked `88.20 ms` / ×36=`3.18 s`，chunked 16×2048 为 `154.52 ms` / ×36=`5.56 s`）。
3. **Stage P1 实现、实机验收与报告归档（已全部完成）**：
   - 扩展核心模块：
     - [src/sitecustomize.py](./src/sitecustomize.py)：按需触发钩子（未设 `HYGON_VLLM_EXT_ENABLE=1` 时零副作用）。
     - [src/tiered_kv/vllm_ext/__init__.py](./src/tiered_kv/vllm_ext/__init__.py)：`validate_or_default_hygon_block_size`、`install_hygon_vllm_optimizations`（挂载 `RocmPlatform.check_and_update_config`、`CacheConfig.__post_init__`/`__init__`、`RocmPlatform.get_attn_backend_cls`，并清理 `_cached_get_attn_backend`）。
     - [src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py](./src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py)：V1/V0 CK FlashAttention 后端（含连续 HND Prefill、纯解码直通 `flash_attn_2_cuda.paged_attention` 且 `>8K` 自适应 `max_seqlen_k=0`、以及 `Case C` 单 token 直通）。
     - [tests/test_p1_hygon_vllm_ck.py](./tests/test_p1_hygon_vllm_ck.py)：5 项 P1 专项单测（含隔离性、门卫、4D gather、Prefill/Mixed 对齐以及 `<=8K/>8K/B=2/padded` 直通 PagedAttention 逐比特一致校验）。
   - 实机评测与可视化：
     - [scripts/bench_p1_vllm_ck.py](./scripts/bench_p1_vllm_ck.py)：加入 `_assert_gpu_idle()` 礼貌空闲等待并在退场释放缓存；已在空闲期完整跑通 `chunked`、`fullprefill`、`prefix_cache`（日志见 [logs/p1_vllm_ck_bench.log](./logs/p1_vllm_ck_bench.log)，分片见 `logs/p1_parts/`）。
     - 产出汇总 [results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json) 与 [results/p1_vllm_ck_optimization.csv](./results/p1_vllm_ck_optimization.csv)（`pass_gate_p1 = True`，**11/11 全部通过**）。
     - [scripts/plot_results.py](./scripts/plot_results.py) 已新增 `plot_p1_ck()` 并支持 `--stage p1`，生成 [results/figures/p1_vllm_ck_prefill_speedup.png](./results/figures/p1_vllm_ck_prefill_speedup.png)（已目视核查无遮挡）。
     - 已撰写中文实测报告 [exe_files/p1_vllm_ck_prefill_explanation.md](./exe_files/p1_vllm_ck_prefill_explanation.md)。

4. **Stage P2 实现、实机验收与报告归档（已全部完成）**：
   - 扩展核心模块：
     - [src/tiered_kv/vllm_ext/flat_ssd_io.py](./src/tiered_kv/vllm_ext/flat_ssd_io.py)：4 KiB 页对齐 Pinned 分配器 `allocate_aligned_pinned_bytes`、连续 LBA 合并器 `coalesce_slot_transfers`（`CoalescedExtent`）、基于 `libc.so.6` `preadv64`/`pwritev64`（释放 GIL）+ `ThreadPoolExecutor` 的高队列深度异步 `O_DIRECT` 引擎 `FlatSSDBlockStore`（`AsyncIOHandle`）。
     - [src/tiered_kv/vllm_ext/vllm_tiered_connector.py](./src/tiered_kv/vllm_ext/vllm_tiered_connector.py)：实现 `HygonTieredKVConnector(KVConnectorBase_V1)`、`HygonTieredConnectorMetadata` 与 `TieredCacheHub`（4 KiB 对齐层优先 Pinned DDR 池、`load_ring`/`save_ring` 双缓冲环形暂存区、`Ref-LRU` 共享前缀保护淘汰、Clean-Evict 后台异步 `O_DIRECT` 写盘、`start_load_kv`/`wait_for_layer_load` 两阶段流水线与 `_load_done_events[layer_idx - 1].synchronize()` 环形复用事件保护、及 `atexit` 自动清理）。
     - [src/tiered_kv/vllm_ext/__init__.py](./src/tiered_kv/vllm_ext/__init__.py)：在 `install_hygon_vllm_optimizations()` 中向 `KVConnectorFactory._registry` 延迟注册 `"HygonTieredKVConnector"`（未设 `HYGON_VLLM_EXT_ENABLE=1` 时零副作用）。
     - [tests/test_p2_tiered_connector.py](./tests/test_p2_tiered_connector.py)：3 项专项单测/集成测试（对齐分配与 Extent 合并、`O_DIRECT` 分散-聚集零拷贝与异步句柄、ROCm 4D 布局下含 `ddr_max_blocks > 0` 与 `ddr_max_blocks=0` 纯 `O_DIRECT` SSD 恢复逐比特误差 `0.0` 校验）。
   - 实机评测、可视化与清理核验：
     - [scripts/bench_p2_tiered_connector.py](./scripts/bench_p2_tiered_connector.py)：已完整跑通 `ssd_microbench`、`ddr_and_exp3`、`pure_ssd_restore` 与 `ddr_overflow_ssd`（日志 [logs/p2_tiered_connector_bench.log](./logs/p2_tiered_connector_bench.log)，分片 `logs/p2_parts/`）。
     - 产出汇总 [results/p2_vllm_tiered_connector.json](./results/p2_vllm_tiered_connector.json) 与 [results/p2_vllm_tiered_connector.csv](./results/p2_vllm_tiered_connector.csv)（`pass_gate_p2 = True`，**10/10 全部通过**）。
     - [scripts/plot_results.py](./scripts/plot_results.py) 已新增 `plot_p2_connector()` 并支持 `--stage p2`，生成 [results/figures/p2_vllm_tiered_connector.png](./results/figures/p2_vllm_tiered_connector.png)（已目视复核无重叠遮挡）。
     - 已撰写中文实测报告 [exe_files/p2_vllm_tiered_connector_explanation.md](./exe_files/p2_vllm_tiered_connector_explanation.md)。
     - 已确认临时物理 SSD 缓存目录 `/workspace/logs/p2_ssd_cache` 已彻底清理（无残留 `.bin` 文件）。

5. **Stage P3 实现、实机验收与报告归档（已全部完成）**：
   - 扩展核心模块：
     - [src/tiered_kv/vllm_ext/subblock_summary.py](./src/tiered_kv/vllm_ext/subblock_summary.py)：`SubBlockSummaryIndex`（34 稀疏层 HBM 常驻 `4×16` 仿射 INT8 `[k_min, k_max]` 索引、无 `.item()` 同步点的 `select_blocks_for_batch` 与 `select_tail_warmup_blocks`）。
     - [src/tiered_kv/vllm_ext/global_lru_planner.py](./src/tiered_kv/vllm_ext/global_lru_planner.py)：`SingleLayerBackingStore`（惰性 4K 对齐 Pinned DDR Slab ↔ 合并 `O_DIRECT` Flat SSD）与 `GlobalSingleLayerLRUPlanner`（`Hybrid-2` 第 `0..1` 层密集 + 第 `2..35` 层共享单层池 Exact-LRU、`O(1)` 世代计数释放、2-layer 热端保护、尾部 64-token 预热、1 层确定性前瞻，及严格行连续 `(bsz, k_out + 1)` Decode `block_table` 构造）。
     - [src/tiered_kv/vllm_ext/__init__.py](./src/tiered_kv/vllm_ext/__init__.py)：按需通过 `HYGON_P3_SPARSE_ENABLE=1` 注入 `_hygon_p3_get_kv_cache_config` 非对称 KV 规划、`GPUModelRunner` / `EngineCore` 请求释放联动；同时优化 [flat_ssd_io.py](./src/tiered_kv/vllm_ext/flat_ssd_io.py) 的 `allocate_aligned_pinned_bytes` 先探测精确大小避免 `2 GiB + 4K` 触发 2 次幂 `4 GiB` 翻倍占用。
     - [tests/test_p3_sparse_lru.py](./tests/test_p3_sparse_lru.py)：5 项专项单测（4×16 索引精度/体积/批量一致性、尾部预热、跨层 LRU + 2-layer pin + `O(1)` 释放 + SSD 溢出、自适应回退 + 前瞻零误差、`B=3` 混合长度并发 batched sparse decode 对比 `B=1` 误差 `0.0`）。
   - 实机评测、可视化与清理核验：
     - [scripts/bench_p3_full_system.py](./scripts/bench_p3_full_system.py)：完整跑通 `index_microbench`、`warmup_and_quality` 与 `concurrency_wall`（日志 [logs/p3_sparse_concurrency_bench.log](./logs/p3_sparse_concurrency_bench.log)，分片 `logs/p3_parts/`）。
     - 产出汇总 [results/p3_vllm_sparse_concurrency.json](./results/p3_vllm_sparse_concurrency.json) 与 [results/p3_vllm_sparse_concurrency.csv](./results/p3_vllm_sparse_concurrency.csv)（`pass_gate_p3 = True`，**9/9 全部通过**）。
     - [scripts/plot_results.py](./scripts/plot_results.py) 已新增 `plot_p3_sparse()` 并支持 `--stage p3`，生成 [results/figures/p3_vllm_sparse_concurrency.png](./results/figures/p3_vllm_sparse_concurrency.png)（已目视核查无遮挡）。
     - 已撰写中文实测报告 [exe_files/p3_vllm_sparse_concurrency_explanation.md](./exe_files/p3_vllm_sparse_concurrency_explanation.md)。
     - 已确认临时物理 SSD 缓存目录 `/workspace/logs/p2_ssd_cache` 与 `/workspace/logs/p3_ssd_cache` 已彻底清理，无任何 `.bin` 残留。

6. **Stage P4 实现、实机验收与报告归档（已全部完成）**：
   - 扩展核心模块：
     - [src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py](./src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py)：实现统一连接器 `HygonUnifiedSparseKVConnector`、三层单层存储后端 `UnifiedTieredSparseHub`（含 `_ddr_has_ssd` 向量化 DDR 淘汰与晋升、哈希摘要持久化 `save_summary_slice`/`load_summary_slice`、`Ref-LRU` Clean-Evict）及统一规划器 `UnifiedPrefixSparsePlanner`（含虚拟块回收 `unbind_virtual_blocks`/`rebind_virtual_blocks`、`_select_sparse_prefix_blocks` 精确尾+子序列 z-norm 稀疏前缀选择、`64`-token 尾预热、及 Decode `stride >= 64` 阶外 `+1` 封口尾块滚动更新）。
     - [src/tiered_kv/vllm_ext/__init__.py](./src/tiered_kv/vllm_ext/__init__.py)：按需通过 `HYGON_P4_UNIFIED_ENABLE=1` 注册 `"HygonUnifiedSparseKVConnector"` 并接入 `_hygon_p3_get_kv_cache_config` / `EngineCore` / `GPUModelRunner`（未设扩展环境变量时零影响）。
     - [tests/test_p4_unified_prefix_sparse.py](./tests/test_p4_unified_prefix_sparse.py)：5 项 P4 专项单测（隔离性与注册、Ref-LRU Clean-Evict 与摘要恢复、虚拟块回收零串扰、精确 vs 稀疏前缀 Prefill 与 1-token 后缀边界、并发共享前缀 batched sparse decode 含 `stride=4` 一致性），全仓总计 **36 项单元测试全部通过**。
   - 实机评测、可视化与清理核验：
     - [scripts/bench_p4_unified_prefix_sparse.py](./scripts/bench_p4_unified_prefix_sparse.py)：完整跑通 Mode 1（`ddr`/`ssd_exact`/`ssd_sparse`）、Mode 2（`8` 路 RAG 硬溢出复用）与 Mode 3（`gpu_util=0.85` Dense vs `0.368` Dense vs `0.368` P4，含 `_wait_ssd_writes_settled` 消除 prime 后后台写竞争），日志 [logs/p4_unified_prefix_sparse_bench.log](./logs/p4_unified_prefix_sparse_bench.log)。
     - 产出汇总 [results/p4_unified_prefix_sparse.json](./results/p4_unified_prefix_sparse.json) 与 [results/p4_unified_prefix_sparse.csv](./results/p4_unified_prefix_sparse.csv)（`pass_gate_p4 = True`，**`10/10` 全部通过**）。
     - [scripts/plot_results.py](./scripts/plot_results.py) 已新增 `plot_p4_unified()` 并支持 `--stage p4`，生成 [results/figures/p4_unified_prefix_sparse.png](./results/figures/p4_unified_prefix_sparse.png)（已目视核查无重叠遮挡且数值与实测对齐）。
     - 已撰写中文实测报告 [exe_files/p4_unified_prefix_sparse_explanation.md](./exe_files/p4_unified_prefix_sparse_explanation.md)。
     - 已验证 `/workspace/logs` 无 `p4_ssd_cache` 或任何 `.bin` 缓存文件残留。

### 3.2 未完成工作、待确认项与下一步 Stage P5 规划（尚未验证）
- **Stage P5（规划待执行）：Stage P4 融合方案与 `LMCache`、`vLLM` 原生 KV Offloading 同负载横向显存对比**：
  - **实验设计方向**：在海光 `K100_AI` + `Qwen3-8B` BF16、确定性采样（`do_sample=False`、`enable_thinking=False`、`seed=42`）、完全一致的长上下文前缀复用与高并发请求队列及同等 `DDR`/`SSD` 外部资源上限下，分别运行：
    1. Stage P4 融合引擎（`HygonUnifiedSparseKVConnector`）
    2. **LMCache**（工业界主流前缀与 CPU/磁盘分级缓存方案）
    3. **`vLLM` 原生 KV Offloading**（镜像 `vllm 0.9.2` 或可控内置连接器基线）
    在**输出结果与任务准确率一致、TTFT 与端到端延迟接近（或更优）**的前提下，重点横向评测 **HBM 峰值显存占用、常驻 KV 池规模、同显存配额下可同时在线并发路数（是否排队或 OOM）、DDR 命中率与 SSD 实盘读写量**。
  - **尚未验证的内容与阻塞/需用户确认事项**：
    - 容器镜像 `k100-study-migraphx:5.1.0-dtk25.04.2-v1` 内是否已安装 `lmcache`、其版本是否兼容 ROCm `DTK-25.04.2` 与 `vllm 0.9.2+das.opt1.dtk25042` 的 V1 `KVConnectorBase_V1` 接口，以及 `vllm 0.9.2` 内置可选原生 Offloading 连接器（如 `OffloadingConnector` / `LMCacheConnectorV1` 等）在当前镜像中的实际可用性，**均尚未实测验证**。
    - 若需安装 `lmcache` 或编译其 ROCm 扩展，涉及共享/容器依赖变更，启动 Stage P5 编码前须先只读探查容器环境并将方案与影响提交用户确认，遵守 `AGENTS.md` §4.3 约定。

---

## 4. 决策记录

| 决策事项 | 选定方案与原因 | 被放弃的方案及原因 | 状态 |
| :--- | :--- | :--- | :--- |
| `vLLM` 适配接入方式 | **方案一：工作区动态注入（`sitecustomize.py` + `HYGON_VLLM_EXT_ENABLE=1`）**。`vllm` 仅含 `905` 个 `.py`（`12.83 MiB`）+ `2` 个 `.so`（`_C.abi3.so` `316.61 MiB`、`_moe_C.abi3.so` `1.86 MiB`），纯 Python monkey-patch 可零侵入替换 Attention Backend 与 Cache Config，且不影响同机其他用户。 | 1. **克隆或拷贝整套 `vLLM` 源码进工作区**：体积大、易与容器内置 `.so` ABI 冲突、增加维护负担。<br>2. **直接修改镜像或全局 `site-packages`**：会污染同一服务器或容器共享环境，违反不干扰他人的约束。 | **已确认** |
| Stage P1 Prefill 算子路径 | 使用 **`gather_paged_kv_to_hnd`（4D 布局重排）+ PyTorch 连续 HND CK SDPA** 接管 Prefill。单层 32K BF16 微基准显示可把 Attention 从 `~1.58–1.70 s/layer` 降至 `~85–88 ms/layer`（chunked `154.52 ms`）。 | 1. **继续使用原生 `flash_attn_varlen_func` / Triton V1**：32K V1 TTFT 高达 `438.21 s`。<br>2. **自研 C++ / CK Kernel**：容器缺失 `/opt/dtk/include/ck` 头文件，超出非硬件/无自研算子范围。 | **已确认（端到端效果待实测确认）** |
| V0 `block_size` 保护策略 | 通过 `validate_or_default_hygon_block_size` 在海光平台默认 `block_size=64`，显式传 `block_size=16` 时抛出显式异常阻断。 | 允许 V0 + `block_size=16` 运行：基线实测证实其发生静默输出损坏（`1/33` 匹配，Exp-2 召回 `0.0`，见 [v0_bs16_bug_graph.json](./logs/vllm_parts/v0_bs16_bug_graph.json)）。 | **已确认** |
| SSD 分级与卸载架构演进 | 将 MiniMax `MFlashKV` 的“统一扁平 SSD 文件 + 两阶段异步 `O_DIRECT` + chunked 卸载 + `KVConnectorBase_V1` + Clean-Evict + Ref-LRU”在 Stage P2 落地，并在 Stage P3 融合 `Hybrid-2` 全局单层 Exact-LRU 与 `4×16` INT8 子块摘要突破高并发墙。 | 直接把现有单机 Python M2/M3 原型硬塞入 `vLLM` 内部、或跨 36 层捆绑搬运（导致 M4 `308,522.25 MiB` H2D 放大）。 | **P2 & P3 均已实测通过** |
| Stage P3 `paged_attention` 页表连续性与 Slab 内存布局 | 1. 向 ROCm `_fa2_cuda.paged_attention` 传入严格行连续 `(bsz, k_out + 1)` 的 `block_table`（[global_lru_planner.py](./src/tiered_kv/vllm_ext/global_lru_planner.py) 与 [hygon_ck_attn_backend.py](./src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py) 加连续性守卫）；<br>2. `allocate_aligned_pinned_bytes` 先尝试精确大小申请并校验 4K 对齐（[flat_ssd_io.py](./src/tiered_kv/vllm_ext/flat_ssd_io.py)）。 | 1. 传入 `stride(0)=82 != size(1)=81` 的切片：海光 `flash_attn 2.6.1` Kernel 按 `size(1)` 索引导致 `B≥2` 中第 2 起请求输出崩溃（`row 1 max diff=1.171875`）；<br>2. 无条件申请 `2 GiB + 4096`：触发 PyTorch `CachingHostAllocator` 对 2 的幂向上翻倍至 `4 GiB/slab`，导致宿主 RAM OOM。 | **已确认并实测根除** |
| Stage P4 P2+P3 统一融合与低显存并发调度关键设计 | 1. 单一融合引擎 `HygonUnifiedSparseKVConnector` + `UnifiedTieredSparseHub` + `UnifiedPrefixSparsePlanner`，以 `50/50` 精确尾+z-norm 进行稀疏前缀按需回填，并用 `_ddr_has_ssd` 向量化管理 DDR Clean-Evict；<br>2. `rebind_virtual_blocks` 使用连续 `stack(axis=0)`+GPU 转置、`meta.req_sealed_hashes` 增量下发、及 Decode `stride >= 64` 阶外 `+1` 封口尾块滚动进 `recent_blocks`（保持 `P_hot` 稳定）；<br>3. Mode 3 `prime` 后引入 `_wait_ssd_writes_settled()` 等待异步写盘静默再计时 `burst`。 | 1. 保留两套独立 HBM/DDR/SSD 池或重启重选整前缀：会在低显存（`0.368`）下产生 `6,036` 次 HBM 驱逐并丢失 `16.4 s`；<br>2. 仅靠最后 1 个 Query 选稀疏前缀：多词条实体如 `FOXTROT`（Split tokens）易被挤出预算；<br>3. `max_num_batched_tokens=8192` 或增大 `k_budget=48`：在 Mode 2/3 低显存下会引发 DDR in-flight pin 耗尽或热池震荡。 | **已确认并 10/10 实测通过**（`hbm_evictions` `6,036 -> 162`，稳态命中 **`99.94%`**，零同步调用 `8,059 / 8,738`，召回 **`1.0`**） |
| Stage P2 `O_DIRECT` 高队列深度与分散-聚集实现 | 通过 `ctypes` 绑定 `libc.so.6` 的 `preadv64`/`pwritev64`（释放 GIL）配合 `ThreadPoolExecutor(max_workers=queue_depth)` 与连续 LBA 合并（`≤ 4 MiB`），在 `/workspace/logs/p2_ssd_cache` 物理 `ext4` NVMe 盘上实现真正高 QD 零拷贝冷读（`1,948.88 MiB/s`）。 | 1. **把 SSD 缓存放在 `/tmp`**：实查容器 `/tmp` 为内存盘 `tmpfs`，非真实 NVMe 磁盘。<br>2. **依赖 `libaio`/`liburing` 或 Python 串行 256K `read`**：容器缺少 `libaio`/`liburing`；串行未合并 `O_DIRECT` 仅 `731.00 MiB/s`。 | **已确认** |
| Stage P2 DDR 溢出清理与环保护 | 采用异步 Clean-Evict（`dirty_evict_spills=0`）并在复用 `load_ring` 前等待 `_load_done_events[layer_idx - 1].synchronize()`；BF16 随机张量逐比特对齐测试统一比较 `.view(torch.int16)` 规避随机 NaN 干扰。 | 同步阻塞式脏逐出或无事件保护复用 staging ring；用 `torch.equal` 直接比较随机 `int16.view(bfloat16)`（NaN 导致假失败）。 | **已确认** |
| Stage P1 Decode 路径选择 | 在 `HygonCKFlashAttentionImpl.forward` 中为纯解码（`max_query_len == 1`）与混合短请求（`q_len == 1`）增加**直通 `_fa2_cuda.paged_attention` 快速路径**，并在 `max_seqlen_k > 8192` 时传 `max_seqlen_k=0`。36 层实测消除分段 HIPGraph 下的 `varlen` 包装与切分惩罚（`32K` Decode ITL 从 `54.35–54.83 ms` 降至 **`52.17–52.53 ms`**，且逐比特误差 **`0.0`**）。 | 1. **仅通过 `super().forward -> vllm_flash_attn_varlen_func` 解码**：32K Decode ITL 为 `54.35–54.83 ms`，略超 `53.0 ms` 门禁。<br>2. **V1 强开 `full_cuda_graph=True`**：`GPUModelRunner._dummy_run` 对 `num_tokens > 1` 传入 `max_query_len=num_tokens` 且未初始化多请求 `query_start_loc`，存在图捕获隐患。 | **已确认** |
| 外部 `k3s` 显存争用下的评测模式 | **方案 A**：保持 `gpu_memory_utilization=0.85` 严格对齐基线 KV 池容量，并通过 `_assert_gpu_idle()` 礼貌轮询等待 GPU 空闲（`<= 512 MiB`）后再拉起引擎。 | 不检查直接强跑 `0.85` 或绕过 `_assert_gpu_idle`：极易在突发抢占时触发 OOM；方案 B（`0.60`）则会改变并发容量基准口径。 | **已确认（用户选定方案 A）** |

---

## 5. 验证情况

### 5.1 已完成且通过的验证
1. **工作区与容器离线单元测试全集（含 M1–M4 与 Stage P1–P4，最新回归）**
   - 运行位置：`/home/cics/zmy/sparse-kv-cache`（通过 `./scripts/run_in_dcu.sh` 进入 `k100-study-migraphx:5.1.0-dtk25.04.2-v1` 容器）
   - 前提：容器镜像可用、`/models` 已挂载且外层显式清除 `HYGON_VLLM_EXT_ENABLE`。
   - 执行命令：
     ```bash
     ./scripts/run_in_dcu.sh bash -lc 'env -u HYGON_VLLM_EXT_ENABLE pytest -v tests/'
     ```
   - 实际结果：**`36 passed, 3 warnings in 23.37s`**（并将于交付前再次核验回归），退出码 `0`（包含 M1–M4 的 18 项、[tests/test_p1_hygon_vllm_ck.py](./tests/test_p1_hygon_vllm_ck.py) 的 5 项、[tests/test_p2_tiered_connector.py](./tests/test_p2_tiered_connector.py) 的 3 项、[tests/test_p3_sparse_lru.py](./tests/test_p3_sparse_lru.py) 的 5 项，以及 [tests/test_p4_unified_prefix_sparse.py](./tests/test_p4_unified_prefix_sparse.py) 的 5 项测试）。
2. **Stage P4 实机端到端基准、10 项 Pass Gate 与绘图/清理验收（已完成并通过）**
   - 执行记录：[logs/p4_unified_prefix_sparse_bench.log](./logs/p4_unified_prefix_sparse_bench.log)，汇总输出 [results/p4_unified_prefix_sparse.json](./results/p4_unified_prefix_sparse.json) 与 [results/p4_unified_prefix_sparse.csv](./results/p4_unified_prefix_sparse.csv)（运行时长 `39m6s`，退出码 `0`）。
   - 实测结论（`pass_gate_p4 = True`，**`10/10` 全通过**）：
     - **Mode 1（32K 语义等价与稀疏前缀恢复）**：`ddr`（`8K` `33/33`，`32K` `16,391.03 -> 2,957.20 ms`，`recall=0.8333`）；`ssd_exact`（`8K` `33/33`，`32K` `17,379.33 -> 4,312.68 ms`，Prefill SSD 读 `4.4912 GiB`，`recall=0.8333`）；`ssd_sparse`（`32K` `17,930.59 -> 2,743.49 ms` / 较冷算快 `6.33×`，Prefill SSD 读 **`1.3120 GiB`** 削减 **`3.42×`**，跳过 `13,022` 块，`recall=0.8333`）；
     - **Mode 2（`4×24K` 共享前缀 `1.5 GiB` DDR 硬溢出 `8` 路 RAG）**：Round 1 冷盘 `wall=189.650 s`，`ttft_med=82,130.621 ms`，`recall=1.0`，写盘 `14.625 GiB`；Round 2 跨请求复用 `wall=85.074 s`，`ttft_med=22,204.503 ms`（提速 **`3.70×`**），盘读 **`15.2397 GiB`**，累计 **`clean_evict_drops=263,338`**、**`dirty_evict_spills=0`**、`peak_simultaneous=8/8`、Step-1/稳态 HBM 命中 `81.33%` / `95.49%`、`recall=1.0`；
     - **Mode 3（同负载 `8 × (24K+1K), 256 步生成` 横向低显存对照，`low_gpu_utilization=0.368`、`DDR=12 GiB`、`SSD=34 GiB`）**：Config A（`0.85` Dense P2）KV 池 `37.7666 GiB`、峰值 VRAM `59,264.44 MiB`（`57.875 GiB`）、`8/8`、耗时 `54.253 s`、TTFT `14,708.26 ms`、`recall=1.0`；Config B（`0.368` Dense P2）KV 池 `6.9258 GiB`、峰值 `26,294.28 MiB`（`25.678 GiB`）、被迫 **`1/8` 排队**、耗时 **`115.360 s`**、TTFT **`54,423.21 ms`**、SSD 读 `16.1719 GiB`、`recall=1.0`；Config C（`0.368` P4 融合）KV 仅 `5.5381 GiB`（含 `894.2 MiB` 索引合计 **`6.4113 GiB`**，对比 A 缩减 **`5.89×`**）、峰值 **`28,828.79 MiB`（`28.153 GiB`，节省 `29.72 GiB`）**、保持 **`8/8` 同时在线**、耗时 **`71.396 s`（快 `1.62×`）**、TTFT **`19,487.30 ms`（快 `2.79×`）**、SSD 读 **`3.7229 GiB`（减 `4.34×`）**、`steady_hbm_hit_rate=99.94%`、`hbm_evictions=162`、`recall=1.0`。
   - 执行 `./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage p4` 生成 [results/figures/p4_unified_prefix_sparse.png](./results/figures/p4_unified_prefix_sparse.png) 并目视检查无重叠遮挡、坐标从 0 线性起始；撰写 [exe_files/p4_unified_prefix_sparse_explanation.md](./exe_files/p4_unified_prefix_sparse_explanation.md)；核验 `remaining_bin_files: []`。
3. **Stage P3 实机端到端基准、9 项 Pass Gate 与绘图/清理验收（已完成并通过）**
   - 执行记录：[logs/p3_sparse_concurrency_bench.log](./logs/p3_sparse_concurrency_bench.log)，分片位于 `logs/p3_parts/`，汇总输出 [results/p3_vllm_sparse_concurrency.json](./results/p3_vllm_sparse_concurrency.json) 与 [results/p3_vllm_sparse_concurrency.csv](./results/p3_vllm_sparse_concurrency.csv)。
   - 实测结论（`pass_gate_p3 = True`，**`9/9` 全通过**）：
     - **`index_microbench`**：32K `512` 块 34 层 `4×16` INT8 摘要仅 **`140.27 MiB`**（占稀疏 KV **`3.22%`**、36L KV **`3.04%`**），`10,752` 块仅 **`2,945.6 MiB`**；`k_budget=80` 针块召回 **`1.0000`（`6/6`）** 优于 `bs=64`（`0.8333`）；`B=1` / `B=20` 34 层打分分别为 **`29.376 ms`** / **`37.944 ms`**；
     - **`warmup_and_quality`（`P_hot=4,096` / `1.0 GiB`）**：64-token 尾预热将 Step-1 命中率从 `0.2184`（`594/2,720`）拉升至 **`0.6831`**（全质量阶段 **`0.7106`**），Step-1 ITL 从 `1,284.496 ms` 降至 **`985.228 ms`（`1.30×`）**；Exp-2 `16K` / `32K`（5 样本 × 120 token）召回率均为 **`0.8333`**（`F=0.8, M=0.9, B=0.8`），`gen_releases=4,375`、`hot_pool_tail_slots=0`；
     - **`concurrency_wall`（`V=11,264`、`P_hot=95,820`、`DDR=26 GiB`、`SSD=62 GiB`）**：原生 P1 `16` 并发峰值同时解码仅 **`7/16`**；Stage P3 实现 **`16/16` 同时在线（`mean_fact_recall = 0.8333`、`min = 0.8333`、稳态 HBM 命中 `88.94%`、H2D `9,074.109 MiB/req` 较 M4 减 `34.00×`、`SSD 写 42.1875 GiB` / `读 79.6794 GiB`）** 与 **`20/20` 同时在线（`mean_fact_recall = 0.8333`、`min = 0.8333`、稳态 HBM 命中 `84.28%`、H2D `12,811.337 MiB/req` 较 M4 减 `24.08×`、`SSD 写 59.1875 GiB` / `读 162.6003 GiB`）**，收尾 `gen_releases=18,506`、`hot_pool_tail_slots=0`、`ddr_used_slots=0`、`ssd_used_slots=0`。
   - 执行 `./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage p3` 生成 [results/figures/p3_vllm_sparse_concurrency.png](./results/figures/p3_vllm_sparse_concurrency.png) 并目视检查无重叠遮挡；撰写 [exe_files/p3_vllm_sparse_concurrency_explanation.md](./exe_files/p3_vllm_sparse_concurrency_explanation.md)；宿主核验 `logs/` 无 `p2_ssd_cache`、`p3_ssd_cache` 或 `.bin` 残留。
3. **Stage P2 实机端到端基准、10 项 Pass Gate 与绘图/清理验收（已完成并通过）**
   - 执行记录：[logs/p2_tiered_connector_bench.log](./logs/p2_tiered_connector_bench.log)，分片位于 `logs/p2_parts/`，汇总输出 [results/p2_vllm_tiered_connector.json](./results/p2_vllm_tiered_connector.json) 与 [results/p2_vllm_tiered_connector.csv](./results/p2_vllm_tiered_connector.csv)。
   - 实测结论（`pass_gate_p2 = True`，**`10/10` 全通过**）：
     - **`ssd_microbench`（`144 MiB` `O_DIRECT` 冷读）**：`scattered_256k_qd1_uncoalesced` **`731.00 MiB/s`**（`576` syscalls）-> `scattered_256k_qd8_uncoalesced` **`1,768.63 MiB/s`** -> `coalesced_extent_qd1` **`1,727.07 MiB/s`**（`36` syscalls）-> `coalesced_extent_qd8` **`1,948.88 MiB/s`**（`2.67×` vs `QD=1` 分散，高于 M0 32-blk 峰值 `1,785.89 MiB/s`）；
     - **`ddr_and_exp3`（`ddr=800`, `ssd=2560`）**：`8K` Cold `1,745.243 ms` -> DDR 恢复 **`127.406 ms`（`13.70×`，`33/33`）**；`32K` Cold `7,936.352 ms` -> DDR 恢复 **`409.546 ms`（`19.38×`，`33/33`）**；Exp-3 `16K+2K` `req0` `4,875.113 ms` -> `req1_5` **`800.14 ms`（`6.09×`，`mean_fact_recall=1.0`，`3,830` DDR + `10` SSD 块）**，`clean_evict_drops=1,076`、`dirty_evict_spills=0`；
     - **`pure_ssd_restore`（`ddr_max_blocks=0`）**：`8K` Cold `1,876.338 ms` -> 纯 `O_DIRECT` SSD 恢复 **`620.696 ms`（`3.02×`，`33/33`）**；`32K` Cold `8,088.685 ms` -> 纯 `O_DIRECT` SSD 恢复 **`2,428.366 ms`（`3.33×`，`33/33`）**，累计 `O_DIRECT` 读盘 **`17.9385 GiB`**（`blocks_loaded_ssd=2,041`）；
     - **`ddr_overflow_ssd`（`4×24K` = `13.5 GiB` 前缀，DDR `160` blk = `1.406 GiB`）**：Round 1 冷中位数 `7,494.242 ms`（`recall=1.0`）-> Round 2–3 命中中位数 **`1,980.188 ms`（`3.78×`，`recall=1.0`）**，触发 **`24.7324 GiB`** 实盘 `O_DIRECT` 读取（`2,814` SSD / `314` DDR 块），`clean_evict_drops=1,414`、`dirty_evict_spills=0`。
   - 执行 `./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage p2` 生成 [results/figures/p2_vllm_tiered_connector.png](./results/figures/p2_vllm_tiered_connector.png) 并目视检查无重叠遮挡；撰写 [exe_files/p2_vllm_tiered_connector_explanation.md](./exe_files/p2_vllm_tiered_connector_explanation.md)；宿主 `ls -la /home/cics/zmy/sparse-kv-cache/logs` 确认无 `p2_ssd_cache` 或 `.bin` 残留。
4. **Stage P1 实机端到端基准与 11 项 Pass Gate（已完成并通过）**
   - 执行记录：[logs/p1_vllm_ck_bench.log](./logs/p1_vllm_ck_bench.log)，分片位于 `logs/p1_parts/`，汇总输出 [results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json) 与 [results/p1_vllm_ck_optimization.csv](./results/p1_vllm_ck_optimization.csv)。
   - 实测结论（`pass_gate_p1 = True`，**`11/11` 全通过**）：
     - **`512` & `8192` 逐 Token 对齐**：`Chunked-2048` 与 `Full-Prefill` 均达 **`33/33` & `33/33`**（`100%`）；
     - **`32K` 冷 Prefill TTFT**：`Full-Prefill` **`9,357.727 ms`**（`9.36 s`，比 `V1 Triton` `438.21 s` 快 **`46.83×`**，比 `V0 FlashAttn` `92.46 s` 快 **`9.88×`**）；`Chunked-2048` **`12,103.078 ms`**（`12.10 s`，分别快 **`36.21×`** 与 **`7.64×`**）；
     - **`32K` Decode ITL 中位数**：`Full-Prefill` **`52.172 ms`**、`Chunked-2048` **`52.534 ms`**（均 `<= 53.0 ms`）；
     - **Exp-2 召回（16K / 32K）**：均为 **`0.8333`**（`F=0.8, M=0.9, B=0.8`）；
     - **Exp-3 `16K+2K` V1 Prefix Cache**：冷写 `req0_cold_ttft` **`4,812.002 ms`**（对比 V0 `26.38 s` 快 `5.48×`），命中后 `req1_5_cached_ttft` **`755.711 ms`**，6 请求整轮 **`24.91 s`**（对比 V0 `46.55 s` 快 `1.87×`），平均召回率 **`1.0`**。
5. **Stage P1 绘图与文档生成验证**（历史已通过记录）
   - 执行 `./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage p1`，生成 [results/figures/p1_vllm_ck_prefill_speedup.png](./results/figures/p1_vllm_ck_prefill_speedup.png) 并目视检查无重叠遮挡；生成 [exe_files/p1_vllm_ck_prefill_explanation.md](./exe_files/p1_vllm_ck_prefill_explanation.md)。
6. **M0–M4 原型验证与海光 `vLLM` 基线评测（历史已通过记录）**
   - 结果见 [results/EXPERIMENT_SUMMARY.md](./results/EXPERIMENT_SUMMARY.md)、[results/m0_microbench.json](./results/m0_microbench.json) 与 [results/vllm_comparison.json](./results/vllm_comparison.json)：
     - M0：Pinned RAM `32_blocks`（`72 MiB`）H2D `13.04 GiB/s`、D2H `12.786 GiB/s`；SSD `o_direct_cold` `32_blocks` 读 `1,785.89 MiB/s`（`1.744 GiB/s`），`buffered_os_cache` `3,594.22 MiB/s`；原生 `sdpa_repeat_kv` 32K Prefill `10,517.63 ms`、TPOT `245.833 ms`。
     - M1–M4：`Hybrid-2` 32K 召回 `0.6667`、TF NLL `0.001`、value-span 命中 `98.94%`；`dynamic_per_layer` 16K 召回 `0.8333`（但存在 `516.9×`/`779.1×` H2D 放大，已作为 P3 优化靶点）。
     - `vLLM` 基线：V1 Triton `bs=16`（32K TTFT `438.21 s`，Decode `49.32 ms`，`37.51 GiB` KV 池下 `8.27x` 并发，Exp-2 召回 `0.8333`）；V0 ROCmFlashAttn `bs=64`（32K TTFT `92.46 s`，Decode `50.73 ms`，`33/33` 匹配，召回 `0.8333`；prefix cache `26.38 s -> 833.7 ms` = `31.6x`，召回 `1.0`）；V0 `bs=16`（静默错误：`1/33` 匹配，召回 `0.0`）。

### 5.2 待关注操作规范与尚未验证边界
- **Stage P4 收尾完成后的未验证范围（Stage P5）**：Stage P1 → P4 全部验收通过，但与 **`LMCache`** 及 **`vLLM` 原生 KV Offloading** 的同负载横向对比（Stage P5）尚未开始，容器内 `lmcache` 是否已安装及 ROCm/`vllm 0.9.2` 接口兼容性尚未检查。
- 原定与新增融合路线 Stage P1 → P4 已全部完成验收；如继续增量开发与压测，请维持无副作用隔离校验及 `block_size=64` / `block_table` 连续性等已验证护栏。
- **Shell 管道陷阱提示**：所有实机长耗时执行如用 `python3 ... | tee log`，**必须**显式加上 `set -o pipefail;`，避免 `tee` 掩盖 Python 非零退出码。

### 5.3 可复现验证命令模板
1. **检查 GPU 实时显存占用（宿主机执行，无需进入容器）**：
   ```bash
   cat /sys/class/drm/card1/device/mem_info_vram_used
   ```
   （正常彻底空闲时约为 `2150400` bytes ≈ `2.05 MiB`；外部 `k3s` 任务激活时会升至约 `1.69–1.73 GiB`。）
2. **离线单元与隔离性回归测试（无需占用大量显存，随时可复现，应为 36 passed）**：
   ```bash
   ./scripts/run_in_dcu.sh bash -lc 'env -u HYGON_VLLM_EXT_ENABLE pytest -v tests/'
   ```
3. **Stage P4 实机基准复现命令（可选，`--mode all` 全流程重跑）**：
   - 运行前提：`/home/cics/zmy/models` 可读；物理 NVMe 目录 `/workspace/logs/p4_ssd_cache` 自动建删；在容器内启用 `HYGON_VLLM_EXT_ENABLE=1` 并显式带 `set -o pipefail;`：
     ```bash
     ./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p4_unified_prefix_sparse.py --mode all 2>&1 | tee logs/p4_unified_prefix_sparse_bench.log'
     ```
4. **Stage P3 实机基准复现命令（可选，`--mode all` 全流程或 `--force` 强制重跑所有分片）**：
   - 运行前提：`/home/cics/zmy/models` 可读；物理 NVMe 目录 `/workspace/logs/p3_ssd_cache` 自动建删；在容器内启用 `HYGON_VLLM_EXT_ENABLE=1` 并显式带 `set -o pipefail;`：
     ```bash
     ./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p3_full_system.py --mode all 2>&1 | tee logs/p3_sparse_concurrency_bench.log'
     ```
4. **Stage P2 实机基准复现命令（可选，`--mode all` 全流程重跑）**：
   - 运行前提：`/home/cics/zmy/models` 可读；物理 NVMe 目录 `/workspace/logs/p2_ssd_cache` 自动建删；在容器内启用 `HYGON_VLLM_EXT_ENABLE=1` 并显式带 `set -o pipefail;`：
     ```bash
     ./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p2_tiered_connector.py --mode all 2>&1 | tee logs/p2_tiered_connector_bench.log'
     ```
5. **Stage P1 实机基准复现命令（可选，`--force` 强制重跑所有分片）**：
   - 运行前提：`/home/cics/zmy/models` 可读；脚本内置 `_assert_gpu_idle()` 礼貌等待空闲窗口；在容器内启用 `HYGON_VLLM_EXT_ENABLE=1` 并显式带 `set -o pipefail;`：
     ```bash
     ./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p1_vllm_ck.py --mode all --force 2>&1 | tee logs/p1_vllm_ck_bench.log'
     ```

---

## 6. 关键文件导航

接手者应按以下顺序阅读关键文档与代码（注：路径可能随 P2/P3 演进，但目前均已存在于工作区根目录基准下）：

1. **规划与实验全景（必读）**
   - [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md)：Stage P1 → P5 总规划（含已完成 Stage P4 与待启动 Stage P5 横向对比）、MiniMax `MFlashKV` 策略吸收明细、各阶段 Pass Gate 定义。
   - [EXPERIMENT_PLAN.md](./EXPERIMENT_PLAN.md)：M0–M4 原始实验设定、KV Cache 容量公式与硬性评测规则。
   - [results/EXPERIMENT_SUMMARY.md](./results/EXPERIMENT_SUMMARY.md)：M0–M4 量化结果、Recall/NLL 与 `dynamic_per_layer` 带宽瓶颈结论。
   - [exe_files/vllm_comparison_explanation.md](./exe_files/vllm_comparison_explanation.md)：海光 `vLLM` 基线表现（V1 Triton vs V0 `bs=64` vs V0 `bs=16` 损坏）与正交定位解释。
2. **Stage P1 扩展实现（核心改动入口）**
   - [src/sitecustomize.py](./src/sitecustomize.py)：Python 启动钩子，仅检查 `os.environ.get("HYGON_VLLM_EXT_ENABLE") == "1"` 后调用 `install_hygon_vllm_optimizations()`。
   - [src/tiered_kv/vllm_ext/__init__.py](./src/tiered_kv/vllm_ext/__init__.py)：核心符号 `validate_or_default_hygon_block_size`、`install_hygon_vllm_optimizations`，负责 `RocmPlatform`、`CacheConfig` 与后端缓存清理。
   - [src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py](./src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py)：
     - V1 Backend：`HygonCKFlashAttentionBackend`、`HygonCKFlashAttentionMetadataBuilder`（含 `build`、`build_for_cudagraph_capture`、`can_run_in_cudagraph`、`_plan_requests_from_cpu_arrays`）、`HygonCKFlashAttentionImpl`（`forward` Cases A/B/C 与 Decode 快速路径）。
     - V0 Backend：`HygonV0CKFlashAttentionBackend`、`HygonV0CKFlashAttentionImpl`。
     - 核心算子桥接与指标：`gather_paged_kv_to_hnd`、`run_ck_hnd_attention`、`get_hygon_ck_stats`、`reset_hygon_ck_stats`。
   - [tests/test_p1_hygon_vllm_ck.py](./tests/test_p1_hygon_vllm_ck.py)：P1 隔离性与数值/Metadata 对齐单测。
3. **Stage P2 扩展实现（新增核心入口）**
   - [src/tiered_kv/vllm_ext/flat_ssd_io.py](./src/tiered_kv/vllm_ext/flat_ssd_io.py)：`allocate_aligned_pinned_bytes`、`CoalescedExtent`、`coalesce_slot_transfers`、`AsyncIOHandle`、`FlatSSDBlockStore`（单文件 `O_DIRECT` + `preadv64`/`pwritev64` 高 QD 引擎）。
   - [src/tiered_kv/vllm_ext/vllm_tiered_connector.py](./src/tiered_kv/vllm_ext/vllm_tiered_connector.py)：`HygonTieredConnectorMetadata`、`TieredBlockRecord`、`TieredCacheHub`、`get_or_create_tiered_hub`、`clear_tiered_hubs`、`HygonTieredKVConnector`（`KVConnectorBase_V1` 三层卸载与两阶段流水线）。
   - [tests/test_p2_tiered_connector.py](./tests/test_p2_tiered_connector.py)：Stage P2 对齐、分散-聚集 `O_DIRECT` 与双模式恢复逐比特单测。
   - [scripts/bench_p2_tiered_connector.py](./scripts/bench_p2_tiered_connector.py)：Stage P2 实机全套基准与 10 项 Pass Gate 评测脚本；日志 [logs/p2_tiered_connector_bench.log](./logs/p2_tiered_connector_bench.log)、结果 [results/p2_vllm_tiered_connector.json](./results/p2_vllm_tiered_connector.json) / [results/p2_vllm_tiered_connector.csv](./results/p2_vllm_tiered_connector.csv)、图表 [results/figures/p2_vllm_tiered_connector.png](./results/figures/p2_vllm_tiered_connector.png)、解读 [exe_files/p2_vllm_tiered_connector_explanation.md](./exe_files/p2_vllm_tiered_connector_explanation.md)。
4. **Stage P3 扩展实现（新增核心入口）**
   - [src/tiered_kv/vllm_ext/subblock_summary.py](./src/tiered_kv/vllm_ext/subblock_summary.py)：`SubBlockSummaryIndex`（34 稀疏层常驻 `4×16` 仿射 INT8 索引、批量打分与尾部预热选块）。
   - [src/tiered_kv/vllm_ext/global_lru_planner.py](./src/tiered_kv/vllm_ext/global_lru_planner.py)：`SingleLayerBackingStore`（惰性 4K 对齐 Pinned DDR Slab + 合并 `O_DIRECT` Flat SSD）与 `GlobalSingleLayerLRUPlanner`（`Hybrid-2` 全局单层 Exact-LRU、`O(1)` 世代释放、2-layer 热端保护、1 层确定性前瞻与连续 `paged_attention` 调度）。
   - [tests/test_p3_sparse_lru.py](./tests/test_p3_sparse_lru.py)：Stage P3 索引/预热/LRU-SSD 溢出/`B=3` batched parity 单测。
   - [scripts/bench_p3_full_system.py](./scripts/bench_p3_full_system.py)：Stage P3 实机全套基准与 9 项 Pass Gate 评测脚本；日志 [logs/p3_sparse_concurrency_bench.log](./logs/p3_sparse_concurrency_bench.log)、结果 [results/p3_vllm_sparse_concurrency.json](./results/p3_vllm_sparse_concurrency.json) / [results/p3_vllm_sparse_concurrency.csv](./results/p3_vllm_sparse_concurrency.csv)、图表 [results/figures/p3_vllm_sparse_concurrency.png](./results/figures/p3_vllm_sparse_concurrency.png)、解读 [exe_files/p3_vllm_sparse_concurrency_explanation.md](./exe_files/p3_vllm_sparse_concurrency_explanation.md)。
4b. **Stage P4 统一融合扩展实现（当前最新核心入口）**
   - [src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py](./src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py)：`UnifiedTieredSparseHub`、`UnifiedPrefixSparsePlanner`、`HygonUnifiedSparseKVConnector`（将 P2 跨请求内容哈希前缀分级卸载与 P3 `Hybrid-2` 全局单层稀疏池、`4×16` 摘要按需前缀复用及阶外尾块滚动融合为一体）。
   - [tests/test_p4_unified_prefix_sparse.py](./tests/test_p4_unified_prefix_sparse.py)：Stage P4 5 项核心集成与边界单元测试（隔离注册、Ref-LRU 摘要恢复、虚拟块回收零串扰、稀疏前缀 Prefill、并发 batched sparse decode）。
   - [scripts/bench_p4_unified_prefix_sparse.py](./scripts/bench_p4_unified_prefix_sparse.py)：Stage P4 实机全套基准与 10 项 Pass Gate 评测脚本；日志 [logs/p4_unified_prefix_sparse_bench.log](./logs/p4_unified_prefix_sparse_bench.log)、结果 [results/p4_unified_prefix_sparse.json](./results/p4_unified_prefix_sparse.json) / [results/p4_unified_prefix_sparse.csv](./results/p4_unified_prefix_sparse.csv)、图表 [results/figures/p4_unified_prefix_sparse.png](./results/figures/p4_unified_prefix_sparse.png)、解读 [exe_files/p4_unified_prefix_sparse_explanation.md](./exe_files/p4_unified_prefix_sparse_explanation.md)。
5. **运行脚本、基线数据与当前日志**
   - [scripts/run_in_dcu.sh](./scripts/run_in_dcu.sh)：容器启动封装（镜像 `k100-study-migraphx:5.1.0-dtk25.04.2-v1`、挂载 `/workspace` 与 `/models`、设置 `PYTHONPATH=/workspace/src`）。
   - [scripts/bench_p1_vllm_ck.py](./scripts/bench_p1_vllm_ck.py)：重点符号 `_assert_gpu_idle`、`_build_engine_p1`、`run_p1_latency_mode`、`run_p1_prefix_cache_mode`、`evaluate_pass_gate_p1`、`write_p1_csv`。
   - [scripts/plot_results.py](./scripts/plot_results.py)：已支持 `--stage p1` / `--stage p2` / `--stage p3` / `--stage p4` / `--stage all`，生成 [results/figures/p1_vllm_ck_prefill_speedup.png](./results/figures/p1_vllm_ck_prefill_speedup.png)、[results/figures/p2_vllm_tiered_connector.png](./results/figures/p2_vllm_tiered_connector.png)、[results/figures/p3_vllm_sparse_concurrency.png](./results/figures/p3_vllm_sparse_concurrency.png) 与 [results/figures/p4_unified_prefix_sparse.png](./results/figures/p4_unified_prefix_sparse.png)。
   - [exe_files/p1_vllm_ck_prefill_explanation.md](./exe_files/p1_vllm_ck_prefill_explanation.md)：Stage P1 实测验收中文报告。
   - [logs/p1_vllm_ck_bench.log](./logs/p1_vllm_ck_bench.log) / [results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json) / [results/p1_vllm_ck_optimization.csv](./results/p1_vllm_ck_optimization.csv)：Stage P1 全量实机运行日志与结构化结果。
   - [results/vllm_comparison.json](./results/vllm_comparison.json) / [results/vllm_comparison.csv](./results/vllm_comparison.csv) / [logs/vllm_parts/v0_bs16_bug_graph.json](./logs/vllm_parts/v0_bs16_bug_graph.json)：基线对照数据。
6. **M1–M4 既有分级引擎模块（Stage P3 复用基础）**
   - [src/tiered_kv/storage_tiers.py](./src/tiered_kv/storage_tiers.py)：Pinned Host Pool 与 `O_DIRECT` SSD 读写参考实现。
   - [src/tiered_kv/eviction.py](./src/tiered_kv/eviction.py) 与 [src/tiered_kv/selector.py](./src/tiered_kv/selector.py)：LRU 淘汰与分层稀疏 KV 选择逻辑（供 Stage P3 对接参考）。

---

## 7. 接手后的行动顺序

1. **核对项目现状（强制第一步）**：
   - 确认工作区仍非 Git 仓库且 Stage P1/P2/P3/P4 全套产出（[results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json)、[results/p2_vllm_tiered_connector.json](./results/p2_vllm_tiered_connector.json)、[results/p3_vllm_sparse_concurrency.json](./results/p3_vllm_sparse_concurrency.json)、[results/p4_unified_prefix_sparse.json](./results/p4_unified_prefix_sparse.json)、四张简体中文对比图及四份中文解读报告）完整在位，且 `/workspace/logs/` 下无 `p2_ssd_cache`、`p3_ssd_cache`、`p4_ssd_cache` 或 `.bin` 残留。
   - 跑一次无副作用回归测试 `./scripts/run_in_dcu.sh bash -lc 'env -u HYGON_VLLM_EXT_ENABLE pytest -v tests/'`，确认 **`36 passed`** 成立。
2. **启动 Stage P5 前的环境只读探查与用户确认**：
   - 进入容器只读检查 `python3 -c "import lmcache"` 与 `vllm 0.9.2` 内置 `KVConnectorFactory` 可用连接器名称；若缺失 `lmcache` 或存在 ROCm/`vllm 0.9.2` 接口兼容问题，先向用户报告查明情况与安装/适配建议，经用户同意后再设计公平的等输出、等精度、近 TTFT、显存效率对比基准（`bench_p5_vs_baselines.py`）。

---

## 8. 风险与待关注事项

### 8.1 后续演进主要技术风险与边界
- **20+ 路极限并发下的 PCIe / SSD 尾延迟与主机内存容量边界**：在 `20` 路同时 32K 压测下，Stage P3 已突破显存并发墙且保证 `0.8333` 无损召回，但海量跨层异步 SSD 冷读（`162.60 GiB`）使单请求 `itl_median_ms` 升至 `2.91 s`；若进一步扩张至 `24–32+` 路，需权衡主存 `64 GiB` 上限、NVMe 磁盘容量及更高 `k_budget` 下的 I/O 排队延迟。
- **共享 `K100_AI` 显存间歇抢占**：宿主机 `k3s` 任务（`/app/worker_candidate.py`）仍会周期性申请约 `1.73 GiB` 显存；继续沿用方案 A 的礼貌等待检查即可，严禁突破并发安全红线。

### 8.2 Agent 可自行判断与处理的工程细节
- 在不改变核心实验指标与接口的前提下，按实查接口调整 Stage P3 扩展实现及对应测试脚本；所有带 `tee` 的实机运行均须带 `set -o pipefail;`，且任何新建 SSD 临时文件均须置于物理 NVMe `/workspace/logs/` 下并做好退场清理。

### 8.3 环境与他人在机作业安全红线
1. **禁止干扰他人作业**：严禁 `kill`、停止或改动宿主机 root 的 `k3s` / `kubectl` 容器进程；严禁修改宿主机系统配置或共享容器镜像内任何全局文件。
2. **禁止在未设 Git 保护的工作区做破坏性清理**：`/home/cics/zmy/sparse-kv-cache` 无 Git 历史，切勿大范围覆盖或删除 `results/`、`logs/`、`exe_files/`、`src/` 既有内容。
3. **环境变量隔离检查**：每次新增测试或脚本后，需确保未设置 `HYGON_VLLM_EXT_ENABLE=1` 时原生 `vLLM` 行为零变化，防止扩展代码意外泄露到常规对比基线。
