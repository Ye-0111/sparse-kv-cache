# Sparse KV Cache：面向海光 DCU 的 HBM / Pinned DDR / `O_DIRECT` SSD 三级分层稀疏 KV-Cache 与非侵入式 `vLLM` 加速引擎

本项目针对**海光 `K100_AI` DCU（`64 GiB` HBM，`DTK-25.04.2`）+ 主机内存 + 本地 NVMe SSD** 异构平台与 `Qwen3-8B`（BF16）长上下文推理场景，构建了一套 **`Tier-0 HBM ↔ Tier-1 4 KiB Pinned DDR ↔ Tier-2 Flat O_DIRECT NVMe SSD` 三级分层稀疏 KV-Cache 运行时**，并通过工作区**零侵入插件架构（[src/sitecustomize.py](./src/sitecustomize.py) + `HYGON_VLLM_EXT_ENABLE=1`）** 正交集成至海光定制版 `vLLM 0.9.2+das.opt1.dtk25042`，在不重训权重、不修改公共容器镜像与全局 `site-packages` 的前提下，突破单卡显存容量墙、前缀重复重算以及海光 ROCm 长文本算子瓶颈。

> **项目文档总览**：原型实验规范见 [EXPERIMENT_PLAN.md](./EXPERIMENT_PLAN.md) 与 [results/EXPERIMENT_SUMMARY.md](./results/EXPERIMENT_SUMMARY.md)；`vLLM` 演进路线（Stage `P1 → P5`）见 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md)；当前进度与交接清单见 [handoff.md](./handoff.md)；AI 协作约束见 [AGENTS.md](./AGENTS.md)。

---

## 1. 硬件基准与核心解决的问题

| 维度 | 基线配置与实测瓶颈 | 本项目解决方案 |
| :--- | :--- | :--- |
| **硬件与模型口径** | 海光 C86 + 海光 `K100_AI`（`64 GiB` HBM）；宿主 DDR4（`~62.8 GiB`）；`QUANXING N200 1TB` NVMe SSD（`ext4`）；`Qwen/Qwen3-8B` BF16（`36` 层、`32Q / 8KV`、`head_dim=128`，每 Token KV `144 KiB`，32K 上下文 `4.50 GiB`） | 全链路基于真实容器环境（`k100-study-migraphx:5.1.0-dtk25.04.2-v1`，`vllm 0.9.2+das.opt1.dtk25042`）验证，`do_sample=False`、`enable_thinking=False`、`seed=42` |
| **算子与静默乱码瓶颈** | 1) 原生 `vLLM V1` 默认回退 Triton 导致 32K 冷预填充慢至 **`438.21 s`**；<br>2) `V0` 默认 `block_size=16` 触发底层硬编码错位导致静默乱码（`1/33` 匹配，召回 `0.0`）；<br>3) 海光 `flash_attn` 使用 `NHD` 布局（32K Prefill `92.46 s`） | **Stage P1**：强制 `block_size=64` 安全护栏；4D 还原连续 `HND` 布局路由至 PyTorch CK FlashAttention Prefill；解码直通 `flash_attn_2_cuda.paged_attention` 快速路径 |
| **SSD 与三级卸载瓶颈** | `libaio`/`liburing` 在容器内缺失；单块分散 `O_DIRECT` 读盘仅 `731.00 MiB/s`；容器 `/tmp` 为 `tmpfs` 内存盘 | **Stage P2**：单文件扁平 `O_DIRECT` + Extent 合并（`≤ 4 MiB`）+ `libc` `preadv64`/`pwritev64` 高 `QD=8`（**`1,948.88 MiB/s`**）；`KVConnectorBase_V1` 异步 `Clean-Evict` 与 `Ref-LRU`（缓存统一落于物理 NVMe `/workspace/logs/...`） |
| **并发墙与跨层搬运爆炸** | 原生全量 KV 在 `0.85` 显存利用率（`~37.5 GiB` 池）仅容纳 `7–8` 路 32K；早期 `M4` 跨 36 层整块捆绑导致 `dynamic_per_layer` Decode H2D 高达 **`308,522 MiB/req`** | **Stage P3**：借鉴 MiniMax `MFlashKV`，采用 `Hybrid-2`（第 `0..1` 层密集常驻 + 第 `2..35` 层共享全局单层 `Exact-LRU` 池）+ `4×16` 仿射 INT8 子块摘要 + 64-token 尾部预热 + 1 层确定性前瞻 |
| **前缀池与稀疏池割裂** | 离线前缀恢复（P2）常全层全块加载入 HBM，且与在线稀疏解码池（P3）双池分离，低显存配额下无法兼顾前缀复用与并发度 | **Stage P4**：统一连接器 `HygonUnifiedSparseKVConnector`，将内容哈希三级前缀缓存与全局单层稀疏池合二为一，实现前缀稀疏按需取回与固定低显存下多路 RAG 并行 |

---

## 2. 阶段成果总览（M0–M4 原型 & Stage P1–P4 `vLLM` 实机验收）

> **单元测试覆盖（最新离线 + DCU 实测）**：在不设置 `HYGON_VLLM_EXT_ENABLE`（验证对原生 `vLLM` 零侵入）条件下执行全套回归测试，共 **`36 passed, 0 failed, 0 skipped`**（含 `18` 项 M1–M4 与 `18` 项 P1–P4 专项单测/集成测试）。

### 2.1 核心量化成绩表

| 阶段 | 核心交付模块与目标 | Pass Gate | 关键实测指标（均来自实际 DCU 落盘日志与 JSON） | 状态 |
| :--- | :--- | :---: | :--- | :---: |
| **M0–M4** | 分级稀疏 KV 独立 PyTorch 原型验证（[EXPERIMENT_PLAN.md](./EXPERIMENT_PLAN.md)） | **PASS** | `M0` Pinned H2D/D2H **`13.04 / 12.79 GiB/s`**，`O_DIRECT` SSD **`1,785.89 MiB/s`**；`M1–M3` 全量/跳块/自适应稀疏对齐原生 HF 误差 **`0.0`**；`Exp-1` 32K `12.5%` HBM 下峰值压至 **`16,253.74 MiB`**、TPOT **`78.764 ms`**（快原生 **`3.13×`**、快全量流式 **`116.9×`**）；`Exp-2` 定位 `Hybrid-2` 答案块命中 **`98.94%`**（vs `Layer-0` `8.51%`） | 已完成 |
| **Stage P1** | 算子层破局与 `bs=64` 护栏（[hygon_ck_attn_backend.py](./src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py)） | **11 / 11** | `32K` 冷预填充 TTFT 从 `438.21 s`（V1 Triton）/ `92.46 s`（V0 FlashAttn）降至 **`9.36 s`**（Full-Prefill，提速 **`46.83×` / `9.88×`**）与 **`12.10 s`**（Chunked-2048）；`32K` Decode ITL **`52.17 ms`**；`512`/`8K` 对齐 **`33/33`**；`Exp-2` **`0.8333`**；`Exp-3` Prefix **`4.81 s → 755.71 ms`**（召回 **`1.0`**） | 已完成 |
| **Stage P2** | 单文件 `O_DIRECT` + `KVConnectorBase_V1` 三级卸载（[flat_ssd_io.py](./src/tiered_kv/vllm_ext/flat_ssd_io.py), [vllm_tiered_connector.py](./src/tiered_kv/vllm_ext/vllm_tiered_connector.py)） | **10 / 10** | `144 MiB` 冷读带宽从 `731.00 MiB/s`（`576` syscalls）升至 **`1,948.88 MiB/s`**（`36` syscalls，**`2.67×`**）；`32K` Tier-1 DDR 恢复 **`409.55 ms`（`19.38×`）**、Tier-2 纯 SSD 恢复 **`2,428.37 ms`（`3.33×`）**，均 **`33/33`** 匹配；`4×24K`（`13.5 GiB` > `1.406 GiB` DDR）SSD 溢出复用 **`1,980.19 ms`（`3.78×`）**，实盘读 **`24.73 GiB`**，`dirty_evict_spills=0`，召回 **`1.0`** | 已完成 |
| **Stage P3** | `Hybrid-2` 全局单层 `Exact-LRU` + `4×16` INT8 索引（[subblock_summary.py](./src/tiered_kv/vllm_ext/subblock_summary.py), [global_lru_planner.py](./src/tiered_kv/vllm_ext/global_lru_planner.py)） | **9 / 9** | 32K 34 层子块索引仅 **`140.27 MiB`**（`3.04%` 36L KV），针块召回 **`1.0000`**（vs `bs=64` `0.8333`）；`64`-token 尾预热拉升 Step-1 命中至 **`68.31%–71.06%`**；单卡 32K 并发墙从原生 **`7/16`** 突破至 **`16/16`（`2.29×`）** 与 **`20/20`（`2.86×`，总 KV `90.0 GiB`，SSD 写 `59.19 GiB`）**，全请求 `Exp-2` 召回保持 **`0.8333`**，H2D 较 M4 降 **`34.00×`** / **`24.08×`** | 已完成 |
| **Stage P4** | 跨请求前缀三级缓存（P2）+ 并发单层稀疏池（P3）统一融合（[p4_unified_sparse_connector.py](./src/tiered_kv/vllm_ext/p4_unified_sparse_connector.py)） | **10 / 10** | `32K` SSD 稀疏前缀恢复较全量恢复减盘读 **`3.42×`**（`4.4912 → 1.3120 GiB`）、TTFT 降至 **`2,743.49 ms`（`6.33×`）**、`recall=0.8333`；`1.5 GiB` DDR 硬溢出 `8` 路 RAG 复用提速 **`3.70×`**（`dirty_spills=0`，`recall=1.0`）；同等 `8×(24K+1K), 256` 步低显存（`gpu_util=0.368`）对照较高显存 Dense（`0.85`）KV+索引压缩 **`5.89×`（省 `29.72 GiB` 峰值显存）**，维持 **`8/8` 同时在线**（低显存 Dense 仅 `1/8` 排队），整轮快 **`1.62×`**、首字快 **`2.79×`**、SSD 读降 **`4.34×`**、稳态命中 **`99.94%`**、`recall=1.0` | 已完成 |
| **Stage P5** | Stage P4 vs `LMCache` vs `vLLM` 原生 KV Offloading 同负载横向显存效率对比 | 规划中 | 待容器依赖探查与公平等精度/等输出对照脚本编写完成后实测 | 待启动 |

### 2.2 四阶段实测结果总图一览

| Stage P1：算子层 32K Prefill 破局与精度一致 | Stage P2：三级缓存与 Flat `O_DIRECT` SSD 溢出复用 |
| :---: | :---: |
| ![Stage P1](./results/figures/p1_vllm_ck_prefill_speedup.png) | ![Stage P2](./results/figures/p2_vllm_tiered_connector.png) |
| **Stage P3：单卡 32K 高并发突破与跨层 H2D 削减** | **Stage P4：前缀稀疏统一融合与低显存 8 路并发优势** |
| ![Stage P3](./results/figures/p3_vllm_sparse_concurrency.png) | ![Stage P4](./results/figures/p4_unified_prefix_sparse.png) |

---

## 3. 核心架构与关键工程发现

```mermaid
flowchart TD
    APP["vLLM 0.9.2+das.opt1.dtk25042 推理请求"] --> HOOK["src/sitecustomize.py (仅 HYGON_VLLM_EXT_ENABLE=1 激活)"]
    HOOK --> GUARD["block_size=64 安全门卫与 KVConnectorFactory 注册"]
    GUARD --> SPLIT{"Hybrid-2 非对称层路由 (Qwen3-8B 36L)"}

    SPLIT -->|"Layer 0..1 密集层"| DENSE["HBM 全量物理块 + 连续 HND CK Prefill / 直通 paged_attention"]
    SPLIT -->|"Layer 2..35 稀疏层 (256 KiB 单层块)"| HOT["全局单层 Exact-LRU 热池 P_hot (O_1 世代计数释放 + 2-layer 保护)"]

    HOT --> IDX["4x16 仿射 INT8 子块摘要 (64-token 尾预热 + 1 层确定性前瞻)"]
    IDX -->|"仅取 Top-K / 稀疏前缀回填"| HOT
    HOT -->|"封口异步 Clean-Evict D2H"| DDR["Tier-1: 4 KiB 对齐 Pinned DDR Slab 池 (精确尺寸防 2 次幂翻倍)"]
    DDR -->|"Ref-LRU 溢写 / 按需并发回填"| SSD["Tier-2: 单文件 Flat O_DIRECT NVMe SSD (Extent<=4MiB + QD=8 preadv64/pwritev64)"]
```

在海光 `K100_AI`（`DTK-25.04.2` / PyTorch 2.5.1）上实证定位并解决了多项底层系统问题：
1. **ROCm 4D Paged KV Cache 真实物理布局**：容器内 `ops.reshape_and_cache_cuda` 写入的 `key_cache` 布局为 `[num_blocks, Hkv, 64, 128]`、`value_cache` 为 `[num_blocks, Hkv, 128, 64]`；经 4D `permute` 还原连续 `HND` 后与原生计算误差严格为 **`0.0`**（错误 5D 反重排会产生 `6.21875` 数值偏差）。
2. **`flash_attn_2_cuda.paged_attention` 的连续 `block_table` 约束**：实测海光 `flash_attn 2.6.1+das.opt1` 内核按 `size(1)` 而非 `stride(0)` 索引二维 `block_table`（非连续切片会导致 `row 0` 正常而 `row >= 1` 偏移损坏，`row 1 max diff = 1.171875`），在 Stage P3/P4 统一构造严格行连续 `(bsz, cols)` 页表并增加单测护栏，保证 `B=3..20` 并发下逐比特零串扰。
3. **避免 `CachingHostAllocator` 对 2 GiB Slab 的 2 次幂翻倍**：[allocate_aligned_pinned_bytes](./src/tiered_kv/vllm_ext/flat_ssd_io.py#L33-L66) 先探测精确 `num_bytes` 申请锁页内存并校验 `4 KiB` 对齐（ROCm 大页分配天然 4K 对齐），避免旧式 `+ 4096` 将 `2 GiB` Slab 向上对齐到 `4 GiB` 引发 20 路压测宿主 OOM。
4. **`/tmp` 为内存盘 `tmpfs` 与 `O_DIRECT` 冷读口径**：所有真实 SSD 缓存统一置于物理 `ext4` NVMe 分区下的 `/workspace/logs/p*_ssd_cache`，各测试与基准均内置清理钩子确保退场零 `.bin` 残留。

---

## 4. 仓库目录结构

```text
sparse-kv-cache/
├── README.md                         # 项目总览、架构、实测指标与复现指南（本文档）
├── EXPERIMENT_PLAN.md                # M0-M4 原型设计规范、KV 容量账本与硬性验收门禁
├── VLLM_OPTIMIZATION_PLAN.md         # Stage P1-P5 海光 vLLM 算子破局与 MFlashKV 融合路线规划
├── handoff.md                        # 当前进度、决策记录、已验证结果与交接清单
├── AGENTS.md                         # 工作区 AI Agent 开发规范与环境安全红线
├── configs/                          # M0-M3 与 Exp-1..4 YAML 实验配置
├── src/
│   ├── sitecustomize.py              # 非侵入启动钩子（仅 HYGON_VLLM_EXT_ENABLE=1 时注入）
│   └── tiered_kv/
│       ├── config.py / block_meta.py / engine.py / selector.py / eviction.py / storage_tiers.py / qwen3_adapter.py / profiler.py
│       │                             # M1-M4 自研分级稀疏 KV 原型引擎与算子适配
│       └── vllm_ext/                 # vLLM V1/V0 非侵入式生产级优化插件（Option-1）
│           ├── __init__.py           # 平台检测、bs=64 护栏、Connector 注册与非对称 KV 钩子
│           ├── hygon_ck_attn_backend.py   # P1: 连续 HND CK Prefill + 直通 PagedAttention Decode
│           ├── flat_ssd_io.py             # P2: 4K Pinned 分配、Extent 合并、High-QD O_DIRECT Flat SSD
│           ├── vllm_tiered_connector.py   # P2: HygonTieredKVConnector (KVConnectorBase_V1)
│           ├── subblock_summary.py        # P3: 4x16 仿射 INT8 子块摘要索引与批量打分
│           ├── global_lru_planner.py      # P3: Hybrid-2 全局单层 Exact-LRU + 尾预热 + 1 层前瞻
│           └── p4_unified_sparse_connector.py # P4: 前缀缓存 + 全局稀疏池深度融合统一运行时
├── scripts/
│   ├── run_in_dcu.sh                 # 海光 DCU Docker 容器封装（只读挂载模型并设置 PYTHONPATH）
│   ├── download_qwen3_8b.py / eval_workloads.py
│   ├── m0_probe_and_bench.py .. m3_verify_dynamic.py / run_exp1_quota.py .. run_exp4_ablation.py
│   ├── bench_vllm_comparison.py      # 同机原生 vLLM (V0/V1) 基线评测
│   ├── bench_p1_vllm_ck.py .. bench_p4_unified_prefix_sparse.py  # P1-P4 端到端压测与 Pass Gate
│   └── plot_results.py               # 全阶段实验可视化绘图工具（支持 --stage m0..p4 / all）
├── tests/                            # 全仓 36 项单元测试与逐比特/并发集成测试
│   ├── test_m1_core.py .. test_m4_streaming.py
│   └── test_p1_hygon_vllm_ck.py .. test_p4_unified_prefix_sparse.py
├── results/                          # M0-M4 与 P1-P4 实测 JSON/CSV 汇总与 figures/*.png
├── exe_files/                        # m0..m4、vllm_comparison 与 p1..p4 中文实测验收报告
└── logs/                             # 运行日志、分片检查点及字体缓存（无 .bin 残留）
```

---

## 5. 快速开始与复现指南

### 5.1 环境要求与容器封装

所有命令均建议通过 [scripts/run_in_dcu.sh](./scripts/run_in_dcu.sh) 在预置镜像 `k100-study-migraphx:5.1.0-dtk25.04.2-v1` 中执行。脚本默认将当前仓库挂载至容器 `/workspace`、模型目录 `MODELS_ROOT`（默认 `/home/cics/zmy/models`）只读/挂载至 `/models`，并设置 `PYTHONPATH=/workspace/src`。

```bash
# 查看宿主机 DCU 实时显存占用（彻底空闲时约为 2~3 MiB；运行实机压测前建议确认空闲 <= 512 MiB）
cat /sys/class/drm/card1/device/mem_info_vram_used

# 如模型存放在其他路径，可通过 MODELS_ROOT 覆盖：
MODELS_ROOT=/path/to/models ./scripts/run_in_dcu.sh python3 -c "import vllm; print(vllm.__version__)"
```

### 5.2 运行全量单元测试（校验 0 侵入与核心不变量）

```bash
# 显式取消 HYGON_VLLM_EXT_ENABLE，验证对原生 vLLM 无副作用并执行 M1-P4 全套 36 项测试
./scripts/run_in_dcu.sh bash -lc 'env -u HYGON_VLLM_EXT_ENABLE pytest -v tests/'
```

### 5.3 核心环境变量与连接器配置说明

> 未设置 `HYGON_VLLM_EXT_ENABLE=1` 时，[src/sitecustomize.py](./src/sitecustomize.py) 完全为空操作（No-op）。启用扩展后的关键运行开关如下（按源码默认值列出）：

| 阶段 / 模块 | 环境变量 | 默认值 | 作用说明 |
| :--- | :--- | :---: | :--- |
| **全局开关** | `HYGON_VLLM_EXT_ENABLE` | `0` | 设为 `1` 时通过 `sitecustomize.py` 注入 P1–P4 优化与连接器注册（兼容 V1 `spawn` 子进程） |
| **Stage P1** | `HYGON_AUTO_BLOCK_SIZE_64` / `HYGON_STRICT_BLOCK_SIZE_64` | `1` / `1` | 默认并将非法 `block_size` 拦截在 `64`，防止海光 DCU `V0` 静默乱码与 `V1` Triton 回退 |
| **Stage P1** | `HYGON_CK_PREFILL_ENABLE` / `HYGON_CK_PREFILL_MIN_QLEN` | `1` / `128` | 将长 Prefill / Chunked-Prefill 路由至连续 `HND` PyTorch CK SDPA；`>8K` 解码传 `max_seqlen_k=0` |
| **Stage P2** | `KVTransferConfig(kv_connector="HygonTieredKVConnector", ...)` | `-` | 在 `AsyncEngineArgs` / `EngineArgs` 通过 `kv_connector_extra_config` 指定 `ddr_max_blocks`、`ssd_cache_dir`、`ssd_queue_depth` 等 |
| **Stage P3** | `HYGON_P3_SPARSE_ENABLE` | `0` | 设为 `1` 开启 `Hybrid-2` 全局单层 `Exact-LRU` 运行时；主要可调参数：`HYGON_P3_DENSE_LAYERS=2`、`HYGON_P3_VIRTUAL_BLOCKS=10752`、`HYGON_P3_K_BUDGET=80`、`HYGON_P3_SINK_BLOCKS=2`、`HYGON_P3_RECENT_BLOCKS=16`、`HYGON_P3_TAIL_WARMUP=64`、`HYGON_P3_LOOKAHEAD=1`、`HYGON_P3_DDR_GIB=28.0`、`HYGON_P3_SSD_GIB=62.0`、`HYGON_P3_SSD_DIR=/workspace/logs/p3_ssd_cache`、`HYGON_P3_SSD_QD=8`、`HYGON_P3_SSD_IO_MODE=o_direct`、`HYGON_P3_HEADROOM_GIB=2.0` |
| **Stage P4** | `HYGON_P4_UNIFIED_ENABLE` + `"HygonUnifiedSparseKVConnector"` | `0` | 设为 `1` 并配合 `HygonUnifiedSparseKVConnector` 启用前缀稀疏融合引擎；主要可调参数：`HYGON_P4_DENSE_LAYERS=2`、`HYGON_P4_VIRTUAL_BLOCKS=4096`、`HYGON_P4_K_BUDGET=80`、`HYGON_P4_PREFILL_K_BUDGET=0`、`HYGON_P4_SINK_BLOCKS=2`、`HYGON_P4_RECENT_BLOCKS=16`、`HYGON_P4_TAIL_WARMUP=64`、`HYGON_P4_DECODE_SELECT_STRIDE=1`、`HYGON_P4_LOOKAHEAD=1`、`HYGON_P4_DDR_GIB=26.0`、`HYGON_P4_SSD_GIB=62.0`、`HYGON_P4_SSD_DIR=/workspace/logs/p4_ssd_cache`、`HYGON_P4_EVICTION=ref_lru`、`HYGON_P4_ASYNC_CLEAN_SSD=1` |

### 5.4 实机基准与绘图复现命令

> **提示**：容器命令中如有管道 `| tee ...`，请务必保留 `set -o pipefail;` 以防掩盖 Python 非零退出码。

```bash
# Stage P1：Hygon CK Prefill + PagedAttention Decode + Prefix Cache (11 项 Pass Gate)
./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p1_vllm_ck.py --mode all 2>&1 | tee logs/p1_vllm_ck_bench.log'

# Stage P2：Flat O_DIRECT + KVConnectorBase_V1 恢复与 4x24K 溢出 (10 项 Pass Gate)
./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p2_tiered_connector.py --mode all 2>&1 | tee logs/p2_tiered_connector_bench.log'

# Stage P3：Hybrid-2 全局单层 Exact-LRU + 16/20 路 32K 并发突破 (9 项 Pass Gate)
./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p3_full_system.py --mode all 2>&1 | tee logs/p3_sparse_concurrency_bench.log'

# Stage P4：前缀缓存 + 全局稀疏统一融合与低显存 8 路并发 (10 项 Pass Gate)
./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p4_unified_prefix_sparse.py --mode all 2>&1 | tee logs/p4_unified_prefix_sparse_bench.log'

# 按实测 JSON/CSV 重绘全部或指定阶段可视化图表
./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage all
```

---

## 6. 实验文档与后续规划（Stage P5）

### 6.1 全套详细技术报告索引
- **原型实验（M0–M4）**：[总报告](./results/EXPERIMENT_SUMMARY.md) | [M0 环境与微基准](./exe_files/m0_results_explanation.md) | [M1 数值对齐](./exe_files/m1_results_explanation.md) | [M2 三级换入](./exe_files/m2_results_explanation.md) | [M3 动态选块](./exe_files/m3_results_explanation.md) | [M4 系统实验与消融](./exe_files/m4_results_explanation.md)
- **`vLLM` 优化与对比（P1–P4）**：[原生 vLLM 基线分析](./exe_files/vllm_comparison_explanation.md) | [Stage P1 算子破局](./exe_files/p1_vllm_ck_prefill_explanation.md) | [Stage P2 三级连接器](./exe_files/p2_vllm_tiered_connector_explanation.md) | [Stage P3 并发突破](./exe_files/p3_vllm_sparse_concurrency_explanation.md) | [Stage P4 统一融合与低显存对比](./exe_files/p4_unified_prefix_sparse_explanation.md)

### 6.2 下一步规划：Stage P5（尚未启动 / 未验证）
根据 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md) 与 [handoff.md](./handoff.md) 第 3.2 节，后续规划开展 **Stage P5 横向基准对比**：在相同海光 `K100_AI` + `Qwen3-8B` 硬件与同等 RAG / 高并发长文本负载下，与 **LMCache** 及 **`vLLM` 原生 KV Offloading** 进行等精度、近延迟条件下的峰值 HBM 占用、同配额并发路数及 SSD 读写放大对比（启动前需先对容器内 `lmcache` 及内置连接器兼容性进行只读环境核查）。
