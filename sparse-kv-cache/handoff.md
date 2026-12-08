# 项目交接文档（Handoff）

> **交接时点摘要**：项目已完成 M0–M4 分层稀疏 KV-Cache 原型验证、海光 DCU 基线 `vLLM`（`0.9.2+das.opt1.dtk25042`）全面对比，以及 **Stage P1（V1/V0 Hygon CK FlashAttention Prefill + 直通 PagedAttention Decode + `block_size=64` 护栏）全部实机验收、11 项 Pass Gate（`11/11 PASS`）、23 项单元测试（`23 passed`）、对比图与解读报告归档**。用户已确认采用 **方案 A（`gpu_memory_utilization=0.85` 礼貌等待空闲后运行）** 与 **先完成 P1 验收再确认推进 P2**；当前已就绪进入 **Stage P2（MFlashKV 风格扁平 SSD I/O + `KVConnectorBase_V1`）**。

---

## 1. 项目目标与当前任务

### 1.1 项目最终目标
在 **海光 C86 + 海光 K100_AI DCU（64 GiB HBM）+ 主机 RAM（64 GiB 级）+ 本地 SSD** 硬件平台上，针对 `Qwen3-8B`（BF16）长上下文推理场景，构建“**HBM → Pinned CPU RAM → SSD（`O_DIRECT`）**”三层分级稀疏 KV-Cache 与异构搬运优化方案，使单卡或有限显存能够支撑长序列与高并发低时延推理，并与海光定制 `vLLM` 形成正交叠加。

### 1.2 当前工作阶段与范围（`VLLM_OPTIMIZATION_PLAN.md`：P1 → P3）
根据 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md) 与用户选定的**方案一（工作区非侵入式动态扩展）**，当前总路线拆分为三个递进阶段：
1. **Stage P1（已完成并全部验收通过）**：解决海光 DCU 上 `vLLM` V1 引擎 Prefill 过慢（`438.21 s` @ 32K）及 V0 引擎 `block_size=16` 静默输出损坏与硬件利用率不足的问题——在工作区实现连续 HND 布局的 PyTorch CK FlashAttention Prefill 后端、纯解码直通 `flash_attn_2_cuda.paged_attention`（`>8K` 自适应 `max_seqlen_k=0`）快速路径，并强制/默认 `block_size=64`（详见 [src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py](./src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py) 与 [src/tiered_kv/vllm_ext/__init__.py](./src/tiered_kv/vllm_ext/__init__.py)）。
2. **Stage P2（下一步待启动）**：融合 MiniMax `MFlashKV` 核心搬运策略，围绕 `vLLM` V1 的 `KVConnectorBase_V1` 构建统一扁平 SSD 存储（`flat_ssd_io.py`）与 Chunked 异步 `O_DIRECT` H2D/D2H 卸载通路（`vllm_tiered_connector.py`）。
3. **Stage P3（待实施）**：将本项目自研 M2/M3 稀疏选择与淘汰策略（`subblock_summary.py`、`global_lru_planner.py`）接入 `vLLM` V1 调度链路，完成端到端正交叠加验证。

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

### 2.2 已确认的技术决策（不可擅自推翻）
- **基线硬件与模型口径**：`Qwen3-8B` BF16（`36` layers、`32` Q heads、`8` KV heads、`head_dim=128`；KV cache 口径 `144 KiB/token`，`block_size=16` 为 `2.25 MiB/block`，`block_size=64` 为 `9.00 MiB/block`，32K 上下文共 `4.50 GiB`）。
- **确定性推理与精度口径**：评测严格固定 `do_sample=False`、`enable_thinking=False`、`seed=42`。
- **SSD 冷读测量纪律**：SSD 带宽与分级读回评测必须绕过 Linux OS Page Cache（`O_DIRECT`），禁止把 Page Cache 缓存速度当成 SSD 实测能力。
- **激活机制隔离**：工作区扩展仅在显式设置 `HYGON_VLLM_EXT_ENABLE=1` 且 `PYTHONPATH` 包含 `/workspace/src` 时触发；未设置该环境变量时，[src/sitecustomize.py](./src/sitecustomize.py) 必须保持完全无副作用（No-op）。
- **ROCm Paged KV Cache 真实物理布局**：容器内 `ops.reshape_and_cache_cuda` 写入的 `key_cache` 形状为 `[num_blocks, Hkv, 64, 128]`、`value_cache` 为 `[num_blocks, Hkv, 128, 64]`，需使用 4D `permute` 还原为连续 HND（此前测试 5D unshuffle 会产生 `diff 5d: 6.21875`，而 4D 转换与原生布局误差为 `0.0`）。

### 2.3 已核实定案与后续待推进项
- **显存利用率策略（`已由用户确认采用方案 A`）**：保持 `gpu_memory_utilization=0.85` 严格对齐基线 KV 池容量（`3,975`–`4,267` blocks，`block_size=64`），并在 [scripts/bench_p1_vllm_ck.py](./scripts/bench_p1_vllm_ck.py) 中采用礼貌空闲轮询 `_assert_gpu_idle(max_busy_mib=512.0, wait_timeout_s=300.0)`，与外部间歇性 `k3s` 任务安全避让运行。
- **Stage P1 性能/召回 Pass Gate 达成情况（`11/11 全部实测通过`）**：结果已固化在 [results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json) 与 [results/p1_vllm_ck_optimization.csv](./results/p1_vllm_ck_optimization.csv)（32K TTFT：`9.36 s` Full-Prefill / `12.10 s` Chunked-2048；32K Decode ITL：`52.17 ms` / `52.53 ms <= 53.0 ms`；512 & 8K 对齐 `33/33`；Exp-2 召回 `0.8333`；Exp-3 Prefix Cache `4.81 s -> 755.7 ms`，召回 `1.0`）。
- **Stage P2 / Stage P3 模块设计（`待用户确认后启动 P2`）**：P2（`flat_ssd_io.py`、`vllm_tiered_connector.py`）和 P3（`subblock_summary.py`、`global_lru_planner.py`）目前仍处于 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md) 规划阶段，尚未编写代码。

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

### 3.2 尚未开始的工作（后续阶段）
1. **Stage P2（待用户确认后开始）**：
   - 创建并单测 `src/tiered_kv/vllm_ext/flat_ssd_io.py`（4 KiB 页对齐扁平文件 + 高 QD `O_DIRECT` 批量冷读）与 `src/tiered_kv/vllm_ext/vllm_tiered_connector.py`（`KVConnectorBase_V1` 集成、Clean-Evict 异步写回、`issue/finish` 两阶段加载）。
2. **Stage P3（待 Stage P2 完成后开始）**：
   - 创建并单测 `src/tiered_kv/vllm_ext/subblock_summary.py`（`4×16` INT8 子块摘要）与 `src/tiered_kv/vllm_ext/global_lru_planner.py`（前 2 层常驻 + 2..35 层全局单层 Exact-LRU + Prefill 尾部预热）。

---

## 4. 决策记录

| 决策事项 | 选定方案与原因 | 被放弃的方案及原因 | 状态 |
| :--- | :--- | :--- | :--- |
| `vLLM` 适配接入方式 | **方案一：工作区动态注入（`sitecustomize.py` + `HYGON_VLLM_EXT_ENABLE=1`）**。`vllm` 仅含 `905` 个 `.py`（`12.83 MiB`）+ `2` 个 `.so`（`_C.abi3.so` `316.61 MiB`、`_moe_C.abi3.so` `1.86 MiB`），纯 Python monkey-patch 可零侵入替换 Attention Backend 与 Cache Config，且不影响同机其他用户。 | 1. **克隆或拷贝整套 `vLLM` 源码进工作区**：体积大、易与容器内置 `.so` ABI 冲突、增加维护负担。<br>2. **直接修改镜像或全局 `site-packages`**：会污染同一服务器或容器共享环境，违反不干扰他人的约束。 | **已确认** |
| Stage P1 Prefill 算子路径 | 使用 **`gather_paged_kv_to_hnd`（4D 布局重排）+ PyTorch 连续 HND CK SDPA** 接管 Prefill。单层 32K BF16 微基准显示可把 Attention 从 `~1.58–1.70 s/layer` 降至 `~85–88 ms/layer`（chunked `154.52 ms`）。 | 1. **继续使用原生 `flash_attn_varlen_func` / Triton V1**：32K V1 TTFT 高达 `438.21 s`。<br>2. **自研 C++ / CK Kernel**：容器缺失 `/opt/dtk/include/ck` 头文件，超出非硬件/无自研算子范围。 | **已确认（端到端效果待实测确认）** |
| V0 `block_size` 保护策略 | 通过 `validate_or_default_hygon_block_size` 在海光平台默认 `block_size=64`，显式传 `block_size=16` 时抛出显式异常阻断。 | 允许 V0 + `block_size=16` 运行：基线实测证实其发生静默输出损坏（`1/33` 匹配，Exp-2 召回 `0.0`，见 [v0_bs16_bug_graph.json](./logs/vllm_parts/v0_bs16_bug_graph.json)）。 | **已确认** |
| SSD 分级与卸载架构演进 | 将 MiniMax `MFlashKV` 的“统一扁平 SSD 文件 + 两阶段异步 `O_DIRECT` + chunked 卸载 + `KVConnectorBase_V1` + 小型热索引驻留”融入 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md) 的 P2/P3。 | 直接把现有单机 Python M2/M3 原型硬塞入 `vLLM` 内部而不经过 `KVConnectorBase_V1`：无法兼容 `vLLM` 连续批处理、PagedAttention 与前缀缓存生命周期。 | **已确认（P2/P3 待实施）** |
| Stage P1 Decode 路径选择 | 在 `HygonCKFlashAttentionImpl.forward` 中为纯解码（`max_query_len == 1`）与混合短请求（`q_len == 1`）增加**直通 `_fa2_cuda.paged_attention` 快速路径**，并在 `max_seqlen_k > 8192` 时传 `max_seqlen_k=0`。36 层实测消除分段 HIPGraph 下的 `varlen` 包装与切分惩罚（`32K` Decode ITL 从 `54.35–54.83 ms` 降至 **`52.17–52.53 ms`**，且逐比特误差 **`0.0`**）。 | 1. **仅通过 `super().forward -> vllm_flash_attn_varlen_func` 解码**：32K Decode ITL 为 `54.35–54.83 ms`，略超 `53.0 ms` 门禁。<br>2. **V1 强开 `full_cuda_graph=True`**：`GPUModelRunner._dummy_run` 对 `num_tokens > 1` 传入 `max_query_len=num_tokens` 且未初始化多请求 `query_start_loc`，存在图捕获隐患。 | **已确认** |
| 外部 `k3s` 显存争用下的评测模式 | **方案 A**：保持 `gpu_memory_utilization=0.85` 严格对齐基线 KV 池容量，并通过 `_assert_gpu_idle()` 礼貌轮询等待 GPU 空闲（`<= 512 MiB`）后再拉起引擎。 | 不检查直接强跑 `0.85` 或绕过 `_assert_gpu_idle`：极易在突发抢占时触发 OOM；方案 B（`0.60`）则会改变并发容量基准口径。 | **已确认（用户选定方案 A）** |

---

## 5. 验证情况

### 5.1 已完成且通过的验证
1. **工作区与容器离线单元测试全集（含 Stage P1，最终回归）**
   - 运行位置：`/home/cics/zmy/sparse-kv-cache`（通过 `./scripts/run_in_dcu.sh` 进入 `k100-study-migraphx:5.1.0-dtk25.04.2-v1` 容器）
   - 前提：容器镜像可用、`/models` 已挂载且外层显式清除 `HYGON_VLLM_EXT_ENABLE`。
   - 执行命令：
     ```bash
     env -u HYGON_VLLM_EXT_ENABLE ./scripts/run_in_dcu.sh pytest -v tests/
     ```
   - 实际结果：**`23 passed, 3 warnings in 14.39s`**，退出码 `0`（包含 M1–M4 的 18 个测试以及 [tests/test_p1_hygon_vllm_ck.py](./tests/test_p1_hygon_vllm_ck.py) 的 5 项测试）。
2. **Stage P1 实机端到端基准与 11 项 Pass Gate（已完成并通过）**
   - 执行记录：[logs/p1_vllm_ck_bench.log](./logs/p1_vllm_ck_bench.log)，分片位于 `logs/p1_parts/`，汇总输出 [results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json) 与 [results/p1_vllm_ck_optimization.csv](./results/p1_vllm_ck_optimization.csv)。
   - 实测结论（`pass_gate_p1 = True`，**`11/11` 全通过**）：
     - **`512` & `8192` 逐 Token 对齐**：`Chunked-2048` 与 `Full-Prefill` 均达 **`33/33` & `33/33`**（`100%`）；
     - **`32K` 冷 Prefill TTFT**：`Full-Prefill` **`9,357.727 ms`**（`9.36 s`，比 `V1 Triton` `438.21 s` 快 **`46.83×`**，比 `V0 FlashAttn` `92.46 s` 快 **`9.88×`**）；`Chunked-2048` **`12,103.078 ms`**（`12.10 s`，分别快 **`36.21×`** 与 **`7.64×`**）；
     - **`32K` Decode ITL 中位数**：`Full-Prefill` **`52.172 ms`**、`Chunked-2048` **`52.534 ms`**（均 `<= 53.0 ms`）；
     - **Exp-2 召回（16K / 32K）**：均为 **`0.8333`**（`F=0.8, M=0.9, B=0.8`）；
     - **Exp-3 `16K+2K` V1 Prefix Cache**：冷写 `req0_cold_ttft` **`4,812.002 ms`**（对比 V0 `26.38 s` 快 `5.48×`），命中后 `req1_5_cached_ttft` **`755.711 ms`**，6 请求整轮 **`24.91 s`**（对比 V0 `46.55 s` 快 `1.87×`），平均召回率 **`1.0`**。
3. **Stage P1 绘图与文档生成验证**
   - 执行 `./scripts/run_in_dcu.sh python3 scripts/plot_results.py --stage p1`，生成 [results/figures/p1_vllm_ck_prefill_speedup.png](./results/figures/p1_vllm_ck_prefill_speedup.png) 并目视检查无重叠遮挡；生成 [exe_files/p1_vllm_ck_prefill_explanation.md](./exe_files/p1_vllm_ck_prefill_explanation.md)。
4. **M0–M4 原型验证与海光 `vLLM` 基线评测（历史已通过记录）**
   - 结果见 [results/EXPERIMENT_SUMMARY.md](./results/EXPERIMENT_SUMMARY.md)、[results/m0_microbench.json](./results/m0_microbench.json) 与 [results/vllm_comparison.json](./results/vllm_comparison.json)：
     - M0：Pinned RAM `32_blocks`（`72 MiB`）H2D `13.04 GiB/s`、D2H `12.786 GiB/s`；SSD `o_direct_cold` `32_blocks` 读 `1,785.89 MiB/s`（`1.744 GiB/s`），`buffered_os_cache` `3,594.22 MiB/s`；原生 `sdpa_repeat_kv` 32K Prefill `10,517.63 ms`、TPOT `245.833 ms`。
     - M1–M4：`Hybrid-2` 32K 召回 `0.6667`、TF NLL `0.001`、value-span 命中 `98.94%`；`dynamic_per_layer` 16K 召回 `0.8333`（但存在 `516.9×`/`779.1×` H2D 放大，已作为 P3 优化靶点）。
     - `vLLM` 基线：V1 Triton `bs=16`（32K TTFT `438.21 s`，Decode `49.32 ms`，`37.51 GiB` KV 池下 `8.27x` 并发，Exp-2 召回 `0.8333`）；V0 ROCmFlashAttn `bs=64`（32K TTFT `92.46 s`，Decode `50.73 ms`，`33/33` 匹配，召回 `0.8333`；prefix cache `26.38 s -> 833.7 ms` = `31.6x`，召回 `1.0`）；V0 `bs=16`（静默错误：`1/33` 匹配，召回 `0.0`）。

### 5.2 尚未开展的验证（Stage P2 / P3）
- Stage P2（`flat_ssd_io.py` 高 QD `O_DIRECT` 与 `vllm_tiered_connector.py` `KVConnectorBase_V1` 异步卸载恢复）与 Stage P3（`4×16` INT8 子块索引 + 单层 Exact-LRU 并发扩展）尚未编码与实测。
- **Shell 管道陷阱提示**：所有实机长耗时执行如用 `python3 ... | tee log`，**必须**显式加上 `set -o pipefail;`，避免 `tee` 掩盖 Python 非零退出码。

### 5.3 可复现验证命令模板
1. **检查 GPU 实时显存占用（宿主机执行，无需进入容器）**：
   ```bash
   cat /sys/class/drm/card1/device/mem_info_vram_used
   ```
   （正常彻底空闲时约为 `2150400` bytes ≈ `2.05 MiB`；外部 `k3s` 任务激活时会升至约 `1.69–1.73 GiB`。）
2. **离线单元与隔离性回归测试（无需占用大量显存，随时可复现）**：
   ```bash
   env -u HYGON_VLLM_EXT_ENABLE ./scripts/run_in_dcu.sh pytest -v tests/
   ```
3. **Stage P1 实机基准复现命令（可选，`--force` 强制重跑所有分片）**：
   - 运行前提：`/home/cics/zmy/models` 可读；脚本内置 `_assert_gpu_idle()` 礼貌等待空闲窗口；在容器内启用 `HYGON_VLLM_EXT_ENABLE=1` 并显式带 `set -o pipefail;`：
     ```bash
     ./scripts/run_in_dcu.sh bash -lc 'set -o pipefail; HYGON_VLLM_EXT_ENABLE=1 python3 scripts/bench_p1_vllm_ck.py --mode all --force 2>&1 | tee logs/p1_vllm_ck_bench.log'
     ```

---

## 6. 关键文件导航

接手者应按以下顺序阅读关键文档与代码（注：路径可能随 P2/P3 演进，但目前均已存在于工作区根目录基准下）：

1. **规划与实验全景（必读）**
   - [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md)：Stage P1 → P3 总规划、MiniMax `MFlashKV` 策略吸收明细、各阶段 Pass Gate 定义。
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
3. **运行脚本、基线数据与当前日志**
   - [scripts/run_in_dcu.sh](./scripts/run_in_dcu.sh)：容器启动封装（镜像 `k100-study-migraphx:5.1.0-dtk25.04.2-v1`、挂载 `/workspace` 与 `/models`、设置 `PYTHONPATH=/workspace/src`）。
   - [scripts/bench_p1_vllm_ck.py](./scripts/bench_p1_vllm_ck.py)：重点符号 `_assert_gpu_idle`、`_build_engine_p1`、`run_p1_latency_mode`、`run_p1_prefix_cache_mode`、`evaluate_pass_gate_p1`、`write_p1_csv`。
   - [scripts/plot_results.py](./scripts/plot_results.py)：已新增 `plot_p1_ck()` 并支持 `--stage p1`，生成 [results/figures/p1_vllm_ck_prefill_speedup.png](./results/figures/p1_vllm_ck_prefill_speedup.png)。
   - [exe_files/p1_vllm_ck_prefill_explanation.md](./exe_files/p1_vllm_ck_prefill_explanation.md)：Stage P1 实测验收中文报告。
   - [logs/p1_vllm_ck_bench.log](./logs/p1_vllm_ck_bench.log) / [results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json) / [results/p1_vllm_ck_optimization.csv](./results/p1_vllm_ck_optimization.csv)：Stage P1 全量实机运行日志与结构化结果。
   - [results/vllm_comparison.json](./results/vllm_comparison.json) / [results/vllm_comparison.csv](./results/vllm_comparison.csv) / [logs/vllm_parts/v0_bs16_bug_graph.json](./logs/vllm_parts/v0_bs16_bug_graph.json)：基线对照数据。
4. **M1–M4 既有分级引擎模块（Stage P2/P3 复用基础）**
   - [src/tiered_kv/storage_tiers.py](./src/tiered_kv/storage_tiers.py)：Pinned Host Pool 与 `O_DIRECT` SSD 读写参考实现。
   - [src/tiered_kv/eviction.py](./src/tiered_kv/eviction.py) 与 [src/tiered_kv/selector.py](./src/tiered_kv/selector.py)：LRU 淘汰与分层稀疏 KV 选择逻辑（供 Stage P3 对接参考）。

---

## 7. 接手后的行动顺序

1. **核对项目现状（强制第一步）**：
   - 确认工作区仍非 Git 仓库且 Stage P1 产出（[results/p1_vllm_ck_optimization.json](./results/p1_vllm_ck_optimization.json)、[results/figures/p1_vllm_ck_prefill_speedup.png](./results/figures/p1_vllm_ck_prefill_speedup.png)、[exe_files/p1_vllm_ck_prefill_explanation.md](./exe_files/p1_vllm_ck_prefill_explanation.md)）完整在位。
   - 跑一次无副作用回归测试 `env -u HYGON_VLLM_EXT_ENABLE ./scripts/run_in_dcu.sh pytest -v tests/`，确认基线 `23 passed` 成立。
2. **确认并启动 Stage P2（`MFlashKV` 风格扁平 SSD + `KVConnectorBase_V1`）**：
   - 先核查容器内当前 `vLLM 0.9.2` 的 `vllm.distributed.kv_transfer.kv_connector.v1.base`（`KVConnectorBase_V1` 接口与调度器对接方式）。
   - 依据 [VLLM_OPTIMIZATION_PLAN.md](./VLLM_OPTIMIZATION_PLAN.md) 实现并单测 `src/tiered_kv/vllm_ext/flat_ssd_io.py`（4 KiB 对齐单文件扁平 SSD 池 + 高 QD 批量 `O_DIRECT` 冷读，对比 [results/m0_microbench.json](./results/m0_microbench.json) 的 `1,785.89 MiB/s`）及 `src/tiered_kv/vllm_ext/vllm_tiered_connector.py`（Clean-Evict 写回 + `issue/finish` 两阶段非阻塞换入）。
   - 完成 Stage P2 实机 Pass Gate 验收、绘图与解读后，再向用户汇报并进入 Stage P3（`subblock_summary.py`、`global_lru_planner.py`）。

---

## 8. 风险与待关注事项

### 8.1 下一阶段主要技术风险
- **`vLLM 0.9.2` `KVConnectorBase_V1` API 与 ROCm 4D KV 布局契合度**：`vLLM 0.9.2` V1 调度器与 Worker 侧 `KVConnectorBase_V1` 钩子可能与上游较新版本存在签名差异，须先在容器内 `inspect.getsource` 实查确认接口，再按 `block_size=64`（单层块 `256 KiB`）映射扁平 SSD 槽位。
- **共享 `K100_AI` 显存间歇抢占**：宿主机 `k3s` 任务（`/app/worker_candidate.py`）仍会周期性申请约 `1.73 GiB` 显存；继续沿用方案 A 的礼貌等待检查即可，严禁突破并发安全红线。

### 8.2 Agent 可自行判断与处理的工程细节
- 在不改变核心实验指标与接口的前提下，按实查接口调整 Stage P2/P3 扩展实现及对应测试脚本；所有带 `tee` 的实机运行均须带 `set -o pipefail;`。

### 8.3 环境与他人在机作业安全红线
1. **禁止干扰他人作业**：严禁 `kill`、停止或改动宿主机 root 的 `k3s` / `kubectl` 容器进程；严禁修改宿主机系统配置或共享容器镜像内任何全局文件。
2. **禁止在未设 Git 保护的工作区做破坏性清理**：`/home/cics/zmy/sparse-kv-cache` 无 Git 历史，切勿大范围覆盖或删除 `results/`、`logs/`、`exe_files/`、`src/` 既有内容。
3. **环境变量隔离检查**：每次新增测试或脚本后，需确保未设置 `HYGON_VLLM_EXT_ENABLE=1` 时原生 `vLLM` 行为零变化，防止扩展代码意外泄露到常规对比基线。
