# 海光 DCU 生产级 vLLM 算子破局与 MFlashKV 融合分层稀疏 KV 优化规划（VLLM_OPTIMIZATION_PLAN.md）

> **文档定位**：本文件承接 [EXPERIMENT_PLAN.md](./EXPERIMENT_PLAN.md)（已完成 M0–M4 验证与同机 `vLLM 0.9.2` 基准对比），作为在**不更换硬件、不修改集群公共容器镜像**的前提下，面向海光 DCU `K100_AI` + `DTK-25.04.2` + `vllm 0.9.2+das.opt1.dtk25042` 推进 **算子层 Prefill 破局 + MFlashKV 策略融合 + 分层稀疏 KV 落地（P1 → P2 → P3）** 的工程执行总纲。

---

## 0. 代码隔离与零侵入原则（Option-1 Plugin Architecture）

- **绝不修改公共镜像与同机用户环境**：本机 `k100-study-migraphx:5.1.0-dtk2504.2-v1` 预装的 `vllm 0.9.2+das.opt1.dtk25042` 属于中科曙光/海光官方发布镜像。通过 [scripts/run_in_dcu.sh](./scripts/run_in_dcu.sh) 以 `docker run --rm` 拉起临时容器，**绝不运行 `docker commit`**，也不往 `/usr/local/lib/python3.10/dist-packages/vllm` 写入永久改动。
- **全部自研代码在工作区可见并受 Git 追踪**：
  - `src/sitecustomize.py`：仅当环境变量 `HYGON_VLLM_EXT_ENABLE=1` 时激活注入（兼容 `vLLM V1` 的 `multiprocessing.spawn` Worker 子进程），未设置时零侵入、零开销；
  - `src/tiered_kv/vllm_ext/`：承载 P1 算子分流、P2 升级版三级存储 `KVConnectorBase_V1` 与 P3 全局单层稀疏 LRU 规划器的全部源码。

---

## 1. 实测诊断根因汇总（来自 M0–M4 与同机 vLLM 基准）

根据 [vllm_comparison_explanation.md](./exe_files/vllm_comparison_explanation.md)、[vllm_comparison.json](./results/vllm_comparison.json) 及容器内算子微基准探针，海光 DCU 上运行 `vllm 0.9.2+das.opt1.dtk25042` 存在四项实测瓶颈/缺陷：

1. **V0（`VLLM_USE_V1=0`）在默认 `block_size=16` 下静默输出乱码**：  
   底层 `flash_attn 2.6.1+das.opt1.dtk2504` 的 `vllm_flash_attn_with_kvcache` / `vllm_mha_varlen_fwd` 硬编码要求 `block_size == 64`。但上层 `RocmPlatform.check_and_update_config` 仍默认设置 `block_size = 16` 且无任何拦截，导致 V0 Decode 从第 1 步起 KV 页表寻址错位（`1/33` 匹配，Exp-2 召回归 `0.0`，见 [v0_bs16_bug_graph.json](./logs/vllm_parts/v0_bs16_bug_graph.json)）。
2. **V1 默认引擎回退 Triton 导致 32K Prefill 慢至 `438.2 s`**：  
   `vllm/platforms/rocm.py` 仅在 `VLLM_USE_FLASH_ATTN_PA=1` 且 `block_size == 64` 时启用 `FlashAttentionBackend`，默认 `block_size=16` 静默回退至未针对 `gfx928` 调优的 `TritonAttentionBackend` 叠加 `chunked_prefill (2048)`，造成 32K TTFT 膨胀到 **`438,206 ms`**。
3. **NHD vs HND 内存布局错配（V0 仍慢 `8.8×` 的底层真相）**：  
   容器内无 `/opt/dtk/include/ck` 头文件，但裸测单层 32K Causal Attention（BF16，`Hq=32, Hkv=8, D=128`）显示：
   - 海光 `flash_attn 2.6.1`（`NHD` `[S, H, D]`）：单层 **`1,581.4 ms`**（36 层纯注意力 `56.93 s`，加上分页写入即 V0 实测 **`92.46 s`**）；
   - DTK `libtorch` 内置 `SDPBackend.FLASH_ATTENTION`（传入连续 **`HND`** `[1, 32, S, 128]` + `repeat_kv`）：单层仅 **`85.33 ms`**（36 层纯注意力仅 **`3.07 s`**，折合有效算力 **`>103 TFLOPS`**），16 块 Chunked (`16×2048` + `causal_lower_right`) 亦仅 **`154.52 ms`**（36 层 `5.56 s`），对应全模型 32K TTFT **`~10.47 s`**。
4. **单卡 64 GiB 并发墙与换出代价**：  
   无原生硬件 FP8 的 `K100_AI` 上，可用 KV 池 `37.51 GiB`（32K 单请求 `4.50 GiB`）仅能容纳 **`8.27×`（最多 8 路并发）**；而 [m0_microbench.json](./results/m0_microbench.json) 实测锁页 DDR 双向 `~13.04 / 12.79 GiB/s`、`O_DIRECT` 单块 SSD 冷读 `~1.74 GiB/s`。

---

## 2. 融合 MiniMax MFlashKV 的核心策略设计（借鉴与本地化取舍）

对照 MiniMax 团队论文《*MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving*》，拆解出 **5 项直接移植策略** 与 **2 项海光本地化改造**：

### 2.1 五项直接吸收的架构与 I/O 策略（零权重重训）
1. **前 2 层常驻 + 第 2..35 层全局共享单层块 Exact-LRU 池（论文 §5.2 & §6.1）**：
   - 将原先“36 层捆绑为一块”升级为 **`(layer_id, req_id, block_id)` 单层独立块**，彻底消除 [Exp-4](./results/exp4_ablation.json) 中 `Dynamic-Per-Layer` 跨层选块漂移带来的 HBM 捆绑浪费；
   - `Qwen3-8B` 单层每 token KV 字节为 $2 \times 8 \times 128 \times 2 = \mathbf{4\text{ KiB}}$；在 vLLM `block_size=64` 下单层块大小恰好 **`256 KiB`（64 个严格 4K 页）**；
   - Layer 0–1 全量常驻 HBM，Layer 2–35 及全部并发请求共享唯一**全局 Exact-LRU HBM 热池**（含 Generation Counter $O(1)$ 请求释放与 2-layer 最坏工作集热端预留，减少跨层波谷未命中 **~30%**）。
2. **Prefill 尾部 Query 选块预热（Best-Effort Tail Warm-Up，论文 §6.3）**：
   - Prefill 结束前用最后 `min(L_ext, 64..128)` 个 Prompt Token 的 Query 扫描子块索引并集（`atomicMax` 按最近被选优先级保留），在 Decode Step 1 前预热进 HBM 热池，将 Step-1 命中率从 `~40–49%` 抬升至 `~74–84%` 并消除冷启动 12× 换页尖峰。
3. **`bs=64` 物理块内嵌 `4 × 16` INT8 子块摘要常驻 HBM（论文 §5.3 & Table 4）**：
   - 物理存储/PagedAttention 核维持 `block_size=64`，但 HBM 索引区为每个块保留 4 组 `16-token` 子窗口的 `INT8` 量化 `[k_min, k_max]`（`max` 归约打分），使选块精度等效 `block_size=16`（避免 4× AvgPool 的精度崩塌）且 32K 下 34 层全索引仅占 **`~136 MiB`**（< 3% KV 体积），永久驻留 HBM。
4. **Clean-Evict 封口即异步写回 + `issue / finish` 两阶段非阻塞 I/O（论文 §7.2）**：
   - 任何块写满封口即在低优先级后台流异步写入 DDR/SSD；HBM LRU 冷端淘汰时直接原地覆盖槽位，关键路径 **D2H 延迟 `0.00 ms`**；读取拆为 `issue`（异步提交，不阻塞计算）与 `finish`（目标层前向使用前同步）。
5. **4 KiB 页对齐单文件扁平块池 + 批量高 QD 并发读取（论文 §3 & §5.4）**：
   - 将分散小文件改为单大文件 4K 对齐槽位，支持连续 LBA 合并与多线程/批量 `O_DIRECT` 提交以消除单块读取放大。

### 2.2 两项面向本机与冻结权重模型的本地化改造
1. **保留三级 `HBM ↔ Pinned DDR (13.04 GiB/s) ↔ SSD (1.74 GiB/s)`，不做无 DRAM 两级直连**：本机仅单块本地 NVMe 且无 RDMA/GPU 直写门铃驱动；锁页 DDR 对 `256 KiB` 单层块换入仅 `~19 µs`，远快于单块 SSD。
2. **以“1 层前瞻异步预取 + 当层精确 DDR 补差（Zero-Loss Hybrid Lookahead）”替代无修正 2 层提前选块**：MFlashKV 表 4 证明未经微调的模型直接吃 `ℓ-2` 层选块会让 RULER-32K 多键检索从 `81.8%` 降至 `70.2%`；我们利用 `13 GiB/s` 锁页 DDR 实现零损失补差，兼顾 >85% 传输隐藏与满血精度。

---

## 3. 分阶段实施路线与硬验收门禁（Stage Gates P1 → P3）

### Stage P1：算子层破局（`vLLM V1` 连续 `HND` CK Prefill + `bs=64` 防乱码门卫）
- **交付模块**：`src/sitecustomize.py`、`src/tiered_kv/vllm_ext/__init__.py`、`src/tiered_kv/vllm_ext/hygon_ck_attn_backend.py`、`tests/test_p1_hygon_vllm_ck.py`、`scripts/bench_p1_vllm_ck.py`。
- **Pass Gate P1**：
  1. 全部 M0–M4 已有 18 项单测与新增 P1 单测 **100% 通过（0 跳过、0 失败）**；
  2. `block_size=16` 安全门卫拦截 V0 静默乱码，未显式指定时自动设 `block_size=64`；
  3. 贪心解码 `512` 与 `8192` 同 Native HF（[m1_alignment.json](./results/m1_alignment.json)）对比达 **`33/33`（`100%`）完全一致**；
  4. `Qwen3-8B` `32768` 冷 Prefill TTFT 从 V1 默认 `438.2 s` / V0 `92.5 s` 降至 **`< 18 s`（chunked-2048）与 `< 14 s`（full-prefill）**，Decode ITL 中位数保持 **`≤ 53.0 ms`**；
  5. Exp-2（16K/32K 6 针 120 步）召回率 **`≥ 0.8333`**，Exp-3（16K+2K Prefix Cache）召回率 **`== 1.0000`**；
  6. `HYGON_VLLM_EXT_ENABLE` 未开启时对原有流程零影响。

### Stage P2：MFlashKV 风格升级版三级存储接入 `KVConnectorBase_V1`
- **交付模块**：`src/tiered_kv/vllm_ext/flat_ssd_io.py`、`src/tiered_kv/vllm_ext/vllm_tiered_connector.py`、测试与压测脚本。
- **Pass Gate P2**：
  1. 4K 对齐单文件高 QD 批量冷读吞吐显著超越单文件串行 `O_DIRECT`（[m0_microbench.json](./results/m0_microbench.json)）；
  2. Clean-Evict 写回 + `issue/finish` 异步加载通过多轮/共享前缀零重算恢复一致性校验（与重算一致或 Exp-3 召回 `1.0`）；
  3. 当前缀规模超出 DDR 容量下放到 SSD 后，多轮命中 TTFT 显著低于冷重算。

### Stage P3：`Hybrid-2` 全局单层块 Exact-LRU + 子块索引 + Prefill 尾部预热深度融合
- **交付模块**：`src/tiered_kv/vllm_ext/subblock_summary.py`、`src/tiered_kv/vllm_ext/global_lru_planner.py`、稀疏 PagedAttention 与多并发压测脚本。
- **Pass Gate P3**：
  1. 4×16 INT8 子块索引精确度校验（相对全精度 16-token Quest 分数 Spearman/Recall 高重合，32K 34 层索引总占 `< 160 MiB`）；
  2. Prefill 尾部 64-token 预热将 Step-1 命中率由无预热显著拉升；
  3. 单卡 64 GiB `K100_AI` 上通过真实多并发 32K 请求压测突破原生 `8.27×`（8 路）硬上限至 **16–24+ 路并发**，同时维持高 Exp-2 多位置召回率。
