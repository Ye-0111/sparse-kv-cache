# M4 实验结果详细解读与对比分析（全篇收官报告）

> **对应实验阶段**：阶段 M4（`Exp-1` 显存配额扫描、`Exp-2` 长上下文多位置召回评测、`Exp-3` 共享前缀淘汰对比、`Exp-4` 三大机制消融与全阶段汇总）  
> **基准总报告**：[EXPERIMENT_SUMMARY.md](../results/EXPERIMENT_SUMMARY.md)  
> **数据真值来源**：  
> - `Exp-1`：[exp1_quota_sweep.json](../results/exp1_quota_sweep.json)、[exp1_quota_sweep.csv](../results/exp1_quota_sweep.csv)、[exp1_run.log](../logs/exp1_run.log)  
> - `Exp-2`：[exp2_recall_eval.json](../results/exp2_recall_eval.json)、[exp2_recall_eval.csv](../results/exp2_recall_eval.csv)、[exp2_run.log](../logs/exp2_run.log)  
> - `Exp-3`：[exp3_prefix_eviction.json](../results/exp3_prefix_eviction.json)、[exp3_prefix_eviction.csv](../results/exp3_prefix_eviction.csv)、[exp3_run.log](../logs/exp3_run.log)  
> - `Exp-4`：[exp4_ablation.json](../results/exp4_ablation.json)、[exp4_ablation.csv](../results/exp4_ablation.csv)、[exp4_run.log](../logs/exp4_run.log)

---

## 0. 全局概览：M4 实验帮我们彻底看清了什么？

阶段 M4 在真实海光 `K100_AI`（64 GiB HBM）+ Host Pinned RAM + `O_DIRECT` 本地 NVMe 上跑完了全套 `Qwen3-8B` BF16（`do_sample=false`, `enable_thinking=false`）长期压力基准。四组实验互相印证，回答了这项课题最核心的四个问题：

1. **能省多少显存、跑多快？（Exp-1）**：32K 上下文（原生峰值 `20,749.90 MiB`, TPOT `246.874 ms`）下，`25% HBM + k50` 将 Decode 显存压到 **`16,869.74 MiB`**（`12.5%` 更低至 **`16,253.74 MiB`**，净省 **`3.79 ~ 4.39 GiB`**），TPOT 稳在 **`80.800 ms` / `78.764 ms`**（**比原生全量快 `3.06× ~ 3.13×`**，比不稀疏的全量分层流式换入 **`9,208.54 ms`** **快 `116.9×`**）；
2. **多针长解码质量真能保住吗？（Exp-2 & Ablation B）**：**不能盲信单纯第 0 层选块**！我们按前/中/后埋入 6 条独立事实连续解码 120 tokens，发现全量 Recall **`0.8333`**，而单纯 `dynamic_layer0` 仅拿 `0.00–0.1333`（Teacher-Forced 目标块命中率仅 `8.51%`）；一旦前 2 层改走全量（**`hybrid_dense_first_2`**，仍净省 `~3.0 GiB` HBM），命中率立刻回升至 **`98.94%`**、Fact Recall 跳升至 **`0.6000` (16K) / `0.6667` (32K)**、32K TPOT **`202.390 ms`（快全量 `2.25×`）**；而 **36 层各自独立选块（`dynamic_per_layer`）在 16K 更 100% 追平全量的 `0.8333`**，证明 Quest 数学机制完全成立，唯一代价是在跨层绑定整块 HBM 池下出现 `516.9×` PCIe H2D 放大；
3. **`Ref-LRU` 在长前缀重负荷下的边界在哪？（Exp-3）**：在 16K 长前缀 + 6 个 2K 私有查询下，`Ref-LRU` 依然把全局 Fast-Tier 留存率提高 `+2.62%`（`90.23%→92.85%` 与 `77.73%→80.35%`）并减少 Prefill SSD 冷盘命中；但当 HBM（`640` 块）显著小于前缀（`1024` 块）时，在 HBM 层面同时锁死共享前缀反而挤占活跃后缀解码工作集，推高了 Decode H2D/SSD 交换（`69.9s→75.8s` / `73.0s→86.2s`），精准指出了“RAM 防下沉用 Ref-LRU、HBM 内部保持 LRU”的优化方向；
4. **块大小与冷磁盘尾延迟是多少？（Exp-4 Abl A/C）**：`block_size=32` 比 `16` 减少选块延迟 `22%`（`1.649→1.285 ms`）、H2D 减少 `13%`、取得最低 P50/P95 TPOT（`75.53 / 83.56 ms`）；`O_DIRECT` 冷盘在 `60% / 90%` 溢出下将 P99 TPOT 推升至 `104.06 ms` / `130.76 ms`（对比会虚低 2.7× SSD 读取尾延迟的 Linux OS Page Cache）。

---

## 1. Exp-1 解读：32K 配额扫描、四阶段显存与全量流式对比墙

![Exp-1 32K 配额扫描与耗时剖析](../results/figures/exp1_quota_and_latency.png)

### 从三张子图看懂系统开销账本
1. **左图 (a) 四阶段显存变化（`PrefillPeak → SwitchPeak → DecodePeak`）**：
   - 由于架构仍采用“全量 Prefill → 归档切池（`Archive & Switch`）→ 受限 HBM 定长 Decode Pool”，因此 `PrefillPeak`（`24.9~26.7 GiB`）仍由完整计算图激活主导；
   - 一旦跨过 `Archive & Switch` 释放全量 `DynamicCache` 并 `empty_cache()`，稳态 Decode Allocated 与 Reserved 同步垂直回落：`native_hf`（`20,749.90 MiB`）→ `50%`（`18,101.74 MiB`）→ `25%`（`16,869.74 MiB`）→ `12.5%`（`16,253.74 MiB`），且 `Reserved` 与 `Allocated` 仅差 `146~186 MiB`，定长池完美消除了分配器碎片膨胀。
2. **中图 (b) Decode TPOT 八分量堆叠对比**：
   - `100%` 足额时触发 `adaptive_full_fallback`（`32/32` 步回退全量），无选块/换入开销（`t_select = 0.06 ms`），全量 Attention+MLP 耗时高达 `274.7~408.4 ms`；
   - 切入 `50% / 25% / 12.5%` 后，纯计算耗时随着参加注意力的 KV 减少 4×~8× 断崖式跌至 **`70.87~99.85 ms`**，`t_select` 固定在极轻的 **`1.62~2.53 ms`**；
   - 对比 `k100` vs `k50`（同为 25% HBM）：`k100` 每次想用满全部 HBM 配额导致 HBM 热槽几乎零缓冲余量，每步引发 **`27.42 ms` D2H 驱逐 + `15.90 ms` H2D 换入**（总 TPOT `149.259 ms`）；`k50` 留出一半槽位作活跃集缓存后，HBM 命中率达 **`97.9%`**，TPOT 立刻压至 **`80.800 ms`**。
3. **右图 (c) 为什么 `full_streaming` 不能替代稀疏？**
   - `proto_full` 在 `<=50%` 时会主动报 `capacity_exceeded`；为了做有诚意的无损离线对照组，我们在 M4 新实现了逐层片式流式换入基线 `proto_full_streaming`（且在 `50% / 25% / 12.5%` 下与全量无损结果 **`17/17` (`100%`) 对齐**）。
   - 但即使按每步每层拼装、全量读回 `7.38 GiB` / `25.81 GiB` / `35.03 GiB` 的 `O_DIRECT` 冷盘（16 步累计）加上 PCIe H2D `36.9~64.5 GiB`，`SSD→RAM` 单步耗时高达 **`1.51 s` / `5.26 s` / `8.03 s`**，总 TPOT 达 **`2.51 s` / `6.37 s` / `9.21 s`**！可见没有稀疏剪枝，单纯靠磁盘换回全量 KV 在物理带宽上根本无法支撑实时推理。

---

## 2. Exp-2 解读：多位置召回、Pareto 权衡与 NLL 逐帧诊断

![Exp-2 多位置召回 Pareto 与 NLL 诊断](../results/figures/exp2_recall_pareto_and_nll.png)

1. **为什么单点“第一个 Token 答对”的 NIAH 不可靠？**
   - 本实验每条样本都在前端（0–30%）、中段（30–70%）、后端（70–100%）埋入 6 条独立事实（名称/代号/配额），迫使模型在 Decode 阶段连续生成 `120` tokens 逐一汇报，彻底暴露了早期靠全量 Prefill “背下第一条答案”的假象。
2. **Pareto 前沿（图 a / 图 b）与分桶位置（图 c）**：
   - `Full KV 100%` 在 16K（`18.0 GiB`, `160.8 ms`）与 32K（`20.6 GiB`, `454.5 ms`）下都达到 **`83.3%` (`0.8333`)** 召回率（前 80%、中 90%、后 80%）；
   - `Sliding Window` 仅依赖末端滑动窗口看到后端少数条目（25% 下 `6.7%` / `13.3%`），前/中段完全为 **`0%`**；
   - 出人意料却又最关键的发现是 **`Dynamic Layer-0` 在 `6.25% ~ 25%` 预算下同样跌回 `0.0% ~ 13.3%`**；而 **`Hybrid Dense First-2` (`12.5%`)** 直接在 Pareto 图左上方拉出一条孤立的黄金折中线：
     * 16K 下用 **`16.4 GiB`（`-1.56 GiB`）、`134.8 ms` TPOT** 拿到 **`60.0%`** Recall；
     * 32K 下用 **`17.6 GiB`（`-2.99 GiB`）、`202.4 ms` TPOT（快 `2.25×`）** 拿到 **`66.7%`** Recall（中段 **`80%`**、后段 **`70%`**、前段 `50%`）。
3. **右下角图 (d) Teacher-Forced NLL 一锤定音解释根因**：
   - 黄色阴影标出了 Sample 0 输出 6 条记录答案值区间（共 `94 / 121` tokens）。在每一个峰值处，**蓝色实线（`DynL0 12.5%`）几乎与灰色虚线（`SW 12.5%`）重合飙升（NLL `2.0~5.9 nats`，均值 `1.167 nats`）**，监控统计确认 `DynL0` 在答案值解码步对目标 KV 块的真实命中率仅有 **`8.51%`**；
   - 反观 **红色实线（`Hybrid-2 12.5%`）全程紧贴黑点线（`Full KV`）地板运行**，目标 KV 块命中率高达 **`98.94%`**、答案区平均 NLL 仅 **`0.0010 nats`**！

---

## 3. Exp-3 解读：16K 共享前缀重负荷下 `Ref-LRU` 的正反两面实测

![Exp-3 共享 16K 前缀 LRU vs Ref-LRU 对比](../results/figures/exp3_prefix_reuse_comparison.png)

对比 [M3 Gate 3](m3_results_explanation.md#L52-L64)（4K 前缀，SSD 冷盘读下降 `98.5%`）与 **M4 Exp-3**（16K 前缀 `1,024` 块，而 HBM 池强制只有 `640` 块 `62.5%`）：
- **左图 (a) 证实前缀保护确已生效**：无论 `Regime A`（`HBM+RAM=1056`）还是严格砍掉 20% 总容量的 `Regime B`（`928 < 1024`），`Ref-LRU` 都比普通 `LRU` 把 Req 2–6 Fast-Tier（`HBM+RAM`）共享前缀留存率稳稳抬高 **`+2.62%`**（`90.23% → 92.85%`、`77.73% → 80.35%`），右图 (c) 也证实 `Regime B` 下 `Ref-LRU` 的 Prefill SSD 命中需求持续下降（`228 → 199–203` 块）。
- **中图 (b) 与右图 (c) 诚实揭示冲突来源**：由于当前 `RefLRUEvictor` 同时在 **HBM 淘汰阶段** 给所有共享前缀块加了最高留存优先级（`tier_prio=2`），导致 `640` 个宝贵的 HBM 槽中有 `~536` 个被静态 prefixes 占据，剩下仅 `~104` 槽要同时应付当前私有 2K 后缀（`128` 块）和 `dynamic_layer0` 每步 Top-K 选出的动态块（`256` 块），造成每请求 Decode 期间在 RAM/SSD 上发生更剧烈的换出重取（Req 2–6 累计 H2D 从 `9.54 GiB` 升至 `13.14 GiB`，总会话耗时从 `69.9s` 增至 `75.8s` / `73.0s → 86.2s`）。这说明**下一代淘汰策略应当分层解耦：HBM 采用纯访问局部性的 LRU，仅在 RAM → SSD 淘汰界面应用 `Ref-LRU` 保护前缀。**

---

## 4. Exp-4 解读：三大核心机理消融的闭环证据

![Exp-4 块大小、选块变体及冷存储介质影响消融图](../results/figures/exp4_ablations_summary.png)

1. **左图 (a) 块大小消融（Ablation A，32K 25%）**：随着 `block_size` 从 `16 → 32 → 64`，Quest 上界摘要张量减为 `1/2` 与 `1/4`，`t_select` 线性降至 `1.65 → 1.29 → 1.12 ms`，累计 H2D 从 `486 → 423 → 369 MiB`；**`bs=32`** 收获最低 TPOT P50（`75.53 ms`）和 P95（`83.56 ms`），是吞吐最优粒度。
2. **中图 (b) 选块机制与全层 Drift 终极对照（Ablation B，16K/32K 12.5%）**：这张图是全课题最有价值的机制证明：
   - **`Dynamic Layer-0`**：H2D 仅有 **`391.5 / 396.0 MiB`（`1.0×`）**、TPOT 仅 `75.4 / 79.7 ms`，但 16K 召回 **`0.0%`**；
   - **`Hybrid Dense First-2`**：H2D 仅放大 **`11.3×` / `18.0×`**（仍远小于全层换盘），16K 召回跳回 **`60.0%`**、TPOT `114.5 / 199.9 ms`；
   - **`Dynamic Per-Layer`**（36 层独立按各自 `(k_min, k_max)` 选 Top-128 块）：**16K Recall 直接飙升至 `83.33%`（100% 追平 Full KV 基线！）**——强有力证明 Quest `(k_min, k_max)` 数学打分毫无问题！但因为在跨层绑定的整块 HBM 池（256/512 槽）中，36 层各自要的不同逻辑块高达上千个，迫使单步内层与层之间互相抢槽覆盖，**导致 H2D 暴涨 `516.9×`（`202.4 GiB`, 16K）/ `779.1×`（`308.5 GiB`, 32K），TPOT 退化至 `1.80s / 5.31s`**。这就为未来**“Per-Layer 独立页槽池 + Per-Layer Quest 选择”**铺平了唯一的演进方向。
3. **右图 (c) 冷读取介质与真实 NVMe 尾延迟（Ablation C，16K）**：
   - 当 RAM 从 `800` 降至 `538` 块（`30%` 容限溢出配置）时，实际稀疏工作集仍被 Tier 1 RAM 吸纳（SSD 命中率 `0.0%`），P99 TPOT 与全 RAM 接近（`87.0 vs 84.8 ms`）；
   - 当 RAM 继续收紧至 `307`（`60%` 溢出）和 `76`（`90%` 溢出）块，在真实 `O_DIRECT` 冷盘模式下，SSD 冷读占比虽仅 `0.5%~1.5%`（`87.75 / 274.50 MiB`），已推动 P95/P99 TPOT 上升至 **`94.7 / 104.1 ms`**（Max `111.7 ms`）与 **`110.2 / 130.8 ms`**（Max `151.5 ms`）；而若换成 `buffered_os_cache`，OS Page Cache 将单步 SSD P99 读取耗时从 **`7.724 ms` 虚低为 `2.834 ms`**，再次验证严格剥离 Page Cache 在本评测中起到了关键保真作用。

---

## 5. 全项目可复现文件索引（M0–M4 交付物总表）

- **源码骨架（`src/tiered_kv/`）**：[config.py](../src/tiered_kv/config.py) | [block_meta.py](../src/tiered_kv/block_meta.py) | [storage_tiers.py](../src/tiered_kv/storage_tiers.py) | [eviction.py](../src/tiered_kv/eviction.py) | [selector.py](../src/tiered_kv/selector.py) | [qwen3_adapter.py](../src/tiered_kv/qwen3_adapter.py) | [engine.py](../src/tiered_kv/engine.py) | [profiler.py](../src/tiered_kv/profiler.py)
- **可视化脚本与全套图表**：[plot_results.py](../scripts/plot_results.py) -> [M0](../results/figures/m0_hardware_and_baselines.png) | [M1](../results/figures/m1_alignment_comparison.png) | [M2](../results/figures/m2_verification_summary.png) | [M3](../results/figures/m3_dynamic_summary.png) | [Exp-1](../results/figures/exp1_quota_and_latency.png) | [Exp-2](../results/figures/exp2_recall_pareto_and_nll.png) | [Exp-3](../results/figures/exp3_prefix_reuse_comparison.png) | [Exp-4](../results/figures/exp4_ablations_summary.png)
