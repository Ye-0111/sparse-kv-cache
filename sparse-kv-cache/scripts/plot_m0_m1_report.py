#!/usr/bin/env python3
"""Generate clean Simplified-Chinese presentation figures for Scheme B (M0 + M1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = (
    Path("/workspace")
    if Path("/workspace/results").exists()
    else Path(__file__).resolve().parent.parent
)


def _configure_cjk_font() -> None:
    """Configure Simplified Chinese sans-serif font across macOS and Linux container."""
    font_dirs = [
        _PROJECT_ROOT / "logs" / "matplotlib",
        Path("/workspace/logs/matplotlib"),
    ]
    chosen_custom: Path | None = None
    for d in font_dirs:
        for name in ("NotoSansCJKsc-Regular.ttf", "NotoSansCJK-Regular.ttc"):
            cand = d / name
            if cand.exists():
                chosen_custom = cand
                break
        if chosen_custom is not None:
            break

    font_candidates: List[str] = []
    if chosen_custom is not None:
        font_manager.fontManager.addfont(str(chosen_custom))
        font_candidates.append(font_manager.FontProperties(fname=str(chosen_custom)).get_name())

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Hiragino Sans GB", "STHeiti", "Heiti TC", "PingFang HK", "Arial Unicode MS"):
        if name in available and name not in font_candidates:
            font_candidates.append(name)
    font_candidates.append("DejaVu Sans")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": font_candidates,
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.6,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _style_ax(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)


def plot_fig1_storage_hierarchy(m0_data: Dict[str, Any], out_path: Path) -> Path:
    """Figure 1: PCIe RAM bandwidth, NVMe SSD read bandwidth, and transfer latency vs 32K decode."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    batches = [1, 8, 16, 32]
    x = np.arange(len(batches))
    batch_labels = ["2.25 MiB\n(1 块)", "18 MiB\n(8 块)", "36 MiB\n(16 块)", "72 MiB\n(32 块)"]

    # (a) Host RAM <-> GPU VRAM bandwidth (PCIe)
    pcie = m0_data["pcie_hbm_ram"]["modes"]
    series_pcie = [
        ("锁页内存 H2D", pcie["pinned_ram"], "h2d", "#1f77b4", "-o", 5),
        ("锁页内存 D2H", pcie["pinned_ram"], "d2h", "#2ca02c", "-s", -11),
        ("普通分页内存 D2H", pcie["pageable_ram"], "d2h", "#ff7f0e", "--v", 4),
        ("普通分页内存 H2D", pcie["pageable_ram"], "h2d", "#d62728", "--^", -10),
    ]
    for label, mode_dict, direction, color, fmt, y_off in series_pcie:
        vals = [float(mode_dict[f"{b}_blocks"][direction]["bandwidth_median_gib_s"]) for b in batches]
        ax1.plot(x, vals, fmt, color=color, linewidth=2.0, markersize=6, label=label)
        ax1.annotate(
            f"{vals[-1]:.2f}",
            xy=(x[-1], vals[-1]),
            xytext=(5, y_off),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(batch_labels)
    ax1.set_xlim(-0.2, 3.48)
    ax1.set_ylim(0, 15.2)
    ax1.set_ylabel("传输带宽 (GiB/s)")
    ax1.set_title("(a) 主机内存与 GPU 显存传输带宽 (PCIe)", pad=8)
    ax1.legend(loc="center", bbox_to_anchor=(0.60, 0.62), frameon=True)
    _style_ax(ax1)

    # (b) NVMe SSD Read Bandwidth
    ssd = m0_data["nvme_ssd"]["modes"]
    series_ssd = [
        ("系统页缓存命中 (Page Cache)", ssd["buffered_os_cache"], "#d62728", "--o", 4),
        ("直接 I/O 冷读 (O_DIRECT)", ssd["o_direct_cold"], "#1f77b4", "-s", 4),
        ("清理页缓存冷读 (fadvise)", ssd["posix_fadvise_cold"], "#2ca02c", "-^", -11),
    ]
    for label, mode_dict, color, fmt, y_off in series_ssd:
        vals = [float(mode_dict[f"{b}_blocks"]["read"]["bandwidth_median_gib_s"]) for b in batches]
        ax2.plot(x, vals, fmt, color=color, linewidth=2.0, markersize=6, label=label)
        ax2.annotate(
            f"{vals[-1]:.2f}",
            xy=(x[-1], vals[-1]),
            xytext=(5, y_off),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(batch_labels)
    ax2.set_xlim(-0.2, 3.48)
    ax2.set_ylim(0, 6.8)
    ax2.set_ylabel("读取带宽 (GiB/s)")
    ax2.set_title("(b) NVMe SSD 读取带宽", pad=8)
    ax2.legend(loc="upper right", frameon=True)
    _style_ax(ax2)

    # (c) Transfer Latency vs 32K Single-Step Decode Time
    tpot_32k = float(
        m0_data["native_qwen3_8b_baselines"]["implementations"]["sdpa_repeat_kv"]["runs"]["32768"][
            "tpot_median_ms"
        ]
    )
    lat_items = [
        ("锁页内存\n1 块", float(pcie["pinned_ram"]["1_blocks"]["h2d"]["latency_median_ms"]), "#2b7bba"),
        ("SSD 直读\n1 块", float(ssd["o_direct_cold"]["1_blocks"]["read"]["latency_median_ms"]), "#17a589"),
        ("锁页内存\n32 块", float(pcie["pinned_ram"]["32_blocks"]["h2d"]["latency_median_ms"]), "#2b7bba"),
        ("SSD 直读\n32 块", float(ssd["o_direct_cold"]["32_blocks"]["read"]["latency_median_ms"]), "#17a589"),
        ("32K 单步解码\n模型计算", tpot_32k, "#7f8c8d"),
    ]
    x3 = np.arange(len(lat_items))
    vals3 = [it[1] for it in lat_items]
    bars3 = ax3.bar(
        x3,
        vals3,
        width=0.56,
        color=[it[2] for it in lat_items],
        edgecolor="#2c3e50",
        linewidth=0.8,
    )
    for bar, v in zip(bars3, vals3):
        lbl = f"{v:.1f} ms" if v >= 100.0 else f"{v:.2f} ms"
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 5.0,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#1b2631",
        )
    ax3.set_xticks(x3)
    ax3.set_xticklabels([it[0] for it in lat_items], fontsize=8.8)
    ax3.set_ylim(0, 290)
    ax3.set_ylabel("耗时 (ms)")
    ax3.set_title("(c) 跨层传输延迟 vs 32K 单步解码耗时", pad=8)
    _style_ax(ax3)

    fig.suptitle(
        "主机内存与 NVMe SSD 传输性能测试（单块 = 16 Tokens KV, 2.25 MiB）",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig2_qwen3_baselines(
    m0_data: Dict[str, Any],
    m1_data: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Figure 2: Qwen3-8B attention baselines (peak VRAM, prefill time, decode TPOT scaling)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    impls = m0_data["native_qwen3_8b_baselines"]["implementations"]
    attn_specs = [
        ("eager", "Eager (标准矩阵乘)", "#8c969e"),
        ("sdpa", "默认 SDPA (回退 Math)", "#e67e22"),
        ("sdpa_repeat_kv", "GQA KV 展开 + FlashAttention", "#2b7bba"),
    ]
    ctx_keys = ["8192", "32768"]
    ctx_labels = ["8K (8192)", "32K (32768)"]
    x = np.arange(len(ctx_keys))
    w = 0.26

    # (a) Peak Allocated VRAM (GiB)
    for idx, (impl_key, label, color) in enumerate(attn_specs):
        offset = (idx - 1) * w
        heights: List[float] = []
        is_oom: List[bool] = []
        for sk in ctx_keys:
            run = impls[impl_key]["runs"][sk]
            if run["status"] == "ok":
                heights.append(float(run["e2e_peak_allocated_mib"]) / 1024.0)
                is_oom.append(False)
            else:
                heights.append(63.984)
                is_oom.append(True)

        bars = ax1.bar(
            x + offset,
            heights,
            width=w,
            color=[("#f5b7b1" if o else color) for o in is_oom],
            edgecolor=[("#c0392b" if o else "#2c3e50") for o in is_oom],
            linewidth=0.9,
            label=label,
        )
        for j, (bar, h, oom) in enumerate(zip(bars, heights, is_oom)):
            cx = bar.get_x() + bar.get_width() / 2.0
            if oom:
                bar.set_hatch("//")
                req_str = "64G" if impl_key == "eager" else "128G"
                y_pos = 49.0 if impl_key == "eager" else 34.0
                ax1.text(
                    cx,
                    y_pos,
                    f"OOM\n({req_str})",
                    ha="center",
                    va="center",
                    fontsize=7.9,
                    fontweight="bold",
                    color="#922b21",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#c0392b", lw=0.9, alpha=0.95),
                    zorder=6,
                )
            else:
                ax1.text(
                    cx,
                    h + 1.2,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1b2631",
                )

    ax1.axhline(63.984, color="#c0392b", linestyle="--", linewidth=1.3, label="单卡显存上限 (64 GiB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctx_labels)
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("峰值显存占用 (GiB)")
    ax1.set_title("(a) 峰值显存占用 (GiB)", pad=8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)
    _style_ax(ax1)

    # (b) Prefill Time (s)
    for idx, (impl_key, label, color) in enumerate(attn_specs):
        offset = (idx - 1) * w
        heights_s: List[float] = []
        is_oom_b: List[bool] = []
        for sk in ctx_keys:
            run = impls[impl_key]["runs"][sk]
            if run["status"] == "ok":
                heights_s.append(float(run["prefill_ms"]) / 1000.0)
                is_oom_b.append(False)
            else:
                heights_s.append(0.0)
                is_oom_b.append(True)

        bars = ax2.bar(
            x + offset,
            heights_s,
            width=w,
            color=color,
            edgecolor="#2c3e50",
            linewidth=0.8,
            label=label,
        )
        for bar, h, oom in zip(bars, heights_s, is_oom_b):
            cx = bar.get_x() + bar.get_width() / 2.0
            if oom:
                ax2.text(
                    cx,
                    0.45,
                    "OOM",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#c0392b",
                )
            else:
                ax2.text(
                    cx,
                    h + 0.25,
                    f"{h:.2f} s",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#1b2631",
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(ctx_labels)
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylim(0, 17.2)
    ax2.set_ylabel("预填充耗时 (秒)")
    ax2.set_title("(b) 预填充耗时 (Prefill, 秒)", pad=8)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)
    _style_ax(ax2)

    # (c) Single-step Decode TPOT & KV Cache Size across Sequence Lengths
    tpot_512 = float(m1_data["cases"]["short_512"]["native_perf"]["tpot"]["median_ms"])
    tpot_8k = float(impls["sdpa_repeat_kv"]["runs"]["8192"]["tpot_median_ms"])
    tpot_32k = float(impls["sdpa_repeat_kv"]["runs"]["32768"]["tpot_median_ms"])
    kv_512_gib = 512 * 144.0 / (1024.0 * 1024.0)
    kv_8k_gib = 8192 * 144.0 / (1024.0 * 1024.0)
    kv_32k_gib = 32768 * 144.0 / (1024.0 * 1024.0)

    x3 = np.arange(3)
    tpots = [tpot_512, tpot_8k, tpot_32k]
    x3_labels = [
        f"512\n(KV: {kv_512_gib:.2f} GiB)",
        f"8K\n(KV: {kv_8k_gib:.2f} GiB)",
        f"32K\n(KV: {kv_32k_gib:.2f} GiB)",
    ]
    bars3 = ax3.bar(x3, tpots, width=0.50, color="#2b7bba", edgecolor="#144870", linewidth=1.0)
    top_labels = [
        f"{tpot_512:.1f} ms",
        f"{tpot_8k:.1f} ms",
        f"{tpot_32k:.1f} ms ({tpot_32k / tpot_8k:.1f}×)",
    ]
    for bar, lbl in zip(bars3, top_labels):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 5.0,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#144870",
        )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(x3_labels, fontsize=8.9)
    ax3.set_xlim(-0.55, 2.55)
    ax3.set_ylim(0, 295)
    ax3.set_ylabel("单步解码延迟 TPOT (ms)")
    ax3.set_title("(c) 不同序列长度下的单步解码延迟与 KV 显存", pad=8)
    _style_ax(ax3)

    fig.suptitle(
        "海光 DCU (64 GiB HBM) 上 Qwen3-8B 注意力算子基线与长序列瓶颈",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig3_paged_kv_validation(m1_data: Dict[str, Any], out_path: Path) -> Path:
    """Figure 3: Paged KV Cache prototype parity, TPOT overhead, and net KV memory."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    cases = m1_data["cases"]
    case_order = ["short_505_partial_tail", "short_512", "long_8k"]
    case_labels = ["505\n(非整块长度)", "512\n(整块对齐)", "8192\n(8K 长序列)"]
    x = np.arange(len(case_order))
    w = 0.34
    native_color = "#8c969e"
    proto_color = "#2b7bba"
    proto_light = "#85c1e9"

    # (a) 8K step-by-step logits error check
    rows_8k = cases["long_8k"]["per_step"]
    steps = np.array([int(r["step"]) for r in rows_8k], dtype=np.int32)
    margins = np.array([float(r["native_top1_top2_margin"]) for r in rows_8k], dtype=np.float64)
    diffs = np.array([float(r["max_abs_diff"]) for r in rows_8k], dtype=np.float64)

    ax1.axhline(0.0, color="#cccccc", linewidth=0.8, zorder=1)
    ax1.fill_between(steps, 0.0, margins, color=proto_color, alpha=0.10, zorder=2)
    ax1.plot(
        steps,
        margins,
        "-",
        color=proto_color,
        linewidth=1.5,
        zorder=3,
        label="原生 Top-1 与 Top-2 Logits 差值",
    )
    ax1.plot(
        steps,
        diffs,
        "-s",
        color="#d62728",
        markersize=2.8,
        markevery=4,
        linewidth=2.0,
        zorder=4,
        label="分页原型 Logits 最大绝对误差 (0.0)",
    )
    ax1.text(
        0.50,
        0.79,
        "505 / 512 / 8K 三组共 195/195 Token 一致",
        transform=ax1.transAxes,
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#145a14",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#2ca02c", lw=0.9),
    )
    ax1.set_xlim(-1.5, 65.5)
    ax1.set_ylim(-2.0, 29.5)
    ax1.set_xticks([0, 16, 32, 48, 64])
    ax1.set_xlabel("解码步骤 (0 ~ 64)")
    ax1.set_ylabel("Logits 差值 / 误差")
    ax1.set_title("(a) 8K 序列逐步解码 Logits 误差校验", pad=8)
    ax1.legend(loc="upper center", fontsize=8.1, frameon=True)
    _style_ax(ax1)

    # (b) Decode TPOT (ms): Median bar + P95 whisker
    nat_tp = [float(cases[k]["native_perf"]["tpot"]["median_ms"]) for k in case_order]
    pro_tp = [float(cases[k]["proto_perf"]["tpot"]["median_ms"]) for k in case_order]
    nat_p95 = [float(cases[k]["native_perf"]["tpot"]["p95_ms"]) for k in case_order]
    pro_p95 = [float(cases[k]["proto_perf"]["tpot"]["p95_ms"]) for k in case_order]

    b2_0 = ax2.bar(
        x - 0.19,
        nat_tp,
        width=w,
        color=native_color,
        edgecolor="#2c3e50",
        linewidth=0.8,
        label="连续 KV Cache (HF 原生)",
    )
    b2_1 = ax2.bar(
        x + 0.19,
        pro_tp,
        width=w,
        color=proto_color,
        edgecolor="#144870",
        linewidth=1.1,
        label="分页 KV Cache (本文原型)",
    )
    ax2.errorbar(
        x - 0.19,
        nat_tp,
        yerr=[np.zeros(len(x)), np.maximum(0.0, np.array(nat_p95) - np.array(nat_tp))],
        fmt="none",
        ecolor="#222222",
        capsize=4,
        linewidth=1.2,
    )
    ax2.errorbar(
        x + 0.19,
        pro_tp,
        yerr=[np.zeros(len(x)), np.maximum(0.0, np.array(pro_p95) - np.array(pro_tp))],
        fmt="none",
        ecolor="#0b3c5d",
        capsize=4,
        linewidth=1.2,
    )
    for bar, m, p95 in zip(b2_0, nat_tp, nat_p95):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            p95 + 2.0,
            f"{m:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#444444",
        )
    for bar, m, p95 in zip(b2_1, pro_tp, pro_p95):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            p95 + 2.0,
            f"{m:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#144870",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(case_labels)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("单步解码延迟 TPOT (ms)")
    ax2.set_title("(b) 单步解码延迟对比 (TPOT, ms)", pad=8)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)
    _style_ax(ax2)

    # (c) Net Decode Memory Breakdown excluding model weights (15624.61 MiB)
    k0 = case_order[0]
    weights_mib = float(cases[k0]["proto_perf"]["engine_init_allocated_mib"]) - float(
        cases[k0]["proto_perf"]["hbm_pool_mib"]
    )
    nat_net = [float(cases[k]["native_perf"]["decode_peak_allocated_mib"]) - weights_mib for k in case_order]
    pro_pool = [float(cases[k]["proto_perf"]["hbm_pool_mib"]) for k in case_order]
    pro_total = [float(cases[k]["proto_perf"]["decode_peak_allocated_mib"]) - weights_mib for k in case_order]
    pro_buf = [max(0.0, tot - pool) for tot, pool in zip(pro_total, pro_pool)]

    b3_0 = ax3.bar(
        x - 0.19,
        nat_net,
        width=w,
        color=native_color,
        edgecolor="#2c3e50",
        linewidth=0.8,
        label="连续 KV Cache (HF 原生)",
    )
    ax3.bar(
        x + 0.19,
        pro_pool,
        width=w,
        color=proto_color,
        edgecolor="#144870",
        linewidth=1.1,
        label="分页 KV Cache (预分配块池)",
    )
    b3_buf = ax3.bar(
        x + 0.19,
        pro_buf,
        bottom=pro_pool,
        width=w,
        color=proto_light,
        edgecolor="#144870",
        linewidth=1.1,
        label="拼接与临时缓冲",
    )
    for bar, v in zip(b3_0, nat_net):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 25.0,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#444444",
        )
    for bar, tot in zip(b3_buf, pro_total):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            tot + 25.0,
            f"{tot:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#144870",
        )
    ax3.set_xticks(x)
    ax3.set_xticklabels(case_labels)
    ax3.set_xlim(-0.55, 2.55)
    ax3.set_ylim(0, 1650)
    ax3.set_ylabel("扣除模型权重后的净显存 (MiB)")
    ax3.set_title("(c) 扣除模型权重后的解码净显存 (MiB)", pad=8)
    ax3.legend(loc="upper left", fontsize=8.0, frameon=True)
    _style_ax(ax3)

    fig.suptitle(
        "分页 KV Cache 原型与 HuggingFace 原生推理对齐及开销对比",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig4_m2_offload_memory_speed(
    m2_data: Dict[str, Any],
    m1_data: Dict[str, Any],
    out_path: Path,
) -> Path:
    """Figure 4 (M2-1): Stage-wise net VRAM drop, 8K net memory reduction, and TPOT distribution."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    gates = m2_data["gates"]
    gate_specs = [
        ("gate1_8k_skip_blocks", "场景1\n8K 滑窗"),
        ("gate2_partial_tail_cross_boundaries", "场景2\n2K 非整块"),
        ("gate3_constrained_hbm_slot_reuse", "场景3\n8K 满池替换"),
        ("gate4_cold_ssd_and_ram_swapback", "场景4\n4K 三级换入"),
    ]
    gate_keys = [gk for gk, _ in gate_specs]
    gate_labels = [lbl for _, lbl in gate_specs]

    m1_weights = float(
        m1_data["cases"]["short_505_partial_tail"]["proto_perf"]["engine_init_allocated_mib"]
    ) - float(m1_data["cases"]["short_505_partial_tail"]["proto_perf"]["hbm_pool_mib"])
    m1_8k_net = (
        float(m1_data["cases"]["long_8k"]["proto_perf"]["decode_peak_allocated_mib"]) - m1_weights
    )
    m1_8k_tpot = float(m1_data["cases"]["long_8k"]["proto_perf"]["tpot"]["median_ms"])

    bases = [
        float(gates[gk]["profiler"]["memory_mib"]["init_allocated_mib"])
        - float(gates[gk]["pool_mib"]["hbm_pool_mib"])
        for gk in gate_keys
    ]
    pf_pk = [
        float(gates[gk]["profiler"]["memory_mib"]["prefill_peak_allocated_mib"]) - b
        for gk, b in zip(gate_keys, bases)
    ]
    post_pf = [
        float(gates[gk]["profiler"]["memory_mib"]["post_prefill_allocated_mib"]) - b
        for gk, b in zip(gate_keys, bases)
    ]
    dec_pk = [
        float(gates[gk]["profiler"]["memory_mib"]["decode_peak_allocated_mib"]) - b
        for gk, b in zip(gate_keys, bases)
    ]

    # (a) Stage-wise net VRAM (Prefill peak -> Post-prefill -> Post-offload decode peak)
    x1 = np.arange(len(gate_keys))
    w1 = 0.25
    bars_a0 = ax1.bar(
        x1 - 0.26, pf_pk, width=w1, color="#e15759", edgecolor="#7f1d1d", linewidth=0.8, label="预填充峰值"
    )
    bars_a1 = ax1.bar(
        x1, post_pf, width=w1, color="#f28e2b", edgecolor="#9c4200", linewidth=0.8, label="卸载前 KV 显存"
    )
    bars_a2 = ax1.bar(
        x1 + 0.26, dec_pk, width=w1, color="#2b7bba", edgecolor="#144870", linewidth=1.0, label="卸载后解码峰值"
    )
    for bars, col, y_off in (
        (bars_a0, "#922b21", 35.0),
        (bars_a1, "#9c4200", 35.0),
        (bars_a2, "#144870", 35.0),
    ):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + y_off,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=col,
            )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(gate_labels, fontsize=8.8)
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(0, 3250)
    ax1.set_ylabel("扣除模型权重后的净显存 (MiB)")
    ax1.set_title("(a) 推理各阶段净显存变化 (MiB)", pad=8)
    ax1.legend(loc="upper center", ncol=3, fontsize=8.0, frameon=True)
    _style_ax(ax1)

    # (b) 8K steady-state decode net VRAM comparison
    g1_net = dec_pk[0]
    g3_net = dec_pk[2]
    x2 = np.arange(3)
    labels_b = [
        "全量分页 KV\n(无卸载)",
        "三级缓存原型\n(场景1: 常规滑窗)",
        "三级缓存原型\n(场景3: 满池替换)",
    ]
    vals_b = [m1_8k_net, g1_net, g3_net]
    cols_b = ["#8c969e", "#2ca02c", "#2b7bba"]
    edges_b = ["#2c3e50", "#145a14", "#144870"]
    bars_b = ax2.bar(x2, vals_b, width=0.50, color=cols_b, edgecolor=edges_b, linewidth=1.0)
    top_b = [
        f"{m1_8k_net:.0f} MiB",
        f"{g1_net:.0f} MiB (-{(1.0 - g1_net / m1_8k_net) * 100:.1f}%)",
        f"{g3_net:.0f} MiB (-{(1.0 - g3_net / m1_8k_net) * 100:.1f}%)",
    ]
    tcols_b = ["#444444", "#145a14", "#144870"]
    for bar, txt, tc in zip(bars_b, top_b, tcols_b):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 28.0,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color=tc,
        )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_b, fontsize=8.8)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 1680)
    ax2.set_ylabel("扣除模型权重后的净显存 (MiB)")
    ax2.set_title("(b) 8K 序列解码稳态净显存对比 (MiB)", pad=8)
    _style_ax(ax2)

    # (c) Decode TPOT median, P95, Max across 4 scenarios
    t_med = [float(gates[gk]["tpot"]["median_ms"]) for gk in gate_keys]
    t_p95 = [float(gates[gk]["tpot"]["p95_ms"]) for gk in gate_keys]
    t_max = [float(gates[gk]["tpot"]["max_ms"]) for gk in gate_keys]

    bars_c = ax3.bar(
        x1, t_med, width=0.46, color="#2b7bba", edgecolor="#144870", linewidth=1.1, label="中位数 (TPOT)"
    )
    for idx in range(len(gate_keys)):
        ax3.plot([x1[idx], x1[idx]], [t_med[idx], t_max[idx]], color="#333333", linewidth=1.4, zorder=3)
    ax3.plot(
        x1,
        t_p95,
        linestyle="None",
        marker="o",
        markersize=6.4,
        color="#f28e2b",
        markeredgecolor="#9c4200",
        markeredgewidth=0.9,
        zorder=4,
        label="P95 尾延迟",
    )
    ax3.plot(
        x1,
        t_max,
        linestyle="None",
        marker="D",
        markersize=6.2,
        color="#d62728",
        markeredgecolor="#7f1d1d",
        markeredgewidth=0.9,
        zorder=5,
        label="最大值 (Max)",
    )
    ax3.axhline(
        m1_8k_tpot,
        color="#666666",
        linestyle="--",
        linewidth=1.3,
        label=f"8K 全量分页基线 ({m1_8k_tpot:.1f} ms)",
    )
    for bar, mv, xv in zip(bars_c, t_med, t_max):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax3.text(cx, mv * 0.48, f"{mv:.1f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white")
        ax3.text(cx, xv + 3.0, f"{xv:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#922b21")

    ax3.set_xticks(x1)
    ax3.set_xticklabels(gate_labels, fontsize=8.8)
    ax3.set_xlim(-0.55, 3.55)
    ax3.set_ylim(0, 148)
    ax3.set_ylabel("单步解码延迟 TPOT (ms)")
    ax3.set_title("(c) 单步解码延迟与尾延迟分布 (TPOT, ms)", pad=8)
    ax3.legend(loc="upper left", ncol=2, fontsize=7.9, frameon=True)
    _style_ax(ax3)

    fig.suptitle(
        "三级 KV Cache 原型显存卸载效果与解码延迟对比（四组测试 228/228 Token 零误差）",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig5_m2_tier_migration_and_io(m2_data: Dict[str, Any], out_path: Path) -> Path:
    """Figure 5 (M2-2): Cross-tier offload traffic, Gate 4 swapback timeline, and step latency breakdown."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    gates = m2_data["gates"]
    gate_specs = [
        ("gate1_8k_skip_blocks", "场景1\n8K 滑窗"),
        ("gate2_partial_tail_cross_boundaries", "场景2\n2K 非整块"),
        ("gate3_constrained_hbm_slot_reuse", "场景3\n8K 满池替换"),
        ("gate4_cold_ssd_and_ram_swapback", "场景4\n4K 三级换入"),
    ]
    gate_keys = [gk for gk, _ in gate_specs]
    gate_labels = [lbl for _, lbl in gate_specs]

    # (a) Cross-tier offload & SSD spill traffic (MiB)
    x1 = np.arange(len(gate_keys))
    w1 = 0.34
    d2h_vals = [float(gates[gk]["profiler"]["traffic"]["d2h_mib"]) for gk in gate_keys]
    ssd_vals = [float(gates[gk]["profiler"]["traffic"]["ram_to_ssd_mib"]) for gk in gate_keys]

    b_d2h = ax1.bar(
        x1 - 0.19,
        d2h_vals,
        width=w1,
        color="#2b7bba",
        edgecolor="#144870",
        linewidth=1.0,
        label="显存至锁页内存 (D2H)",
    )
    b_ssd = ax1.bar(
        x1 + 0.19,
        ssd_vals,
        width=w1,
        color="#f28e2b",
        edgecolor="#9c4200",
        linewidth=1.0,
        label="锁页内存至 SSD (O_DIRECT)",
    )
    for bar, v in zip(b_d2h, d2h_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 20.0,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#144870",
        )
    for bar, v in zip(b_ssd, ssd_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 20.0,
            f"{v:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#9c4200" if v > 0 else "#7f8c8d",
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(gate_labels, fontsize=8.8)
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(0, 1320)
    ax1.set_ylabel("搬运数据量 (MiB)")
    ax1.set_title("(a) 跨层卸载与落盘数据量 (MiB)", pad=8)
    ax1.legend(loc="upper right", fontsize=8.1, frameon=True)
    _style_ax(ax1)

    # (b) Gate 4 decode-phase cross-tier block swap-in timeline
    g4 = gates["gate4_cold_ssd_and_ram_swapback"]
    events = g4["profiler"]["hbm_slot_reuse_events_sample"]
    steps_tail: Dict[int, int] = {}
    steps_ram: Dict[int, int] = {}
    steps_ssd: Dict[int, int] = {}
    for ev in events:
        st = int(ev["step"])
        rs = ev["new_reason"]
        if rs == "new_tail":
            steps_tail[st] = steps_tail.get(st, 0) + 1
        elif rs == "promote_ram":
            steps_ram[st] = steps_ram.get(st, 0) + 1
        elif rs == "promote_ssd":
            steps_ssd[st] = steps_ssd.get(st, 0) + 1

    bw = 1.3
    if steps_tail:
        ax2.bar(
            list(steps_tail.keys()),
            list(steps_tail.values()),
            width=bw,
            color="#8c969e",
            edgecolor="#2c3e50",
            linewidth=0.8,
            label=f"新块分配 ({sum(steps_tail.values())} 块)",
        )
    if steps_ram:
        ax2.bar(
            list(steps_ram.keys()),
            list(steps_ram.values()),
            width=bw,
            color="#2ca02c",
            edgecolor="#145a14",
            linewidth=1.0,
            label=f"锁页内存换入 ({sum(steps_ram.values())} 块)",
        )
    if steps_ssd:
        ax2.bar(
            list(steps_ssd.keys()),
            list(steps_ssd.values()),
            width=bw,
            color="#8e44ad",
            edgecolor="#4a235a",
            linewidth=1.0,
            label=f"SSD 直读换入 ({sum(steps_ssd.values())} 块)",
        )

    swap_notes = [
        (11, steps_ram.get(11, 0), "#145a14"),
        (19, steps_ssd.get(19, 0), "#4a235a"),
        (27, steps_ssd.get(27, 0), "#4a235a"),
        (37, steps_ram.get(37, 0), "#145a14"),
    ]
    for sx, sy, scol in swap_notes:
        if sy > 0:
            ax2.text(
                sx,
                sy + 0.22,
                f"{sy} 块",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=scol,
            )

    ax2.set_xlim(-1.0, 50.0)
    ax2.set_ylim(0, 10.8)
    ax2.set_xticks([0, 8, 16, 24, 32, 40, 48])
    ax2.set_xlabel("解码步骤 (1 ~ 48)")
    ax2.set_ylabel("单步换入 / 分配块数")
    ax2.set_title("(b) 场景4 解码期跨层块换入时间线", pad=8)
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True)
    _style_ax(ax2)

    # (c) Gate 4 single-step latency breakdown: routine median vs 8-block SSD burst P99
    lat = g4["profiler"]["latency_ms"]
    med_fwd = float(lat["t_model_forward"]["median_ms"])
    med_tot = float(lat["t_step_total"]["median_ms"])
    med_sched = max(0.0, med_tot - med_fwd)

    p99_fwd = float(lat["t_model_forward"]["p99_ms"])
    p99_evict = float(lat["t_evict_d2h"]["p99_ms"])
    p99_ssd = float(lat["t_fetch_ssd_to_ram"]["p99_ms"])
    p99_h2d = float(lat["t_fetch_ram_to_hbm"]["p99_ms"])
    p99_tot = float(lat["t_step_total"]["p99_ms"])
    p99_sched = max(0.0, p99_tot - (p99_fwd + p99_evict + p99_ssd + p99_h2d))
    p99_io = p99_evict + p99_ssd + p99_h2d

    x3 = np.arange(2)
    w3 = 0.44
    comp_specs = [
        ("模型前向计算", [med_fwd, p99_fwd], "#2b7bba", "#144870"),
        ("驱逐写回 (D2H/落盘)", [0.0, p99_evict], "#f28e2b", "#9c4200"),
        ("SSD 直读 (O_DIRECT)", [0.0, p99_ssd], "#8e44ad", "#4a235a"),
        ("内存拷贝至显存 (H2D)", [0.0, p99_h2d], "#2ca02c", "#145a14"),
        ("调度开销", [med_sched, p99_sched], "#b0bec5", "#546e7a"),
    ]
    bottoms = np.zeros(2, dtype=np.float64)
    for clabel, cvals, ccol, cedg in comp_specs:
        arr = np.asarray(cvals, dtype=np.float64)
        ax3.bar(
            x3,
            arr,
            bottom=bottoms,
            width=w3,
            color=ccol,
            edgecolor=cedg,
            linewidth=0.8,
            label=clabel,
        )
        bottoms += arr

    ax3.text(
        0,
        med_tot + 2.5,
        f"{med_tot:.1f} ms",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#144870",
    )
    ax3.text(
        1,
        p99_tot + 2.5,
        f"{p99_tot:.1f} ms\n(+{p99_io:.1f} ms I/O)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#4a235a",
    )

    ax3.set_xticks(x3)
    ax3.set_xticklabels(["常规解码步\n(中位数)", "8块 SSD 突发步\n(P99)"], fontsize=9.0)
    ax3.set_xlim(-0.55, 1.55)
    ax3.set_ylim(0, 162)
    ax3.set_ylabel("单步耗时 (ms)")
    ax3.set_title("(c) 场景4 单步耗时构成：常规步 vs 突发步", pad=8)
    ax3.legend(loc="upper left", fontsize=7.9, frameon=True)
    _style_ax(ax3)

    fig.suptitle(
        "跨层级 KV 块迁移流量与三级存储（显存 / 锁页内存 / NVMe SSD）换入耗时拆解",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    _configure_cjk_font()
    results_dir = _PROJECT_ROOT / "results"
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    m0_data = json.loads((results_dir / "m0_microbench.json").read_text(encoding="utf-8"))
    m1_data = json.loads((results_dir / "m1_alignment.json").read_text(encoding="utf-8"))
    m2_data = json.loads((results_dir / "m2_verification.json").read_text(encoding="utf-8"))

    p1 = plot_fig1_storage_hierarchy(
        m0_data, figures_dir / "report_fig1_m0_storage_hierarchy.png"
    )
    p2 = plot_fig2_qwen3_baselines(
        m0_data, m1_data, figures_dir / "report_fig2_m0_qwen3_baselines.png"
    )
    p3 = plot_fig3_paged_kv_validation(
        m1_data, figures_dir / "report_fig3_m1_paged_kv_validation.png"
    )
    p4 = plot_fig4_m2_offload_memory_speed(
        m2_data, m1_data, figures_dir / "report_fig4_m2_offload_memory_speed.png"
    )
    p5 = plot_fig5_m2_tier_migration_and_io(
        m2_data, figures_dir / "report_fig5_m2_tier_migration_and_io.png"
    )
    print(f"Generated:\n  {p1}\n  {p2}\n  {p3}\n  {p4}\n  {p5}")


if __name__ == "__main__":
    main()
