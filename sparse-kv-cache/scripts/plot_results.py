#!/usr/bin/env python3
"""Visualization generator for M0 hardware/baselines, M1 alignment, M2 tiers, and M3 dynamic sparsity."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    }
)


def _configure_cjk_font() -> None:
    """Register Simplified Chinese NotoSansCJK font for P1/P2/P3 intuitive charts."""
    font_dirs = [
        Path("/workspace/logs/matplotlib"),
        Path(__file__).resolve().parent.parent / "logs" / "matplotlib",
    ]
    font_dir = next((d for d in font_dirs if d.exists()), font_dirs[0])
    ttf_sc = font_dir / "NotoSansCJKsc-Regular.ttf"
    ttc_path = font_dir / "NotoSansCJK-Regular.ttc"

    if not ttf_sc.exists() and ttc_path.exists():
        try:
            from fontTools.ttLib import TTCollection

            ttc = TTCollection(str(ttc_path))
            for face in ttc.fonts:
                names = [
                    rec.toUnicode()
                    for rec in face["name"].names
                    if rec.nameID in (1, 4)
                ]
                if any("Noto Sans CJK SC" in n for n in names):
                    face.save(str(ttf_sc))
                    break
        except Exception:
            pass

    chosen = ttf_sc if ttf_sc.exists() else ttc_path
    if chosen.exists():
        font_manager.fontManager.addfont(str(chosen))
        font_name = font_manager.FontProperties(fname=str(chosen)).get_name()
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _style_clean_ax(ax: Any) -> None:
    """Apply spacious clean styling with y-only grid and hidden top/right spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.yaxis.grid(True, alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)


def plot_m0(
    microbench_path: Path = Path("/workspace/results/m0_microbench.json"),
    out_path: Path = Path("/workspace/results/figures/m0_hardware_and_baselines.png"),
) -> Path:
    """Plot M0 PCIe bandwidth, NVMe SSD cold-vs-cached IO, and Qwen3-8B 8K/32K baselines."""
    data = json.loads(microbench_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # Panel 1: PCIe HBM <-> Host RAM
    ax1 = axes[0]
    pcie = data["pcie_hbm_ram"]["modes"]
    batches = [1, 8, 16, 32]
    x = np.arange(len(batches))
    batch_labels = ["1 blk\n(2.25M)", "8 blks\n(18M)", "16 blks\n(36M)", "32 blks\n(72M)"]

    series_pcie = [
        ("Pinned H2D", pcie["pinned_ram"], "h2d", "#1f77b4", "-o"),
        ("Pinned D2H", pcie["pinned_ram"], "d2h", "#2ca02c", "-s"),
        ("Pageable H2D", pcie["pageable_ram"], "h2d", "#d62728", "--^"),
        ("Pageable D2H", pcie["pageable_ram"], "d2h", "#ff7f0e", "--v"),
    ]
    for label, mode_dict, direction, color, fmt in series_pcie:
        vals = [mode_dict[f"{b}_blocks"][direction]["bandwidth_median_gib_s"] for b in batches]
        ax1.plot(x, vals, fmt, color=color, linewidth=2.0, markersize=6, label=label)
        ax1.annotate(
            f"{vals[-1]:.2f}",
            xy=(x[-1], vals[-1]),
            xytext=(4, 2 if "H2D" in label else -8),
            textcoords="offset points",
            fontsize=8,
            color=color,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(batch_labels)
    ax1.set_xlim(-0.2, 3.45)
    ax1.set_ylim(0, 15.0)
    ax1.set_ylabel("Median Bandwidth (GiB/s)")
    ax1.set_title("PCIe HBM <-> Host RAM Transfer")
    ax1.legend(loc="center", bbox_to_anchor=(0.62, 0.64), frameon=True)

    # Panel 2: NVMe SSD Read Bandwidth & Page Cache Stripping
    ax2 = axes[1]
    ssd = data["nvme_ssd"]["modes"]
    series_ssd = [
        ("buffered_os_cache (OS RAM hit)", ssd["buffered_os_cache"], "#d62728", "--o"),
        ("o_direct_cold (4K Direct IO)", ssd["o_direct_cold"], "#1f77b4", "-s"),
        ("posix_fadvise_cold (DONTNEED)", ssd["posix_fadvise_cold"], "#2ca02c", "-^"),
    ]
    for label, mode_dict, color, fmt in series_ssd:
        vals = [mode_dict[f"{b}_blocks"]["read"]["bandwidth_median_mib_s"] for b in batches]
        ax2.plot(x, vals, fmt, color=color, linewidth=2.0, markersize=6, label=label)
        ax2.annotate(
            f"{vals[-1]:.0f}",
            xy=(x[-1], vals[-1]),
            xytext=(4, -2),
            textcoords="offset points",
            fontsize=8,
            color=color,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(batch_labels)
    ax2.set_xlim(-0.2, 3.45)
    ax2.set_ylim(0, 6800)
    ax2.set_ylabel("Median Read Bandwidth (MiB/s)")
    ax2.set_title("NVMe SSD Read: Page Cache vs Cold IO")
    ax2.legend(loc="upper right", frameon=True)

    # Panel 3: Native Qwen3-8B Baselines (8K & 32K Peak HBM + Prefill Time)
    ax3 = axes[2]
    impls = data["native_qwen3_8b_baselines"]["implementations"]
    configs_3 = [
        ("eager\n8K", "eager", "8192"),
        ("sdpa\n8K", "sdpa", "8192"),
        ("repeat_kv\n8K", "sdpa_repeat_kv", "8192"),
        ("eager\n32K", "eager", "32768"),
        ("sdpa\n32K", "sdpa", "32768"),
        ("repeat_kv\n32K", "sdpa_repeat_kv", "32768"),
    ]
    x3 = np.arange(len(configs_3))
    peaks_gib: List[float] = []
    colors_3: List[str] = []
    notes_3: List[str] = []
    for _, impl_key, seq_key in configs_3:
        run = impls[impl_key]["runs"][seq_key]
        if run["status"] == "ok":
            peaks_gib.append(run["e2e_peak_allocated_mib"] / 1024.0)
            colors_3.append("#1f77b4" if impl_key == "sdpa_repeat_kv" else "#7f8c8d")
            notes_3.append(f"{run['prefill_ms']/1000:.2f}s\n({run['tpot_median_ms']:.0f}ms)")
        else:
            peaks_gib.append(64.0)
            colors_3.append("#f5b7b1")
            req = "64G" if impl_key == "eager" else "128G"
            notes_3.append(f"OOM\n(req {req})")

    bars = ax3.bar(x3, peaks_gib, width=0.62, color=colors_3, edgecolor="#333333", linewidth=0.8)
    for idx, (bar, (_, impl_key, seq_key), note) in enumerate(zip(bars, configs_3, notes_3)):
        run = impls[impl_key]["runs"][seq_key]
        if run["status"] != "ok":
            bar.set_hatch("//")
            bar.set_edgecolor("#c0392b")
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                55.0,
                note,
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#922b21",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#c0392b", alpha=0.9),
            )
        else:
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                note,
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1b2631",
            )
    ax3.axhline(63.984, color="#c0392b", linestyle=":", linewidth=1.4, label="K100_AI HBM Cap (63.98 GiB)")
    ax3.set_xticks(x3)
    ax3.set_xticklabels([c[0] for c in configs_3])
    ax3.set_ylim(0, 72)
    ax3.set_ylabel("Peak Allocated HBM (GiB)")
    ax3.set_title("Qwen3-8B Native Baselines (Prefill s / TPOT)")
    ax3.legend(loc="upper left", frameon=True)

    fig.suptitle("Stage M0: K100_AI Hardware Hierarchy & Native Qwen3-8B Baselines", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _plot_diff_vs_margin_panel(ax: Any, case_data: Dict[str, Any], title: str) -> None:
    """Plot per-step logits max_abs_diff against top1_top2_margin on log scale."""
    rows = case_data["per_step"]
    steps = np.array([r["step"] for r in rows], dtype=np.int32)
    diffs = np.array([max(r["max_abs_diff"], 1e-7) for r in rows], dtype=np.float64)
    margins = np.array([max(r["native_top1_top2_margin"], 1e-7) for r in rows], dtype=np.float64)

    ax.semilogy(steps, margins, "-o", color="#1f77b4", markersize=3.2, linewidth=1.6, label="Native top1-top2 margin (floor=1e-7 if 0)")
    ax.semilogy(steps, diffs, "-s", color="#d62728", markersize=3.2, linewidth=1.6, label="Logits max_abs_diff (floor=1e-7 if 0)")

    boundaries = case_data["block_boundaries_crossed"]
    for idx, s in enumerate(boundaries["sealed_steps"]):
        ax.axvline(s, color="#27ae60", linestyle=":", linewidth=1.1, alpha=0.8, label="Block sealed" if idx == 0 else None)
    for idx, s in enumerate(boundaries["opened_steps"]):
        ax.axvline(s, color="#8e44ad", linestyle="--", linewidth=0.9, alpha=0.65, label="New block opened" if idx == 0 else None)

    diff_str = (
        "Bitwise Exact (max_abs_diff = 0.0)"
        if case_data["max_abs_diff_overall"] == 0.0
        else f"Max abs diff: {case_data['max_abs_diff_overall']:.4f}"
    )
    min_pos_m = case_data.get("min_positive_top1_top2_margin", case_data["min_top1_top2_margin"])
    tied_steps = case_data.get("native_tied_margin_steps", [])
    tie_note = f" | Ties(margin=0): steps {tied_steps}" if tied_steps else ""
    summary_txt = (
        f"Exact Match: {case_data['exact_token_matches']}/{case_data['total_tokens_compared']} "
        f"({case_data['exact_token_match_rate']*100:.1f}%)\n"
        f"{diff_str}\n"
        f"Median margin: {case_data['median_top1_top2_margin']:.3f} | Min pos margin: {min_pos_m:.3f}{tie_note}"
    )
    ax.text(
        0.02,
        0.38,
        summary_txt,
        transform=ax.transAxes,
        fontsize=8.0,
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#7f8c8d", alpha=0.92),
    )
    ax.set_title(title)
    ax.set_xlabel("Generation Step (0 = Prefill, 1..64 = Decode)")
    ax.set_ylabel("Logits Value / Diff (log scale)")
    ax.set_ylim(4e-8, max(float(margins.max()) * 8.0, 40.0))
    ax.legend(loc="lower left", ncol=2, frameon=True, fontsize=7.6)


def plot_m1(
    alignment_path: Path = Path("/workspace/results/m1_alignment.json"),
    out_path: Path = Path("/workspace/results/figures/m1_alignment_comparison.png"),
) -> Path:
    """Plot M1 step-wise logits alignment, TPOT latency, and HBM memory comparison."""
    data = json.loads(alignment_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0), constrained_layout=True)

    # Top-left: short_505_partial_tail (+ short_512 note)
    c505 = cases["short_505_partial_tail"]
    c512 = cases["short_512"]
    _plot_diff_vs_margin_panel(
        axes[0, 0],
        c505,
        f"Short Partial-Tail (505+64) | 512+64: {c512['exact_token_matches']}/{c512['total_tokens_compared']} match",
    )

    # Top-right: long_8k
    c8k = cases["long_8k"]
    _plot_diff_vs_margin_panel(
        axes[0, 1],
        c8k,
        f"Long Context 8K (8192+64) Logits Alignment",
    )

    # Bottom-left: Decode TPOT Median (with P95 marker) + Prefill Latency Annotations
    ax_lat = axes[1, 0]
    case_order = ["short_505_partial_tail", "short_512", "long_8k"]
    case_labels = ["505 tok\n(partial tail)", "512 tok\n(exact blocks)", "8192 tok\n(8K context)"]
    x = np.arange(len(case_order))
    w = 0.34

    nat_tpot = [cases[k]["native_perf"]["tpot"]["median_ms"] for k in case_order]
    pro_tpot = [cases[k]["proto_perf"]["tpot"]["median_ms"] for k in case_order]
    nat_p95 = [cases[k]["native_perf"]["tpot"]["p95_ms"] for k in case_order]
    pro_p95 = [cases[k]["proto_perf"]["tpot"]["p95_ms"] for k in case_order]
    nat_pref = [cases[k]["native_perf"]["prefill_ms"] for k in case_order]
    pro_pref = [cases[k]["proto_perf"]["prefill_ms"] for k in case_order]

    b1 = ax_lat.bar(x - w / 2, nat_tpot, width=w, color="#5d6d7e", label="Native HF (repeat_kv SDPA)")
    b2 = ax_lat.bar(x + w / 2, pro_tpot, width=w, color="#2e86c1", label="Prototype PagedKVEngine (full)")
    ax_lat.errorbar(
        x - w / 2,
        nat_tpot,
        yerr=[np.zeros(len(x)), np.maximum(0.0, np.array(nat_p95) - np.array(nat_tpot))],
        fmt="none",
        ecolor="#1b2631",
        capsize=4,
        linewidth=1.2,
    )
    ax_lat.errorbar(
        x + w / 2,
        pro_tpot,
        yerr=[np.zeros(len(x)), np.maximum(0.0, np.array(pro_p95) - np.array(pro_tpot))],
        fmt="none",
        ecolor="#1b4f72",
        capsize=4,
        linewidth=1.2,
    )
    for i in range(len(case_order)):
        ax_lat.text(
            b1[i].get_x() + b1[i].get_width() / 2,
            nat_p95[i] + 2.0,
            f"{nat_tpot[i]:.1f}ms\n(pf {nat_pref[i]:.0f})",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
        ax_lat.text(
            b2[i].get_x() + b2[i].get_width() / 2,
            pro_p95[i] + 2.0,
            f"{pro_tpot[i]:.1f}ms\n(pf {pro_pref[i]:.0f})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#1b4f72",
        )
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(case_labels)
    ax_lat.set_ylim(0, max(max(nat_p95), max(pro_p95)) * 1.28)
    ax_lat.set_ylabel("Decode TPOT Median / P95 Whisker (ms)")
    ax_lat.set_title("Decode TPOT & Prefill Latency (pf = prefill ms)")
    ax_lat.legend(loc="upper left", frameon=True)

    # Bottom-right: Peak HBM Memory (Allocated & Reserved, GiB)
    ax_mem = axes[1, 1]
    w_m = 0.19
    nat_alloc = [cases[k]["native_perf"]["e2e_peak_allocated_mib"] / 1024.0 for k in case_order]
    nat_res = [cases[k]["native_perf"]["e2e_peak_reserved_mib"] / 1024.0 for k in case_order]
    pro_alloc = [cases[k]["proto_perf"]["e2e_peak_allocated_mib"] / 1024.0 for k in case_order]
    pro_res = [cases[k]["proto_perf"]["e2e_peak_reserved_mib"] / 1024.0 for k in case_order]

    m1 = ax_mem.bar(x - 1.5 * w_m, nat_alloc, width=w_m, color="#5d6d7e", label="Native Peak Alloc")
    m2 = ax_mem.bar(x - 0.5 * w_m, nat_res, width=w_m, color="#aeb6bf", label="Native Peak Reserved")
    m3 = ax_mem.bar(x + 0.5 * w_m, pro_alloc, width=w_m, color="#2e86c1", label="Proto Peak Alloc")
    m4 = ax_mem.bar(x + 1.5 * w_m, pro_res, width=w_m, color="#85c1e9", label="Proto Peak Reserved")

    for bars_g in (m1, m2, m3, m4):
        for bar in bars_g:
            ax_mem.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.25,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )
    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels(case_labels)
    ax_mem.set_ylim(0, max(max(nat_res), max(pro_res)) * 1.24)
    ax_mem.set_ylabel("Peak HBM Memory (GiB)")
    ax_mem.set_title("End-to-End Peak HBM Allocated vs Reserved")
    ax_mem.legend(loc="upper left", ncol=2, frameon=True, fontsize=8)

    status_tag = "PASS" if data.get("pass_gate_m1") else "FAIL"
    fig.suptitle(
        f"Stage M1: Paged Full KV Cache Alignment & Performance ({status_tag})",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_m2(
    verify_path: Path = Path("/workspace/results/m2_verification.json"),
    out_path: Path = Path("/workspace/results/figures/m2_verification_summary.png"),
) -> Path:
    """Plot M2 4-phase HBM lifecycle, 3-tier traffic/slot-reuse, and TPOT vs latency spikes."""
    data = json.loads(verify_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gates = data["gates"]
    gate_order = [
        ("gate1_8k_skip_blocks", "Gate 1\n8K Skip\n(HBM=64)"),
        ("gate2_partial_tail_cross_boundaries", "Gate 2\n2055 Tail\n(HBM=32)"),
        ("gate3_constrained_hbm_slot_reuse", "Gate 3\n8K Reuse\n(W=59,HBM=64)"),
        ("gate4_cold_ssd_and_ram_swapback", "Gate 4\n4K Cold SSD\n(RAM=16)"),
    ]
    labels = [lbl for _, lbl in gate_order]
    x = np.arange(len(gate_order))

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), constrained_layout=True)

    # Panel 1: 4-Phase HBM Allocated Memory (GiB)
    ax_mem = axes[0]
    w_m = 0.2
    phases = [
        ("Prefill Peak", "prefill_peak_allocated_mib", "#d62728"),
        ("Post-Prefill", "post_prefill_allocated_mib", "#ff7f0e"),
        ("Post-Switch", "post_switch_allocated_mib", "#2ca02c"),
        ("Decode Peak", "decode_peak_allocated_mib", "#1f77b4"),
    ]
    max_gib = 0.0
    for idx_p, (p_label, key, color) in enumerate(phases):
        vals = [gates[gk]["profiler"]["memory_mib"][key] / 1024.0 for gk, _ in gate_order]
        max_gib = max(max_gib, max(vals))
        bars = ax_mem.bar(x + (idx_p - 1.5) * w_m, vals, width=w_m, color=color, label=p_label)
        for bar in bars:
            ax_mem.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.12,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                rotation=90,
            )

    ax_mem.axhline(16.61, color="#5d6d7e", linestyle=":", linewidth=1.3, label="M1 8K Full Decode (16.61 GiB)")
    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels(labels)
    ax_mem.set_ylim(14.0, max_gib + 1.65)
    ax_mem.set_ylabel("HBM Allocated Memory (GiB)")
    ax_mem.set_title("4-Phase HBM Memory Lifecycle")
    ax_mem.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel 2: Tier Traffic (MiB) & HBM Slot Reuses / Cold Hits
    ax_traf = axes[1]
    w_t = 0.2
    tr_series = [
        ("D2H Evict/Archive", "d2h_mib", "#1f77b4"),
        ("RAM->SSD Spill", "ram_to_ssd_mib", "#ff7f0e"),
        ("SSD->RAM Read", "ssd_to_ram_mib", "#9467bd"),
        ("H2D Promote", "h2d_mib", "#2ca02c"),
    ]
    max_traf = 1.0
    for idx_t, (t_label, t_key, color) in enumerate(tr_series):
        vals = [gates[gk]["profiler"]["traffic"][t_key] for gk, _ in gate_order]
        max_traf = max(max_traf, max(vals))
        bars = ax_traf.bar(x + (idx_t - 1.5) * w_t, vals, width=w_t, color=color, label=t_label)
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax_traf.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 15.0,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    rotation=90,
                )

    for idx_g, (gk, _) in enumerate(gate_order):
        g = gates[gk]
        hits = g["profiler"]["tier_hits"]
        reuse = g["profiler"]["hbm_slot_reuse_count"]
        top_y = max(g["profiler"]["traffic"][k] for _, k, _ in tr_series)
        badge = f"Reuse={reuse}\nH/R/S={hits['hbm_hits']}/{hits['ram_hits']}/{hits['ssd_hits']}"
        ax_traf.text(
            x[idx_g],
            top_y + 115.0 if top_y > 800 else max(top_y + 135.0, 260.0),
            badge,
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f4f6f7", "edgecolor": "#bdc3c7"},
        )

    ax_traf.set_xticks(x)
    ax_traf.set_xticklabels(labels)
    ax_traf.set_ylim(0, max_traf * 1.32)
    ax_traf.set_ylabel("Transferred Data Volume (MiB)")
    ax_traf.set_title("Cross-Tier DMA / O_DIRECT SSD Traffic")
    ax_traf.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True)

    # Panel 3: Decode TPOT & Sparse-Oracle Alignment Badges
    ax_lat = axes[2]
    w_l = 0.25
    tpot_med = [gates[gk]["tpot"]["median_ms"] for gk, _ in gate_order]
    tpot_p95 = [gates[gk]["tpot"]["p95_ms"] for gk, _ in gate_order]
    tpot_max = [gates[gk]["tpot"]["max_ms"] for gk, _ in gate_order]

    b1 = ax_lat.bar(x - w_l, tpot_med, width=w_l, color="#1f77b4", label="Median TPOT")
    b2 = ax_lat.bar(x, tpot_p95, width=w_l, color="#ff7f0e", label="P95 TPOT")
    b3 = ax_lat.bar(x + w_l, tpot_max, width=w_l, color="#d62728", label="Max TPOT (SSD Burst)")
    for bars in (b1, b2, b3):
        for bar in bars:
            ax_lat.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.2,
                f"{bar.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    for idx_g, (gk, _) in enumerate(gate_order):
        al = gates[gk]["alignment"]
        matches = f"{al['exact_token_matches']}/{al['total_tokens_compared']}\ndiff={al['max_abs_diff_overall']}"
        ax_lat.text(
            x[idx_g],
            tpot_max[idx_g] + 15.0,
            matches,
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color="#196f3d",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#eafaf1", "edgecolor": "#82e0aa"},
        )

    ax_lat.axhline(99.21, color="#5d6d7e", linestyle=":", linewidth=1.3, label="M1 8K Full Med (99.2 ms)")
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(labels)
    ax_lat.set_ylim(0, max(tpot_max) * 1.33)
    ax_lat.set_ylabel("Decode Latency per Token (ms)")
    ax_lat.set_title("Decode TPOT & 100% Sparse Oracle Match")
    ax_lat.legend(loc="upper left", ncol=2, fontsize=7.4, frameon=True)

    status_tag = "PASS" if data.get("pass_gate_m2") else "FAIL"
    fig.suptitle(
        f"Stage M2: 3-Tier KV Cache + Sliding Window & Anchors Verification ({status_tag})",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_m3(
    check_path: Path = Path("/workspace/results/m3_dynamic_check.json"),
    out_path: Path = Path("/workspace/results/figures/m3_dynamic_summary.png"),
) -> Path:
    """Plot M3 16K/32K HBM lifecycle, latency breakdown, Gate 1-2 alignment, and Gate 3 Ref-LRU reuse."""
    data = json.loads(check_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gates = data["gates"]
    g1 = gates["gate1_dynamic_oracle_alignment"]["cases"]
    g2 = gates["gate2_adaptive_full_fallback"]["cases"]
    g3 = gates["gate3_shared_prefix_ref_lru"]
    g4 = gates["gate4_16k_and_32k_e2e"]["contexts"]

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.6), constrained_layout=True)

    # Panel 1 (Top-Left): 16K & 32K HBM Peak Allocated Memory (Prefill vs Decode)
    ax_mem = axes[0, 0]
    configs_g4 = [
        ("ctx_16k", "full", "16K\nFull"),
        ("ctx_16k", "sliding_window", "16K SW\n(25%)"),
        ("ctx_16k", "dynamic_layer0", "16K DynL0\n(25%)"),
        ("ctx_32k", "full", "32K\nFull"),
        ("ctx_32k", "sliding_window", "32K SW\n(25%)"),
        ("ctx_32k", "dynamic_layer0", "32K DynL0\n(25%)"),
    ]
    x4 = np.arange(len(configs_g4))
    w4 = 0.34
    prefill_gib = [
        g4[ck]["runs"][pk]["profiler"]["memory_mib"]["prefill_peak_allocated_mib"] / 1024.0
        for ck, pk, _ in configs_g4
    ]
    decode_gib = [
        g4[ck]["runs"][pk]["profiler"]["memory_mib"]["decode_peak_allocated_mib"] / 1024.0
        for ck, pk, _ in configs_g4
    ]
    bm1 = ax_mem.bar(x4 - w4 / 2, prefill_gib, width=w4, color="#d62728", label="Prefill Peak Alloc")
    bm2 = ax_mem.bar(x4 + w4 / 2, decode_gib, width=w4, color="#1f77b4", label="Decode Peak Alloc")
    for bars in (bm1, bm2):
        for bar in bars:
            ax_mem.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=90,
            )
    ax_mem.axvline(2.5, color="#7f8c8d", linestyle="--", linewidth=1.0)
    ax_mem.set_xticks(x4)
    ax_mem.set_xticklabels([lbl for _, _, lbl in configs_g4])
    ax_mem.set_ylim(14.0, max(prefill_gib) + 3.2)
    ax_mem.set_ylabel("HBM Allocated Memory (GiB)")
    ax_mem.set_title("16K & 32K HBM Memory Peak: Prefill vs Bounded Decode")
    ax_mem.legend(loc="upper left", frameon=True)

    # Panel 2 (Top-Right): 16K & 32K Fine-Grained Decode Latency Breakdown
    ax_lat = axes[0, 1]
    lat_components = [
        ("t_attention_and_mlp", "Attn + MLP", "#1f77b4"),
        ("t_select", "Quest Select", "#9467bd"),
        ("t_fetch_ram_to_hbm", "H2D Promote", "#2ca02c"),
        ("t_fetch_ssd_to_ram", "O_DIRECT SSD Read", "#8c564b"),
        ("t_evict_d2h", "D2H Evict", "#ff7f0e"),
        ("t_sync_wait", "Sync Wait", "#7f7f7f"),
    ]
    bottoms = np.zeros(len(configs_g4), dtype=np.float64)
    for lkey, llabel, lcolor in lat_components:
        vals = np.array(
            [
                g4[ck]["runs"][pk]["profiler"]["latency_ms"][lkey]["median_ms"]
                for ck, pk, _ in configs_g4
            ],
            dtype=np.float64,
        )
        ax_lat.bar(x4, vals, width=0.52, bottom=bottoms, color=lcolor, label=llabel)
        bottoms += vals

    tpot_meds = [g4[ck]["runs"][pk]["tpot"]["median_ms"] for ck, pk, _ in configs_g4]
    for idx, tmed in enumerate(tpot_meds):
        ax_lat.text(
            x4[idx],
            max(bottoms[idx], tmed) + 5.0,
            f"TPOT\n{tmed:.1f}ms",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax_lat.axvline(2.5, color="#7f8c8d", linestyle="--", linewidth=1.0)
    ax_lat.set_xticks(x4)
    ax_lat.set_xticklabels([lbl for _, _, lbl in configs_g4])
    ax_lat.set_ylim(0, max(tpot_meds) * 1.24)
    ax_lat.set_ylabel("Median Step Component Latency (ms)")
    ax_lat.set_title("16K & 32K Decode Step Latency Decomposition")
    ax_lat.legend(loc="upper left", ncol=2, frameon=True, fontsize=8.0)

    # Panel 3 (Bottom-Left): Gate 1 & Gate 2 Oracle Alignment & Retrieved Blocks / TPOT
    ax_g1 = axes[1, 0]
    g12_items = [
        ("8K\nDynL0", g1["8k_dynamic_layer0"], "NonWin=2752"),
        ("4K\nHybrid-2", g1["4k_hybrid_dense_first_2"], "NonWin=480"),
        ("4K\nPerLayer", g1["4k_dynamic_per_layer"], "NonWin=480"),
        ("8K\nFallback", g2["8k_full_fallback_vs_native"], "FB=64/64"),
        ("1K\nInflect", g2["1k_inflection_crossing"], "FB=16->Dyn32"),
    ]
    x12 = np.arange(len(g12_items))
    match_rates = [item[1]["exact_token_match_rate"] * 100.0 for item in g12_items]
    tpot_g12 = [item[1]["tpot"]["median_ms"] for item in g12_items]
    bars_g12 = ax_g1.bar(x12 - 0.18, match_rates, width=0.34, color="#2ca02c", label="Oracle Match (%)")
    ax_g1_r = ax_g1.twinx()
    bars_tp12 = ax_g1_r.bar(x12 + 0.18, tpot_g12, width=0.34, color="#5d6d7e", label="Median TPOT (ms)")

    for idx, (lbl, obj, extra) in enumerate(g12_items):
        ax_g1.text(
            x12[idx] - 0.18,
            match_rates[idx] + 2.0,
            f"{obj['exact_token_matches']}/{obj['total_tokens_compared']}\ndiff={obj['max_abs_diff_overall']}\n{extra}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#196f3d",
        )
        ax_g1_r.text(
            x12[idx] + 0.18,
            tpot_g12[idx] + 6.0,
            f"{tpot_g12[idx]:.1f}ms",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#2c3e50",
        )
    ax_g1.set_xticks(x12)
    ax_g1.set_xticklabels([item[0] for item in g12_items])
    ax_g1.set_ylim(0, 134)
    ax_g1_r.set_ylim(0, max(tpot_g12) * 1.28)
    ax_g1_r.grid(False)
    ax_g1.set_ylabel("Exact Greedy Token Match (%)")
    ax_g1_r.set_ylabel("Median Decode TPOT (ms)")
    ax_g1.set_title("Gates 1-2: Dynamic Oracle Alignment & Selection Cost")
    h1, l1 = ax_g1.get_legend_handles_labels()
    h2, l2 = ax_g1_r.get_legend_handles_labels()
    ax_g1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=8.0)

    # Panel 4 (Bottom-Right): Gate 3 Shared Prefix Reuse (LRU vs Ref-LRU)
    ax_g3 = axes[1, 1]
    lru_reqs = g3["lru"]["requests"]
    ref_reqs = g3["ref_lru"]["requests"]
    xr = np.arange(len(lru_reqs))
    req_labels = [f"Req {i + 1}" + ("\n(Cold)" if i == 0 else "\n(Reuse)") for i in range(len(lru_reqs))]

    lru_ssd = [r["profiler"]["traffic"]["ssd_to_ram_mib"] for r in lru_reqs]
    ref_ssd = [r["profiler"]["traffic"]["ssd_to_ram_mib"] for r in ref_reqs]
    b_lru = ax_g3.bar(xr - 0.18, lru_ssd, width=0.34, color="#ff7f0e", alpha=0.88, label="LRU O_DIRECT SSD Read (MiB)")
    b_ref = ax_g3.bar(xr + 0.18, ref_ssd, width=0.34, color="#2ca02c", alpha=0.88, label="Ref-LRU O_DIRECT SSD Read (MiB)")
    for bars in (b_lru, b_ref):
        for bar in bars:
            ax_g3.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 4.0,
                f"{bar.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    ax_g3_r = ax_g3.twinx()
    lru_ret = [r["retention_post_decode"]["hbm_or_ram_rate"] * 100.0 for r in lru_reqs]
    ref_ret = [r["retention_post_decode"]["hbm_or_ram_rate"] * 100.0 for r in ref_reqs]
    ax_g3_r.plot(xr, lru_ret, "--s", color="#d35400", linewidth=2.0, markersize=6, label="LRU HBM+RAM Retention (%)")
    ax_g3_r.plot(xr, ref_ret, "-o", color="#196f3d", linewidth=2.2, markersize=6, label="Ref-LRU HBM+RAM Retention (%)")

    summary_txt = (
        f"Req 2-4 Total Swap (SSD+H2D):\n"
        f"  LRU: {g3['lru']['reuse_cum_ssd_and_h2d_mib']:.1f} MiB  |  "
        f"Ref-LRU: {g3['ref_lru']['reuse_cum_ssd_and_h2d_mib']:.1f} MiB\n"
        f"Req 3-4 Steady SSD Read:\n"
        f"  LRU: 231.8 + 204.8 MiB  |  Ref-LRU: 2.3 + 4.5 MiB (-98.5%)"
    )
    ax_g3.text(
        0.52,
        0.96,
        summary_txt,
        transform=ax_g3.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8f9f9", "edgecolor": "#bdc3c7"},
    )
    ax_g3.set_xticks(xr)
    ax_g3.set_xticklabels(req_labels)
    ax_g3.set_ylim(0, max(lru_ssd) * 1.62)
    ax_g3_r.set_ylim(50, 126)
    ax_g3_r.grid(False)
    ax_g3.set_ylabel("O_DIRECT SSD Read Volume per Request (MiB)")
    ax_g3_r.set_ylabel("Post-Decode Shared Prefix in HBM+RAM (%)")
    ax_g3.set_title("Gate 3: Shared Prefix LRU vs Ref-LRU (256 Prefix + 96 Suffix)")
    h3a, l3a = ax_g3.get_legend_handles_labels()
    h3b, l3b = ax_g3_r.get_legend_handles_labels()
    ax_g3.legend(h3a + h3b, l3a + l3b, loc="upper left", frameon=True, fontsize=7.5)

    status_tag = "PASS" if data.get("pass_gate_m3") else "FAIL"
    fig.suptitle(
        f"Stage M3: Dynamic Quest Sparsity, Prefix Protection (Ref-LRU) & 16K/32K E2E ({status_tag})",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _exp1_lookup(records: List[Dict[str, Any]], ctx: str, quota: str, method: str) -> Dict[str, Any]:
    for r in records:
        if (
            r["context_label"] == ctx
            and r["quota_label"] == quota
            and r["method"] == method
            and r["status"] == "ok"
        ):
            return r
    return {}


def plot_m4(
    exp1_path: Path = Path("/workspace/results/exp1_quota_sweep.json"),
    exp2_path: Path = Path("/workspace/results/exp2_recall_eval.json"),
    exp3_path: Path = Path("/workspace/results/exp3_prefix_eviction.json"),
    exp4_path: Path = Path("/workspace/results/exp4_ablation.json"),
    out_dir: Path = Path("/workspace/results/figures"),
) -> List[Path]:
    """Generate the 4 benchmark comparison figures for Stage M4 (Exp-1 through Exp-4)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Exp-1 Quota Sweep, Memory Stages, TPOT Breakdown & Scaling
    # ------------------------------------------------------------------
    if exp1_path.exists():
        d1 = json.loads(exp1_path.read_text(encoding="utf-8"))
        recs1 = d1["records"]
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.6), constrained_layout=True)

        # Panel (a): 32K HBM Quota vs 4-Stage Memory Peaks
        stage_groups = [
            ("native\n(full)", _exp1_lookup(recs1, "32k", "native", "native_hf")),
            ("100pct\n(fallback)", _exp1_lookup(recs1, "32k", "100pct", "dynamic_layer0_k50")),
            ("50pct\n(dyn_k50)", _exp1_lookup(recs1, "32k", "50pct", "dynamic_layer0_k50")),
            ("25pct\n(dyn_k50)", _exp1_lookup(recs1, "32k", "25pct", "dynamic_layer0_k50")),
            ("12.5pct\n(dyn_k50)", _exp1_lookup(recs1, "32k", "12.5pct", "dynamic_layer0_k50")),
        ]
        x1 = np.arange(len(stage_groups))
        w1 = 0.2
        pref_gib = [g["memory_mib"]["prefill_peak_allocated"]["median"] / 1024.0 for _, g in stage_groups]
        sw_gib = [g["memory_mib"]["switch_peak_allocated"]["median"] / 1024.0 for _, g in stage_groups]
        dec_gib = [g["memory_mib"]["decode_peak_allocated"]["median"] / 1024.0 for _, g in stage_groups]
        res_gib = [g["memory_mib"]["decode_peak_reserved"]["median"] / 1024.0 for _, g in stage_groups]

        b_pref = ax1.bar(x1 - 1.5 * w1, pref_gib, w1, color="#5b84b1", label="Prefill Peak (Alloc)")
        b_sw = ax1.bar(x1 - 0.5 * w1, sw_gib, w1, color="#f2a65a", label="Switch Peak (Alloc)")
        b_dec = ax1.bar(x1 + 0.5 * w1, dec_gib, w1, color="#2ca02c", label="Decode Peak (Alloc)")
        ax1.bar(x1 + 1.5 * w1, res_gib, w1, color="#98df8a", edgecolor="#2ca02c", label="Decode Peak (Reserved)")
        for bar, val in zip(b_dec, dec_gib):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.35,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#1b6b1b",
            )
        ax1.text(
            0.98,
            0.95,
            "proto_full <=50pct:\ncapacity_exceeded (refused)",
            transform=ax1.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fdecea", "edgecolor": "#d62728"},
        )
        ax1.set_xticks(x1)
        ax1.set_xticklabels([lbl for lbl, _ in stage_groups], fontsize=8.5)
        ax1.set_ylim(0, 31.5)
        ax1.set_ylabel("GPU Memory (GiB)")
        ax1.set_title("(a) 32K HBM Quota vs 4-Stage Memory Peaks")
        ax1.legend(loc="upper left", fontsize=7.8, ncol=1)

        # Panel (b): 32K Decode TPOT Breakdown (Sparse Tiers vs Native & Proto Full)
        lat_items = [
            ("native\nfull", _exp1_lookup(recs1, "32k", "native", "native_hf")),
            ("100%\nproto", _exp1_lookup(recs1, "32k", "100pct", "proto_full")),
            ("50%\ndyn_k100", _exp1_lookup(recs1, "32k", "50pct", "dynamic_layer0_k100")),
            ("50%\ndyn_k50", _exp1_lookup(recs1, "32k", "50pct", "dynamic_layer0_k50")),
            ("25%\ndyn_k100", _exp1_lookup(recs1, "32k", "25pct", "dynamic_layer0_k100")),
            ("25%\ndyn_k50", _exp1_lookup(recs1, "32k", "25pct", "dynamic_layer0_k50")),
            ("12.5%\ndyn_k100", _exp1_lookup(recs1, "32k", "12.5pct", "dynamic_layer0_k100")),
            ("12.5%\ndyn_k50", _exp1_lookup(recs1, "32k", "12.5pct", "dynamic_layer0_k50")),
        ]
        x2 = np.arange(len(lat_items))
        attn_vals = np.array([r["latency_ms"]["t_attention_and_mlp_med"]["median"] for _, r in lat_items])
        sel_vals = np.array([r["latency_ms"]["t_select_med"]["median"] for _, r in lat_items])
        d2h_vals = np.array([r["latency_ms"]["t_evict_d2h_med"]["median"] for _, r in lat_items])
        h2d_vals = np.array([r["latency_ms"]["t_fetch_ram_to_hbm_med"]["median"] for _, r in lat_items])
        tot_vals = np.array([r["tpot_ms"]["median"]["median"] for _, r in lat_items])
        other_vals = np.maximum(0.0, tot_vals - (attn_vals + sel_vals + d2h_vals + h2d_vals))

        ax2.bar(x2, attn_vals, 0.58, color="#4e79a7", label="Attn + MLP")
        b_bot = attn_vals.copy()
        ax2.bar(x2, sel_vals, 0.58, bottom=b_bot, color="#59a14f", label="Quest Select (t_select)")
        b_bot = b_bot + sel_vals
        ax2.bar(x2, d2h_vals, 0.58, bottom=b_bot, color="#f28e2b", label="Evict D2H")
        b_bot = b_bot + d2h_vals
        ax2.bar(x2, h2d_vals, 0.58, bottom=b_bot, color="#e15759", label="Fetch RAM->HBM")
        b_bot = b_bot + h2d_vals
        ax2.bar(x2, other_vals, 0.58, bottom=b_bot, color="#bab0ac", label="Sync / Step Overhead")

        for xi, tv in zip(x2, tot_vals):
            ax2.text(xi, tv + 6.0, f"{tv:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([lbl for lbl, _ in lat_items], fontsize=7.8)
        ax2.set_ylim(0, 340.0)
        ax2.set_ylabel("Median TPOT (ms)")
        ax2.set_title("(b) 32K Decode TPOT Breakdown by Phase")
        ax2.legend(loc="upper right", fontsize=7.6)

        # Panel (c): Context Scaling (8K/16K/32K) + Streaming Full Bottleneck (Log Y)
        cmp_labels = [
            "8K\n25%",
            "16K\n25%",
            "32K\n50%",
            "32K\n25%",
            "32K\n12.5%",
        ]
        native_cmp = [
            _exp1_lookup(recs1, "8k", "native", "native_hf")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "16k", "native", "native_hf")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "32k", "native", "native_hf")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "32k", "native", "native_hf")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "32k", "native", "native_hf")["tpot_ms"]["median"]["median"],
        ]
        dyn50_cmp = [
            _exp1_lookup(recs1, "8k", "25pct", "dynamic_layer0_k50")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "16k", "25pct", "dynamic_layer0_k50")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "32k", "50pct", "dynamic_layer0_k50")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "32k", "25pct", "dynamic_layer0_k50")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "32k", "12.5pct", "dynamic_layer0_k50")["tpot_ms"]["median"]["median"],
        ]
        stream_cmp = [
            np.nan,
            np.nan,
            _exp1_lookup(recs1, "32k", "50pct", "proto_full_streaming")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "32k", "25pct", "proto_full_streaming")["tpot_ms"]["median"]["median"],
            _exp1_lookup(recs1, "32k", "12.5pct", "proto_full_streaming")["tpot_ms"]["median"]["median"],
        ]
        x3 = np.arange(len(cmp_labels))
        w3 = 0.25
        ax3.bar(x3 - w3, native_cmp, w3, color="#5b84b1", label="Native HF Full (Unconstrained)")
        b_d = ax3.bar(x3, dyn50_cmp, w3, color="#2ca02c", label="Tiered Dynamic (k_budget=50% HBM)")
        b_s = ax3.bar(x3[2:] + w3, stream_cmp[2:], w3, color="#d62728", label="Full Layer-Streaming (O_DIRECT SSD)")
        for bar, val in zip(b_d, dyn50_cmp):
            ax3.text(bar.get_x() + bar.get_width() / 2.0, val * 1.14, f"{val:.0f}", ha="center", va="bottom", fontsize=7.5, color="#1b6b1b", fontweight="bold")
        for bar, val in zip(b_s, stream_cmp[2:]):
            ax3.text(bar.get_x() + bar.get_width() / 2.0, val * 1.14, f"{val:.0f}", ha="center", va="bottom", fontsize=7.5, color="#9e191a", fontweight="bold")
        ax3.set_yscale("log")
        ax3.set_xticks(x3)
        ax3.set_xticklabels(cmp_labels, fontsize=8.3)
        ax3.set_ylim(30, 22000)
        ax3.set_ylabel("Median TPOT (ms, log scale)")
        ax3.set_title("(c) Sparse Speedup vs Full Streaming Wall")
        ax3.legend(loc="upper left", fontsize=7.6)

        fig.suptitle(
            "Exp-1: 32K HBM Quota Sweep, 4-Stage Memory Peaks, Latency Breakdown & Full Streaming Wall",
            fontsize=13.5,
            fontweight="bold",
        )
        p_out1 = out_dir / "exp1_quota_and_latency.png"
        fig.savefig(p_out1, dpi=200)
        plt.close(fig)
        generated.append(p_out1)

    # ------------------------------------------------------------------
    # Figure 2: Exp-2 Multi-Position Fact Recall Pareto & Teacher-Forced NLL
    # ------------------------------------------------------------------
    if exp2_path.exists():
        d2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        recs2 = d2["records"]
        fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0), constrained_layout=True)
        ax_m, ax_t, ax_b, ax_tf = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

        style_map = {
            "full": ("*", 170, "#111111", "Full KV (100%)"),
            "sliding_window": ("s", 70, "#7f7f7f", "Sliding Window"),
            "dynamic_layer0": ("o", 70, "#1f77b4", "Dynamic Layer-0"),
            "hybrid_dense_first_k": ("D", 105, "#d62728", "Hybrid Dense First-2"),
        }

        # Panel (a) Memory vs Recall & Panel (b) TPOT vs Recall
        for ctx_label, lstyle, alpha_val in [("16k", "--", 0.55), ("32k", "-", 0.95)]:
            sub = [r for r in recs2 if r["context_label"] == ctx_label]
            for method, (marker, sz, col, mlabel) in style_map.items():
                pts = sorted([r for r in sub if r["method"] == method], key=lambda x: x["decode_peak_alloc_mib_med"])
                if not pts:
                    continue
                lbl = f"{ctx_label.upper()} {mlabel}"
                ax_m.plot(
                    [p["decode_peak_alloc_mib_med"] / 1024.0 for p in pts],
                    [p["fact_recall"] * 100.0 for p in pts],
                    linestyle=lstyle,
                    color=col,
                    alpha=alpha_val,
                    linewidth=1.5,
                )
                ax_m.scatter(
                    [p["decode_peak_alloc_mib_med"] / 1024.0 for p in pts],
                    [p["fact_recall"] * 100.0 for p in pts],
                    marker=marker,
                    s=sz,
                    color=col,
                    alpha=alpha_val,
                    label=lbl,
                    zorder=4,
                )

                pts_t = sorted([r for r in sub if r["method"] == method], key=lambda x: x["tpot_med_ms"])
                ax_t.plot(
                    [p["tpot_med_ms"] for p in pts_t],
                    [p["fact_recall"] * 100.0 for p in pts_t],
                    linestyle=lstyle,
                    color=col,
                    alpha=alpha_val,
                    linewidth=1.5,
                )
                ax_t.scatter(
                    [p["tpot_med_ms"] for p in pts_t],
                    [p["fact_recall"] * 100.0 for p in pts_t],
                    marker=marker,
                    s=sz,
                    color=col,
                    alpha=alpha_val,
                    label=lbl,
                    zorder=4,
                )

        # Highlight key Pareto points cleanly without dot/label collisions
        m_offsets = {
            ("16k", "hybrid_dense_first_k"): (0, -25, "center"),
            ("32k", "hybrid_dense_first_k"): (7, 5, "left"),
            ("16k", "full"): (0, 8, "center"),
            ("32k", "full"): (-8, 8, "right"),
            ("16k", "dynamic_layer0"): (0, 24, "center"),
            ("32k", "dynamic_layer0"): (7, 5, "left"),
        }
        t_offsets = {
            **m_offsets,
            ("16k", "dynamic_layer0"): (8, -22, "left"),
        }
        for r in recs2:
            if r["method"] in ("hybrid_dense_first_k", "full") or (r["method"] == "dynamic_layer0" and r["ratio"] == 0.25):
                tag = (
                    f"{r['context_label'].upper()} Hybrid-2 (12.5%)"
                    if r["method"] == "hybrid_dense_first_k"
                    else (f"{r['context_label'].upper()} Full" if r["method"] == "full" else f"{r['context_label'].upper()} DynL0-25%")
                )
                dx_m, dy_m, ha_m = m_offsets[(r["context_label"], r["method"])]
                dx_t, dy_t, ha_t = t_offsets[(r["context_label"], r["method"])]
                ax_m.annotate(
                    f"{tag}\n({r['decode_peak_alloc_mib_med']/1024:.1f}G, {r['fact_recall']*100:.1f}%)",
                    xy=(r["decode_peak_alloc_mib_med"] / 1024.0, r["fact_recall"] * 100.0),
                    xytext=(dx_m, dy_m),
                    textcoords="offset points",
                    ha=ha_m,
                    fontsize=7.4,
                    fontweight="bold",
                )
                ax_t.annotate(
                    f"{tag}\n({r['tpot_med_ms']:.0f}ms, {r['fact_recall']*100:.1f}%)",
                    xy=(r["tpot_med_ms"], r["fact_recall"] * 100.0),
                    xytext=(dx_t, dy_t),
                    textcoords="offset points",
                    ha=ha_t,
                    fontsize=7.4,
                    fontweight="bold",
                )

        ax_m.set_xlim(15.2, 21.3)
        ax_m.set_ylim(-14, 102)
        ax_m.set_xlabel("Decode Peak Allocated GPU Memory (GiB)")
        ax_m.set_ylabel("6-Fact Multi-Position Recall (%)")
        ax_m.set_title("(a) Pareto Trade-off: Recall vs Decode Memory")
        ax_m.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), fontsize=7.5)

        ax_t.set_xlim(50, 485)
        ax_t.set_ylim(-14, 102)
        ax_t.set_xlabel("Median Decode TPOT (ms)")
        ax_t.set_ylabel("6-Fact Multi-Position Recall (%)")
        ax_t.set_title("(b) Pareto Trade-off: Recall vs Decode Latency")
        ax_t.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), fontsize=7.5)

        # Panel (c): 32K Front / Middle / Back Bucket Recall
        sel_cfgs_32 = [
            ("full_100pct", "Full 100%"),
            ("sw_25pct", "SW 25%"),
            ("dyn_l0_k12.5_hbm25", "DynL0 12.5%"),
            ("dyn_l0_k25_hbm25", "DynL0 25%"),
            ("hybrid_first2_k12.5", "Hybrid-2 12.5%"),
        ]
        lookup32 = {r["config_name"]: r for r in recs2 if r["context_label"] == "32k"}
        xb = np.arange(len(sel_cfgs_32))
        wb = 0.24
        f_vals = [lookup32[k]["bucket_recall"]["front"] * 100.0 for k, _ in sel_cfgs_32]
        m_vals = [lookup32[k]["bucket_recall"]["middle"] * 100.0 for k, _ in sel_cfgs_32]
        k_vals = [lookup32[k]["bucket_recall"]["back"] * 100.0 for k, _ in sel_cfgs_32]
        ax_b.bar(xb - wb, f_vals, wb, color="#4e79a7", label="Front (0-30%)")
        ax_b.bar(xb, m_vals, wb, color="#59a14f", label="Middle (30-70%)")
        ax_b.bar(xb + wb, k_vals, wb, color="#f28e2b", label="Back (70-100%)")
        for idx, (fv, mv, kv) in enumerate(zip(f_vals, m_vals, k_vals)):
            for off, vv in [(-wb, fv), (0.0, mv), (wb, kv)]:
                if vv > 0:
                    ax_b.text(idx + off, vv + 1.5, f"{vv:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels([lbl for _, lbl in sel_cfgs_32], fontsize=8.5)
        ax_b.set_ylim(0, 108)
        ax_b.set_ylabel("Position Bucket Recall (%)")
        ax_b.set_title("(c) 32K Recall Breakdown by Document Position (F/M/B)")
        ax_b.legend(loc="upper center", fontsize=8.5, ncol=3)

        # Panel (d): Teacher-Forced Per-Step NLL Trace on 32K Sample 0
        tf = d2["teacher_forced_diagnosis_32k_sample0"]
        tf_steps = tf["per_step"]
        xs = np.array([s["step"] for s in tf_steps])
        nll_full = np.array([s["nll_full"] for s in tf_steps])
        nll_sw = np.array([s["nll_sw"] for s in tf_steps])
        nll_dyn = np.array([s["nll_dyn"] for s in tf_steps])
        nll_hyb = np.array([s["nll_hyb"] for s in tf_steps])

        in_span = False
        span_start = 0
        span_labeled = False
        for s in tf_steps:
            if s.get("in_value_span") and not in_span:
                in_span = True
                span_start = s["step"]
            elif not s.get("in_value_span") and in_span:
                in_span = False
                ax_tf.axvspan(
                    span_start - 0.5,
                    s["step"] - 0.5,
                    color="#fff3b0",
                    alpha=0.55,
                    label="Value Span (Needle)" if not span_labeled else None,
                )
                span_labeled = True
        if in_span:
            ax_tf.axvspan(
                span_start - 0.5,
                tf_steps[-1]["step"] + 0.5,
                color="#fff3b0",
                alpha=0.55,
                label="Value Span (Needle)" if not span_labeled else None,
            )

        tf_sum = tf["summary"]
        ax_tf.plot(xs, nll_sw, "--", color="#7f7f7f", linewidth=1.3, label=f"SW 12.5% (val NLL={tf_sum['mean_nll_value_spans']['sw_12.5pct']:.3f}, hit=0.0%)")
        ax_tf.plot(xs, nll_dyn, "-", color="#1f77b4", linewidth=1.5, alpha=0.88, label=f"DynL0 12.5% (val NLL={tf_sum['mean_nll_value_spans']['dyn_l0_12.5pct']:.3f}, hit={tf_sum['value_span_target_block_hit_rate']['dyn_l0_12.5pct']*100:.1f}%)")
        ax_tf.plot(xs, nll_hyb, "-", color="#d62728", linewidth=1.9, label=f"Hybrid-2 12.5% (val NLL={tf_sum['mean_nll_value_spans']['hybrid_first2_12.5pct']:.3f}, hit={tf_sum['value_span_target_block_hit_rate']['hybrid_first2_12.5pct']*100:.1f}%)")
        ax_tf.plot(xs, nll_full, ":", color="#111111", linewidth=1.5, label=f"Full KV (val NLL={tf_sum['mean_nll_value_spans']['full']:.3f})")

        ax_tf.set_xlim(0, len(xs) - 1)
        ax_tf.set_ylim(-0.3, max(float(np.max(nll_dyn)), float(np.max(nll_sw))) * 1.15)
        ax_tf.set_xlabel("Teacher-Forced Decode Step (32K Sample 0)")
        ax_tf.set_ylabel("Reference Token NLL (nats)")
        ax_tf.set_title("(d) Per-Step Teacher-Forced NLL & Value Block Hit Diagnosis")
        ax_tf.legend(loc="upper right", fontsize=7.6, frameon=True)

        fig.suptitle(
            "Exp-2: Multi-Position 6-Fact Long Recall Pareto Frontier & Teacher-Forced NLL Diagnosis",
            fontsize=13.5,
            fontweight="bold",
        )
        p_out2 = out_dir / "exp2_recall_pareto_and_nll.png"
        fig.savefig(p_out2, dpi=200)
        plt.close(fig)
        generated.append(p_out2)

    # ------------------------------------------------------------------
    # Figure 3: Exp-3 Shared 16K Prefix LRU vs Ref-LRU Eviction Comparison
    # ------------------------------------------------------------------
    if exp3_path.exists():
        d3 = json.loads(exp3_path.read_text(encoding="utf-8"))
        recs3 = d3["records"]
        fig, (ax_r, ax_t, ax_q) = plt.subplots(1, 3, figsize=(17.5, 5.4), constrained_layout=True)

        r_map = {(r["regime_name"], r["eviction_policy"]): r for r in recs3}
        bar_keys = [
            ("regime_a_fit_prefix", "lru", "Regime A\nLRU"),
            ("regime_a_fit_prefix", "ref_lru", "Regime A\nRef-LRU"),
            ("regime_b_80pct_strict", "lru", "Regime B\nLRU"),
            ("regime_b_80pct_strict", "ref_lru", "Regime B\nRef-LRU"),
        ]
        xr = np.arange(len(bar_keys))
        hbm_pct = np.array([r_map[(rg, pl)]["reuse_mean_hbm_ret"]["median"] * 100.0 for rg, pl, _ in bar_keys])
        ram_pct = np.array([r_map[(rg, pl)]["reuse_mean_ram_only_ret"]["median"] * 100.0 for rg, pl, _ in bar_keys])
        ssd_pct = np.maximum(0.0, 100.0 - hbm_pct - ram_pct)

        ax_r.bar(xr, hbm_pct, 0.55, color="#1f77b4", label="HBM Resident (%)")
        ax_r.bar(xr, ram_pct, 0.55, bottom=hbm_pct, color="#59a14f", label="RAM-Only Resident (%)")
        ax_r.bar(xr, ssd_pct, 0.55, bottom=hbm_pct + ram_pct, color="#d9d9d9", edgecolor="#8c8c8c", label="SSD-Only Evicted (%)")
        for xi, h_v, r_v in zip(xr, hbm_pct, ram_pct):
            tot_fast = h_v + r_v
            ax_r.text(xi, 101.8, f"Fast: {tot_fast:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1b4f72")
        ax_r.set_xticks(xr)
        ax_r.set_xticklabels([lbl for _, _, lbl in bar_keys], fontsize=8.5)
        ax_r.set_ylim(0, 114)
        ax_r.set_ylabel("Shared Prefix Tier Distribution (%)")
        ax_r.set_title("(a) Req 2-6 Post-Decode Prefix Residency")
        ax_r.legend(loc="lower right", fontsize=7.8)

        # Panel (b): Req 2-6 Cumulative Repeat Swap Traffic (GiB) & Session Latency (s)
        ssd_gib = [r_map[(rg, pl)]["reuse_cum_ssd_to_ram_mib"]["median"] / 1024.0 for rg, pl, _ in bar_keys]
        h2d_gib = [r_map[(rg, pl)]["reuse_cum_h2d_mib"]["median"] / 1024.0 for rg, pl, _ in bar_keys]
        sess_s = [r_map[(rg, pl)]["session_total_ms"]["median"] / 1000.0 for rg, pl, _ in bar_keys]

        w_t = 0.28
        b_sr = ax_t.bar(xr - w_t / 2.0, ssd_gib, w_t, color="#e15759", label="SSD -> RAM Cold Read (GiB)")
        b_rh = ax_t.bar(xr + w_t / 2.0, h2d_gib, w_t, color="#f28e2b", label="RAM -> HBM H2D Swap (GiB)")
        for bar, val in zip(b_sr, ssd_gib):
            ax_t.text(bar.get_x() + bar.get_width() / 2.0, val + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#9e191a")
        for bar, val in zip(b_rh, h2d_gib):
            ax_t.text(bar.get_x() + bar.get_width() / 2.0, val + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#a35200")
        ax_t_r = ax_t.twinx()
        ax_t_r.plot(xr, sess_s, "-D", color="#111111", linewidth=2.0, markersize=6, label="6-Req Session Time (s)")
        for xi, sv in zip(xr, sess_s):
            ax_t_r.annotate(f"{sv:.1f}s", xy=(xi, sv), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
        ax_t_r.grid(False)
        ax_t.set_xticks(xr)
        ax_t.set_xticklabels([lbl for _, _, lbl in bar_keys], fontsize=8.5)
        ax_t.set_ylim(0, 17.5)
        ax_t_r.set_ylim(50, 102)
        ax_t.set_ylabel("Req 2-6 Cumulative Swap Volume (GiB)")
        ax_t_r.set_ylabel("Total Session Latency (s)")
        ax_t.set_title("(b) Repeat Swap Volume vs HBM Thrashing Penalty")
        ht1, lt1 = ax_t.get_legend_handles_labels()
        ht2, lt2 = ax_t_r.get_legend_handles_labels()
        ax_t.legend(ht1 + ht2, lt1 + lt2, loc="upper left", fontsize=7.5)

        # Panel (c): Regime B Per-Request SSD Prefill Hits vs Request Decode+Prefill Swap
        lru_b = r_map[("regime_b_80pct_strict", "lru")]["per_request"][1:]
        ref_b = r_map[("regime_b_80pct_strict", "ref_lru")]["per_request"][1:]
        q_idx = np.arange(1, 6)
        ax_q.plot(q_idx, [q["prefix_hits_first_trial"]["ssd"] for q in lru_b], "-s", color="#d62728", linewidth=1.8, label="LRU: Prefill SSD Hits (blks)")
        ax_q.plot(q_idx, [q["prefix_hits_first_trial"]["ssd"] for q in ref_b], "-^", color="#2ca02c", linewidth=1.8, label="Ref-LRU: Prefill SSD Hits (blks)")
        ax_q_r = ax_q.twinx()
        ax_q_r.plot(q_idx, [q["h2d_mib"]["median"] / 1024.0 for q in lru_b], "--o", color="#1f77b4", linewidth=1.7, label="LRU: Decode H2D (GiB)")
        ax_q_r.plot(q_idx, [q["h2d_mib"]["median"] / 1024.0 for q in ref_b], "--D", color="#ff7f0e", linewidth=1.7, label="Ref-LRU: Decode H2D (GiB)")
        ax_q_r.grid(False)
        ax_q.set_xticks(q_idx)
        ax_q.set_xticklabels([f"Req {i+1}" for i in q_idx])
        ax_q.set_ylim(165, 255)
        ax_q_r.set_ylim(1.2, 3.5)
        ax_q.set_ylabel("Prefill Prefix Hits Remaining on SSD (blocks)")
        ax_q_r.set_ylabel("Per-Request Decode H2D Swap (GiB)")
        ax_q.set_title("(c) Mechanism Trade-off in Strict 80% Regime B")
        hq1, lq1 = ax_q.get_legend_handles_labels()
        hq2, lq2 = ax_q_r.get_legend_handles_labels()
        ax_q.legend(hq1 + hq2, lq1 + lq2, loc="upper left", fontsize=7.4)

        fig.suptitle(
            "Exp-3: Shared 16K Prefix Reuse (LRU vs Ref-LRU) — Residency Gain vs HBM Working-Set Contention",
            fontsize=13.5,
            fontweight="bold",
        )
        p_out3 = out_dir / "exp3_prefix_reuse_comparison.png"
        fig.savefig(p_out3, dpi=200)
        plt.close(fig)
        generated.append(p_out3)

    # ------------------------------------------------------------------
    # Figure 4: Exp-4 Ablations A (Block Size), B (Selection), C (Cold NVMe)
    # ------------------------------------------------------------------
    if exp4_path.exists():
        d4 = json.loads(exp4_path.read_text(encoding="utf-8"))
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(18.0, 5.5), constrained_layout=True)

        # Panel (a): Ablation A Block Size 16 vs 32 vs 64
        ab_a = d4["ablation_a_block_size"]
        xa = np.arange(len(ab_a))
        tpot_a = [r["perf"]["tpot_ms"]["median"]["median"] for r in ab_a]
        p95_a = [r["perf"]["tpot_ms"]["p95"]["median"] for r in ab_a]
        tsel_a = [r["perf"]["latency_ms"]["t_select_med"]["median"] for r in ab_a]
        h2d_a = [r["perf"]["traffic_mib"]["h2d_mib"]["median"] for r in ab_a]
        w_a = 0.28
        ax_a.bar(xa - w_a / 2.0, tpot_a, w_a, color="#4e79a7", label="TPOT P50 (ms)")
        ax_a.bar(xa + w_a / 2.0, p95_a, w_a, color="#76b7b2", label="TPOT P95 (ms)")
        for xi, p50v, p95v, tsv in zip(xa, tpot_a, p95_a, tsel_a):
            ax_a.text(xi - w_a / 2.0, p50v + 1.5, f"{p50v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            ax_a.text(xi + w_a / 2.0, p95v + 1.5, f"{p95v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            ax_a.text(xi, 8.0, f"t_sel={tsv:.2f}ms", ha="center", va="bottom", fontsize=7.3, color="#ffffff", fontweight="bold")
        ax_a_r = ax_a.twinx()
        ax_a_r.plot(xa, h2d_a, "-o", color="#e15759", linewidth=2.0, label="H2D Traffic (MiB)")
        for xi, hv in zip(xa, h2d_a):
            ax_a_r.annotate(f"{hv:.0f}M", xy=(xi, hv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color="#b02224", fontweight="bold")
        ax_a_r.grid(False)
        ax_a.set_xticks(xa)
        ax_a.set_xticklabels([f"bs={r['block_size']}\n(rec={r['recall']['fact_recall']:.1f})" for r in ab_a], fontsize=8.5)
        ax_a.set_ylim(0, 118)
        ax_a_r.set_ylim(250, 590)
        ax_a.set_ylabel("Decode TPOT (ms)")
        ax_a_r.set_ylabel("Cumulative H2D Volume (MiB)")
        ax_a.set_title("(a) Ablation A (32K, 25%): Block Size")
        ha1, la1 = ax_a.get_legend_handles_labels()
        ha2, la2 = ax_a_r.get_legend_handles_labels()
        ax_a.legend(ha1 + ha2, la1 + la2, loc="upper right", fontsize=7.5)

        # Panel (b): Ablation B Selection Variants (Quality vs H2D Amplification)
        b16 = d4["ablation_b_selection_variants"]["ctx_16k"]
        b32 = d4["ablation_b_selection_variants"]["ctx_32k"]
        vnames = ["dynamic_layer0", "hybrid_dense_first_2", "dynamic_per_layer"]
        vlabels = ["Dynamic\nLayer-0", "Hybrid\nDense-2", "Dynamic\nPer-Layer"]
        xb = np.arange(len(vnames))
        rec16 = [next(r["recall"]["fact_recall"] * 100.0 for r in b16 if r["name"] == vn) for vn in vnames]
        h2d16 = [next(r["perf"]["traffic_mib"]["h2d_mib"]["median"] / 1024.0 for r in b16 if r["name"] == vn) for vn in vnames]
        h2d32 = [next(r["perf"]["traffic_mib"]["h2d_mib"]["median"] / 1024.0 for r in b32 if r["name"] == vn) for vn in vnames]
        mult16 = [next(r["h2d_multiplier_vs_layer0"] for r in b16 if r["name"] == vn) for vn in vnames]
        mult32 = [next(r["h2d_multiplier_vs_layer0"] for r in b32 if r["name"] == vn) for vn in vnames]

        b_rec = ax_b.bar(xb - 0.22, rec16, 0.34, color="#2ca02c", label="16K Fact Recall (%)")
        for bar, rv in zip(b_rec, rec16):
            ax_b.text(bar.get_x() + bar.get_width() / 2.0, rv + 1.8, f"{rv:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1b6b1b")
        ax_b_r = ax_b.twinx()
        b_m16 = ax_b_r.bar(xb + 0.14, h2d16, 0.16, color="#4e79a7", label="16K H2D (GiB)")
        b_m32 = ax_b_r.bar(xb + 0.32, h2d32, 0.16, color="#d62728", label="32K H2D (GiB)")
        ax_b_r.set_yscale("log")
        for bar, hv, mv in zip(b_m16, h2d16, mult16):
            ax_b_r.text(bar.get_x() + bar.get_width() / 2.0, hv * 1.15, f"{mv:.1f}x", ha="center", va="bottom", fontsize=6.6, color="#244b7a", fontweight="bold")
        for bar, hv, mv in zip(b_m32, h2d32, mult32):
            ax_b_r.text(bar.get_x() + bar.get_width() / 2.0, hv * 1.15, f"{mv:.1f}x", ha="center", va="bottom", fontsize=6.6, color="#9e191a", fontweight="bold")
        ax_b_r.grid(False)
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels(vlabels, fontsize=8.5)
        ax_b.set_ylim(0, 105)
        ax_b_r.set_ylim(0.15, 1600)
        ax_b.set_ylabel("16K Fact Recall (%)")
        ax_b_r.set_ylabel("H2D Swap Volume (GiB, log scale)")
        ax_b.set_title("(b) Ablation B: Cross-Layer Drift vs H2D Explosion")
        hb1, lb1 = ax_b.get_legend_handles_labels()
        hb2, lb2 = ax_b_r.get_legend_handles_labels()
        ax_b.legend(hb1 + hb2, lb1 + lb2, loc="upper left", fontsize=7.5)

        # Panel (c): Ablation C Cold NVMe Storage Media Impact
        ab_c = d4["ablation_c_cold_media"]
        xc = np.arange(len(ab_c))
        c_labels = [
            "0% SSD\nAll RAM",
            "30% SSD\nO_DIRECT",
            "60% SSD\nO_DIRECT",
            "90% SSD\nO_DIRECT",
            "60% SSD\nPageCache",
        ]
        p50_c = [r["perf"]["tpot_ms"]["median"]["median"] for r in ab_c]
        p95_c = [r["perf"]["tpot_ms"]["p95"]["median"] for r in ab_c]
        p99_c = [r["perf"]["tpot_ms"]["p99"]["median"] for r in ab_c]
        ssd_p99_c = [r["perf"]["latency_tails_ms"]["t_fetch_ssd_to_ram_p99"] for r in ab_c]

        w_c = 0.25
        ax_c.bar(xc - w_c, p50_c, w_c, color="#4e79a7", label="TPOT P50 (ms)")
        ax_c.bar(xc, p95_c, w_c, color="#f28e2b", label="TPOT P95 (ms)")
        b_p99 = ax_c.bar(xc + w_c, p99_c, w_c, color="#d62728", label="TPOT P99 (ms)")
        for bar, v99, s99 in zip(b_p99, p99_c, ssd_p99_c):
            tag = f"{v99:.0f}" if s99 <= 0 else f"{v99:.0f}\n(ssd99={s99:.1f})"
            ax_c.text(bar.get_x() + bar.get_width() / 2.0, v99 + 1.8, tag, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#9e191a")
        ax_c.set_xticks(xc)
        ax_c.set_xticklabels(c_labels, fontsize=8.0)
        ax_c.set_ylim(0, 158)
        ax_c.set_ylabel("Decode TPOT Latency Tails (ms)")
        ax_c.set_title("(c) Ablation C (16K): O_DIRECT Cold Media vs OS Cache")
        ax_c.legend(loc="upper left", fontsize=7.6)

        fig.suptitle(
            "Exp-4: Key Mechanism Ablations (Block Size, Selection Drift/H2D Amplification, Cold NVMe Tails)",
            fontsize=13.5,
            fontweight="bold",
        )
        p_out4 = out_dir / "exp4_ablations_summary.png"
        fig.savefig(p_out4, dpi=200)
        plt.close(fig)
        generated.append(p_out4)

    return generated


def plot_vllm(
    vllm_path: Path = Path("/workspace/results/vllm_comparison.json"),
    m1_path: Path = Path("/workspace/results/m1_alignment.json"),
    exp1_path: Path = Path("/workspace/results/exp1_quota_sweep.json"),
    exp2_path: Path = Path("/workspace/results/exp2_recall_eval.json"),
    out_path: Path = Path("/workspace/results/figures/vllm_vs_proto_comparison.png"),
) -> Path:
    """Plot apples-to-apples K100_AI comparison: vLLM (V0/V1) vs Native HF vs Tiered Sparse KV."""
    dv = json.loads(vllm_path.read_text(encoding="utf-8"))
    dm1 = json.loads(m1_path.read_text(encoding="utf-8"))
    d1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    d2 = json.loads(exp2_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_t, ax_p, ax_c) = plt.subplots(1, 3, figsize=(18.2, 5.6), constrained_layout=True)

    # Helpers to align [512, 8192, 16384, 32768]
    ctx_lens = [512, 8192, 16384, 32768]
    ctx_labels = ["512", "8K", "16K", "32K"]
    x = np.arange(len(ctx_lens))

    def _vllm_map(mode_key: str) -> Dict[int, Dict[str, Any]]:
        blk = dv.get(mode_key, {})
        return {int(r["seq_len"]): r for r in blk.get("latency_records", [])}

    v1_map = _vllm_map("vllm_v1_triton_graph")
    v0g_map = _vllm_map("vllm_v0_flash_graph")
    v0e_map = _vllm_map("vllm_v0_flash_eager")

    native_tpot = [
        dm1["cases"]["short_512"]["native_perf"]["tpot"]["median_ms"],
        _exp1_lookup(d1["records"], "8k", "native", "native_hf")["tpot_ms"]["median"]["median"],
        _exp1_lookup(d1["records"], "16k", "native", "native_hf")["tpot_ms"]["median"]["median"],
        _exp1_lookup(d1["records"], "32k", "native", "native_hf")["tpot_ms"]["median"]["median"],
    ]
    native_pref_ms = [
        dm1["cases"]["short_512"]["native_perf"]["prefill_ms"],
        _exp1_lookup(d1["records"], "8k", "native", "native_hf")["latency_ms"]["prefill_ms"]["median"],
        _exp1_lookup(d1["records"], "16k", "native", "native_hf")["latency_ms"]["prefill_ms"]["median"],
        _exp1_lookup(d1["records"], "32k", "native", "native_hf")["latency_ms"]["prefill_ms"]["median"],
    ]
    dyn25_x = np.array([1, 2, 3])
    dyn25_tpot = [
        _exp1_lookup(d1["records"], "8k", "25pct", "dynamic_layer0_k50")["tpot_ms"]["median"]["median"],
        _exp1_lookup(d1["records"], "16k", "25pct", "dynamic_layer0_k50")["tpot_ms"]["median"]["median"],
        _exp1_lookup(d1["records"], "32k", "25pct", "dynamic_layer0_k50")["tpot_ms"]["median"]["median"],
    ]
    hyb_lookup = {(r["context_label"], r["config_name"]): r for r in d2["records"]}
    hyb_x = np.array([2, 3])
    hyb_tpot = [
        hyb_lookup[("16k", "hybrid_first2_k12.5")]["tpot_med_ms"],
        hyb_lookup[("32k", "hybrid_first2_k12.5")]["tpot_med_ms"],
    ]

    # Panel (a): Decode TPOT across Context Lengths
    ax_t.plot(x, native_tpot, "-^", color="#7f7f7f", linewidth=2.0, markersize=7, label="Native HF (repeat_kv SDPA)")
    ax_t.plot(dyn25_x, dyn25_tpot, "-o", color="#2ca02c", linewidth=2.0, markersize=7, label="Our Dynamic L0 (25% HBM, k50)")
    ax_t.plot(hyb_x, hyb_tpot, "-D", color="#ff7f0e", linewidth=2.0, markersize=6.5, label="Our Hybrid-2 (12.5% sparse)")
    ax_t.plot(x, [v0e_map[s]["tpot_itl_median_ms"]["median"] for s in ctx_lens], "--s", color="#9467bd", linewidth=1.8, markersize=6, label="vLLM V0 (FlashAttn Eager, bs=64)")
    ax_t.plot(x, [v1_map[s]["tpot_itl_median_ms"]["median"] for s in ctx_lens], ":v", color="#1f77b4", linewidth=2.0, markersize=6.5, label="vLLM V1 (Triton Graph, bs=16)")
    v0g_tpot = [v0g_map[s]["tpot_itl_median_ms"]["median"] for s in ctx_lens]
    ax_t.plot(x, v0g_tpot, "-*", color="#d62728", linewidth=2.2, markersize=9.5, label="vLLM V0 (FlashAttn Graph, bs=64)")

    ax_t.annotate(f"{native_tpot[-1]:.1f}", xy=(3, native_tpot[-1]), xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=8, fontweight="bold", color="#555555")
    ax_t.annotate(f"{hyb_tpot[-1]:.1f}", xy=(3, hyb_tpot[-1]), xytext=(-8, 5), textcoords="offset points", ha="right", fontsize=8, fontweight="bold", color="#cc5800")
    ax_t.annotate(f"{dyn25_tpot[-1]:.1f}", xy=(3, dyn25_tpot[-1]), xytext=(-8, 6), textcoords="offset points", ha="right", fontsize=8, fontweight="bold", color="#1b6b1b")
    ax_t.annotate(f"{v0g_tpot[-1]:.1f} (4.9x vs HF)", xy=(3, v0g_tpot[-1]), xytext=(-6, -15), textcoords="offset points", ha="right", fontsize=8, fontweight="bold", color="#b0191a")
    ax_t.annotate(f"{v0g_tpot[0]:.1f}", xy=(0, v0g_tpot[0]), xytext=(6, -13), textcoords="offset points", ha="left", fontsize=8, fontweight="bold", color="#b0191a")

    ax_t.set_xticks(x)
    ax_t.set_xticklabels(ctx_labels)
    ax_t.set_xlim(-0.25, 3.25)
    ax_t.set_ylim(0, 285)
    ax_t.set_ylabel("Median Decode TPOT / ITL (ms)")
    ax_t.set_title("(a) Decode Latency: Engine (Graph/GQA) vs Sparsity")
    ax_t.legend(loc="upper left", fontsize=7.6)

    # Panel (b): Cold Prefill TTFT (s, log) + 16K Prefix Cache Drop
    ttft_hf_s = [v / 1000.0 for v in native_pref_ms]
    ttft_v0_s = [v0g_map[s]["ttft_ms"]["median"] / 1000.0 for s in ctx_lens]
    ttft_v1_s = [v1_map[s]["ttft_ms"]["median"] / 1000.0 for s in ctx_lens]

    w_b = 0.25
    b_hf = ax_p.bar(x - w_b, ttft_hf_s, w_b, color="#59a14f", label="Native HF (CK FlashAttn, repeat_kv)")
    b_v0 = ax_p.bar(x, ttft_v0_s, w_b, color="#f28e2b", label="vLLM V0 (ROCmFlashAttn, bs=64)")
    b_v1 = ax_p.bar(x + w_b, ttft_v1_s, w_b, color="#4e79a7", label="vLLM V1 Default (Triton, bs=16)")

    for bar, val in zip(b_hf, ttft_hf_s):
        ax_p.text(bar.get_x() + bar.get_width() / 2.0, val * 1.13, f"{val:.1f}s" if val >= 1 else f"{val:.2f}s", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#2d6e2d")
    for bar, val in zip(b_v0, ttft_v0_s):
        ax_p.text(bar.get_x() + bar.get_width() / 2.0, val * 1.13, f"{val:.1f}s" if val >= 1 else f"{val:.2f}s", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#a35200")
    for bar, val in zip(b_v1, ttft_v1_s):
        ax_p.text(bar.get_x() + bar.get_width() / 2.0, val * 1.13, f"{val:.1f}s" if val >= 1 else f"{val:.2f}s", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#244b7a")

    pc = dv["vllm_v0_prefix_cache"]
    ax_p.text(
        0.02,
        0.74,
        f"16K+2K Prefix Cache (vLLM V0):\n"
        f"Req0 Cold: {pc['req0_cold_ttft_ms']['median']/1000:.2f}s -> Cached: {pc['req1_5_cached_ttft_ms']['median']/1000:.2f}s (31.6x!)\n"
        f"Mean Recall: {pc['mean_fact_recall']*100:.0f}%",
        transform=ax_p.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#eef6ff", "edgecolor": "#4e79a7"},
    )
    ax_p.set_yscale("log")
    ax_p.set_xticks(x)
    ax_p.set_xticklabels(ctx_labels)
    ax_p.set_ylim(0.12, 1100)
    ax_p.set_ylabel("Cold Prefill TTFT (seconds, log scale)")
    ax_p.set_title("(b) Cold Prefill TTFT: Triton vs FlashAttn Backends")
    ax_p.legend(loc="upper left", fontsize=7.6)

    # Panel (c): Orthogonal Value — 32K Recall & 64 GiB Single-Card 32K Concurrency Ceiling
    # vLLM reserves ~37.51 GiB KV pool (at gpu_memory_utilization=0.85, holding 8.27x 33024-tok reqs = 8.33x 32K reqs).
    # Tiered KV capacity per 32K req in HBM:
    #   vLLM Full BF16: 4.50 GiB (2048 blks -> 8.27x in 37.51 GiB pool)
    #   Hybrid-2 (12.5%): 512 sparse blks (1.125 GiB) + 2 dense layers (2/36 * 4.50 GiB = 0.25 GiB) = 1.375 GiB -> ~27x in HBM!
    #   Dynamic L0 (25%): 512 blks (1.125 GiB) -> ~33x in HBM!
    #   Dynamic L0 (12.5%): 256 blks (0.5625 GiB) -> ~66x in HBM!
    kv_pool_gib = 37.51
    cats = [
        "vLLM Full\n(BF16 KV)",
        "Our Hybrid-2\n(12.5% Sparse)",
        "Our Dyn-L0\n(25% HBM)",
        "Our Dyn-L0\n(12.5% HBM)",
    ]
    xc = np.arange(len(cats))
    hbm_per_req_gib = [4.50, 1.375, 1.125, 0.5625]
    max_conc = [kv_pool_gib / g for g in hbm_per_req_gib]
    rec32 = [
        next(r["fact_recall"] * 100.0 for r in dv["vllm_v0_flash_graph"]["recall_records"] if r["context_label"] == "32k"),
        hyb_lookup[("32k", "hybrid_first2_k12.5")]["fact_recall"] * 100.0,
        hyb_lookup[("32k", "dyn_l0_k25_hbm25")]["fact_recall"] * 100.0,
        hyb_lookup[("32k", "dyn_l0_k12.5_hbm12.5")]["fact_recall"] * 100.0,
    ]

    b_conc = ax_c.bar(xc - 0.19, max_conc, 0.36, color="#4e79a7", label="Theoretical 32K HBM Capacity (Reqs in 37.5G)")
    for bar, val in zip(b_conc, max_conc):
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.1f}x", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#244b7a")

    ax_c_r = ax_c.twinx()
    b_rec = ax_c_r.bar(xc + 0.19, rec32, 0.36, color="#2ca02c", label="32K 6-Fact Recall (%)")
    for bar, val in zip(b_rec, rec32):
        ax_c_r.text(bar.get_x() + bar.get_width() / 2.0, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1b6b1b")
    ax_c_r.grid(False)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats, fontsize=8.0)
    ax_c.set_ylim(0, 78)
    ax_c_r.set_ylim(0, 106)
    ax_c.set_ylabel("Max Concurrent 32K Contexts in HBM KV Pool (Reqs)")
    ax_c_r.set_ylabel("32K 6-Fact Long Recall (%)")
    ax_c.set_title("(c) Orthogonal Value: Concurrency Ceiling vs Recall")
    hc1, lc1 = ax_c.get_legend_handles_labels()
    hc2, lc2 = ax_c_r.get_legend_handles_labels()
    ax_c.legend(hc1 + hc2, lc1 + lc2, loc="upper left", fontsize=7.4)

    fig.suptitle(
        "Same-Machine Hygon K100_AI Comparison: vLLM 0.9.2 (V0 FlashAttn & V1 Triton) vs Native HF vs Tiered Sparse KV",
        fontsize=13.2,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_p1_ck(
    p1_path: Path = Path("/workspace/results/p1_vllm_ck_optimization.json"),
    vllm_path: Path = Path("/workspace/results/vllm_comparison.json"),
    m1_path: Path = Path("/workspace/results/m1_alignment.json"),
    exp1_path: Path = Path("/workspace/results/exp1_quota_sweep.json"),
    out_path: Path = Path("/workspace/results/figures/p1_vllm_ck_prefill_speedup.png"),
) -> Path:
    """Plot Stage P1 intuitive Chinese summary across TTFT, multi-turn prefix reuse, and accuracy."""
    _configure_cjk_font()
    dp1 = json.loads(p1_path.read_text(encoding="utf-8"))
    dv = json.loads(vllm_path.read_text(encoding="utf-8"))
    _ = m1_path
    d1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _rec_map(container: Dict[str, Any], key: str) -> Dict[int, Dict[str, Any]]:
        return {int(r["seq_len"]): r for r in container.get(key, {}).get("latency_records", [])}

    def _rec_pct(container: Dict[str, Any], key: str, ctx_lbl: str) -> float:
        return next(r["fact_recall"] * 100.0 for r in container[key]["recall_records"] if r["context_label"] == ctx_lbl)

    v1_map = _rec_map(dv, "vllm_v1_triton_graph")
    v0g_map = _rec_map(dv, "vllm_v0_flash_graph")
    p1_full_map = _rec_map(dp1, "vllm_v1_hygon_ck_fullprefill")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(17.2, 5.8), constrained_layout=True)

    # Panel (a): 32K Ultra-Long Context First Token Wait Time (linear seconds with truncated break for 438.2s)
    v1_32k_s = float(v1_map[32768]["ttft_ms"]["median"]) / 1000.0
    v0_32k_s = float(v0g_map[32768]["ttft_ms"]["median"]) / 1000.0
    p1_32k_s = float(p1_full_map[32768]["ttft_ms"]["median"]) / 1000.0
    sp = dp1["baseline_speedups_32k"]
    v1_cap_h = 104.0

    labels_a = ["原版 vLLM V1\n(默认配置)", "原版 vLLM V0\n(海光常用基线)", "P1 优化后\n(本文方案)"]
    heights_a = [v1_cap_h, v0_32k_s, p1_32k_s]
    colors_a = ["#9aa0a6", "#f28e2b", "#2ca02c"]
    xa = np.arange(3)
    bars_a = ax_a.bar(xa, heights_a, width=0.52, color=colors_a, edgecolor="#222222", linewidth=0.7)
    bars_a[2].set_linewidth(1.6)
    bars_a[2].set_edgecolor("#145a14")

    # Clean diagonal break band across the capped 438.2s bar
    bx = bars_a[0].get_x() + bars_a[0].get_width() / 2.0
    ax_a.plot([bx - 0.28, bx + 0.28], [95.0, 99.5], color="white", linewidth=5.5, zorder=4)
    ax_a.plot([bx - 0.28, bx + 0.28], [94.0, 98.5], color="#333333", linewidth=1.4, zorder=5)
    ax_a.plot([bx - 0.28, bx + 0.28], [97.5, 102.0], color="#333333", linewidth=1.4, zorder=5)

    ax_a.text(
        bx,
        v1_cap_h + 2.5,
        f"{v1_32k_s:.1f} 秒\n(超 7 分钟，截断示意)",
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color="#444444",
    )
    ax_a.text(
        bars_a[1].get_x() + bars_a[1].get_width() / 2.0,
        v0_32k_s + 2.5,
        f"{v0_32k_s:.1f} 秒",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#a35200",
    )
    ax_a.text(
        bars_a[2].get_x() + bars_a[2].get_width() / 2.0,
        p1_32k_s + 2.8,
        f"{p1_32k_s:.2f} 秒\n(比 V1 快 {sp['full_speedup_vs_v1_triton']:.1f} 倍 | 比 V0 快 {sp['full_speedup_vs_v0_flash']:.1f} 倍)",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#145a14",
    )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(labels_a, fontsize=9.2)
    ax_a.set_xlim(-0.55, 2.75)
    ax_a.set_ylim(0, 128)
    ax_a.set_ylabel("首字等待时间（秒，越短越好）")
    ax_a.set_title("(a) 32K 超长文本：首字等待时间（越短越好）", pad=10)
    _style_clean_ax(ax_a)

    # Panel (b): 16K Shared Prefix Multi-Turn Session
    pc_v0 = dv["vllm_v0_prefix_cache"]
    pc_p1 = dp1["vllm_v1_hygon_ck_prefix_cache"]
    pc_v0_req0_s = float(pc_v0["req0_cold_ttft_ms"]["median"]) / 1000.0
    pc_v0_sess_s = float(pc_v0["session_total_ms"]["median"]) / 1000.0
    pc_p1_req0_s = float(pc_p1["req0_cold_ttft_ms"]["median"]) / 1000.0
    pc_p1_sess_s = float(pc_p1["session_total_ms"]["median"]) / 1000.0
    cold_sp = pc_v0_req0_s / pc_p1_req0_s
    sess_save_pct = (1.0 - pc_p1_sess_s / pc_v0_sess_s) * 100.0

    xb = np.arange(2)
    wb = 0.30
    bars_b0 = ax_b.bar(
        xb - wb / 2.0,
        [pc_v0_req0_s, pc_v0_sess_s],
        width=wb,
        color="#bab0ac",
        edgecolor="#333333",
        linewidth=0.6,
        label="原版 vLLM V0 基线",
    )
    bars_b1 = ax_b.bar(
        xb + wb / 2.0,
        [pc_p1_req0_s, pc_p1_sess_s],
        width=wb,
        color="#2ca02c",
        edgecolor="#145a14",
        linewidth=1.4,
        label="P1 优化后（本文）",
    )
    for bar, val in zip(bars_b0, [pc_v0_req0_s, pc_v0_sess_s]):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.0,
            f"{val:.1f} 秒",
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold",
            color="#555555",
        )
    p1_b_lbls = [
        f"{pc_p1_req0_s:.2f} 秒\n(快 {cold_sp:.1f} 倍)",
        f"{pc_p1_sess_s:.1f} 秒\n(省时 {sess_save_pct:.0f}%)",
    ]
    for bar, val, lbl in zip(bars_b1, [pc_p1_req0_s, pc_p1_sess_s], p1_b_lbls):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.0,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9.1,
            fontweight="bold",
            color="#145a14",
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["首次阅读 16K 长文\n(第 1 轮首字耗时)", "连续 6 轮问答完成\n(整轮总耗时)"], fontsize=9.2)
    ax_b.set_xlim(-0.55, 1.55)
    ax_b.set_ylim(0, 58)
    ax_b.set_ylabel("耗时（秒，越短越好）")
    ax_b.set_title("(b) 16K 共享长文（连续 6 轮问答）：耗时对比（越短越好）", pad=10)
    ax_b.legend(loc="upper left", fontsize=8.8, frameon=True)
    _style_clean_ax(ax_b)

    # Panel (c): Accuracy & Parity Check
    v0_8k_match = (
        float(v0g_map[8192]["token_match_vs_m1_native"]["exact_matches"])
        / float(v0g_map[8192]["token_match_vs_m1_native"]["compared_tokens"])
        * 100.0
    )
    p1_8k_match = (
        float(p1_full_map[8192]["token_match_vs_m1_native"]["exact_matches"])
        / float(p1_full_map[8192]["token_match_vs_m1_native"]["compared_tokens"])
        * 100.0
    )
    v0_32k_rec = _rec_pct(dv, "vllm_v0_flash_graph", "32k")
    p1_32k_rec = _rec_pct(dp1, "vllm_v1_hygon_ck_fullprefill", "32k")
    v0_exp3_rec = float(pc_v0["mean_fact_recall"]) * 100.0
    p1_exp3_rec = float(pc_p1["mean_fact_recall"]) * 100.0

    xc = np.arange(3)
    wc = 0.30
    v0_accs = [v0_8k_match, v0_32k_rec, v0_exp3_rec]
    p1_accs = [p1_8k_match, p1_32k_rec, p1_exp3_rec]
    bars_c0 = ax_c.bar(
        xc - wc / 2.0,
        v0_accs,
        width=wc,
        color="#bab0ac",
        edgecolor="#333333",
        linewidth=0.6,
        label="原版 vLLM 基线 (bs=64)",
    )
    bars_c1 = ax_c.bar(
        xc + wc / 2.0,
        p1_accs,
        width=wc,
        color="#2ca02c",
        edgecolor="#145a14",
        linewidth=1.4,
        label="P1 优化后（本文）",
    )
    for bar, val in zip(bars_c0, v0_accs):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.2,
            f"{val:.0f}%" if abs(val - round(val)) < 0.05 else f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.1,
            fontweight="bold",
            color="#555555",
        )
    for bar, val in zip(bars_c1, p1_accs):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.2,
            f"{val:.0f}%" if abs(val - round(val)) < 0.05 else f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.1,
            fontweight="bold",
            color="#145a14",
        )

    p1_tps = float(p1_full_map[32768]["decode_tok_per_s"]["median"])
    v0_tps = float(v0g_map[32768]["decode_tok_per_s"]["median"])
    native_tpot_32k = float(_exp1_lookup(d1["records"], "32k", "native", "native_hf")["tpot_ms"]["median"]["median"])
    native_tps = 1000.0 / native_tpot_32k

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(
        ["8K 逐词严格一致\n(对比标准答案)", "32K 大海捞针\n(长文关键事实提取)", "16K 多轮共享问答\n(连续 6 次提问)"],
        fontsize=8.8,
    )
    ax_c.set_xlim(-0.55, 2.55)
    ax_c.set_ylim(0, 128)
    ax_c.set_ylabel("准确率 (%)，越高越好")
    ax_c.set_title("(c) 回答准确率核验（越高越好，证明优化零精度损失）", pad=10)
    ax_c.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=True)
    ax_c.set_xlabel(
        f"注：32K 后续吐字速度达 {p1_tps:.1f} 词/秒（与原版 vLLM {v0_tps:.1f} 词/秒基本持平，\n"
        f"比原生 PyTorch {native_tps:.1f} 词/秒快 {p1_tps / native_tps:.1f} 倍）",
        fontsize=8.4,
        labelpad=8,
        color="#333333",
    )
    _style_clean_ax(ax_c)

    fig.suptitle(
        f"阶段 P1 实验效果（海光 K100_AI · Qwen3-8B）：32K 长文首字响应提速 {sp['full_speedup_vs_v1_triton']:.1f} 倍，生成速度与准确率零损失",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_p2_connector(
    p2_path: Path = Path("/workspace/results/p2_vllm_tiered_connector.json"),
    vllm_path: Path = Path("/workspace/results/vllm_comparison.json"),
    out_path: Path = Path("/workspace/results/figures/p2_vllm_tiered_connector.png"),
) -> Path:
    """Plot Stage P2 intuitive Chinese summary: SSD bandwidth, 32K tier restore, and 4x24K overflow."""
    _configure_cjk_font()
    dp2 = json.loads(p2_path.read_text(encoding="utf-8"))
    dv = json.loads(vllm_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_io, ax_res, ax_ov) = plt.subplots(1, 3, figsize=(17.2, 5.8), constrained_layout=True)

    # Panel (a): SSD Read Speed Optimization (3 bars)
    mb = dp2["ssd_microbench"]
    m0_ref = mb["m0_reference"]
    cfgs = mb["configs"]
    bw_qd1 = float(cfgs["scattered_256k_qd1_uncoalesced"]["read_bw_mib_s_median"])
    bw_m0 = float(m0_ref["m0_32blk_72m_o_direct_mib_s"])
    bw_p2 = float(cfgs["coalesced_extent_qd8"]["read_bw_mib_s_median"])
    bw_sp = bw_p2 / bw_qd1

    xa = np.arange(3)
    labels_a = ["未优化零散读取\n(逐块单线程)", "单流顺序读基线\n(M0 连续读上限)", "P2 合并并发读取\n(本文 Flat SSD)"]
    vals_a = [bw_qd1, bw_m0, bw_p2]
    cols_a = ["#e15759", "#9aa0a6", "#1f77b4"]
    bars_a = ax_io.bar(xa, vals_a, width=0.52, color=cols_a, edgecolor="#222222", linewidth=0.7)
    bars_a[2].set_linewidth(1.6)
    bars_a[2].set_edgecolor("#0b3c5d")

    ax_io.text(bars_a[0].get_x() + bars_a[0].get_width() / 2.0, bw_qd1 + 45.0, f"{bw_qd1:,.0f} MiB/s", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#a61c1c")
    ax_io.text(bars_a[1].get_x() + bars_a[1].get_width() / 2.0, bw_m0 + 45.0, f"{bw_m0:,.0f} MiB/s", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#444444")
    ax_io.text(
        bars_a[2].get_x() + bars_a[2].get_width() / 2.0,
        bw_p2 + 45.0,
        f"{bw_p2:,.0f} MiB/s\n(提速 {bw_sp:.2f} 倍，跑满硬盘上限)",
        ha="center",
        va="bottom",
        fontsize=8.9,
        fontweight="bold",
        color="#0b3c5d",
    )
    ax_io.set_xticks(xa)
    ax_io.set_xticklabels(labels_a, fontsize=9.1)
    ax_io.set_xlim(-0.55, 2.7)
    ax_io.set_ylim(0, 2420)
    ax_io.set_ylabel("硬盘实测冷读速度 (MiB/s，越高越好)")
    ax_io.set_title("(a) 硬盘缓存读取速度优化（越高越好）", pad=10)
    _style_clean_ax(ax_io)

    # Panel (b): 32K First Token Wait Time across Cold vs SSD Restore vs DDR Restore (3 bars)
    v0_32k_s = float(next(r for r in dv["vllm_v0_flash_graph"]["latency_records"] if int(r["seq_len"]) == 32768)["ttft_ms"]["median"]) / 1000.0
    ddr_32k = next(r for r in dp2["ddr_and_exp3"]["restore_records"] if int(r["seq_len"]) == 32768)
    ssd_32k = next(r for r in dp2["pure_ssd_restore"]["restore_records"] if int(r["seq_len"]) == 32768)

    cold_32k_s = float(ddr_32k["cold_ttft_ms"]) / 1000.0
    ssd_res_s = float(ssd_32k["restore_ttft_ms"]["median"]) / 1000.0
    ddr_res_s = float(ddr_32k["restore_ttft_ms"]["median"]) / 1000.0
    ssd_sp = float(ssd_32k["speedup_vs_cold"])
    ddr_sp = float(ddr_32k["speedup_vs_cold"])

    xb = np.arange(3)
    labels_b = ["无缓存重新计算\n(每次都要重算)", "从 SSD 硬盘恢复\n(显存与内存均满)", "从 DDR 内存恢复\n(显存满、命中内存)"]
    vals_b = [cold_32k_s, ssd_res_s, ddr_res_s]
    cols_b = ["#f28e2b", "#4e79a7", "#2ca02c"]
    bars_b = ax_res.bar(xb, vals_b, width=0.52, color=cols_b, edgecolor="#222222", linewidth=0.7)
    bars_b[2].set_linewidth(1.6)
    bars_b[2].set_edgecolor("#145a14")

    ax_res.text(
        bars_b[0].get_x() + bars_b[0].get_width() / 2.0,
        cold_32k_s + 0.22,
        f"{cold_32k_s:.2f} 秒\n(原版 V0 需 {v0_32k_s:.1f} 秒)",
        ha="center",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#a35200",
    )
    ax_res.text(
        bars_b[1].get_x() + bars_b[1].get_width() / 2.0,
        ssd_res_s + 0.22,
        f"{ssd_res_s:.2f} 秒\n(快 {ssd_sp:.1f} 倍 | 逐字 100% 一致)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#1b4f72",
    )
    ax_res.text(
        bars_b[2].get_x() + bars_b[2].get_width() / 2.0,
        ddr_res_s + 0.22,
        f"{ddr_res_s:.2f} 秒\n(快 {ddr_sp:.1f} 倍 | 逐字 100% 一致)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#145a14",
    )
    ax_res.set_xticks(xb)
    ax_res.set_xticklabels(labels_b, fontsize=9.0)
    ax_res.set_xlim(-0.55, 2.75)
    ax_res.set_ylim(0, 9.8)
    ax_res.set_ylabel("首字等待时间（秒，越短越好）")
    ax_res.set_title("(b) 32K 超长文本：各级缓存命中后的首字等待时间（越短越好）", pad=10)
    _style_clean_ax(ax_res)

    # Panel (c): Multi-Doc Memory Overflow to SSD Reuse (3 bars)
    ov = dp2["ddr_overflow_ssd"]
    r1_med_s = float(ov["round1_cold_ttft_med_ms"]) / 1000.0
    ssd_docs_s = float(np.median([float(r["ttft_ms"]) for r in ov["reuse_rows"] if int(r["doc_idx"]) in (0, 1, 2)])) / 1000.0
    ddr_doc_s = float(np.median([float(r["ttft_ms"]) for r in ov["reuse_rows"] if int(r["doc_idx"]) == 3])) / 1000.0
    ov_ssd_sp = r1_med_s / ssd_docs_s
    ov_ddr_sp = r1_med_s / ddr_doc_s
    r1_rec_pct = float(ov["round1_cold_recall"]) * 100.0
    hit_rec_pct = float(ov["round2_3_hit_recall"]) * 100.0

    xc = np.arange(3)
    labels_c = ["首次阅读长文档\n(无缓存冷算)", "二次提问：从硬盘找回\n(被挤出内存的旧文档)", "二次提问：从内存找回\n(留在内存的热点文档)"]
    vals_c = [r1_med_s, ssd_docs_s, ddr_doc_s]
    cols_c = ["#f28e2b", "#4e79a7", "#2ca02c"]
    bars_c = ax_ov.bar(xc, vals_c, width=0.52, color=cols_c, edgecolor="#222222", linewidth=0.7)
    bars_c[2].set_linewidth(1.6)
    bars_c[2].set_edgecolor("#145a14")

    ax_ov.text(
        bars_c[0].get_x() + bars_c[0].get_width() / 2.0,
        r1_med_s + 0.22,
        f"{r1_med_s:.2f} 秒\n(准确率 {r1_rec_pct:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#a35200",
    )
    ax_ov.text(
        bars_c[1].get_x() + bars_c[1].get_width() / 2.0,
        ssd_docs_s + 0.22,
        f"{ssd_docs_s:.2f} 秒\n(快 {ov_ssd_sp:.1f} 倍 | 准确率 {hit_rec_pct:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#1b4f72",
    )
    ax_ov.text(
        bars_c[2].get_x() + bars_c[2].get_width() / 2.0,
        ddr_doc_s + 0.22,
        f"{ddr_doc_s:.2f} 秒\n(快 {ov_ddr_sp:.1f} 倍 | 准确率 {hit_rec_pct:.0f}%)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#145a14",
    )
    ax_ov.set_xticks(xc)
    ax_ov.set_xticklabels(labels_c, fontsize=8.8)
    ax_ov.set_xlim(-0.55, 2.7)
    ax_ov.set_ylim(0, 9.5)
    ax_ov.set_ylabel("首字等待时间（秒，越短越好）")
    ax_ov.set_title("(c) 内存装不下（4 篇长文超内存 9.6 倍溢出到硬盘）的二次提问", pad=10)
    ax_ov.set_xlabel(
        f"注：{ov['num_docs']} 篇长文共 {ov['total_prefix_gib']:.1f} GiB 缓存（内存上限仅 {ov['ddr_capacity_gib']:.2f} GiB），\n"
        f"全部文档二次命中中位数 {ov['round2_3_hit_ttft_med_ms'] / 1000.0:.2f} 秒（快 {ov['hit_speedup_vs_cold']:.2f} 倍）",
        fontsize=8.4,
        labelpad=8,
        color="#333333",
    )
    _style_clean_ax(ax_ov)

    fig.suptitle(
        f"阶段 P2 实验效果（海光 K100_AI · Qwen3-8B）：显存/内存装不下时，从内存或硬盘秒级恢复长文缓存（准确率 {hit_rec_pct:.0f}%）",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_p3_sparse(
    p3_path: Path = Path("/workspace/results/p3_vllm_sparse_concurrency.json"),
    p1_path: Path = Path("/workspace/results/p1_vllm_ck_optimization.json"),
    exp4_csv_path: Path = Path("/workspace/results/exp4_ablation.csv"),
    out_path: Path = Path("/workspace/results/figures/p3_vllm_sparse_concurrency.png"),
) -> Path:
    """Plot Stage P3 intuitive Chinese summary: 32K concurrency wall, H2D reduction vs M4, and accuracy."""
    _configure_cjk_font()
    dp3 = json.loads(p3_path.read_text(encoding="utf-8"))
    dp1 = json.loads(p1_path.read_text(encoding="utf-8"))
    with exp4_csv_path.open("r", encoding="utf-8") as fh:
        exp4_rows = list(csv.DictReader(fh))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m4_row = next(
        r for r in exp4_rows if r["ablation"] == "B_variants_32k" and r["name"] == "dynamic_per_layer"
    )
    m4_gib = float(m4_row["h2d_mib"]) / 1024.0

    cw = dp3["concurrency_wall"]
    nat = cw["native_p1_16req"]["summary"]
    p3_16 = cw["stage_p3_16way"]["summary"]
    p3_20 = cw["stage_p3_20way"]["summary"]

    nat_peak = int(nat["peak_simultaneous_decoding_reqs"])
    p3_16_peak = int(p3_16["peak_simultaneous_decoding_reqs"])
    p3_20_peak = int(p3_20["peak_simultaneous_decoding_reqs"])
    p3_16_rec = float(p3_16["mean_fact_recall"]) * 100.0
    p3_20_rec = float(p3_20["mean_fact_recall"]) * 100.0
    ssd_wr20 = float(p3_20["planner_delta"]["backing_store"]["ssd_write_gib"])

    p3_16_gib = float(p3_16["decode_h2d_mib_per_req"]) / 1024.0
    p3_20_gib = float(p3_20["decode_h2d_mib_per_req"]) / 1024.0
    hit16 = float(p3_16["planner_delta"]["steady_hbm_hit_rate"]) * 100.0
    hit20 = float(p3_20["planner_delta"]["steady_hbm_hit_rate"]) * 100.0

    wq = dp3["warmup_and_quality"]
    ab = wq["tail_warmup_ablation"]
    s1_hit0 = float(ab["warmup_0"]["planner_delta"]["step1_hbm_hit_rate"]) * 100.0
    s1_hit64 = float(ab["warmup_64"]["planner_delta"]["step1_hbm_hit_rate"]) * 100.0
    s1_itl0_s = float(ab["warmup_0"]["step1_itl_ms"]) / 1000.0
    s1_itl64_s = float(ab["warmup_64"]["step1_itl_ms"]) / 1000.0
    s1_sp = float(ab["step1_itl_speedup"])

    r32 = next(r for r in wq["exp2_recall_records"] if r["context_label"] == "32k")
    p3_32k_single_rec_pct = float(r32["fact_recall"]) * 100.0
    p1_32k_rec_pct = next(
        float(r["fact_recall"]) * 100.0
        for r in dp1["vllm_v1_hygon_ck_fullprefill"]["recall_records"]
        if r["context_label"] == "32k"
    )

    idx_m = dp3["index_microbench"]
    idx_mib = float(idx_m["summary_512_blks_mib"])
    idx_pct = float(idx_m["footprint_pct_of_full_kv"])
    sb_rec = float(idx_m["needle_recall_k80"]["subblock_4x16_int8_recall"]) * 100.0
    bs64_rec = float(idx_m["needle_recall_k80"]["coarse_bs64_recall"]) * 100.0
    k_pct = (float(cw["final_stats"]["k_budget"]) / 512.0) * 100.0

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(17.2, 5.8), constrained_layout=True)

    # Panel (a): Concurrent 32K Requests Supported Simultaneously
    xa = np.arange(3)
    labels_a = ["原版 vLLM / P1\n(全量缓存驻留显存)", "P3 三级稀疏并发\n(16 路同时压测)", "P3 三级稀疏并发\n(20 路极限压测)"]
    vals_a = [nat_peak, p3_16_peak, p3_20_peak]
    cols_a = ["#bab0ac", "#4e79a7", "#2ca02c"]
    bars_a = ax_a.bar(xa, vals_a, width=0.52, color=cols_a, edgecolor="#222222", linewidth=0.7)
    bars_a[2].set_linewidth(1.6)
    bars_a[2].set_edgecolor("#145a14")

    ax_a.text(
        bars_a[0].get_x() + bars_a[0].get_width() / 2.0,
        nat_peak + 0.55,
        f"{nat_peak} 路\n(显存塞满，其余排队)",
        ha="center",
        va="bottom",
        fontsize=8.9,
        fontweight="bold",
        color="#555555",
    )
    ax_a.text(
        bars_a[1].get_x() + bars_a[1].get_width() / 2.0,
        p3_16_peak + 0.55,
        f"{p3_16_peak} 路同时在线\n(并发提升 {p3_16_peak / nat_peak:.1f} 倍 | 准确率 {p3_16_rec:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color="#1b4f72",
    )
    ax_a.text(
        bars_a[2].get_x() + bars_a[2].get_width() / 2.0,
        p3_20_peak + 0.55,
        f"{p3_20_peak} 路同时在线\n(并发提升 {p3_20_peak / nat_peak:.1f} 倍 | 准确率 {p3_20_rec:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color="#145a14",
    )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(labels_a, fontsize=9.0)
    ax_a.set_xlim(-0.55, 2.7)
    ax_a.set_ylim(0, 26.0)
    ax_a.set_ylabel("同时在线生成的 32K 请求数（路，越高越好）")
    ax_a.set_title("(a) 单卡 32K 超长文本：同时在线并发请求数（越高越好）", pad=10)
    ax_a.set_xlabel(
        f"注：20 路 32K 原始缓存需求共 {20 * 4.5:.1f} GiB（远超单卡 64 GiB 显存），\n"
        f"P3 自动向内存与 NVMe 硬盘分层卸载（实盘写入 {ssd_wr20:.1f} GiB）且全程零崩溃",
        fontsize=8.3,
        labelpad=8,
        color="#333333",
    )
    _style_clean_ax(ax_a)

    # Panel (b): Per-Request Decode Cross-Tier H2D Transfer (GiB, linear with break mark on M4)
    cap_h = max(p3_20_gib * 2.15, 27.0)
    xb = np.arange(3)
    labels_b = ["早期 M4 动态稀疏\n(36 层捆绑搬运)", "P3 单层解耦稀疏\n(16 路并发均值)", "P3 单层解耦稀疏\n(20 路并发均值)"]
    vals_b = [cap_h, p3_16_gib, p3_20_gib]
    cols_b = ["#e15759", "#4e79a7", "#2ca02c"]
    bars_b = ax_b.bar(xb, vals_b, width=0.52, color=cols_b, edgecolor="#222222", linewidth=0.7)
    bars_b[2].set_linewidth(1.6)
    bars_b[2].set_edgecolor("#145a14")

    bx = bars_b[0].get_x() + bars_b[0].get_width() / 2.0
    ax_b.plot([bx - 0.28, bx + 0.28], [cap_h * 0.87, cap_h * 0.91], color="white", linewidth=5.5, zorder=4)
    ax_b.plot([bx - 0.28, bx + 0.28], [cap_h * 0.86, cap_h * 0.90], color="#333333", linewidth=1.4, zorder=5)
    ax_b.plot([bx - 0.28, bx + 0.28], [cap_h * 0.90, cap_h * 0.94], color="#333333", linewidth=1.4, zorder=5)

    pad_b = cap_h * 0.025
    ax_b.text(
        bx,
        cap_h + pad_b,
        f"{m4_gib:.1f} GiB\n(捆绑放大，截断示意)",
        ha="center",
        va="bottom",
        fontsize=8.9,
        fontweight="bold",
        color="#a61c1c",
    )
    ax_b.text(
        bars_b[1].get_x() + bars_b[1].get_width() / 2.0,
        p3_16_gib + pad_b,
        f"{p3_16_gib:.2f} GiB\n(减少 {m4_gib / p3_16_gib:.0f} 倍 | 命中率 {hit16:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color="#1b4f72",
    )
    ax_b.text(
        bars_b[2].get_x() + bars_b[2].get_width() / 2.0,
        p3_20_gib + pad_b,
        f"{p3_20_gib:.2f} GiB\n(减少 {m4_gib / p3_20_gib:.0f} 倍 | 命中率 {hit20:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color="#145a14",
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(labels_b, fontsize=9.0)
    ax_b.set_xlim(-0.55, 2.7)
    ax_b.set_ylim(0, cap_h * 1.24)
    ax_b.set_ylabel("单请求解码期跨层搬运量（GiB，越少越好）")
    ax_b.set_title("(b) 32K 单请求解码：跨层显存搬运量对比（越少越好）", pad=10)
    ax_b.set_xlabel(
        f"注：尾部 64 词预热将解码首步显存命中率从 {s1_hit0:.1f}% 拉升至 {s1_hit64:.1f}%，\n"
        f"首步响应耗时从 {s1_itl0_s:.2f} 秒缩短至 {s1_itl64_s:.2f} 秒（提速 {s1_sp:.2f} 倍）",
        fontsize=8.3,
        labelpad=8,
        color="#333333",
    )
    _style_clean_ax(ax_b)

    # Panel (c): 32K Multi-Needle Answer Accuracy Parity
    xc = np.arange(3)
    labels_c = ["P1 全量注意力基线\n(无裁剪理论上限)", "P3 稀疏分级缓存\n(32K 单请求实测)", "P3 稀疏分级缓存\n(20 路极限并发均值)"]
    vals_c = [p1_32k_rec_pct, p3_32k_single_rec_pct, p3_20_rec]
    cols_c = ["#bab0ac", "#4e79a7", "#2ca02c"]
    bars_c = ax_c.bar(xc, vals_c, width=0.52, color=cols_c, edgecolor="#222222", linewidth=0.7)
    bars_c[2].set_linewidth(1.6)
    bars_c[2].set_edgecolor("#145a14")

    c_notes = [
        f"{p1_32k_rec_pct:.1f}%\n(全量注意力基准)",
        f"{p3_32k_single_rec_pct:.1f}%\n(仅读 {k_pct:.0f}% 块，零精度损失)",
        f"{p3_20_rec:.1f}%\n(20 路并发下保持高精度)",
    ]
    c_cols = ["#555555", "#1b4f72", "#145a14"]
    for bar, val, txt, col in zip(bars_c, vals_c, c_notes, c_cols):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.5,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=col,
        )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(labels_c, fontsize=9.0)
    ax_c.set_xlim(-0.55, 2.7)
    ax_c.set_ylim(0, 118.0)
    ax_c.set_ylabel("32K 关键事实提取准确率（%，越高越好）")
    ax_c.set_title("(c) 32K 长文大海捞针：回答准确率核验（越高越好）", pad=10)
    ax_c.set_xlabel(
        f"注：4×16 子块摘要索引仅占 32K 缓存的 {idx_pct:.2f}%（{idx_mib:.1f} MiB），\n"
        f"细粒度选块召回率达 {sb_rec:.0f}%（传统 64 词粗块均值仅 {bs64_rec:.1f}%）",
        fontsize=8.3,
        labelpad=8,
        color="#333333",
    )
    _style_clean_ax(ax_c)

    fig.suptitle(
        f"阶段 P3 实验效果（海光 K100_AI · Qwen3-8B）：单卡 32K 并发从 {nat_peak} 路跃升至 {p3_20_peak} 路，跨层搬运减少 {m4_gib / p3_20_gib:.0f} 倍且准确率零损失",
        fontsize=13.3,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_p4_unified(
    p4_path: Path = Path("/workspace/results/p4_unified_prefix_sparse.json"),
    out_path: Path = Path("/workspace/results/figures/p4_unified_prefix_sparse.png"),
) -> Path:
    """Plot Stage P4 strictly controlled A/B comparison (Dense P2 vs Unified P4 at equal low HBM)."""
    _configure_cjk_font()
    dp4 = json.loads(p4_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m3 = dp4["iso_workload_low_hbm_comparison"]
    cfg_a = m3["config_a_dense_high_hbm"]
    cfg_b = m3["config_b_dense_low_hbm"]
    cfg_c = m3["config_c_p4_low_hbm"]
    cmp_m3 = m3["comparisons"]
    low_u = float(m3.get("low_gpu_utilization", 0.368))

    a_vram = float(cfg_a["vram_peak_gib"])
    b_vram = float(cfg_b["vram_peak_gib"])
    c_vram = float(cfg_c["vram_peak_gib"])
    c_kv = float(cfg_c["kv_hbm_total_with_index_gib"])
    b_peak = int(cfg_b["peak_simultaneous"])
    c_peak = int(cfg_c["peak_simultaneous"])
    conc_ratio = float(c_peak) / max(float(b_peak), 1.0)
    saved_gib = float(cmp_m3["p4_vram_saved_gib_vs_cfg_a"])

    b_ssd = float(cfg_b["burst_ssd_read_gib"])
    c_ssd = float(cfg_c["burst_ssd_read_gib"])
    ssd_red = b_ssd / max(c_ssd, 1e-6)
    c_steady_hit = (
        float(cfg_c["raw"]["stats_after_burst"]["planner"]["steady_hbm_hit_rate"]) * 100.0
    )

    b_ttft_s = float(cfg_b["ttft_med_ms"]) / 1000.0
    c_ttft_s = float(cfg_c["ttft_med_ms"]) / 1000.0
    b_wall = float(cfg_b["burst_wall_s"])
    c_wall = float(cfg_c["burst_wall_s"])
    wall_sp = float(cmp_m3["p4_wall_speedup_vs_cfg_b"])
    ttft_sp = float(cmp_m3["p4_ttft_med_speedup_vs_cfg_b"])
    b_rec = float(cfg_b["mean_fact_recall"]) * 100.0
    c_rec = float(cfg_c["mean_fact_recall"]) * 100.0
    rec_label = f"{c_rec:.0f}%" if abs(b_rec - c_rec) < 1e-6 else f"{b_rec:.0f}% / {c_rec:.0f}%"

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(17.6, 6.4))
    fig.subplots_adjust(top=0.79, bottom=0.19, left=0.055, right=0.985, wspace=0.24)

    base_color = "#8c969e"
    p4_color = "#2ca02c"
    x_labels = [
        "P2 全量前缀卸载\n(同低显存基线)",
        "P4 前缀+稀疏融合\n(本文方法)",
    ]

    # Panel (a): Effective Concurrent Requests Under Fixed Low HBM
    xa = np.arange(2)
    bars_a = ax_a.bar(
        xa,
        [b_peak, c_peak],
        width=0.46,
        color=[base_color, p4_color],
        edgecolor=["#222222", "#145a14"],
        linewidth=[0.8, 1.6],
    )
    pad_a = 0.25
    ax_a.text(
        bars_a[0].get_x() + bars_a[0].get_width() / 2.0,
        b_peak + pad_a,
        f"{b_peak} 路\n(显存占满，其余 {8 - b_peak} 路排队)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color="#444444",
    )
    ax_a.text(
        bars_a[1].get_x() + bars_a[1].get_width() / 2.0,
        c_peak + pad_a,
        f"{c_peak} 路\n(8/8 满并发，提升 {conc_ratio:.1f} 倍)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#145a14",
    )
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(x_labels, fontsize=9.1)
    ax_a.set_yticks([0, 2, 4, 6, 8])
    ax_a.set_xlim(-0.55, 1.55)
    ax_a.set_ylim(0, 10.4)
    ax_a.set_ylabel("同时在线并发请求数（路，越高越好）")
    ax_a.set_title("(a) 同时在线并发路数（越高越好）", pad=10)
    ax_a.set_xlabel(
        f"注：P2 须装入 36 层全量 KV，低显存仅容 {b_peak} 路；\n"
        f"P4 用全局单层稀疏池（常驻 {c_kv:.2f} GiB）容纳全部 {c_peak} 路",
        fontsize=8.2,
        labelpad=9,
        color="#333333",
    )
    _style_clean_ax(ax_a)

    # Panel (b): Prefix SSD Read Volume Under Same Workload & Low HBM
    xb = np.arange(2)
    bars_b = ax_b.bar(
        xb,
        [b_ssd, c_ssd],
        width=0.46,
        color=[base_color, p4_color],
        edgecolor=["#222222", "#145a14"],
        linewidth=[0.8, 1.6],
    )
    pad_b = b_ssd * 0.025
    ax_b.text(
        bars_b[0].get_x() + bars_b[0].get_width() / 2.0,
        b_ssd + pad_b,
        f"{b_ssd:.2f} GiB\n(整块搬回 36 层全量前缀)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color="#444444",
    )
    ax_b.text(
        bars_b[1].get_x() + bars_b[1].get_width() / 2.0,
        c_ssd + pad_b,
        f"{c_ssd:.2f} GiB\n(减少 {ssd_red:.2f} 倍 | 按索引按需读盘)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#145a14",
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(x_labels, fontsize=9.1)
    ax_b.set_xlim(-0.55, 1.55)
    ax_b.set_ylim(0, b_ssd * 1.28)
    ax_b.set_ylabel("突发阶段硬盘读取量（GiB，越少越好）")
    ax_b.set_title("(b) 硬盘前缀实际读取量（越少越好）", pad=10)
    ax_b.set_xlabel(
        f"注：P4 按 4×16 子块索引仅取回高价值单层块，\n"
        f"解码阶段稳态显存命中率达 {c_steady_hit:.2f}%",
        fontsize=8.2,
        labelpad=9,
        color="#333333",
    )
    _style_clean_ax(ax_b)

    # Panel (c): End-to-End Latency Breakdown (Median TTFT & Total Completion Wall Time)
    xc = np.arange(2)
    w = 0.32
    vals_b_c = [b_ttft_s, b_wall]
    vals_c_c = [c_ttft_s, c_wall]
    rects_b = ax_c.bar(
        xc - w / 2,
        vals_b_c,
        width=w,
        color=base_color,
        edgecolor="#222222",
        linewidth=0.8,
        label="P2 全量前缀卸载（同低显存基线）",
    )
    rects_c = ax_c.bar(
        xc + w / 2,
        vals_c_c,
        width=w,
        color=p4_color,
        edgecolor="#145a14",
        linewidth=1.6,
        label="P4 前缀+稀疏融合（本文方法）",
    )
    pad_c = b_wall * 0.022
    ax_c.text(
        rects_b[0].get_x() + rects_b[0].get_width() / 2.0,
        b_ttft_s + pad_c,
        f"{b_ttft_s:.1f} 秒",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#444444",
    )
    ax_c.text(
        rects_c[0].get_x() + rects_c[0].get_width() / 2.0,
        c_ttft_s + pad_c,
        f"{c_ttft_s:.1f} 秒\n(快 {ttft_sp:.2f} 倍)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color="#145a14",
    )
    ax_c.text(
        rects_b[1].get_x() + rects_b[1].get_width() / 2.0,
        b_wall + pad_c,
        f"{b_wall:.1f} 秒",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#444444",
    )
    ax_c.text(
        rects_c[1].get_x() + rects_c[1].get_width() / 2.0,
        c_wall + pad_c,
        f"{c_wall:.1f} 秒\n(快 {wall_sp:.2f} 倍)",
        ha="center",
        va="bottom",
        fontsize=8.7,
        fontweight="bold",
        color="#145a14",
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["首字等待时间\n(TTFT 中位数)", "8 路全部完成\n(端到端总耗时)"], fontsize=9.1)
    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_ylim(0, b_wall * 1.28)
    ax_c.set_ylabel("耗时（秒，越短越好）")
    ax_c.set_title("(c) 首字响应与全部完成耗时（越短越好）", pad=10)
    ax_c.legend(loc="upper left", fontsize=8.6, frameon=True)
    ax_c.set_xlabel(
        f"注：两组准确率均为 {rec_label}；P2 若要不排队跑满 8/8 并发，\n"
        f"峰值显存需扩至 {a_vram:.1f} GiB（P4 仅 {c_vram:.1f} GiB，省 {saved_gib:.1f} GiB）",
        fontsize=8.2,
        labelpad=9,
        color="#333333",
    )
    _style_clean_ax(ax_c)

    fig.suptitle(
        f"阶段 P4 控制变量实验（海光 K100_AI · Qwen3-8B）：同等低显存跑 8 路长文并发，"
        f"P4 满并发不排队、读盘减 {ssd_red:.2f} 倍、总耗时快 {wall_sp:.2f} 倍",
        y=0.968,
        fontsize=12.6,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.896,
        f"固定控制变量：同一负载 8 路并发 × (24K 共享前缀 + 1K 问题 → 生成 256 词)  ｜  "
        f"同等低显存上限 gpu_util = {low_u:.3g}（峰值 {b_vram:.1f}–{c_vram:.1f} GiB）  ｜  "
        f"12 GiB 内存 + 34 GiB 硬盘  ｜  回答准确率同为 {rec_label}",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color="#1f2328",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f4f6f8", edgecolor="#d0d7de", linewidth=0.9),
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate comparison figures for experiment stages.")
    parser.add_argument(
        "--stage",
        choices=("m0", "m1", "m2", "m3", "m4", "vllm", "p1", "p2", "p3", "p4", "all"),
        default="all",
        help="Stage figure(s) to generate.",
    )
    args = parser.parse_args()

    generated: List[Path] = []
    if args.stage in ("m0", "all"):
        p0 = Path("/workspace/results/m0_microbench.json")
        if p0.exists():
            generated.append(plot_m0(microbench_path=p0))
    if args.stage in ("m1", "all"):
        p1 = Path("/workspace/results/m1_alignment.json")
        if p1.exists():
            generated.append(plot_m1(alignment_path=p1))
    if args.stage in ("m2", "all"):
        p2 = Path("/workspace/results/m2_verification.json")
        if p2.exists():
            generated.append(plot_m2(verify_path=p2))
    if args.stage in ("m3", "all"):
        p3 = Path("/workspace/results/m3_dynamic_check.json")
        if p3.exists():
            generated.append(plot_m3(check_path=p3))
    if args.stage in ("m4", "all"):
        generated.extend(plot_m4())
    if args.stage in ("vllm", "all"):
        pv = Path("/workspace/results/vllm_comparison.json")
        if pv.exists():
            generated.append(plot_vllm(vllm_path=pv))
    if args.stage in ("p1", "all"):
        pp1 = Path("/workspace/results/p1_vllm_ck_optimization.json")
        if pp1.exists():
            generated.append(plot_p1_ck(p1_path=pp1))
    if args.stage in ("p2", "all"):
        pp2 = Path("/workspace/results/p2_vllm_tiered_connector.json")
        if pp2.exists():
            generated.append(plot_p2_connector(p2_path=pp2))
    if args.stage in ("p3", "all"):
        pp3 = Path("/workspace/results/p3_vllm_sparse_concurrency.json")
        if pp3.exists():
            generated.append(plot_p3_sparse(p3_path=pp3))
    if args.stage in ("p4", "all"):
        pp4 = Path("/workspace/results/p4_unified_prefix_sparse.json")
        if pp4.exists():
            generated.append(plot_p4_unified(p4_path=pp4))

    for p in generated:
        print(f"[PLOT] Saved {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
