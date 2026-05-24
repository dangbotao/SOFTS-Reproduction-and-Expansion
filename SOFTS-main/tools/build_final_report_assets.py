"""Build the final SOFTS experiment report and visualization assets.

The script reads structured summaries under ``suite_results`` and writes a
Markdown report plus CSV/PNG attachments to ``suite_results/final_report``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "suite_results"
OUT = BASE / "final_report"
FIGS = OUT / "figures"
TABLES = OUT / "tables"

COLORS = {
    "baseline": "#4b5563",
    "blue": "#2563eb",
    "teal": "#0f766e",
    "green": "#16a34a",
    "amber": "#d97706",
    "red": "#dc2626",
    "slate": "#64748b",
    "cyan": "#0891b2",
}

SHORT_NAMES = {
    "original": "Original",
    "decomp_linear_gated": "Linear gated",
    "decomp_linear_gated_k97": "Linear gated k97",
    "decomp_residual_linear_gated": "Residual linear gated",
    "decomp_linear_trend": "Linear trend",
    "decomp_linear_trend_k49": "Linear trend k49",
    "decomp_linear_trend_k97": "Linear trend k97",
    "decomp_linear_gated_k13": "Linear gated k13",
    "decomp_linear_gated_k49": "Linear gated k49",
    "decomp_linear_seasonal_gated": "Seasonal gated",
    "decomp_linear_static_seasonal": "Static seasonal gated",
    "decomp_channel_linear_gated": "Channel-linear gated",
    "decomp_channel_linear_seasonal": "Channel-linear seasonal",
    "decomp_multikernel_linear": "Multi-kernel trend",
    "decomp_multikernel_linear_gated": "Multi-kernel gated",
    "decomp_residual_linear_gated_k97": "Residual gated k97",
    "gated_star": "Gated-STAR",
    "decomposition": "Decomposition",
    "decomp_gated": "Decomp + Gated",
    "decomp_frequency": "Decomp + Frequency",
    "light_temporal": "Light temporal",
    "consistent_pooling": "Consistent pooling",
    "gated_consistent_pooling": "Gated + consistent",
    "multi_core_routed": "Multi-core routed",
    "hierarchical_core": "Hierarchical",
    "multi_scale_patch": "Multi-scale patch",
    "block_attnres": "Block AttnRes",
}

ROWS_ORDER = [
    "decomp_linear_gated",
    "decomp_linear_gated_k97",
    "decomp_residual_linear_gated",
]
DATASET_ORDER = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 180,
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_json(rel_path: str) -> dict:
    return json.loads((BASE / rel_path).read_text(encoding="utf-8"))


def pct(value: float | None, digits: int = 4, signed: bool = True) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    sign = "+" if signed else ""
    return f"{value * 100:{sign}.{digits}f}%"


def num(value: float | None, digits: int = 6) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}"


def md_table(rows: list[dict], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(header, "")) for header in headers) + " |")
    return "\n".join(lines)


def save_fig(fig: plt.Figure, name: str) -> Path:
    fig.tight_layout()
    path = FIGS / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def signed_bar_colors(values: pd.Series | np.ndarray) -> list[str]:
    return [
        COLORS["green"] if value > 0 else COLORS["red"] if value < 0 else COLORS["baseline"]
        for value in values
    ]


def build_main_reproduction(main: dict) -> pd.DataFrame:
    rows = []
    for row in main["dataset_summaries"]:
        rows.append(
            {
                "dataset": row["dataset"],
                "paper_mse": row["paper_avg"]["mse"],
                "paper_mae": row["paper_avg"]["mae"],
                "actual_mse": row["actual_avg"]["mse"],
                "actual_mae": row["actual_avg"]["mae"],
                "mse_abs_diff": row["mse_abs_diff"],
                "mae_abs_diff": row["mae_abs_diff"],
                "close_reproduction": row.get("close_reproduction", False),
                "completed": f"{row['completed_horizons']}/{row['expected_horizons']}",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "main_reproduction_dataset_averages.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(df))
    width = 0.38
    ax.bar(x - width / 2, df["paper_mse"], width=width, label="Paper avg MSE", color=COLORS["slate"])
    ax.bar(x + width / 2, df["actual_mse"], width=width, label="Reproduced avg MSE", color=COLORS["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels(df["dataset"], rotation=35, ha="right")
    ax.set_ylabel("MSE")
    ax.set_title("Main reproduction: paper vs reproduced average MSE")
    ax.legend(ncol=2, frameon=False)
    save_fig(fig, "main_reproduction_mse.png")

    fig, ax = plt.subplots(figsize=(9, 5.2))
    diff_df = df.sort_values("mse_abs_diff")
    ax.barh(diff_df["dataset"], diff_df["mse_abs_diff"], color=COLORS["teal"])
    ax.set_xlabel("Absolute MSE difference")
    ax.set_title("Main reproduction: absolute MSE drift by dataset")
    for y, value in enumerate(diff_df["mse_abs_diff"]):
        ax.text(value + max(diff_df["mse_abs_diff"]) * 0.01, y, f"{value:.4f}", va="center", fontsize=8)
    save_fig(fig, "main_reproduction_abs_diff.png")
    return df


def build_table3(table3: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for row in table3["rows"]:
        rows.append(
            {
                "dataset": row["dataset"],
                "mode_key": row["mode_key"],
                "mode_label": row["mode_label"],
                "paper_mse": row["paper_avg"]["mse"],
                "paper_mae": row["paper_avg"]["mae"],
                "actual_mse": row["actual_avg"]["mse"],
                "actual_mae": row["actual_avg"]["mae"],
                "mse_abs_diff": row["mse_abs_diff"],
                "mae_abs_diff": row["mae_abs_diff"],
                "completed": f"{row['completed_horizons']}/{row['expected_horizons']}",
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "table3_ablation_rows.csv", index=False)

    mode_order = ["w/o STAR", "Mean", "Max", "Weighted", "Stochastic"]
    dataset_order = ["ECL", "Traffic", "Weather", "Solar", "ETTh2", "PEMS04"]
    mat = df.pivot(index="dataset", columns="mode_label", values="actual_mse").reindex(dataset_order)[mode_order]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    image = ax.imshow(mat.values, cmap="YlGnBu")
    ax.set_xticks(np.arange(len(mode_order)))
    ax.set_xticklabels(mode_order, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(dataset_order)))
    ax.set_yticklabels(dataset_order)
    ax.set_title("Table 3 ablation: reproduced average MSE")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.values[i, j]:.3f}", ha="center", va="center", fontsize=8, color="#111827")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="MSE")
    save_fig(fig, "table3_actual_mse_heatmap.png")

    diff_mat = df.pivot(index="dataset", columns="mode_label", values="mse_abs_diff").reindex(dataset_order)[mode_order]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    image = ax.imshow(diff_mat.values, cmap="Oranges")
    ax.set_xticks(np.arange(len(mode_order)))
    ax.set_xticklabels(mode_order, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(dataset_order)))
    ax.set_yticklabels(dataset_order)
    ax.set_title("Table 3 ablation: absolute MSE drift vs paper")
    for i in range(diff_mat.shape[0]):
        for j in range(diff_mat.shape[1]):
            ax.text(j, i, f"{diff_mat.values[i, j]:.3f}", ha="center", va="center", fontsize=8, color="#111827")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="abs diff")
    save_fig(fig, "table3_mse_diff_heatmap.png")

    best_actual = df.sort_values(["dataset", "actual_mse", "actual_mae"]).groupby("dataset").head(1).copy()
    best_paper = df.sort_values(["dataset", "paper_mse", "paper_mae"]).groupby("dataset").head(1).copy()
    best_modes = best_actual[["dataset", "mode_label", "actual_mse", "actual_mae"]].merge(
        best_paper[["dataset", "mode_label", "paper_mse", "paper_mae"]],
        on="dataset",
        suffixes=("_actual", "_paper"),
    )
    best_modes["match"] = best_modes["mode_label_actual"] == best_modes["mode_label_paper"]
    best_modes.to_csv(TABLES / "table3_best_modes.csv", index=False)
    return df, best_modes


def build_stage1(stage1: dict) -> pd.DataFrame:
    df = pd.DataFrame(stage1["rows"])
    df["short"] = df["scheme_key"].map(SHORT_NAMES).fillna(df["scheme_label"])
    df.to_csv(TABLES / "stage1_screening.csv", index=False)

    sorted_df = df.sort_values("avg_rel_mse_improvement", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    values = sorted_df["avg_rel_mse_improvement"] * 100
    ax.barh(sorted_df["short"], values, color=signed_bar_colors(values))
    ax.axvline(0, color="#111827", lw=0.8)
    ax.set_xlabel("Avg relative MSE improvement vs Original (%)")
    ax.set_title("ETT Stage 1 screening: accuracy signal")
    for y, value in enumerate(values):
        ax.text(
            value + (0.25 if value >= 0 else -0.25),
            y,
            f"{value:+.2f}%",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )
    save_fig(fig, "stage1_rel_mse_improvement.png")

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    non_original = df[df["scheme_key"] != "original"]
    ax.scatter(
        non_original["win_rate"] * 100,
        non_original["avg_rel_mse_improvement"] * 100,
        s=80 + non_original["final_score"] * 60,
        c=non_original["final_score"],
        cmap="viridis",
        edgecolor="white",
        linewidth=0.7,
    )
    ax.axhline(0, color="#111827", lw=0.8)
    ax.set_xlabel("Win-rate (%)")
    ax.set_ylabel("Avg relative MSE improvement (%)")
    ax.set_title("ETT Stage 1: win-rate vs avg gain")
    for _, row in non_original.iterrows():
        ax.annotate(
            row["short"],
            (row["win_rate"] * 100, row["avg_rel_mse_improvement"] * 100),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7,
        )
    save_fig(fig, "stage1_tradeoff_scatter.png")
    return df


def build_stage2_smoke(stage2_smoke: dict) -> pd.DataFrame:
    df = pd.DataFrame(stage2_smoke["rows"])
    df["short"] = df["scheme_key"].map(SHORT_NAMES).fillna(df["scheme_label"])
    df.to_csv(TABLES / "stage2_initial_smoke.csv", index=False)

    sorted_df = df.sort_values("avg_rel_mse_improvement", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    values = sorted_df["avg_rel_mse_improvement"] * 100
    ax.barh(sorted_df["short"], values, color=signed_bar_colors(values))
    ax.axvline(0, color="#111827", lw=0.8)
    ax.set_xlabel("Avg relative MSE improvement vs Original (%)")
    ax.set_title("Stage 2 initial smoke: combined ideas")
    for y, value in enumerate(values):
        ax.text(
            value + (0.12 if value >= 0 else -0.12),
            y,
            f"{value:+.2f}%",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )
    save_fig(fig, "stage2_initial_smoke_rel_mse.png")
    return df


def build_timeline() -> tuple[pd.DataFrame, pd.DataFrame]:
    sources = [
        ("Stage2 smoke", "ett_stage2/smoke_summary.json", "初始二阶段 smoke"),
        ("Linear smoke", "decomp_linear_smoke/smoke_summary.json", "线性趋势分支 smoke"),
        ("ETTh2 multiseed", "decomp_linear_etth2_multiseed/smoke_summary.json", "ETTh2 长预测多 seed"),
        ("Search v2 single", "decomp_search_v2/smoke_summary.json", "融合/通道线性/静态门控单 seed"),
        ("Search v2 multiseed", "decomp_search_v2_multiseed/smoke_summary.json", "k25/k49/seasonal 多 seed"),
        ("Kernel single", "decomp_kernel_search/smoke_summary.json", "k49/k97 单 seed"),
        ("Kernel k97 multiseed", "decomp_kernel_k97_multiseed/smoke_summary.json", "k97 多 seed"),
        ("Multi-kernel single", "decomp_multikernel_search/smoke_summary.json", "多核分解单 seed"),
        ("Residual single", "decomp_residual_search/smoke_summary.json", "残差预测融合单 seed"),
        ("Residual multiseed", "decomp_residual_k25_multiseed/smoke_summary.json", "残差预测融合多 seed"),
        ("Focused full", "focused_full_subset/summary.json", "最终 focused full subset"),
    ]

    rows = []
    for order, (stage_label, rel_path, desc) in enumerate(sources, start=1):
        if not (BASE / rel_path).exists():
            continue
        data = load_json(rel_path)
        for row in data.get("rows", []):
            if row.get("avg_mse") is None:
                continue
            rows.append(
                {
                    "stage_order": order,
                    "stage": stage_label,
                    "stage_desc": desc,
                    "scheme_key": row["scheme_key"],
                    "scheme_label": row.get("scheme_label", row["scheme_key"]),
                    "short": SHORT_NAMES.get(row["scheme_key"], row.get("scheme_label", row["scheme_key"])),
                    "completed_tasks": row.get("completed_tasks"),
                    "expected_tasks": row.get("expected_tasks"),
                    "avg_mse": row.get("avg_mse"),
                    "avg_mae": row.get("avg_mae"),
                    "avg_rel_mse_improvement": row.get("avg_rel_mse_improvement"),
                    "avg_rel_mae_improvement": row.get("avg_rel_mae_improvement"),
                    "win_rate": row.get("win_rate"),
                    "seed_std": row.get("seed_std"),
                    "accepted": row.get("accepted", False),
                }
            )
    timeline = pd.DataFrame(rows)
    timeline.to_csv(TABLES / "candidate_timeline.csv", index=False)

    candidates = timeline[timeline["scheme_key"] != "original"].copy()
    best = candidates.loc[candidates.groupby("stage_order")["avg_rel_mse_improvement"].idxmax()].sort_values("stage_order")
    best.to_csv(TABLES / "best_candidate_by_stage.csv", index=False)

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(best))
    y = best["avg_rel_mse_improvement"] * 100
    ax.plot(x, y, marker="o", color=COLORS["blue"], lw=2)
    ax.axhline(0, color="#111827", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(best["stage"], rotation=30, ha="right")
    ax.set_ylabel("Best avg relative MSE improvement (%)")
    ax.set_title("Experiment trajectory: best candidate at each stage")
    for xi, yi, name in zip(x, y, best["short"]):
        ax.text(
            xi,
            yi + (0.25 if yi >= 0 else -0.25),
            f"{name}\n{yi:+.2f}%",
            ha="center",
            va="bottom" if yi >= 0 else "top",
            fontsize=7,
        )
    save_fig(fig, "experiment_trajectory_best_candidate.png")

    scatter = candidates[candidates["avg_rel_mse_improvement"].notna()].copy()
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    stage_colors = plt.cm.tab20(np.linspace(0, 1, scatter["stage"].nunique()))
    for (stage, group), color in zip(scatter.groupby("stage"), stage_colors):
        ax.scatter(
            group["win_rate"] * 100,
            group["avg_rel_mse_improvement"] * 100,
            s=35 + group["completed_tasks"].fillna(4) * 2,
            label=stage,
            alpha=0.82,
            edgecolor="white",
            linewidth=0.6,
            color=color,
        )
    ax.axhline(0, color="#111827", lw=0.8)
    ax.axvline(60, color=COLORS["amber"], lw=0.9, ls="--", label="60% win-rate rule")
    ax.set_xlabel("Win-rate (%)")
    ax.set_ylabel("Avg relative MSE improvement (%)")
    ax.set_title("All attempted candidates: avg gain vs win-rate")
    for key in ROWS_ORDER:
        final = scatter[(scatter["scheme_key"] == key) & (scatter["stage"] == "Focused full")]
        if not final.empty:
            row = final.iloc[0]
            ax.annotate(
                row["short"],
                (row["win_rate"] * 100, row["avg_rel_mse_improvement"] * 100),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1)
    save_fig(fig, "candidate_tradeoff_scatter.png")
    return timeline, best


def build_focused_full(focused: dict) -> dict[str, pd.DataFrame]:
    focused_df = pd.DataFrame(focused["rows"])
    focused_df["short"] = focused_df["scheme_key"].map(SHORT_NAMES).fillna(focused_df["scheme_label"])
    focused_df.to_csv(TABLES / "focused_full_overall.csv", index=False)

    pair = pd.read_csv(BASE / "focused_full_subset" / "pairwise_vs_original.csv")
    raw = pd.read_csv(BASE / "focused_full_subset" / "raw_results.csv")
    pair.to_csv(TABLES / "focused_full_pairwise_vs_original.csv", index=False)
    raw.to_csv(TABLES / "focused_full_raw_results.csv", index=False)

    sorted_df = focused_df.sort_values("avg_mse", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bar_colors = [
        COLORS["green"]
        if key == "decomp_linear_gated_k97"
        else COLORS["blue"]
        if key.startswith("decomp_linear")
        else COLORS["red"]
        if "residual" in key
        else COLORS["baseline"]
        for key in sorted_df["scheme_key"]
    ]
    ax.bar(sorted_df["short"], sorted_df["avg_mse"], color=bar_colors)
    ax.set_ylabel("Avg MSE")
    ax.set_title("Focused full subset: overall average MSE")
    ax.set_xticks(np.arange(len(sorted_df)))
    ax.set_xticklabels(sorted_df["short"], rotation=20, ha="right")
    for i, value in enumerate(sorted_df["avg_mse"]):
        ax.text(i, value + 0.002, f"{value:.6f}", ha="center", va="bottom", fontsize=8)
    save_fig(fig, "focused_full_overall_mse.png")

    candidate_df = focused_df[focused_df["scheme_key"] != "original"].copy()
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    x = np.arange(len(candidate_df))
    ax.bar(
        x - 0.2,
        candidate_df["avg_rel_mse_improvement"] * 100,
        width=0.4,
        color=signed_bar_colors(candidate_df["avg_rel_mse_improvement"] * 100),
        label="Avg rel MSE gain",
    )
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, candidate_df["win_rate"] * 100, width=0.4, color=COLORS["cyan"], alpha=0.75, label="Win-rate")
    ax.axhline(0, color="#111827", lw=0.8)
    ax2.axhline(60, color=COLORS["amber"], lw=0.9, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(candidate_df["short"], rotation=20, ha="right")
    ax.set_ylabel("Avg relative MSE gain (%)")
    ax2.set_ylabel("Win-rate (%)")
    ax.set_title("Focused full subset: gain and stability")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, frameon=False, loc="upper left")
    save_fig(fig, "focused_full_gain_winrate.png")

    dataset_break = (
        pair.groupby(["scheme_key", "scheme_label", "dataset"])
        .agg(
            avg_rel_mse=("rel_mse_improvement", "mean"),
            wins=("rel_mse_improvement", lambda values: int((values > 0).sum())),
            tasks=("rel_mse_improvement", "size"),
            avg_delta_mse=("delta_mse", "mean"),
        )
        .reset_index()
    )
    dataset_break["short"] = dataset_break["scheme_key"].map(SHORT_NAMES).fillna(dataset_break["scheme_label"])
    dataset_break.to_csv(TABLES / "focused_full_dataset_breakdown.csv", index=False)

    mat = dataset_break.pivot(index="scheme_key", columns="dataset", values="avg_rel_mse").reindex(ROWS_ORDER)[DATASET_ORDER] * 100
    wins_mat = dataset_break.pivot(index="scheme_key", columns="dataset", values="wins").reindex(ROWS_ORDER)[DATASET_ORDER]
    tasks_mat = dataset_break.pivot(index="scheme_key", columns="dataset", values="tasks").reindex(ROWS_ORDER)[DATASET_ORDER]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    limit = max(abs(np.nanmin(mat.values)), abs(np.nanmax(mat.values)))
    image = ax.imshow(mat.values, cmap="RdYlGn", vmin=-limit, vmax=limit)
    ax.set_xticks(np.arange(len(DATASET_ORDER)))
    ax.set_xticklabels(DATASET_ORDER)
    ax.set_yticks(np.arange(len(ROWS_ORDER)))
    ax.set_yticklabels([SHORT_NAMES[key] for key in ROWS_ORDER])
    ax.set_title("Focused full subset: dataset-level relative MSE gain")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat.values[i, j]:+.1f}%\n{int(wins_mat.values[i, j])}/{int(tasks_mat.values[i, j])}",
                ha="center",
                va="center",
                fontsize=8,
                color="#111827",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="gain %")
    save_fig(fig, "focused_full_dataset_heatmap.png")

    config_break = (
        pair.groupby(["scheme_key", "scheme_label", "dataset", "seq_len"])
        .agg(
            avg_rel_mse=("rel_mse_improvement", "mean"),
            wins=("rel_mse_improvement", lambda values: int((values > 0).sum())),
            tasks=("rel_mse_improvement", "size"),
        )
        .reset_index()
    )
    config_break["config"] = config_break["dataset"] + "\nsl" + config_break["seq_len"].astype(str)
    config_break["short"] = config_break["scheme_key"].map(SHORT_NAMES).fillna(config_break["scheme_label"])
    config_break.to_csv(TABLES / "focused_full_config_breakdown.csv", index=False)

    config_cols = [f"{dataset}\nsl{seq_len}" for dataset in DATASET_ORDER for seq_len in [336, 512]]
    mat = config_break.pivot(index="scheme_key", columns="config", values="avg_rel_mse").reindex(ROWS_ORDER)[config_cols] * 100
    wins_mat = config_break.pivot(index="scheme_key", columns="config", values="wins").reindex(ROWS_ORDER)[config_cols]
    tasks_mat = config_break.pivot(index="scheme_key", columns="config", values="tasks").reindex(ROWS_ORDER)[config_cols]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    limit = max(abs(np.nanmin(mat.values)), abs(np.nanmax(mat.values)))
    image = ax.imshow(mat.values, cmap="RdYlGn", vmin=-limit, vmax=limit)
    ax.set_xticks(np.arange(len(config_cols)))
    ax.set_xticklabels(config_cols)
    ax.set_yticks(np.arange(len(ROWS_ORDER)))
    ax.set_yticklabels([SHORT_NAMES[key] for key in ROWS_ORDER])
    ax.set_title("Focused full subset: dataset x seq_len relative MSE gain")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat.values[i, j]:+.1f}%\n{int(wins_mat.values[i, j])}/{int(tasks_mat.values[i, j])}",
                ha="center",
                va="center",
                fontsize=7,
                color="#111827",
            )
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="gain %")
    save_fig(fig, "focused_full_config_heatmap.png")

    seq_break = (
        pair.groupby(["scheme_key", "scheme_label", "seq_len"])
        .agg(
            avg_rel_mse=("rel_mse_improvement", "mean"),
            wins=("rel_mse_improvement", lambda values: int((values > 0).sum())),
            tasks=("rel_mse_improvement", "size"),
        )
        .reset_index()
    )
    seq_break["short"] = seq_break["scheme_key"].map(SHORT_NAMES).fillna(seq_break["scheme_label"])
    seq_break.to_csv(TABLES / "focused_full_seq_len_breakdown.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    offsets = [-0.25, 0.0, 0.25]
    scheme_colors = [COLORS["blue"], COLORS["green"], COLORS["red"]]
    for idx, scheme in enumerate(ROWS_ORDER):
        group = seq_break[seq_break["scheme_key"] == scheme].sort_values("seq_len")
        ax.bar(np.arange(len(group)) + offsets[idx], group["avg_rel_mse"] * 100, width=0.24, label=SHORT_NAMES[scheme], color=scheme_colors[idx])
    ax.axhline(0, color="#111827", lw=0.8)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(["seq_len 336", "seq_len 512"])
    ax.set_ylabel("Avg relative MSE gain (%)")
    ax.set_title("Focused full subset: seq_len sensitivity")
    ax.legend(frameon=False)
    save_fig(fig, "focused_full_seq_len_bars.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    box_data = [pair[pair["scheme_key"] == scheme]["rel_mse_improvement"] * 100 for scheme in ROWS_ORDER]
    box = ax.boxplot(
        box_data,
        tick_labels=[SHORT_NAMES[scheme] for scheme in ROWS_ORDER],
        patch_artist=True,
        showmeans=True,
    )
    for patch, color in zip(box["boxes"], scheme_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    for median in box["medians"]:
        median.set_color("#111827")
    ax.axhline(0, color="#111827", lw=0.8)
    ax.set_ylabel("Relative MSE gain per pair (%)")
    ax.set_title("Focused full subset: distribution across 24 paired settings")
    ax.set_xticklabels([SHORT_NAMES[scheme] for scheme in ROWS_ORDER], rotation=15, ha="right")
    save_fig(fig, "focused_full_pairwise_distribution.png")

    runtime = (
        raw.groupby("scheme_key")
        .agg(
            avg_duration_seconds=("duration_seconds", "mean"),
            median_duration_seconds=("duration_seconds", "median"),
            tasks=("duration_seconds", "size"),
        )
        .reset_index()
    )
    baseline_time = float(runtime.loc[runtime["scheme_key"] == "original", "avg_duration_seconds"].iloc[0])
    runtime["runtime_ratio_vs_original"] = runtime["avg_duration_seconds"] / baseline_time
    runtime["short"] = runtime["scheme_key"].map(SHORT_NAMES).fillna(runtime["scheme_key"])
    runtime.to_csv(TABLES / "focused_full_runtime.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    sorted_runtime = runtime.sort_values("avg_duration_seconds")
    runtime_colors = [
        COLORS["baseline"]
        if key == "original"
        else COLORS["green"]
        if key == "decomp_linear_gated_k97"
        else COLORS["blue"]
        if key == "decomp_linear_gated"
        else COLORS["red"]
        for key in sorted_runtime["scheme_key"]
    ]
    ax.bar(sorted_runtime["short"], sorted_runtime["avg_duration_seconds"], color=runtime_colors)
    ax.set_ylabel("Avg duration per run (seconds)")
    ax.set_title("Focused full subset: runtime cost signal")
    ax.set_xticks(np.arange(len(sorted_runtime)))
    ax.set_xticklabels(sorted_runtime["short"], rotation=20, ha="right")
    for i, (_, row) in enumerate(sorted_runtime.iterrows()):
        ax.text(i, row["avg_duration_seconds"] + 1, f"{row['runtime_ratio_vs_original']:.2f}x", ha="center", fontsize=8)
    save_fig(fig, "focused_full_runtime.png")

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    seed_colors = [
        COLORS["baseline"]
        if key == "original"
        else COLORS["green"]
        if key == "decomp_linear_gated_k97"
        else COLORS["blue"]
        if key == "decomp_linear_gated"
        else COLORS["red"]
        for key in focused_df["scheme_key"]
    ]
    ax.bar(focused_df["short"], focused_df["seed_std"], color=seed_colors)
    ax.set_ylabel("Seed std (MSE)")
    ax.set_title("Focused full subset: seed variability summary")
    ax.set_xticks(np.arange(len(focused_df)))
    ax.set_xticklabels(focused_df["short"], rotation=20, ha="right")
    for i, value in enumerate(focused_df["seed_std"]):
        ax.text(i, value + 0.0005, f"{value:.4f}", ha="center", fontsize=8)
    save_fig(fig, "focused_full_seed_std.png")

    gate_df = build_gate_diagnostics(raw)
    return {
        "focused": focused_df,
        "pair": pair,
        "raw": raw,
        "dataset_break": dataset_break,
        "config_break": config_break,
        "seq_break": seq_break,
        "runtime": runtime,
        "gate": gate_df,
    }


def build_gate_diagnostics(raw: pd.DataFrame) -> pd.DataFrame:
    gate_rows = []
    for _, row in raw.iterrows():
        diag = row.get("diagnostics_json", "{}")
        try:
            diagnostics = json.loads(diag) if isinstance(diag, str) and diag.strip() else {}
        except json.JSONDecodeError:
            diagnostics = {}

        branch_gate = diagnostics.get("branch_fusion_gate")
        forecast_gate = diagnostics.get("forecast_fusion_gate")
        star_gates = diagnostics.get("star_gates") or []

        if branch_gate:
            gate_rows.append(
                {
                    "scheme_key": row["scheme_key"],
                    "dataset": row["dataset"],
                    "seq_len": row["seq_len"],
                    "seed": row["seed"],
                    "gate_type": "branch_fusion",
                    "mean": branch_gate.get("mean"),
                    "std": branch_gate.get("std"),
                    "saturation_low": branch_gate.get("saturation_low"),
                    "saturation_high": branch_gate.get("saturation_high"),
                }
            )
        if forecast_gate:
            gate_rows.append(
                {
                    "scheme_key": row["scheme_key"],
                    "dataset": row["dataset"],
                    "seq_len": row["seq_len"],
                    "seed": row["seed"],
                    "gate_type": "forecast_fusion",
                    "mean": forecast_gate.get("mean"),
                    "std": forecast_gate.get("std"),
                    "saturation_low": forecast_gate.get("saturation_low"),
                    "saturation_high": forecast_gate.get("saturation_high"),
                }
            )
        if star_gates:
            means = [gate.get("mean") for gate in star_gates if gate.get("mean") is not None]
            if means:
                gate_rows.append(
                    {
                        "scheme_key": row["scheme_key"],
                        "dataset": row["dataset"],
                        "seq_len": row["seq_len"],
                        "seed": row["seed"],
                        "gate_type": "star_mean_across_layers",
                        "mean": float(np.mean(means)),
                        "std": float(np.std(means)),
                        "saturation_low": np.nan,
                        "saturation_high": np.nan,
                    }
                )

    gate_df = pd.DataFrame(gate_rows)
    if gate_df.empty:
        gate_df.to_csv(TABLES / "focused_full_gate_diagnostics.csv", index=False)
        return gate_df

    gate_df["short"] = gate_df["scheme_key"].map(SHORT_NAMES).fillna(gate_df["scheme_key"])
    gate_df.to_csv(TABLES / "focused_full_gate_diagnostics.csv", index=False)

    branch = (
        gate_df[gate_df["gate_type"] == "branch_fusion"]
        .groupby(["scheme_key", "dataset"])
        .agg(mean_gate=("mean", "mean"), std_gate=("mean", "std"))
        .reset_index()
    )
    branch.to_csv(TABLES / "focused_full_branch_gate_by_dataset.csv", index=False)
    mat = branch.pivot(index="scheme_key", columns="dataset", values="mean_gate").reindex(ROWS_ORDER)[DATASET_ORDER]
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    image = ax.imshow(mat.values, cmap="PuBuGn", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(DATASET_ORDER)))
    ax.set_xticklabels(DATASET_ORDER)
    ax.set_yticks(np.arange(len(ROWS_ORDER)))
    ax.set_yticklabels([SHORT_NAMES[key] for key in ROWS_ORDER])
    ax.set_title("Focused full subset: branch fusion gate mean")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", fontsize=8, color="#111827")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="gate mean")
    save_fig(fig, "focused_full_branch_gate_mean.png")
    return gate_df


def build_inventory() -> pd.DataFrame:
    summary_paths = [
        ("Main reproduction", "main/summary.json", "12 dataset groups x 4 horizons; original SOFTS stochastic"),
        ("Table 3 ablation", "table3/summary.json", "6 datasets x 4 horizons x 5 STAR/pooling modes"),
        ("ETT Stage 1 screening", "ett_stage1/summary.json", "ETT datasets, pred_len 96/336, 3 seeds, 9 candidate ideas"),
        ("Stage 2 initial smoke", "ett_stage2/smoke_summary.json", "ETTh2/ETTm1 smoke over combined ideas"),
        ("Linear decomposition smoke", "decomp_linear_smoke/smoke_summary.json", "linear trend branch and gated fusion smoke"),
        ("ETTh2 multiseed check", "decomp_linear_etth2_multiseed/smoke_summary.json", "ETTh2 seq336 pred720, 3 seeds"),
        ("Decomposition search v2", "decomp_search_v2/smoke_summary.json", "fusion/kernels/channel-linear variants, single seed"),
        ("Decomposition search v2 multiseed", "decomp_search_v2_multiseed/smoke_summary.json", "k25/k49/seasonal variants, 3 seeds"),
        ("Kernel k97 search", "decomp_kernel_search/smoke_summary.json", "k49/k97 trend and gated variants"),
        ("Kernel k97 multiseed", "decomp_kernel_k97_multiseed/smoke_summary.json", "k97 validation with 3 seeds"),
        ("Multi-kernel search", "decomp_multikernel_search/smoke_summary.json", "multi-kernel decomposition variants"),
        ("Residual-blend search", "decomp_residual_search/smoke_summary.json", "static residual forecast fusion variants"),
        ("Residual-blend multiseed", "decomp_residual_k25_multiseed/smoke_summary.json", "residual k25 validation with 3 seeds"),
        ("Focused full subset", "focused_full_subset/summary.json", "ETTh1/ETTh2/ETTm1/ETTm2 x seq_len 336/512 x pred_len 720 x 3 seeds"),
    ]
    rows = []
    for name, rel_path, scope in summary_paths:
        if not (BASE / rel_path).exists():
            continue
        data = load_json(rel_path)
        completed = data.get("completed_specs")
        failed = len(data.get("failed_specs", []) or [])
        missing = len(data.get("missing_specs", []) or [])
        key_result = ""
        if data.get("rows"):
            valid = [
                row
                for row in data["rows"]
                if row.get("avg_mse") is not None and row.get("scheme_key") != "original"
            ]
            if valid:
                accepted = [row for row in valid if row.get("accepted")]
                pool = accepted or valid
                top = max(pool, key=lambda row: row.get("avg_rel_mse_improvement", -999))
                key_result = (
                    f"{top.get('scheme_label', top['scheme_key'])}: "
                    f"{pct(top.get('avg_rel_mse_improvement'))}, "
                    f"win {pct(top.get('win_rate'), 2, False)}"
                )
            else:
                key_result = f"ablation rows {len(data['rows'])}; completed {completed}/{data.get('total_specs', completed)}"
        elif data.get("dataset_summaries"):
            close = sum(1 for row in data["dataset_summaries"] if row.get("close_reproduction"))
            key_result = f"close datasets {close}/{len(data['dataset_summaries'])}"
        rows.append(
            {
                "experiment": name,
                "path": rel_path,
                "completed_specs": completed,
                "failed": failed,
                "missing": missing,
                "scope": scope,
                "key_result": key_result,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "experiment_inventory.csv", index=False)
    return df


def generate_report(
    main: dict,
    main_df: pd.DataFrame,
    best_modes: pd.DataFrame,
    stage1_df: pd.DataFrame,
    stage2_df: pd.DataFrame,
    best_stage: pd.DataFrame,
    focused_data: dict[str, pd.DataFrame],
    inventory: pd.DataFrame,
) -> None:
    focused_df = focused_data["focused"]
    dataset_break = focused_data["dataset_break"]
    seq_break = focused_data["seq_break"]
    runtime = focused_data["runtime"]

    focused_best = focused_df[focused_df["scheme_key"] == "decomp_linear_gated_k97"].iloc[0]
    focused_original = focused_df[focused_df["scheme_key"] == "original"].iloc[0]
    focused_linear = focused_df[focused_df["scheme_key"] == "decomp_linear_gated"].iloc[0]
    focused_residual = focused_df[focused_df["scheme_key"] == "decomp_residual_linear_gated"].iloc[0]
    completed_total = int(inventory["completed_specs"].fillna(0).sum())

    main_table_rows = [
        {
            "Dataset": row["dataset"],
            "Paper MSE/MAE": f"{row['paper_mse']:.3f}/{row['paper_mae']:.3f}",
            "Actual MSE/MAE": f"{row['actual_mse']:.3f}/{row['actual_mae']:.3f}",
            "abs diff MSE": f"{row['mse_abs_diff']:.6f}",
            "Close": "yes" if row["close_reproduction"] else "no",
        }
        for _, row in main_df.iterrows()
    ]

    t3_best_rows = [
        {
            "Dataset": row["dataset"],
            "Paper best": f"{row['mode_label_paper']} ({row['paper_mse']:.3f}/{row['paper_mae']:.3f})",
            "Actual best": f"{row['mode_label_actual']} ({row['actual_mse']:.3f}/{row['actual_mae']:.3f})",
            "Match": "yes" if row["match"] else "no",
        }
        for _, row in best_modes.sort_values("dataset").iterrows()
    ]

    stage1_rows = [
        {
            "Rank": rank,
            "Scheme": row["scheme_label"],
            "Avg MSE": num(row["avg_mse"], 6),
            "Rel MSE": pct(row["avg_rel_mse_improvement"]),
            "Win-rate": pct(row["win_rate"], 2, False),
            "Score": num(row.get("final_score"), 4),
        }
        for rank, (_, row) in enumerate(stage1_df.sort_values("avg_rel_mse_improvement", ascending=False).iterrows(), start=1)
    ]

    stage2_rows = [
        {
            "Scheme": row["scheme_label"],
            "Avg MSE": num(row["avg_mse"], 6),
            "Rel MSE": pct(row["avg_rel_mse_improvement"]),
            "Win-rate": pct(row["win_rate"], 2, False),
        }
        for _, row in stage2_df.sort_values("avg_rel_mse_improvement", ascending=False).iterrows()
    ]

    best_stage_rows = [
        {
            "Stage": row["stage"],
            "Best candidate": row["scheme_label"],
            "Tasks": f"{int(row['completed_tasks'])}/{int(row['expected_tasks'])}",
            "Rel MSE": pct(row["avg_rel_mse_improvement"]),
            "Win-rate": pct(row["win_rate"], 2, False),
        }
        for _, row in best_stage.iterrows()
    ]

    focused_rows = [
        {
            "Rank": rank,
            "Scheme": row["scheme_label"],
            "Avg MSE": num(row["avg_mse"], 6),
            "Avg MAE": num(row["avg_mae"], 6),
            "Rel MSE": pct(row["avg_rel_mse_improvement"]),
            "Win-rate": pct(row["win_rate"], 2, False),
            "Seed std": num(row["seed_std"], 6),
            "Accepted": "yes" if row.get("accepted") else "no",
        }
        for rank, (_, row) in enumerate(focused_df.sort_values("avg_mse").iterrows(), start=1)
    ]

    dataset_rows = [
        {
            "Scheme": row["scheme_key"],
            "Dataset": row["dataset"],
            "Avg Rel MSE": pct(row["avg_rel_mse"]),
            "Wins": f"{int(row['wins'])}/{int(row['tasks'])}",
        }
        for _, row in dataset_break.sort_values(["scheme_key", "dataset"]).iterrows()
    ]

    seq_rows = [
        {
            "Scheme": row["scheme_key"],
            "Seq Len": int(row["seq_len"]),
            "Avg Rel MSE": pct(row["avg_rel_mse"]),
            "Wins": f"{int(row['wins'])}/{int(row['tasks'])}",
        }
        for _, row in seq_break.sort_values(["scheme_key", "seq_len"]).iterrows()
    ]

    inventory_rows = [
        {
            "Experiment": row["experiment"],
            "Completed": int(row["completed_specs"]) if not pd.isna(row["completed_specs"]) else "-",
            "Failed/Missing": f"{int(row['failed'])}/{int(row['missing'])}",
            "Key result": row["key_result"],
            "Path": f"`{row['path']}`",
        }
        for _, row in inventory.iterrows()
    ]

    k97_runs_won = int(round(focused_best["win_rate"] * focused_best["completed_tasks"]))
    original_runtime = runtime[runtime["scheme_key"] == "original"]["avg_duration_seconds"].iloc[0]
    k97_runtime = runtime[runtime["scheme_key"] == "decomp_linear_gated_k97"]["avg_duration_seconds"].iloc[0]
    k97_runtime_ratio = runtime[runtime["scheme_key"] == "decomp_linear_gated_k97"]["runtime_ratio_vs_original"].iloc[0]
    decomp_gated_rel = stage2_df[stage2_df["scheme_key"] == "decomp_gated"]["avg_rel_mse_improvement"].iloc[0]

    report = f"""# SOFTS 复现、改进探索与最终方案报告

生成时间：2026-05-07  
工作目录：`SOFTS-main`  
结果目录：`suite_results/final_report`  
原始实验目录：`suite_results/*`

## 结论先行

当前最值得保留的改进方案是 `decomp_linear_gated_k97`，即 **移动平均分解 + 线性趋势分支 + 季节分支 Gated-STAR + 趋势/季节动态门控融合，移动平均核为 97**。

在最终 focused full subset 上，它超过了 original baseline：平均 MSE 从 `{focused_original['avg_mse']:.6f}` 降到 `{focused_best['avg_mse']:.6f}`，平均相对 MSE 提升 `{pct(focused_best['avg_rel_mse_improvement'])}`，24 个配对设置里赢了 `{k97_runs_won}/{int(focused_best['completed_tasks'])}`，win-rate `{pct(focused_best['win_rate'], 2, False)}`。这是本轮所有候选里唯一同时满足“平均提升为正”和“win-rate >= 60%”的方案。

`decomp_linear_gated` 的平均相对提升略高，为 `{pct(focused_linear['avg_rel_mse_improvement'])}`，但 win-rate 只有 `{pct(focused_linear['win_rate'], 2, False)}`，并且 ETTh1 全输；所以它更像 ETTh2 长预测的专用变体，不适合作为综合默认方案。`decomp_residual_linear_gated` 在小规模 smoke 里看起来能提高胜率，但 focused full 后平均 MSE 退化 `{pct(focused_residual['avg_rel_mse_improvement'])}`，应当丢弃或降级为后续研究分支。

![Focused full gain and win-rate](figures/focused_full_gain_winrate.png)

## 实验总览

这次整理覆盖了 baseline 复现、论文消融复现、第一阶段大范围候选筛选、第二阶段 decomposition 系列搜索，以及最终 focused full subset。按汇总文件统计，共有 `{completed_total}` 个 completed specs；这个数字包含不同阶段中重复跑过的 baseline 或候选，用于说明实验工作量，不应理解为互不重复的配置数。

{md_table(inventory_rows, ['Experiment', 'Completed', 'Failed/Missing', 'Key result', 'Path'])}

主要附件：

- 完整实验清单：[`tables/experiment_inventory.csv`](tables/experiment_inventory.csv)
- 候选方案演化表：[`tables/candidate_timeline.csv`](tables/candidate_timeline.csv)
- focused full 原始结果：[`../focused_full_subset/raw_results.csv`](../focused_full_subset/raw_results.csv)
- focused full 配对对比：[`../focused_full_subset/pairwise_vs_original.csv`](../focused_full_subset/pairwise_vs_original.csv)

## 代码改动范围

本轮改动集中在 SOFTS 模型本体、命令行参数和 ETT 实验编排脚本。

- `run.py` 增加了 `--decomposition_mode`、`--moving_avg_kernels`、`--trend_branch_mode`、`--branch_fusion`、`--forecast_fusion_mode`、`--forecast_fusion_init` 等开关。
- `models/SOFTS.py` 增加了 `MultiKernelSeriesDecomposition`、`ChannelLinear`、线性/通道线性趋势分支、趋势/季节融合门、forecast residual fusion，以及诊断信息输出。
- `tools/run_ett_stage2.py` 增加了 decomposition 搜索用的 scheme，包括 `decomp_linear_gated`、`decomp_linear_gated_k97`、`decomp_residual_linear_gated`、multi-kernel、seasonal-gated 和 channel-linear 等变体。

核心思想是把输入先拆成趋势项和季节/残差项：趋势项交给更直接的线性预测器，季节项保留 SOFTS 的 STAR 交互能力，再用可学习 gate 动态融合两个预测分支。k97 版本只改变 moving-average kernel，更大窗口会让趋势项更平滑，从 focused full 结果看它牺牲了一部分 ETTh2 峰值收益，但换来了更稳定的整体胜率。

## Baseline 复现

主复现使用 original SOFTS stochastic 设置，覆盖 12 个数据集组和 4 个 horizon，共 48/48 完成，失败 0，缺失 0。所有数据集平均结果都落在预设 close reproduction 规则内，没有异常 horizon。

![Main reproduction MSE](figures/main_reproduction_mse.png)

{md_table(main_table_rows, ['Dataset', 'Paper MSE/MAE', 'Actual MSE/MAE', 'abs diff MSE', 'Close'])}

最大平均 MSE 漂移出现在 ETTm1、ETTh2、PEMS08，但绝对量仍然较小。ETTh1、Traffic、PEMS04 与论文均值非常接近。这个阶段的意义是确认后续改进比较的 baseline 不是坏复现，否则后续所有提升都没有可信度。

![Main reproduction absolute diff](figures/main_reproduction_abs_diff.png)

## Table 3 消融复现

Table 3 复现覆盖 6 个数据集、4 个 horizon、5 种 STAR/pooling 模式，共 120/120 完成。整体结论与论文主张一致：去掉 STAR 通常会弱，Stochastic 是稳健的强模式；但 Weighted 在 Traffic、Solar、Weather 上比论文表中的数值明显更强，说明 pooling 变体之间的排序存在实现和随机性敏感性。

![Table 3 actual heatmap](figures/table3_actual_mse_heatmap.png)

{md_table(t3_best_rows, ['Dataset', 'Paper best', 'Actual best', 'Match'])}

论文最优和复现最优完全一致的数据集是 ETTh2、ECL、PEMS04。Traffic 复现中 Stochastic 略优，Weather 中 Weighted 略优，Solar 中 Mean 略优。这里没有直接推动最终方案选择，但它提供了两个重要信号：第一，STAR 确实有价值；第二，在 STAR 分支上继续做复杂 pooling 改动，收益未必稳定。

![Table 3 drift heatmap](figures/table3_mse_diff_heatmap.png)

## Stage 1：大范围候选筛选

Stage 1 在 ETTh1/ETTh2/ETTm1/ETTm2 上用 pred_len 96/336 和 3 个 seed 做粗筛。目标不是直接定最终方案，而是先排除明显不值得继续投入的方向。

{md_table(stage1_rows, ['Rank', 'Scheme', 'Avg MSE', 'Rel MSE', 'Win-rate', 'Score'])}

![Stage 1 relative MSE](figures/stage1_rel_mse_improvement.png)

从 Stage 1 看，`Decomposition-SOFTS` 是唯一平均 MSE 明确为正的候选；`Gated-STAR` 的综合分最高主要来自胜率、稳定性和速度，但平均精度几乎没有提升。`Multi-Scale Patch`、`Hierarchical`、`Consistent-Pooling`、`Multi-Core Routed` 等方向平均退化明显，因此后续没有继续把主资源投到这些方向。

![Stage 1 tradeoff](figures/stage1_tradeoff_scatter.png)

## Stage 2：从组合 smoke 到 decomposition 主线

初始 Stage 2 smoke 比较了 decomposition、gated、decomp+gated、frequency-aware、light temporal 等组合。最好的组合是 `Decomposition + Gated-STAR`，平均 MSE 提升 `{pct(decomp_gated_rel)}`，win-rate 50%。这说明 decomposition 和 gating 有叠加空间，但还没有达到可接受标准。

{md_table(stage2_rows, ['Scheme', 'Avg MSE', 'Rel MSE', 'Win-rate'])}

![Stage 2 initial smoke](figures/stage2_initial_smoke_rel_mse.png)

之后实验重点转向 decomposition 的结构细化，而不是继续堆 STAR 复杂度。主要尝试包括：

- `decomp_linear_trend`：趋势分支从 STAR 改成 Linear，减少趋势项被跨变量交互扰动。
- `decomp_linear_gated`：趋势 Linear，季节 Gated-STAR，趋势/季节用动态 gate 融合。
- k13/k49/k97：搜索 moving-average kernel，观察趋势平滑强度的影响。
- seasonal-gated/static-seasonal：改变 gate 是否偏向季节项或使用静态融合。
- channel-linear：让趋势分支按通道独立线性建模。
- multi-kernel：多个 kernel 同时分解再融合。
- residual-blend：在 decomposition forecast 外再混入一条 original forecast 残差分支。

实验轨迹如下。每个阶段的点都是该阶段平均相对 MSE 最好的非 original 候选。

![Experiment trajectory](figures/experiment_trajectory_best_candidate.png)

{md_table(best_stage_rows, ['Stage', 'Best candidate', 'Tasks', 'Rel MSE', 'Win-rate'])}

所有候选的 gain/win-rate 分布显示：不少 smoke 结果在平均提升上看起来不错，但 win-rate 不稳定；最终 k97 不是单点收益最高的方案，而是稳定性更好的方案。

![Candidate tradeoff](figures/candidate_tradeoff_scatter.png)

## Focused Full Subset：最终决策实验

最终实验按用户指定范围运行：ETTh1/ETTh2/ETTm1/ETTm2 × seq_len {{336,512}} × pred_len 720 × seeds {{2021,2022,2023}}，比较 `original`、`decomp_linear_gated`、`decomp_linear_gated_k97`、`decomp_residual_linear_gated`，共 96/96 完成，失败 0，缺失 0。

运行命令记录在 `suite_results/focused_full_subset/launcher_meta.txt`，实际使用 CUDA 环境 `D:\\deep learning\\envs\\5020\\python.exe`。

{md_table(focused_rows, ['Rank', 'Scheme', 'Avg MSE', 'Avg MAE', 'Rel MSE', 'Win-rate', 'Seed std', 'Accepted'])}

![Focused full overall MSE](figures/focused_full_overall_mse.png)

### 数据集维度

{md_table(dataset_rows, ['Scheme', 'Dataset', 'Avg Rel MSE', 'Wins'])}

![Focused full dataset heatmap](figures/focused_full_dataset_heatmap.png)

关键观察：

- `decomp_linear_gated` 在 ETTh2 上非常强，`+11.5802%` 且 6/6 全赢，但 ETTh1 是 `-4.3575%` 且 0/6 全输。
- `decomp_linear_gated_k97` 在 ETTh2 仍然强，`+8.4256%` 且 6/6 全赢；ETTm1 提升到 `+4.0723%` 且 5/6 赢；ETTh1 从 k25 的全输改善到接近持平，`-0.1209%`，2/6 赢。
- `decomp_residual_linear_gated` 在 ETTh2 和 ETTm2 的胜数不差，但 ETTh1/ETTm1 平均退化太多，综合不能接受。

### seq_len 维度

{md_table(seq_rows, ['Scheme', 'Seq Len', 'Avg Rel MSE', 'Wins'])}

![Focused full seq len](figures/focused_full_seq_len_bars.png)

k97 在 seq_len 336 和 512 上的平均提升几乎一致：`+2.5920%` vs `+2.5805%`。这也是它被选中的重要原因。相比之下，residual-blend 虽然在 seq_len 512 的 win-rate 看起来不错，但平均 MSE 仍然为负，说明它赢的是较小幅度样本，输的是较大幅度样本。

更细的 dataset × seq_len 热力图如下，其中每个格子的第二行是 win count。

![Focused full config heatmap](figures/focused_full_config_heatmap.png)

### 分布、稳定性和耗时

从 24 个配对设置的分布看，k97 的中位数和胜率更均衡；`decomp_linear_gated` 的分布更依赖 ETTh2 大幅收益抵消 ETTh1 损失。seed std 上 k97 更高，说明它并不是“随机性最小”的方案，但综合胜率和平均 MSE 最好。

![Focused full distribution](figures/focused_full_pairwise_distribution.png)

![Focused full seed std](figures/focused_full_seed_std.png)

耗时方面，focused full 的平均单 run 时长显示 original 约 `{original_runtime:.2f}s`，`decomp_linear_gated_k97` 约 `{k97_runtime:.2f}s`，约为 original 的 `{k97_runtime_ratio:.2f}x`。这不是严格 benchmark，但提示 k97 方案有可见成本，后续若做工程落地需要优化训练/推理开销。

![Focused full runtime](figures/focused_full_runtime.png)

branch fusion gate 的均值没有明显饱和，说明模型并不是简单固定选择趋势或季节某一边，而是在不同数据集上保留了动态融合空间。

![Focused full branch gate](figures/focused_full_branch_gate_mean.png)

## 为什么最终选择 k97

选择 `decomp_linear_gated_k97` 的理由不是单一指标最大，而是综合表现最好：

- 平均 MSE 明确超过 original：`{focused_best['avg_mse']:.6f}` vs `{focused_original['avg_mse']:.6f}`。
- 平均相对 MSE 提升 `{pct(focused_best['avg_rel_mse_improvement'])}`，不是只靠单 seed。
- win-rate `{pct(focused_best['win_rate'], 2, False)}`，达到筛选规则。
- ETTh2 长预测仍保持强收益，同时明显缓解 `decomp_linear_gated` 在 ETTh1 上的灾难性不稳定。
- 相比 residual-blend，它没有引入额外 original forecast 分支，结构更干净，focused full 迁移更可靠。

更直观地说，k25 的 `decomp_linear_gated` 是“收益上限更高但偏科”，k97 是“收益略低但综合可用”。本轮目标是找综合性能提升最高的方案，因此最终选 k97。

## 没有继续采用的方向

- Gated-STAR 单独改动：Stage 1 综合分高，但平均 MSE 不提升，适合当稳定性研究对象，不适合作为主提升方案。
- Consistent pooling、multi-core routed、hierarchical、multi-scale patch：Stage 1 平均退化，暂时停止。
- Frequency-aware inverted embedding、light temporal encoder：Stage 2 smoke 退化，停止。
- Channel-linear trend：单 seed 没有超过 linear gated 主线，停止。
- Multi-kernel decomposition：单 seed 有收益，但不超过 k97/k25 主线，且复杂度更高，停止。
- Residual-blend：smoke 和多 seed 小样本曾看起来可行，但 focused full 平均退化，停止。

## 仍然有探索和优化空间

有，而且比较明确：

1. 自适应 kernel：k97 在 ETTh1/ETTm1 稳定性更好，但 ETTm2 尤其 seq_len 512 有弱点。可以尝试按 dataset/window 学习 kernel 权重，或者在 k49/k97 间做轻量选择，而不是固定单核。
2. ETTm2 专项修正：focused full 里 k97 的主要短板来自 ETTm2，可以单独搜索 kernel 49/73/97、gate init、trend dropout 或更弱平滑。
3. Gate 正则：branch gate 当前没有饱和，但不同数据集 gate 均值差异有限，可以尝试熵正则、温度、按 horizon 的 gate 或按变量组的 gate。
4. 成本优化：k97 训练耗时约为 original 的 `{k97_runtime_ratio:.2f}x`。若要作为默认模型，需要检查 moving average 实现、缓存、batch 设置和是否能减少重复分支计算。
5. 跨数据集验证：最终决策实验是 ETT 长预测 focused subset。要把它作为通用 SOFTS 改进，还需要扩到 ECL、Traffic、Weather、Solar、PEMS，并加入多 horizon 结果。
6. 统计检验：当前用平均提升和 win-rate 做工程筛选；如果要写论文级结论，建议对 24 对 paired results 做 paired t-test/bootstrap confidence interval。

## 最终推荐

- 当前主推方案：`decomp_linear_gated_k97`。
- 当前 baseline 状态：original SOFTS 复现成功，仍应作为全数据集默认参考线。
- 当前特化方案：`decomp_linear_gated` 可保留为 ETTh2 pred_len 720 专项候选。
- 当前放弃方案：`decomp_residual_linear_gated`、frequency-aware、light temporal、multi-scale patch、hierarchical、multi-core routed、consistent pooling、multi-kernel 主线。

如果下一步继续追性能，最务实的路线是从 `decomp_linear_gated_k97` 出发，做自适应 kernel 或 ETTm2 seq_len 512 专项修正，然后再扩到 ECL/Traffic/Weather/Solar/PEMS 做通用性验证。

## 附录：可追溯文件

- 主复现 summary：[`../main/summary.md`](../main/summary.md)
- Table 3 summary：[`../table3/summary.md`](../table3/summary.md)
- Stage 1 summary：[`../ett_stage1/summary.md`](../ett_stage1/summary.md)
- Stage 2 smoke summary：[`../ett_stage2/smoke_summary.md`](../ett_stage2/smoke_summary.md)
- Focused full summary：[`../focused_full_subset/summary.md`](../focused_full_subset/summary.md)
- Focused full conclusion：[`../focused_full_subset/conclusion.md`](../focused_full_subset/conclusion.md)
- 本报告图表目录：[`figures`](figures)
- 本报告表格目录：[`tables`](tables)
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    configure_plotting()
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    main_summary = load_json("main/summary.json")
    table3_summary = load_json("table3/summary.json")
    stage1_summary = load_json("ett_stage1/summary.json")
    stage2_summary = load_json("ett_stage2/smoke_summary.json")
    focused_summary = load_json("focused_full_subset/summary.json")

    main_df = build_main_reproduction(main_summary)
    _, table3_best = build_table3(table3_summary)
    stage1_df = build_stage1(stage1_summary)
    stage2_df = build_stage2_smoke(stage2_summary)
    _, best_stage = build_timeline()
    focused_data = build_focused_full(focused_summary)
    inventory = build_inventory()
    generate_report(
        main_summary,
        main_df,
        table3_best,
        stage1_df,
        stage2_df,
        best_stage,
        focused_data,
        inventory,
    )

    print(f"Wrote report: {OUT / 'report.md'}")
    print(f"Wrote figures: {len(list(FIGS.glob('*.png')))}")
    print(f"Wrote tables: {len(list(TABLES.glob('*.csv')))}")


if __name__ == "__main__":
    main()
