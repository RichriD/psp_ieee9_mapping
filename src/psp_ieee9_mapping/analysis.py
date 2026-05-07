from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .case9 import load_case9_system, solve_dc_power_flow
from .psp import trace_psp_allocation
from .scenarios import (
    Scenario,
    generation_shift_path,
    load_shift_path,
    random_balanced_scenarios,
    uniform_scale_path,
)


def run_analysis(output_dir: Path, *, n_random: int = 800, seed: int = 20260506) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    system = load_case9_system()

    base_flow = solve_dc_power_flow(system, system.base_pg_mw, system.base_pd_mw)
    base_trace = trace_psp_allocation(system, system.base_pg_mw, system.base_pd_mw, base_flow)
    base_trace.allocation_mw.to_csv(output_dir / "base_allocation_mw.csv")
    base_trace.load_share.to_csv(output_dir / "base_load_share.csv")
    base_trace.gen_share.to_csv(output_dir / "base_gen_share.csv")
    base_trace.throughflow_mw.to_csv(output_dir / "base_throughflow_mw.csv")

    random_scenarios = random_balanced_scenarios(system, n_random, seed=seed)
    random_df = scenarios_to_frame(system, random_scenarios)
    random_df.to_csv(output_dir / "random_scenarios.csv", index=False)

    global_fit = fit_affine_by_entry(random_df, system, by_signature=False)
    global_fit.to_csv(output_dir / "affine_fit_global.csv", index=False)
    signature_fit = fit_affine_by_entry(random_df, system, by_signature=True)
    signature_fit.to_csv(output_dir / "affine_fit_by_signature.csv", index=False)

    scale_df = scenarios_to_frame(
        system,
        uniform_scale_path(system, np.linspace(0.7, 1.3, 61)),
    )
    scale_df.to_csv(output_dir / "uniform_scale_path.csv", index=False)

    gen_shift_df = scenarios_to_frame(
        system,
        generation_shift_path(system, np.linspace(-55.0, 55.0, 111)),
    )
    gen_shift_df.to_csv(output_dir / "generation_shift_path.csv", index=False)

    load_shift_df = scenarios_to_frame(
        system,
        load_shift_path(system, np.linspace(-55.0, 55.0, 111)),
    )
    load_shift_df.to_csv(output_dir / "load_shift_path.csv", index=False)

    curvature_df = pd.DataFrame(
        [
            curvature_check(gen_shift_df, "parameter", "alloc_G1_D5"),
            curvature_check(gen_shift_df, "parameter", "loadshare_G1_D5"),
            curvature_check(load_shift_df, "parameter", "alloc_G1_D5"),
            curvature_check(load_shift_df, "parameter", "loadshare_G1_D5"),
        ]
    )
    curvature_df.to_csv(output_dir / "path_curvature_checks.csv", index=False)

    _plot_generation_shift(gen_shift_df, output_dir / "generation_shift_G1_D5.png")
    _plot_generation_shift(gen_shift_df, output_dir / "generation_shift_G1_D5.pdf")
    _plot_global_r2(global_fit, output_dir / "global_affine_r2_load_share.png")
    _plot_global_r2(global_fit, output_dir / "global_affine_r2_load_share.pdf")
    _write_summary(
        output_dir / "summary.md",
        system=system,
        base_trace=base_trace,
        random_df=random_df,
        global_fit=global_fit,
        signature_fit=signature_fit,
        curvature_df=curvature_df,
        scale_df=scale_df,
    )


def scenarios_to_frame(system, scenarios: list[Scenario]) -> pd.DataFrame:
    rows = []
    for idx, scenario in enumerate(scenarios):
        flow = solve_dc_power_flow(system, scenario.pg_mw, scenario.pd_mw)
        trace = trace_psp_allocation(system, scenario.pg_mw, scenario.pd_mw, flow)
        row = {
            "scenario": scenario.name,
            "scenario_id": idx,
            "parameter": scenario.parameter,
            "branch_signature": "".join(str(v + 1) for v in trace.branch_signature),
            **{f"pg_{g}": float(scenario.pg_mw[g]) for g in system.gen_labels},
            **{f"pd_{d}": float(scenario.pd_mw[d]) for d in system.load_labels},
            **{f"validation_{k}": v for k, v in trace.validation.items()},
        }
        for g in system.gen_labels:
            for d in system.load_labels:
                row[f"alloc_{g}_{d}"] = float(trace.allocation_mw.loc[g, d])
                row[f"loadshare_{g}_{d}"] = float(trace.load_share.loc[g, d])
                row[f"genshare_{g}_{d}"] = float(trace.gen_share.loc[g, d])
        rows.append(row)
    return pd.DataFrame(rows)


def fit_affine_by_entry(df: pd.DataFrame, system, *, by_signature: bool) -> pd.DataFrame:
    feature_cols = [f"pg_{g}" for g in system.gen_labels] + [f"pd_{d}" for d in system.load_labels]
    target_cols = [
        f"loadshare_{g}_{d}" for g in system.gen_labels for d in system.load_labels
    ]
    groups = [(None, df)]
    if by_signature:
        groups = [
            (signature, part)
            for signature, part in df.groupby("branch_signature", sort=False)
            if len(part) >= 25
        ]

    rows = []
    for signature, part in groups:
        x = part[feature_cols].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(part)), x])
        for target in target_cols:
            y = part[target].to_numpy(dtype=float)
            coef, *_ = np.linalg.lstsq(x, y, rcond=None)
            pred = x @ coef
            resid = y - pred
            ss_res = float(np.sum(resid**2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            if ss_tot <= 1e-20:
                r2 = 1.0 if ss_res <= 1e-18 else float("nan")
            else:
                r2 = 1.0 - ss_res / ss_tot
            rows.append(
                {
                    "branch_signature": signature if signature is not None else "all",
                    "n": len(part),
                    "target": target,
                    "r2": r2,
                    "rmse": float(np.sqrt(np.mean(resid**2))),
                    "max_abs_residual": float(np.max(np.abs(resid))),
                }
            )
    return pd.DataFrame(rows)


def curvature_check(df: pd.DataFrame, x_col: str, y_col: str) -> dict[str, float | str | int]:
    """Second-difference check inside contiguous fixed-signature path segments."""

    ordered = df.sort_values(x_col).reset_index(drop=True)
    max_second = 0.0
    max_segment_len = 0
    segment_count = 0
    start = 0
    while start < len(ordered):
        signature = ordered.loc[start, "branch_signature"]
        end = start + 1
        while end < len(ordered) and ordered.loc[end, "branch_signature"] == signature:
            end += 1
        part = ordered.iloc[start:end]
        if len(part) >= 3:
            second = np.diff(part[y_col].to_numpy(dtype=float), n=2)
            max_second = max(max_second, float(np.max(np.abs(second))))
            max_segment_len = max(max_segment_len, len(part))
            segment_count += 1
        start = end
    return {
        "path_target": y_col,
        "segments_checked": segment_count,
        "max_fixed_signature_segment_len": max_segment_len,
        "max_abs_second_difference": max_second,
    }


def _plot_generation_shift(df: pd.DataFrame, path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(df["parameter"], df["loadshare_G1_D5"], label="G1 share of D5", color="#1f77b4")
    ax1.set_xlabel("MW shifted from G2 to G1")
    ax1.set_ylabel("Load share")
    ax2 = ax1.twinx()
    ax2.plot(df["parameter"], df["alloc_G1_D5"], label="G1->D5 MW", color="#d62728", alpha=0.75)
    ax2.set_ylabel("Allocation MW")
    ax1.grid(True, alpha=0.25)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_global_r2(fit: pd.DataFrame, path: Path) -> None:
    pivot = fit.assign(
        gen=fit["target"].str.extract(r"loadshare_(G\d+)_(D\d+)")[0],
        load=fit["target"].str.extract(r"loadshare_(G\d+)_(D\d+)")[1],
    ).pivot(index="gen", columns="load", values="r2")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    im = ax.imshow(pivot.to_numpy(dtype=float), vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center", color="white")
    ax.set_title("Global affine fit R2 for load-share entries")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_summary(
    path: Path,
    *,
    system,
    base_trace,
    random_df: pd.DataFrame,
    global_fit: pd.DataFrame,
    signature_fit: pd.DataFrame,
    curvature_df: pd.DataFrame,
    scale_df: pd.DataFrame,
) -> None:
    global_min_r2 = float(global_fit["r2"].min())
    global_max_resid = float(global_fit["max_abs_residual"].max())
    segmented_min_r2 = float(signature_fit["r2"].min()) if not signature_fit.empty else float("nan")
    segmented_max_resid = (
        float(signature_fit["max_abs_residual"].max()) if not signature_fit.empty else float("nan")
    )
    scale_cols = [col for col in scale_df.columns if col.startswith("loadshare_")]
    scale_drift = float((scale_df[scale_cols] - scale_df.loc[0, scale_cols]).abs().max().max())
    max_curvature = float(curvature_df["max_abs_second_difference"].max())
    signature_counts = random_df["branch_signature"].value_counts().head(8)

    lines = [
        "# IEEE 9 PSP mapping analysis summary",
        "",
        "## Problem",
        "",
        "Given fixed IEEE 9-bus network parameters, map a balanced generation/load",
        "snapshot to a PSP generator-load allocation matrix. The central question is",
        "whether this mapping is linear, piecewise linear, or another functional form.",
        "",
        "## Method",
        "",
        "1. Solve lossless DC power flow using the PYPOWER/MATPOWER case9 data.",
        "2. Orient each branch by the solved active-power flow direction.",
        "3. Set transition T[i,j] = positive_flow(i,j) / throughflow(i).",
        "4. Solve (I - T.T) X = G, where X[n,g] is the MW component of generator g",
        "   in bus n throughflow and G is the bus-generator injection matrix.",
        "5. Allocate load d at bus n as A[g,d] = Pd[d] * X[n,g] / throughflow(n).",
        "",
        "## Base snapshot",
        "",
        f"Generators: {system.base_pg_mw}",
        f"Loads: {system.base_pd_mw}",
        f"Validation residuals: {base_trace.validation}",
        "",
        "Base allocation MW:",
        "",
        "```text",
        base_trace.allocation_mw.round(6).to_string(),
        "```",
        "",
        "Base load-share matrix:",
        "",
        "```text",
        base_trace.load_share.round(6).to_string(),
        "```",
        "",
        "## Linearity diagnostics",
        "",
        f"Random scenarios: {len(random_df)}",
        f"Distinct branch-flow signatures: {random_df['branch_signature'].nunique()}",
        f"Global affine fit min R2 over load-share entries: {global_min_r2:.8f}",
        f"Global affine fit max absolute residual: {global_max_resid:.8e}",
        f"Fixed-signature affine fit min R2: {segmented_min_r2:.8f}",
        f"Fixed-signature affine fit max absolute residual: {segmented_max_resid:.8e}",
        f"Uniform scaling load-share drift: {scale_drift:.8e}",
        f"Max fixed-signature path second difference: {max_curvature:.8e}",
        "",
        "Most common branch signatures in the random scan:",
        "",
        "Signature digits encode branch-flow sign plus one: 0 = negative, 1 = near zero, 2 = positive.",
        "",
        "```text",
        signature_counts.to_string(),
        "```",
        "",
        "## Interpretation",
        "",
        "The mapping is not globally affine. Grouping by branch-flow sign pattern improves",
        "the affine fit, but fixed-signature second differences remain nonzero. This is",
        "consistent with the formula: within one fixed orientation, branch flows and",
        "throughflows are affine in injections, but transition entries divide one affine",
        "quantity by another and the inverse (I - T.T)^-1 makes the allocation a rational",
        "function. Flow reversals introduce additional regime boundaries.",
        "",
        "A special case is uniform scaling of every generator and every load by the same",
        "factor. Then all transition ratios remain unchanged, normalized load-share",
        "allocations are constant, and MW allocations scale linearly.",
        "",
        "## Output files",
        "",
        "- base_allocation_mw.csv",
        "- base_load_share.csv",
        "- random_scenarios.csv",
        "- affine_fit_global.csv",
        "- affine_fit_by_signature.csv",
        "- generation_shift_path.csv",
        "- load_shift_path.csv",
        "- path_curvature_checks.csv",
        "- generation_shift_G1_D5.png",
        "- global_affine_r2_load_share.png",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--n-random", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20260506)
    args = parser.parse_args()
    run_analysis(args.output_dir, n_random=args.n_random, seed=args.seed)


if __name__ == "__main__":
    main()
