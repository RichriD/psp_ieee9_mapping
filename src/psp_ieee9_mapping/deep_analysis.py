from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .case9 import load_case9_system, solve_dc_power_flow
from .psp import trace_psp_allocation
from .scenarios import load_shift_path, random_balanced_scenarios


def run_deep_analysis(output_dir: Path, *, n_random: int = 1200, seed: int = 20260506) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    system = load_case9_system()
    scenarios = random_balanced_scenarios(system, n_random, seed=seed)

    rows = []
    for idx, scenario in enumerate(scenarios):
        flow = solve_dc_power_flow(system, scenario.pg_mw, scenario.pd_mw)
        trace = trace_psp_allocation(system, scenario.pg_mw, scenario.pd_mw, flow)
        row = {
            "scenario": scenario.name,
            "branch_signature": "".join(str(v + 1) for v in trace.branch_signature),
            **{f"pg_{g}": scenario.pg_mw[g] for g in system.gen_labels},
            **{f"pd_{d}": scenario.pd_mw[d] for d in system.load_labels},
        }
        for line, value in flow.branch_flow_mw.items():
            row[f"flow_{line}"] = value
        for g in system.gen_labels:
            for d in system.load_labels:
                row[f"alloc_{g}_{d}"] = float(trace.allocation_mw.loc[g, d])
                row[f"loadshare_{g}_{d}"] = float(trace.load_share.loc[g, d])
                row[f"genshare_{g}_{d}"] = float(trace.gen_share.loc[g, d])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "deep_random_scenarios.csv", index=False)

    fit = _fit_target_families(df, system)
    fit.to_csv(output_dir / "deep_affine_fit_by_family.csv", index=False)

    base_signature = "220220020"
    base_formula = _base_signature_flow_formula(df, system, base_signature)
    base_formula.to_csv(output_dir / "base_signature_flow_formula.csv", index=False)

    identity = _base_signature_identity_errors(df, base_signature)
    identity.to_csv(output_dir / "base_signature_identity_errors.csv", index=False)

    path_df = _load_shift_full_curvature(system)
    path_df.to_csv(output_dir / "load_shift_full_curvature.csv", index=False)

    metrics = {
        "n_random": int(len(df)),
        "seed": int(seed),
        "signature_counts": {str(k): int(v) for k, v in df["branch_signature"].value_counts().items()},
        "global_min_r2_by_family": _min_r2(fit, "global"),
        "base_signature_min_r2_by_family": _min_r2(fit, base_signature),
        "base_signature_identity_max_error_mw": float(identity["max_abs_error_mw"].max()),
        "load_shift_max_second_difference": float(path_df["max_abs_second_difference"].max()),
    }
    (output_dir / "deep_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _fit_target_families(df: pd.DataFrame, system) -> pd.DataFrame:
    feature_cols = [f"pg_{g}" for g in system.gen_labels] + [f"pd_{d}" for d in system.load_labels]
    families = ("alloc", "loadshare", "genshare")
    groups = [("global", df)]
    groups.extend(
        (signature, part)
        for signature, part in df.groupby("branch_signature")
        if len(part) >= 25
    )

    rows = []
    for group_name, part in groups:
        x = np.column_stack([np.ones(len(part)), part[feature_cols].to_numpy(dtype=float)])
        for family in families:
            for g in system.gen_labels:
                for d in system.load_labels:
                    target = f"{family}_{g}_{d}"
                    y = part[target].to_numpy(dtype=float)
                    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
                    resid = y - x @ coef
                    ss_res = float(np.sum(resid**2))
                    ss_tot = float(np.sum((y - y.mean()) ** 2))
                    if ss_tot <= 1e-20:
                        r2 = 1.0 if ss_res <= 1e-18 else float("nan")
                    else:
                        r2 = 1.0 - ss_res / ss_tot
                    rows.append(
                        {
                            "group": group_name,
                            "n": len(part),
                            "family": family,
                            "target": target,
                            "r2": r2,
                            "rmse": float(np.sqrt(np.mean(resid**2))),
                            "max_abs_residual": float(np.max(np.abs(resid))),
                        }
                    )
    return pd.DataFrame(rows)


def _base_signature_flow_formula(df: pd.DataFrame, system, signature: str) -> pd.DataFrame:
    part = df[df["branch_signature"] == signature].copy()
    feature_cols = [f"pg_{g}" for g in ("G1", "G2")] + [f"pd_{d}" for d in system.load_labels]
    targets = {
        "A_G1_D5 = F_4_to_5": "flow_L2_4_5",
        "A_G3_D5 = F_6_to_5": "flow_L3_5_6",
        "A_G3_D7 = F_6_to_7": "flow_L5_6_7",
        "A_G2_D7 = F_8_to_7": "flow_L6_7_8",
        "A_G2_D9 = F_8_to_9": "flow_L8_8_9",
        "A_G1_D9 = F_4_to_9": "flow_L9_9_4",
    }
    signs = {
        "A_G1_D5 = F_4_to_5": 1.0,
        "A_G3_D5 = F_6_to_5": -1.0,
        "A_G3_D7 = F_6_to_7": 1.0,
        "A_G2_D7 = F_8_to_7": -1.0,
        "A_G2_D9 = F_8_to_9": 1.0,
        "A_G1_D9 = F_4_to_9": -1.0,
    }
    x = np.column_stack([np.ones(len(part)), part[feature_cols].to_numpy(dtype=float)])
    rows = []
    for name, col in targets.items():
        y = signs[name] * part[col].to_numpy(dtype=float)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        pred = x @ coef
        rows.append(
            {
                "identity": name,
                "intercept": float(coef[0]),
                **{feature: float(value) for feature, value in zip(feature_cols, coef[1:])},
                "max_abs_fit_error_mw": float(np.max(np.abs(y - pred))),
            }
        )
    return pd.DataFrame(rows)


def _base_signature_identity_errors(df: pd.DataFrame, signature: str) -> pd.DataFrame:
    part = df[df["branch_signature"] == signature].copy()
    identities = {
        "A_G1_D5 = F_4_to_5": ("alloc_G1_D5", "flow_L2_4_5", 1.0),
        "A_G3_D5 = F_6_to_5": ("alloc_G3_D5", "flow_L3_5_6", -1.0),
        "A_G3_D7 = F_6_to_7": ("alloc_G3_D7", "flow_L5_6_7", 1.0),
        "A_G2_D7 = F_8_to_7": ("alloc_G2_D7", "flow_L6_7_8", -1.0),
        "A_G2_D9 = F_8_to_9": ("alloc_G2_D9", "flow_L8_8_9", 1.0),
        "A_G1_D9 = F_4_to_9": ("alloc_G1_D9", "flow_L9_9_4", -1.0),
    }
    rows = []
    for name, (alloc_col, flow_col, sign) in identities.items():
        err = part[alloc_col].to_numpy(dtype=float) - sign * part[flow_col].to_numpy(dtype=float)
        rows.append(
            {
                "identity": name,
                "n": len(part),
                "max_abs_error_mw": float(np.max(np.abs(err))),
                "rmse_mw": float(np.sqrt(np.mean(err**2))),
            }
        )
    return pd.DataFrame(rows)


def _load_shift_full_curvature(system) -> pd.DataFrame:
    rows = []
    scenarios = load_shift_path(system, np.linspace(-55.0, 55.0, 111))
    data = []
    for scenario in scenarios:
        flow = solve_dc_power_flow(system, scenario.pg_mw, scenario.pd_mw)
        trace = trace_psp_allocation(system, scenario.pg_mw, scenario.pd_mw, flow)
        row = {
            "parameter": scenario.parameter,
            "branch_signature": "".join(str(v + 1) for v in trace.branch_signature),
        }
        for family, matrix in (
            ("alloc", trace.allocation_mw),
            ("loadshare", trace.load_share),
            ("genshare", trace.gen_share),
        ):
            for g in system.gen_labels:
                for d in system.load_labels:
                    row[f"{family}_{g}_{d}"] = float(matrix.loc[g, d])
        data.append(row)
    df = pd.DataFrame(data).sort_values("parameter").reset_index(drop=True)
    for family in ("alloc", "loadshare", "genshare"):
        for g in system.gen_labels:
            for d in system.load_labels:
                col = f"{family}_{g}_{d}"
                max_second = 0.0
                segment_count = 0
                start = 0
                while start < len(df):
                    signature = df.loc[start, "branch_signature"]
                    end = start + 1
                    while end < len(df) and df.loc[end, "branch_signature"] == signature:
                        end += 1
                    part = df.iloc[start:end]
                    if len(part) >= 3:
                        second = np.diff(part[col].to_numpy(dtype=float), n=2)
                        max_second = max(max_second, float(np.max(np.abs(second))))
                        segment_count += 1
                    start = end
                rows.append(
                    {
                        "family": family,
                        "target": col,
                        "segments_checked": segment_count,
                        "max_abs_second_difference": max_second,
                    }
                )
    return pd.DataFrame(rows)


def _min_r2(fit: pd.DataFrame, group: str) -> dict[str, float]:
    part = fit[fit["group"] == group]
    return {
        family: float(part[part["family"] == family]["r2"].min())
        for family in ("alloc", "loadshare", "genshare")
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--n-random", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=20260506)
    args = parser.parse_args()
    run_deep_analysis(args.output_dir, n_random=args.n_random, seed=args.seed)


if __name__ == "__main__":
    main()
