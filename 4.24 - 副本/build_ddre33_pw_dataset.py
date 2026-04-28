"""Build a training dataset by injecting DDRE-33 PV/wind generation.

The current environment expects the RL-ADN CSV schema:
date_time, active_power_node_1..N, renewable_active_power_node_1..N, price.

This script keeps the existing load and price series, replaces renewable
generation with DDRE-33 actual MW profiles at nodes 18, 22, 25 and 33, and
writes values back in kW to match the original time-series CSV convention.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


SOURCE_FILES: Dict[int, Tuple[str, str]] = {
    18: ("node_18_PV_actual.csv", "PV"),
    22: ("node_22_wind_actual.csv", "wind"),
    25: ("node_25_wind_actual.csv", "wind"),
    33: ("node_33_PV_actual.csv", "PV"),
}


def find_default_source_dir(root: Path) -> Path:
    matches = [
        p for p in root.iterdir()
        if p.is_dir() and p.name.startswith("33") and (p / "Readme.txt").exists()
    ]
    if not matches:
        raise FileNotFoundError("Could not find the DDRE-33 source directory.")
    return matches[0]


def select_profile(path: Path, n_rows: int, scenario: str) -> pd.Series:
    if scenario.lower() == "mean":
        data = pd.read_csv(path, nrows=n_rows)
        value_cols = [col for col in data.columns if col != "timestamp"]
        if not value_cols:
            raise ValueError(f"No power columns found in {path}")
        return data[value_cols].mean(axis=1)

    scenario_index = int(scenario)
    data = pd.read_csv(path, nrows=n_rows)
    value_cols = [col for col in data.columns if col != "timestamp"]
    if scenario_index < 1 or scenario_index > len(value_cols):
        raise ValueError(
            f"Scenario index {scenario_index} is outside 1..{len(value_cols)} for {path.name}"
        )
    return data[value_cols[scenario_index - 1]]


def build_dataset(
    source_dir: Path,
    base_data_dir: Path,
    output_dir: Path,
    scenario: str,
    keep_existing_renewables: bool,
) -> Path:
    base_ts_path = base_data_dir / "34_node_time_series.csv"
    nodes_path = base_data_dir / "Nodes_34.csv"
    lines_path = base_data_dir / "Lines_34.csv"

    if not base_ts_path.exists():
        raise FileNotFoundError(base_ts_path)
    if not nodes_path.exists():
        raise FileNotFoundError(nodes_path)
    if not lines_path.exists():
        raise FileNotFoundError(lines_path)

    base = pd.read_csv(base_ts_path)
    n_rows = len(base)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = base.copy()
    renewable_cols = [col for col in result.columns if col.startswith("renewable_active_power_node_")]
    if not keep_existing_renewables:
        result[renewable_cols] = 0.0

    profile_stats = []
    for node_id, (filename, source_type) in SOURCE_FILES.items():
        src_path = source_dir / filename
        if not src_path.exists():
            raise FileNotFoundError(src_path)

        profile_mw = select_profile(src_path, n_rows=n_rows, scenario=scenario)
        profile_mw = profile_mw.astype(float).clip(lower=0.0).reset_index(drop=True)
        target_col = f"renewable_active_power_node_{node_id}"
        if target_col not in result.columns:
            raise KeyError(f"Missing target column {target_col}")

        # The original RL-ADN CSV stores powers in kW; the environment converts to MW.
        result[target_col] = result[target_col].astype(float) + profile_mw * 1000.0
        profile_stats.append({
            "node": node_id,
            "type": source_type,
            "source_file": filename,
            "mean_mw": float(profile_mw.mean()),
            "max_mw": float(profile_mw.max()),
            "energy_mwh": float(profile_mw.sum() * 0.25),
        })

    output_ts_path = output_dir / "34_node_time_series.csv"
    result.to_csv(output_ts_path, index=False, encoding="utf-8-sig")
    shutil.copy2(nodes_path, output_dir / "Nodes_34.csv")
    shutil.copy2(lines_path, output_dir / "Lines_34.csv")

    stats_df = pd.DataFrame(profile_stats)
    stats_df.to_csv(output_dir / "renewable_mapping.csv", index=False, encoding="utf-8-sig")

    load_cols = [col for col in result.columns if col.startswith("active_power_node_")]
    total_load_mw = result[load_cols].sum(axis=1) / 1000.0
    total_renewable_mw = result[renewable_cols].sum(axis=1) / 1000.0
    surplus_mw = total_renewable_mw - total_load_mw

    summary_lines = [
        "# DDRE-33 PV/Wind Training Dataset",
        "",
        f"- Source directory: `{source_dir}`",
        f"- Base data directory: `{base_data_dir}`",
        f"- Scenario selection: `{scenario}`",
        f"- Rows: `{n_rows}`",
        "- Output schema: same as `data/34_node_time_series.csv`",
        "- Power convention: CSV values are kW; DDRE actual MW values are multiplied by 1000.",
        "",
        "## Renewable Mapping",
        "",
        stats_df.to_markdown(index=False),
        "",
        "## Aggregate Checks",
        "",
        f"- Load MW min/mean/max: {total_load_mw.min():.4f} / {total_load_mw.mean():.4f} / {total_load_mw.max():.4f}",
        f"- Renewable MW min/mean/max: {total_renewable_mw.min():.4f} / {total_renewable_mw.mean():.4f} / {total_renewable_mw.max():.4f}",
        f"- Renewable surplus steps: {int((surplus_mw > 0).sum())}",
        f"- Renewable surplus ratio: {(surplus_mw > 0).mean() * 100:.2f}%",
    ]
    (output_dir / "DATASET_SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")
    return output_ts_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RL-ADN-format dataset with DDRE-33 PV/wind profiles.")
    parser.add_argument("--source_dir", type=str, default="")
    parser.add_argument("--base_data_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, default="data_ddre33_pw")
    parser.add_argument("--scenario", type=str, default="mean", help="'mean' or a 1-based scenario column index")
    parser.add_argument("--keep_existing_renewables", action="store_true")
    args = parser.parse_args()

    root = Path.cwd()
    source_dir = Path(args.source_dir) if args.source_dir else find_default_source_dir(root)
    output_path = build_dataset(
        source_dir=source_dir,
        base_data_dir=Path(args.base_data_dir),
        output_dir=Path(args.output_dir),
        scenario=args.scenario,
        keep_existing_renewables=bool(args.keep_existing_renewables),
    )
    print(f"Saved dataset: {output_path}")


if __name__ == "__main__":
    main()
