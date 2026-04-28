"""
Storage sizing sweep for the PSH + BESS dispatch environment.

This script evaluates a small, practical set of PSH/BESS power and energy
capacity candidates with the existing trained policy. It is intended as a fast
screening pass before retraining the top candidates.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from algorithms.ppo import PPOAgent
from envs.distribution_network import DistributionNetworkEnv


BASE_PSH_CONFIG = {
    "unit_id": 1,
    "node_id": 34,
    "rated_generation_power": 0.2,
    "rated_pumping_power": 0.2,
    "upper_reservoir_capacity": 1.0,
    "lower_reservoir_capacity": 1.0,
    "upper_reservoir_min": 0.1,
    "lower_reservoir_min": 0.1,
    "upper_reservoir_max": 0.9,
    "lower_reservoir_max": 0.9,
    "generation_efficiency": 0.90,
    "pumping_efficiency": 0.90,
    "initial_upper_soc": 0.5,
    "initial_lower_soc": 0.5,
    "min_daily_cycles": 2,
    "max_daily_cycles": 4,
    "min_operation_duration": 8,
    "max_operation_duration": 24,
}


BASE_BESS_CONFIGS = [
    {
        "unit_id": 2,
        "node_id": 16,
        "max_power": 0.05,
        "capacity": 0.2,
        "min_soc": 0.1,
        "max_soc": 0.9,
        "charge_efficiency": 0.95,
        "discharge_efficiency": 0.95,
        "initial_soc": 0.5,
        "ramp_rate_limit": 1.0,
        "degradation_cost": 0.0,
    },
    {
        "unit_id": 3,
        "node_id": 27,
        "max_power": 0.05,
        "capacity": 0.2,
        "min_soc": 0.1,
        "max_soc": 0.9,
        "charge_efficiency": 0.95,
        "discharge_efficiency": 0.95,
        "initial_soc": 0.5,
        "ramp_rate_limit": 1.0,
        "degradation_cost": 0.0,
    },
]


DEFAULT_CANDIDATES = [
    {"name": "base", "psh_power": 0.20, "psh_energy": 1.00, "bess_power": 0.050, "bess_energy": 0.20},
    {"name": "psh_energy_up", "psh_power": 0.20, "psh_energy": 1.50, "bess_power": 0.050, "bess_energy": 0.20},
    {"name": "psh_power_up", "psh_power": 0.30, "psh_energy": 1.00, "bess_power": 0.050, "bess_energy": 0.20},
    {"name": "psh_mid", "psh_power": 0.30, "psh_energy": 1.50, "bess_power": 0.050, "bess_energy": 0.20},
    {"name": "bess_mid", "psh_power": 0.20, "psh_energy": 1.00, "bess_power": 0.075, "bess_energy": 0.30},
    {"name": "bess_large", "psh_power": 0.20, "psh_energy": 1.00, "bess_power": 0.100, "bess_energy": 0.40},
    {"name": "both_mid", "psh_power": 0.30, "psh_energy": 1.50, "bess_power": 0.075, "bess_energy": 0.30},
    {"name": "both_power", "psh_power": 0.40, "psh_energy": 1.50, "bess_power": 0.100, "bess_energy": 0.30},
    {"name": "both_high", "psh_power": 0.40, "psh_energy": 2.00, "bess_power": 0.100, "bess_energy": 0.50},
]


def build_storage_configs(candidate: Dict[str, float]) -> Tuple[Dict, List[Dict]]:
    psh = dict(BASE_PSH_CONFIG)
    psh["rated_generation_power"] = float(candidate["psh_power"])
    psh["rated_pumping_power"] = float(candidate["psh_power"])
    psh["upper_reservoir_capacity"] = float(candidate["psh_energy"])
    psh["lower_reservoir_capacity"] = float(candidate["psh_energy"])
    psh["upper_reservoir_min"] = 0.1 * float(candidate["psh_energy"])
    psh["lower_reservoir_min"] = 0.1 * float(candidate["psh_energy"])
    psh["upper_reservoir_max"] = 0.9 * float(candidate["psh_energy"])
    psh["lower_reservoir_max"] = 0.9 * float(candidate["psh_energy"])

    bess_configs = []
    for base in BASE_BESS_CONFIGS:
        bess = dict(base)
        bess["max_power"] = float(candidate["bess_power"])
        bess["capacity"] = float(candidate["bess_energy"])
        bess_configs.append(bess)

    return psh, bess_configs


def select_eval_starts(time_series_file: Path, num_days: int) -> List[int]:
    data = pd.read_csv(time_series_file)
    load_cols = [col for col in data.columns if col.startswith("active_power_node_")]
    renewable_cols = [col for col in data.columns if col.startswith("renewable_active_power_node_")]

    n_days = len(data) // 96
    if n_days <= 0:
        raise ValueError("Not enough time-series data for one daily window.")

    load_mw = data[load_cols].sum(axis=1).to_numpy()[: n_days * 96] / 1000.0
    renewable_mw = data[renewable_cols].sum(axis=1).to_numpy()[: n_days * 96] / 1000.0
    daily_surplus = np.maximum(
        renewable_mw.reshape(n_days, 96) - load_mw.reshape(n_days, 96),
        0.0,
    ).sum(axis=1)

    candidate_days = []
    quantiles = [0.95, 0.75, 0.50, 0.25, 0.05]
    for q in quantiles:
        target = np.quantile(daily_surplus, q)
        day = int(np.argmin(np.abs(daily_surplus - target)))
        if day not in candidate_days:
            candidate_days.append(day)

    for day in np.argsort(daily_surplus)[::-1]:
        day = int(day)
        if day not in candidate_days:
            candidate_days.append(day)
        if len(candidate_days) >= num_days:
            break

    candidate_days = sorted(candidate_days[: min(num_days, n_days)])
    return [day * 96 for day in candidate_days]


def make_env(data_dir: Path, candidate: Dict[str, float]) -> DistributionNetworkEnv:
    psh_config, bess_configs = build_storage_configs(candidate)
    return DistributionNetworkEnv(
        node_file=str(data_dir / "Nodes_34.csv"),
        line_file=str(data_dir / "Lines_34.csv"),
        time_series_file=str(data_dir / "34_node_time_series.csv"),
        psh_config=psh_config,
        bess_configs=bess_configs,
        time_step=0.25,
        episode_length=96,
        enable_domain_randomization=True,
        apply_domain_randomization=False,
    )


def load_agent(env: DistributionNetworkEnv, model_path: Path) -> PPOAgent:
    agent = PPOAgent(
        state_dim=env.state_dim,
        n_discrete_actions=3,
        n_continuous_actions=3,
        hidden_dims=[256, 256],
        device="cpu",
    )
    agent.load(str(model_path))
    return agent


def evaluate_candidate(
    candidate: Dict[str, float],
    data_dir: Path,
    model_path: Path,
    starts: List[int],
) -> Dict[str, float]:
    env = make_env(data_dir, candidate)
    agent = load_agent(env, model_path)

    totals = {
        "reward": 0.0,
        "steps": 0.0,
        "renewable_total": 0.0,
        "renewable_consumed": 0.0,
        "curtailment_mwh": 0.0,
        "grid_saving": 0.0,
        "grid_cost_after": 0.0,
        "voltage_violations": 0.0,
        "psh_gen_mwh": 0.0,
        "psh_pump_mwh": 0.0,
        "psh_terminal_abs_delta_mwh": 0.0,
        "bess_charge_mwh": 0.0,
        "bess_discharge_mwh": 0.0,
        "bess_terminal_abs_delta_mwh": 0.0,
        "bess_charge_days": 0.0,
        "bess_surplus_correction_steps": 0.0,
    }

    for start_idx in starts:
        state = env.reset(start_idx=start_idx, reset_psh_storage=True)
        day_bess_charge = 0.0

        for _ in range(env.episode_length):
            action, _, _ = agent.select_action(state, deterministic=True)
            next_state, reward, done, info = env.step(action)

            if not np.isfinite(reward):
                reward = -1.0

            totals["reward"] += float(reward)
            totals["steps"] += 1.0
            totals["renewable_total"] += float(info.get("renewable_total", 0.0)) * env.time_step
            totals["renewable_consumed"] += float(info.get("renewable_consumed", 0.0)) * env.time_step
            totals["curtailment_mwh"] += float(info.get("curtailment", 0.0)) * env.time_step
            totals["voltage_violations"] += float(info.get("v_violation_count", 0.0))

            psh_power = float(info.get("psh_power", 0.0))
            if psh_power > 0.0:
                totals["psh_gen_mwh"] += psh_power * env.time_step
            elif psh_power < 0.0:
                totals["psh_pump_mwh"] += abs(psh_power) * env.time_step

            for bess_power in info.get("bess_powers", []):
                bess_power = float(bess_power)
                if bess_power > 0.0:
                    totals["bess_discharge_mwh"] += bess_power * env.time_step
                elif bess_power < 0.0:
                    charge = abs(bess_power) * env.time_step
                    totals["bess_charge_mwh"] += charge
                    day_bess_charge += charge

            correction = info.get("bess_surplus_charging", {})
            if correction.get("triggered", False):
                totals["bess_surplus_correction_steps"] += 1.0

            breakdown = info.get("reward_breakdown", {})
            totals["grid_saving"] += float(breakdown.get("grid_cost_saving", 0.0))
            totals["grid_cost_after"] += float(breakdown.get("grid_purchase_cost_after", 0.0))

            if done:
                totals["psh_terminal_abs_delta_mwh"] += abs(
                    float(info.get("psh_terminal_energy_delta_mwh", 0.0))
                )
                totals["bess_terminal_abs_delta_mwh"] += abs(
                    float(info.get("bess_terminal_energy_delta_mwh", 0.0))
                )
                break
            state = next_state

        if day_bess_charge > 1e-6:
            totals["bess_charge_days"] += 1.0

    n_days = max(len(starts), 1)
    total_power = float(candidate["psh_power"]) + 2.0 * float(candidate["bess_power"])
    total_energy = float(candidate["psh_energy"]) + 2.0 * float(candidate["bess_energy"])
    base_power = BASE_PSH_CONFIG["rated_generation_power"] + 2.0 * BASE_BESS_CONFIGS[0]["max_power"]
    base_energy = BASE_PSH_CONFIG["upper_reservoir_capacity"] + 2.0 * BASE_BESS_CONFIGS[0]["capacity"]

    result = {
        **candidate,
        "total_power_mw": total_power,
        "total_energy_mwh": total_energy,
        "size_index": total_power / base_power + total_energy / base_energy,
        "reward_per_day": totals["reward"] / n_days,
        "avg_reward_step": totals["reward"] / max(totals["steps"], 1.0),
        "renewable_rate_pct": 100.0 * totals["renewable_consumed"] / max(totals["renewable_total"], 1e-9),
        "curtailment_mwh_day": totals["curtailment_mwh"] / n_days,
        "grid_saving_day": totals["grid_saving"] / n_days,
        "grid_cost_after_day": totals["grid_cost_after"] / n_days,
        "voltage_violations_day": totals["voltage_violations"] / n_days,
        "psh_gen_mwh_day": totals["psh_gen_mwh"] / n_days,
        "psh_pump_mwh_day": totals["psh_pump_mwh"] / n_days,
        "psh_terminal_abs_delta_mwh_day": totals["psh_terminal_abs_delta_mwh"] / n_days,
        "bess_charge_mwh_day": totals["bess_charge_mwh"] / n_days,
        "bess_discharge_mwh_day": totals["bess_discharge_mwh"] / n_days,
        "bess_charge_day_rate": totals["bess_charge_days"] / n_days,
        "bess_terminal_abs_delta_mwh_day": totals["bess_terminal_abs_delta_mwh"] / n_days,
        "bess_surplus_correction_steps_day": totals["bess_surplus_correction_steps"] / n_days,
    }
    return result


def add_comparison_columns(results: pd.DataFrame) -> pd.DataFrame:
    valid = results[results["voltage_violations_day"] <= 0.0].copy()
    if valid.empty:
        valid = results.copy()

    best_operational = valid.sort_values(
        ["reward_per_day", "renewable_rate_pct", "grid_saving_day"],
        ascending=[False, False, False],
    ).iloc[0]

    best_reward = float(best_operational["reward_per_day"])
    best_size = float(best_operational["size_index"])

    results = results.copy()
    results["reward_gap_pct_vs_best"] = (
        100.0 * (best_reward - results["reward_per_day"]) / max(abs(best_reward), 1e-9)
    )
    results["size_reduction_pct_vs_best"] = (
        100.0 * (best_size - results["size_index"]) / max(best_size, 1e-9)
    )
    return results


def write_report(
    results: pd.DataFrame,
    output_dir: Path,
    starts: List[int],
    compact_reward_tolerance_pct: float,
) -> Path:
    valid = results[results["voltage_violations_day"] <= 0.0].copy()
    if valid.empty:
        valid = results.copy()

    best_operational = valid.sort_values(
        ["reward_per_day", "renewable_rate_pct", "grid_saving_day"],
        ascending=[False, False, False],
    ).iloc[0]

    margin = max(0.02, abs(float(best_operational["reward_per_day"])) * compact_reward_tolerance_pct)
    near_best = valid[valid["reward_per_day"] >= float(best_operational["reward_per_day"]) - margin].copy()
    compact = near_best.sort_values(
        ["size_index", "total_energy_mwh", "total_power_mw"],
        ascending=[True, True, True],
    ).iloc[0]

    no_psh_expansion = valid[
        (valid["psh_power"] <= BASE_PSH_CONFIG["rated_generation_power"] + 1e-9)
        & (valid["psh_energy"] <= BASE_PSH_CONFIG["upper_reservoir_capacity"] + 1e-9)
    ].copy()
    best_no_psh_expansion = None
    if not no_psh_expansion.empty:
        best_no_psh_expansion = no_psh_expansion.sort_values(
            ["reward_per_day", "renewable_rate_pct", "grid_saving_day"],
            ascending=[False, False, False],
        ).iloc[0]

    report_path = output_dir / "storage_sizing_report.md"
    lines = [
        "# Storage Sizing Sweep Report",
        "",
        f"- Evaluation starts: {', '.join(str(x) for x in starts)}",
        f"- Candidates tested: {len(results)}",
        "",
        "## Recommended Compact Candidate",
        f"- Reward tolerance vs best: {compact_reward_tolerance_pct * 100:.1f}%",
        f"- Name: {compact['name']}",
        f"- PSH: {compact['psh_power']:.3f} MW / {compact['psh_energy']:.3f} MWh",
        f"- BESS each: {compact['bess_power']:.3f} MW / {compact['bess_energy']:.3f} MWh",
        f"- Total storage: {compact['total_power_mw']:.3f} MW / {compact['total_energy_mwh']:.3f} MWh",
        f"- Reward per day: {compact['reward_per_day']:.4f}",
        f"- Reward gap vs best: {compact['reward_gap_pct_vs_best']:.2f}%",
        f"- Size reduction vs best: {compact['size_reduction_pct_vs_best']:.2f}%",
        f"- Renewable rate: {compact['renewable_rate_pct']:.2f}%",
        f"- PSH terminal energy delta: {compact['psh_terminal_abs_delta_mwh_day']:.4f} MWh/day",
        f"- BESS charge: {compact['bess_charge_mwh_day']:.4f} MWh/day",
        "",
        "## Best Operational Candidate",
        f"- Name: {best_operational['name']}",
        f"- PSH: {best_operational['psh_power']:.3f} MW / {best_operational['psh_energy']:.3f} MWh",
        f"- BESS each: {best_operational['bess_power']:.3f} MW / {best_operational['bess_energy']:.3f} MWh",
        f"- Total storage: {best_operational['total_power_mw']:.3f} MW / {best_operational['total_energy_mwh']:.3f} MWh",
        f"- Reward per day: {best_operational['reward_per_day']:.4f}",
        f"- Renewable rate: {best_operational['renewable_rate_pct']:.2f}%",
        f"- PSH terminal energy delta: {best_operational['psh_terminal_abs_delta_mwh_day']:.4f} MWh/day",
        f"- BESS charge: {best_operational['bess_charge_mwh_day']:.4f} MWh/day",
        "",
        *(
            [
                "## Best No-PSH-Expansion Candidate",
                f"- Name: {best_no_psh_expansion['name']}",
                f"- PSH: {best_no_psh_expansion['psh_power']:.3f} MW / {best_no_psh_expansion['psh_energy']:.3f} MWh",
                f"- BESS each: {best_no_psh_expansion['bess_power']:.3f} MW / {best_no_psh_expansion['bess_energy']:.3f} MWh",
                f"- Total storage: {best_no_psh_expansion['total_power_mw']:.3f} MW / {best_no_psh_expansion['total_energy_mwh']:.3f} MWh",
                f"- Reward per day: {best_no_psh_expansion['reward_per_day']:.4f}",
                f"- Reward gap vs best: {best_no_psh_expansion['reward_gap_pct_vs_best']:.2f}%",
                f"- Size reduction vs best: {best_no_psh_expansion['size_reduction_pct_vs_best']:.2f}%",
                f"- Renewable rate: {best_no_psh_expansion['renewable_rate_pct']:.2f}%",
                f"- PSH terminal energy delta: {best_no_psh_expansion['psh_terminal_abs_delta_mwh_day']:.4f} MWh/day",
                f"- BESS charge: {best_no_psh_expansion['bess_charge_mwh_day']:.4f} MWh/day",
                "",
            ]
            if best_no_psh_expansion is not None
            else []
        ),
        "## Practical Reading",
        "- Best operational maximizes the current reward without considering equipment capital cost.",
        "- Compact candidate keeps reward within the configured tolerance and then minimizes storage size.",
        "- Best no-PSH-expansion candidate is the strongest option when PSH civil/equipment expansion is not preferred.",
        "- If compact and best differ, retrain both before final capacity selection.",
        "",
        "## Top Results",
        "",
        results.sort_values("reward_per_day", ascending=False)
        .head(5)[
            [
                "name",
                "psh_power",
                "psh_energy",
                "bess_power",
                "bess_energy",
                "reward_per_day",
                "reward_gap_pct_vs_best",
                "renewable_rate_pct",
                "psh_terminal_abs_delta_mwh_day",
                "bess_charge_mwh_day",
                "grid_saving_day",
                "size_index",
                "size_reduction_pct_vs_best",
            ]
        ]
        .to_markdown(index=False),
        "",
        "Note: this is a fast no-retrain sensitivity sweep. Retraining the top 1-2 candidates is the next step before finalizing capacity.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PSH/BESS power and capacity candidates.")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--model_path", type=str, default="best_model.pth")
    parser.add_argument("--output_dir", type=str, default="storage_sizing_results")
    parser.add_argument("--num_days", type=int, default=5)
    parser.add_argument("--compact_reward_tolerance_pct", type=float, default=0.10)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    starts = select_eval_starts(data_dir / "34_node_time_series.csv", args.num_days)
    print(f"Selected starts: {starts}")

    rows = []
    for idx, candidate in enumerate(DEFAULT_CANDIDATES, start=1):
        print(f"[{idx}/{len(DEFAULT_CANDIDATES)}] Evaluating {candidate['name']}...")
        rows.append(evaluate_candidate(candidate, data_dir, model_path, starts))

    results = add_comparison_columns(pd.DataFrame(rows)).sort_values("reward_per_day", ascending=False)
    results_path = output_dir / "storage_sizing_results.csv"
    results.to_csv(results_path, index=False, encoding="utf-8-sig")
    report_path = write_report(results, output_dir, starts, args.compact_reward_tolerance_pct)

    best = results.iloc[0]
    print("\nBest operational candidate:")
    print(
        f"  {best['name']}: PSH {best['psh_power']:.3f}MW/{best['psh_energy']:.3f}MWh, "
        f"BESS each {best['bess_power']:.3f}MW/{best['bess_energy']:.3f}MWh"
    )
    print(f"  reward/day={best['reward_per_day']:.4f}, renewable={best['renewable_rate_pct']:.2f}%")
    print(f"\nSaved: {results_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    # Keep CPU threading modest so repeated pandapower solves do not overwhelm a desktop session.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
