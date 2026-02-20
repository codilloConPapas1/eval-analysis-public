#!/usr/bin/env python3
"""
Analyze METR Time Horizon v1.1 benchmark data.

This script processes the raw runs data from the METR eval-analysis-public
repository and produces a comprehensive analysis of AI agent capabilities,
including:
  - Per-agent time horizon estimates (p50, p80) with bootstrap CIs
  - Overall success rates by task length
  - Doubling time estimates for capability growth
  - Summary tables and statistics

It replicates the DVC pipeline stages (bootstrap, logistic regression,
benchmark results generation) without requiring DVC installation.
"""

import logging
import pathlib
import sys
import json
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
import yaml

# Add src to path so we can import horizon modules
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

# Mock dvc.api before importing horizon modules (DVC has build issues in this env)
import types
dvc_mock = types.ModuleType("dvc")
dvc_api_mock = types.ModuleType("dvc.api")
dvc_api_mock.params_show = lambda *a, **kw: {}  # type: ignore
dvc_mock.api = dvc_api_mock  # type: ignore
sys.modules["dvc"] = dvc_mock
sys.modules["dvc.api"] = dvc_api_mock

from horizon.compute_task_weights import add_task_weight_columns
from horizon.utils.logistic import get_x_for_quantile, logistic_regression
from horizon.wrangle.bootstrap import (
    bootstrap_sample,
    compute_bootstrap_regressions,
    _process_bootstrap,
)
from horizon.wrangle.logistic import (
    agent_regression,
    run_logistic_regressions,
    WrangleParams,
)
from horizon.generate_benchmark_results import generate_benchmark_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR = pathlib.Path(__file__).parent
REPORT_DIR = BASE_DIR / "reports" / "time-horizon-1-1"
RUNS_FILE = REPORT_DIR / "data" / "raw" / "runs.jsonl"
RELEASE_DATES_FILE = BASE_DIR / "data" / "external" / "release_dates.yaml"
OUTPUT_DIR = REPORT_DIR / "analysis_output"

# ── Pipeline parameters (from params.yaml and figs.yaml) ──────────────────
WRANGLE_PARAMS: WrangleParams = {
    "runs_file": RUNS_FILE,
    "weighting": "invsqrt_task_weight",
    "categories": ["task_family", "task_id", "run_id"],
    "regularization": 0.1,
    "exclude": [],
    "success_percents": [50, 80],
    "confidence_level": 0.95,
}
N_BOOTSTRAP = 200  # Reduced from 1000 for speed; increase for publication quality
BENCHMARK_NAME = "METR-Horizon-v1.1"
LONG_TASKS_VERSION = "799cc9c4b4483a93fc3445623a49ea1bd74fdeb2"
SWAA_VERSION = "f6cc84052e2a79dd540766c8a1b15ff399696371"


def load_data() -> tuple[pd.DataFrame, dict[str, str]]:
    """Load and prepare the runs data and release dates."""
    logger.info(f"Loading runs from {RUNS_FILE}")
    df = pd.read_json(RUNS_FILE, lines=True, orient="records", convert_dates=False)
    logger.info(f"Loaded {len(df)} runs across {df['alias'].nunique()} agents")

    # Add task weight columns if not already present
    if "equal_task_weight" not in df.columns or "invsqrt_task_weight" not in df.columns:
        df = add_task_weight_columns(df)

    release_dates = yaml.safe_load(RELEASE_DATES_FILE.read_text())["date"]
    return df, release_dates


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 80}")
    print(f"  {title}")
    print(f"{'=' * 80}\n")


def analyze_raw_data(df: pd.DataFrame, release_dates: dict[str, str]) -> None:
    """Print summary statistics about the raw dataset."""
    print_section("1. DATASET OVERVIEW")

    agents = sorted(df["alias"].unique())
    print(f"Total runs:           {len(df):,}")
    print(f"Unique agents:        {len(agents)}")
    print(f"Unique tasks:         {df['task_id'].nunique()}")
    print(f"Unique task families: {df['task_family'].nunique()}")

    if "task_source" in df.columns:
        print(f"\nTask sources:")
        for src, count in df["task_source"].value_counts().items():
            n_tasks = df[df["task_source"] == src]["task_id"].nunique()
            print(f"  {src:30s}  {count:5d} runs, {n_tasks:3d} tasks")

    print(f"\nAgents and run counts:")
    print(f"  {'Agent':<40s} {'Runs':>6s} {'Tasks':>6s} {'Release Date':>14s} {'Avg Score':>10s}")
    print(f"  {'-' * 40} {'-' * 6} {'-' * 6} {'-' * 14} {'-' * 10}")
    for agent in agents:
        if agent == "human":
            continue
        agent_df = df[df["alias"] == agent]
        avg_score = agent_df["score_binarized"].mean()
        n_tasks = agent_df["task_id"].nunique()
        rd = release_dates.get(agent, "N/A")
        print(f"  {agent:<40s} {len(agent_df):>6d} {n_tasks:>6d} {str(rd):>14s} {avg_score:>10.3f}")


def run_bootstrap_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Run bootstrap logistic regressions to get confidence intervals."""
    print_section("2. BOOTSTRAP ANALYSIS")

    df_boot = df.copy()
    df_boot.rename(columns={"alias": "agent"}, inplace=True)

    logger.info(f"Running {N_BOOTSTRAP} bootstrap iterations...")
    print(f"Running {N_BOOTSTRAP} bootstrap iterations (this may take a few minutes)...")

    bootstrap_results = compute_bootstrap_regressions(
        data=df_boot,
        categories=WRANGLE_PARAMS["categories"],
        n_bootstrap=N_BOOTSTRAP,
        weights_col=WRANGLE_PARAMS["weighting"],
        regularization=WRANGLE_PARAMS["regularization"],
        success_percents=WRANGLE_PARAMS["success_percents"],
        score_col="score_binarized",
    )

    logger.info(f"Bootstrap completed: {bootstrap_results.shape}")
    print(f"Bootstrap shape: {bootstrap_results.shape[0]} samples x {bootstrap_results.shape[1]} columns")
    return bootstrap_results


def run_logistic_analysis(
    df: pd.DataFrame,
    bootstrap_results: pd.DataFrame,
) -> pd.DataFrame:
    """Fit logistic regressions and compute time horizons with CIs."""
    print_section("3. LOGISTIC REGRESSION RESULTS")

    # Save bootstrap to temp file for the logistic function
    bootstrap_file = OUTPUT_DIR / "bootstrap_headline.csv"
    bootstrap_file.parent.mkdir(parents=True, exist_ok=True)
    bootstrap_results.to_csv(bootstrap_file, index=False)

    regressions = run_logistic_regressions(
        runs=df.copy(),
        release_dates_file=RELEASE_DATES_FILE,
        wrangle_params=WRANGLE_PARAMS,
        bootstrap_file=bootstrap_file,
        include_empirical_rates=True,
        ensure_weights_sum_to_1=True,
    )

    # Display results sorted by p50 (descending)
    regressions_sorted = regressions.sort_values("p50", ascending=False)

    print(f"\n{'Agent':<40s} {'p50 (min)':>10s} {'p50 CI low':>11s} {'p50 CI high':>12s} {'p80 (min)':>10s} {'Avg Score':>10s} {'Release':>12s}")
    print(f"{'-' * 40} {'-' * 10} {'-' * 11} {'-' * 12} {'-' * 10} {'-' * 10} {'-' * 12}")

    for _, row in regressions_sorted.iterrows():
        agent = row["agent"]
        if agent == "human":
            continue
        p50 = row.get("p50", float("nan"))
        p50_lo = row.get("p50q0.025", float("nan"))
        p50_hi = row.get("p50q0.975", float("nan"))
        p80 = row.get("p80", float("nan"))
        avg = row.get("average", float("nan"))
        rd = row.get("release_date", "N/A")

        print(f"{agent:<40s} {p50:>10.1f} {p50_lo:>11.1f} {p50_hi:>12.1f} {p80:>10.1f} {avg:>10.3f} {str(rd):>12s}")

    return regressions


def compute_doubling_time(
    regressions: pd.DataFrame,
    bootstrap_results: pd.DataFrame,
    release_dates: dict[str, str],
) -> None:
    """Compute and display doubling time statistics."""
    print_section("4. DOUBLING TIME ANALYSIS")

    from horizon.plot.bootstrap_ci import (
        compute_bootstrap_confidence_region,
        get_sota_agents,
        _compute_doubling_time_and_predictions_from_p50s,
    )

    # Compute for different time windows
    configs = {
        "All time (2019+)": ("2019-01-01", "2030-01-01"),
        "From 2023 onwards": ("2023-01-01", "2030-01-01"),
    }

    for label, (after_date, before_date) in configs.items():
        try:
            stats, _, _, _ = compute_bootstrap_confidence_region(
                agent_summaries=regressions,
                bootstrap_results=bootstrap_results,
                release_dates={"date": release_dates},
                after_date=after_date,
                sota_before_date=before_date,
                trendline_end_date=before_date,
                confidence_level=0.95,
            )

            print(f"\n  {label}:")
            print(f"    SOTA agents used:     {len(stats.sota_agents)}")
            print(f"    Point estimate:       {stats.point_estimate:.1f} days")
            print(f"    Bootstrap median:     {stats.median:.1f} days")
            print(f"    95% CI:               [{stats.ci_lower:.1f}, {stats.ci_upper:.1f}] days")
            print(f"    Bootstrap samples:    {stats.n_samples}")
            print(f"    SOTA agents:          {', '.join(stats.sota_agents)}")
        except Exception as e:
            print(f"\n  {label}: Could not compute - {e}")


def generate_benchmark_output(
    df: pd.DataFrame,
    regressions: pd.DataFrame,
    bootstrap_results: pd.DataFrame,
    release_dates: dict[str, str],
) -> dict[str, Any]:
    """Generate the benchmark_results.yaml output."""
    print_section("5. BENCHMARK RESULTS GENERATION")

    metrics = generate_benchmark_metrics(
        df_runs=df.copy(),
        df_summaries=regressions,
        df_bootstrap_results=bootstrap_results,
        release_dates=release_dates,
        benchmark_name=BENCHMARK_NAME,
        long_tasks_version=LONG_TASKS_VERSION,
        swaa_version=SWAA_VERSION,
        logger=logger,
        include_transcript_links=False,
    )

    # Save to file
    output_file = OUTPUT_DIR / "benchmark_results.yaml"
    with open(output_file, "w") as f:
        yaml.dump(metrics, f, default_flow_style=False, sort_keys=True)
    print(f"Saved benchmark results to: {output_file}")

    # Display summary
    print(f"\nBenchmark:        {metrics['benchmark_name']}")
    print(f"Long tasks ver:   {metrics['long_tasks_version']}")
    print(f"SWAA version:     {metrics['swaa_version']}")

    if "doubling_time_in_days" in metrics:
        dt = metrics["doubling_time_in_days"]
        for period, stats in dt.items():
            pe = stats.get("point_estimate", "N/A")
            ci_lo = stats.get("ci_low", "N/A")
            ci_hi = stats.get("ci_high", "N/A")
            print(f"\n  Doubling time ({period}):")
            print(f"    Point estimate: {pe}")
            if ci_lo != "N/A":
                print(f"    95% CI:         [{ci_lo}, {ci_hi}]")

    print(f"\nResults for {len(metrics.get('results', {}))} models:")
    results = metrics.get("results", {})
    for model_name, model_data in sorted(
        results.items(),
        key=lambda x: x[1].get("metrics", {}).get("p50_horizon_length", {}).get("estimate", 0),
        reverse=True,
    ):
        m = model_data.get("metrics", {})
        p50 = m.get("p50_horizon_length", {}).get("estimate", "N/A")
        p80 = m.get("p80_horizon_length", {}).get("estimate", "N/A")
        is_sota = m.get("is_sota", False)
        rd = model_data.get("release_date", "N/A")
        sota_marker = " *SOTA*" if is_sota else ""
        print(f"  {model_name:<45s}  p50={p50:>8}  p80={p80:>8}  release={rd}{sota_marker}")

    return metrics


def analyze_task_difficulty(df: pd.DataFrame) -> None:
    """Analyze task difficulty distribution and success rates by task length."""
    print_section("6. TASK DIFFICULTY ANALYSIS")

    time_buckets = [1, 4, 16, 64, 256, 960, 2880]
    bucket_labels = [f"{s}-{e} min" for s, e in zip(time_buckets[:-1], time_buckets[1:])]

    print(f"{'Bucket':<15s} {'Tasks':>6s} {'Runs':>6s} {'Avg Success':>12s}")
    print(f"{'-' * 15} {'-' * 6} {'-' * 6} {'-' * 12}")

    for i in range(len(time_buckets) - 1):
        mask = (df["human_minutes"] >= time_buckets[i]) & (df["human_minutes"] < time_buckets[i + 1])
        bucket_df = df[mask]
        if len(bucket_df) > 0:
            n_tasks = bucket_df["task_id"].nunique()
            avg_score = bucket_df["score_binarized"].mean()
            print(f"{bucket_labels[i]:<15s} {n_tasks:>6d} {len(bucket_df):>6d} {avg_score:>12.3f}")

    # Top performing agents per time bucket
    print(f"\nTop agent per time bucket (by weighted success rate):")
    for i in range(len(time_buckets) - 1):
        mask = (df["human_minutes"] >= time_buckets[i]) & (df["human_minutes"] < time_buckets[i + 1])
        bucket_df = df[mask]
        if len(bucket_df) > 0:
            agent_scores = bucket_df.groupby("alias")["score_binarized"].mean()
            best_agent = agent_scores.idxmax()
            best_score = agent_scores.max()
            if best_agent != "human":
                print(f"  {bucket_labels[i]:<15s}  {best_agent:<35s}  {best_score:.3f}")


def compare_models_head_to_head(df: pd.DataFrame, regressions: pd.DataFrame) -> None:
    """Show head-to-head comparison of top models."""
    print_section("7. HEAD-TO-HEAD MODEL COMPARISON")

    # Get top models by p50
    reg_sorted = regressions[regressions["agent"] != "human"].sort_values("p50", ascending=False)
    top_models = reg_sorted["agent"].head(8).tolist()

    print(f"Comparing top {len(top_models)} models by p50 time horizon:\n")

    # For each pair of top models, compute task-level win rates
    print(f"{'Model A':<35s} vs {'Model B':<35s} {'A wins':>7s} {'B wins':>7s} {'Ties':>7s}")
    print(f"{'-' * 35}    {'-' * 35} {'-' * 7} {'-' * 7} {'-' * 7}")

    for i in range(min(3, len(top_models))):
        for j in range(i + 1, min(5, len(top_models))):
            agent_a = top_models[i]
            agent_b = top_models[j]

            # Get shared tasks
            tasks_a = set(df[df["alias"] == agent_a]["task_id"].unique())
            tasks_b = set(df[df["alias"] == agent_b]["task_id"].unique())
            shared_tasks = tasks_a & tasks_b

            if not shared_tasks:
                continue

            a_wins = b_wins = ties = 0
            for task in shared_tasks:
                score_a = df[(df["alias"] == agent_a) & (df["task_id"] == task)]["score_binarized"].mean()
                score_b = df[(df["alias"] == agent_b) & (df["task_id"] == task)]["score_binarized"].mean()
                if score_a > score_b:
                    a_wins += 1
                elif score_b > score_a:
                    b_wins += 1
                else:
                    ties += 1

            print(f"{agent_a:<35s} vs {agent_b:<35s} {a_wins:>7d} {b_wins:>7d} {ties:>7d}")


def analyze_task_families(df: pd.DataFrame) -> None:
    """Analyze performance by task family."""
    print_section("8. PERFORMANCE BY TASK FAMILY")

    family_stats = df.groupby("task_family").agg(
        n_tasks=("task_id", "nunique"),
        n_runs=("run_id", "count"),
        avg_score=("score_binarized", "mean"),
        median_human_minutes=("human_minutes", "median"),
    ).sort_values("avg_score", ascending=True)

    print(f"{'Task Family':<45s} {'Tasks':>6s} {'Runs':>6s} {'Avg Score':>10s} {'Med Human Min':>14s}")
    print(f"{'-' * 45} {'-' * 6} {'-' * 6} {'-' * 10} {'-' * 14}")

    for family, row in family_stats.iterrows():
        print(f"{str(family)[:44]:<45s} {row['n_tasks']:>6.0f} {row['n_runs']:>6.0f} {row['avg_score']:>10.3f} {row['median_human_minutes']:>14.1f}")


def main() -> None:
    """Run the full METR benchmark analysis pipeline."""
    print("\n" + "=" * 80)
    print("  METR TIME HORIZON v1.1 BENCHMARK ANALYSIS")
    print("  Data source: reports/time-horizon-1-1/data/raw/runs.jsonl")
    print("=" * 80)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    df, release_dates = load_data()

    # 2. Raw data overview
    analyze_raw_data(df, release_dates)

    # 3. Bootstrap analysis
    bootstrap_results = run_bootstrap_analysis(df)

    # Save bootstrap results
    bootstrap_file = OUTPUT_DIR / "bootstrap_headline.csv"
    bootstrap_results.to_csv(bootstrap_file, index=False)
    logger.info(f"Saved bootstrap results to {bootstrap_file}")

    # 4. Logistic regression
    regressions = run_logistic_analysis(df, bootstrap_results)

    # Save regressions
    reg_file = OUTPUT_DIR / "logistic_fits_headline.csv"
    regressions.to_csv(reg_file, index=False)
    logger.info(f"Saved logistic fits to {reg_file}")

    # 5. Doubling time
    compute_doubling_time(regressions, bootstrap_results, release_dates)

    # 6. Generate benchmark results YAML
    benchmark_metrics = generate_benchmark_output(
        df, regressions, bootstrap_results, release_dates,
    )

    # 7. Task difficulty analysis
    analyze_task_difficulty(df)

    # 8. Head-to-head comparison
    compare_models_head_to_head(df, regressions)

    # 9. Task family analysis
    analyze_task_families(df)

    print_section("ANALYSIS COMPLETE")
    print(f"Output files saved to: {OUTPUT_DIR}")
    print(f"  - benchmark_results.yaml    (main benchmark output)")
    print(f"  - bootstrap_headline.csv    (bootstrap samples)")
    print(f"  - logistic_fits_headline.csv (logistic regression fits)")


if __name__ == "__main__":
    main()
