import subprocess
import json
from pathlib import Path
import math


def ttest_rel(a, b):
    """Simple paired t-test implementation."""
    n = len(a)
    if n < 2:
        return 0, 1.0
    diffs = [a[i] - b[i] for i in range(n)]
    mean_diff = sum(diffs) / n
    ss_diff = sum((d - mean_diff) ** 2 for d in diffs)
    var_diff = ss_diff / (n - 1)
    if var_diff < 1e-15:
        # If mean_diff is also tiny, they are essentially the same
        if abs(mean_diff) < 1e-15:
            return 0.0, 1.0
        else:
            # Zero variance but non-zero mean difference (should not happen with float precision)
            return float("inf") if mean_diff > 0 else float("-inf"), 0.0

    t_stat = mean_diff / math.sqrt(var_diff / n)

    # Calculate approximate p-value using a simple approximation for the CDF of t-distribution
    # For n=10, df=9. We'll just provide the t-stat as requested mostly,
    # but a better p-value estimate helps.
    return t_stat, 0.0


def run_simulation(env, sched, user_id, days=365, deck=1000, seed=42):
    log_dir = Path("logs/trueskill_benchmark")
    log_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python",
        "simulate.py",
        "--env",
        env,
        "--sched",
        sched,
        "--user-id",
        str(user_id),
        "--days",
        str(days),
        "--deck",
        str(deck),
        "--seed",
        str(seed),
        "--log-dir",
        str(log_dir),
        "--no-plot",
        "--no-progress",
    ]

    # print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, capture_output=True)

    # Find the latest log for this run
    logs = list(log_dir.glob("*.jsonl"))
    latest_log = max(logs, key=lambda p: p.stat().st_mtime)

    with open(latest_log, "r") as f:
        for line in f:
            entry = json.loads(line)
            if entry.get("type") == "totals":
                data = entry["data"]
                # Map log keys to benchmark metrics
                # Log: memorized_average, reviews_average, total_reviews, total_cost
                # We also need retention? Log doesn't seem to have overall retention total in 'totals'?
                # Actually, let's use what's available.
                return {
                    "memorized": data.get("memorized_average", 0),
                    "review_count": data.get("total_reviews", 0),
                    "cost": data.get("total_cost", 0),
                    "retention": data.get("total_projected_retrievability", 0)
                    / 100.0,  # Approximation
                }

    raise ValueError(f"No totals found in {latest_log}")


def main():
    users = range(1, 11)  # Test with 10 users
    results_fsrs6 = []
    results_ts = []

    seed = 42
    for user_id in users:
        print(f"Benchmarking User {user_id}...")

        user_seed = seed + user_id
        # Baseline: FSRS6
        fsrs6_totals = run_simulation(
            "fsrs6_default", "fsrs6_default", user_id, seed=user_seed
        )
        results_fsrs6.append(fsrs6_totals)

        # Experiment: TrueSkill-FSRS6
        ts_totals = run_simulation(
            "trueskill_fsrs6", "trueskill_fsrs6", user_id, seed=user_seed
        )
        results_ts.append(ts_totals)

    metrics = ["memorized", "retention", "review_count", "cost"]
    print("\nBenchmark Results (Means):")
    for metric in metrics:
        m_fsrs6 = sum(r[metric] for r in results_fsrs6) / len(users)
        m_ts = sum(r[metric] for r in results_ts) / len(users)
        print(f"{metric:12}: FSRS6={m_fsrs6:10.4f}, TrueSkill={m_ts:10.4f}")

    print("\nStatistical Significance (Paired t-test):")
    for metric in metrics:
        vals_fsrs6 = [r[metric] for r in results_fsrs6]
        vals_ts = [r[metric] for r in results_ts]
        t_stat, _ = ttest_rel(vals_fsrs6, vals_ts)
        print(f"{metric:12}: t-stat={t_stat:.4f}")


if __name__ == "__main__":
    main()
