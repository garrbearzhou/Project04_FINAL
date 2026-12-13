"""Run repeatable comparisons and save a chart and CSV."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from data_ml import analyze_models
from simulation import (
    AllocationWorld,
    QAllocator,
    allocate_equal,
    allocate_proportional,
    select_counties,
)


def evaluate_policy(selected, policy_factory, seeds=20, days=30):
    records = []

    for seed in range(seeds):
        world = AllocationWorld(selected, seed=seed)
        policy = policy_factory(world)

        for _ in range(days):
            results = world.step(policy)

            records.append(
                {
                    "seed": seed,
                    "day": world.day,
                    "demand": sum(row["demand"] for row in results),
                    "served": sum(row["served"] for row in results),
                    "shortfall": sum(row["shortfall"] for row in results),
                    "worst_shortfall_rate": max(
                        row["shortfall_rate"] for row in results
                    ),
                }
            )

    return pd.DataFrame(records)


def main():
    analysis = analyze_models()
    selected = select_counties(analysis.data)

    reference = AllocationWorld(selected)

    total_agent = QAllocator(
        reference.base_demands,
        reference.supply,
        "total",
        seed=10,
    )
    equity_agent = QAllocator(
        reference.base_demands,
        reference.supply,
        "equity",
        seed=20,
    )

    total_agent.train()
    equity_agent.train()

    factories = {
        "Equal": lambda world: (
            lambda demands, supply: allocate_equal(demands, supply)
        ),
        "Need proportional": lambda world: (
            lambda demands, supply: allocate_proportional(demands, supply)
        ),
        "RL total": lambda world: (
            lambda demands, supply: total_agent.allocate(demands)
        ),
        "RL equity": lambda world: (
            lambda demands, supply: equity_agent.allocate(demands)
        ),
    }

    all_results = []
    summaries = []

    for name, factory in factories.items():
        result = evaluate_policy(selected, factory)
        result["policy"] = name
        all_results.append(result)

        summaries.append(
            {
                "policy": name,
                "mean_served": result["served"].mean(),
                "mean_shortfall": result["shortfall"].mean(),
                "mean_worst_county_shortfall": result[
                    "worst_shortfall_rate"
                ].mean(),
            }
        )

    output = Path("data")
    output.mkdir(exist_ok=True)

    pd.concat(all_results).to_csv(
        output / "policy_trials.csv",
        index=False,
    )

    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "policy_summary.csv", index=False)
    print(summary.to_string(index=False))

    figure, axes = plt.subplots(1, 2, figsize=(11, 5))

    axes[0].bar(summary["policy"], summary["mean_served"])
    axes[0].set_title("Average units served")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(
        summary["policy"],
        summary["mean_worst_county_shortfall"],
        color="tomato",
    )
    axes[1].set_title("Average worst-county shortfall")
    axes[1].set_ylabel("Shortfall proportion")
    axes[1].tick_params(axis="x", rotation=20)

    figure.suptitle("Efficiency versus equity")
    figure.tight_layout()
    figure.savefig(output / "policy_comparison.png", dpi=180)
    plt.show()


if __name__ == "__main__":
    main()

