"""Compare baselines and learned rewards on normal roads and during an eastern closure."""


from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np


from data_ml import analyze_models
from simulation import (
    LinearAllocator,
    World,
    policy_equal,
    policy_logistics,
    policy_proportional,
)




def learned_policy(agent, world):
    carry = np.array([c.carryover for c in world.counties])
    rural = np.array([c.rural for c in world.counties])
    return lambda demand, supply, costs: agent.allocate(
        demand, supply, costs, carry, rural
    )




def run(frame, policy_builder, closure=False, seeds=8, days=20):
    served, worst, miles, gap = [], [], [], []
    for seed in range(seeds):
        world = World(frame, seed=seed)
        world.eastern_closure = closure
        policy = policy_builder(world)
        for _ in range(days):
            rows = world.step(policy)
            served.append(sum(r["served"] for r in rows))
            worst.append(max(r["shortfall_rate"] for r in rows))
            miles.append(sum(r["miles"] * r["served"] for r in rows))
            rural = [r["shortfall_rate"] for r in rows if r["rural"] >= 50]
            urban = [r["shortfall_rate"] for r in rows if r["rural"] < 50]
            gap.append(float(np.mean(rural) - np.mean(urban)))
    return {
        "meals": float(np.mean(served)),
        "worst_shortfall": float(np.mean(worst)),
        "meal_miles": float(np.mean(miles)),
        "rural_minus_urban_shortfall": float(np.mean(gap)),
    }




def main():
    analysis = analyze_models()
    print(analysis.report)
    if analysis.used_demo_data:
        raise SystemExit("Refusing to write final results from synthetic data.")


    probe = World(analysis.data)
    base = np.array([
        max(1.0, c.population * c.predicted / 1000.0) for c in probe.counties
    ])
    rural = np.array([c.rural for c in probe.counties])
    agents = {}
    for mode in ("meals", "equity"):
        print(f"Searching {mode} policy...")
        agent = LinearAllocator(mode, seed=10 if mode == "meals" else 20)
        agent.train(base, probe.costs, rural, probe.supply)
        agents[mode] = agent


    builders = {
        "Equal": lambda world: policy_equal,
        "Proportional": lambda world: policy_proportional,
        "A* cost-aware": lambda world: policy_logistics,
        "Learned meals": lambda world: learned_policy(agents["meals"], world),
        "Learned equity": lambda world: learned_policy(agents["equity"], world),
    }
    records = []
    for closure, label in ((False, "Normal roads"), (True, "Eastern closure")):
        for name, builder in builders.items():
            print(f"Evaluating {name} / {label}")
            records.append({"scenario": label, "policy": name, **run(analysis.data, builder, closure)})


    import pandas as pd


    summary = pd.DataFrame(records)
    Path("data").mkdir(exist_ok=True)
    summary.to_csv("data/final_policy_summary.csv", index=False)
    print("\n" + summary.to_string(index=False))
    print(
        "\nMeals should now match across policies. "
        "Compare worst_shortfall and meal_miles."
    )


    policies = list(builders)
    x = np.arange(len(policies))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, column, title in (
        (axes[0], "worst_shortfall", "Worst-county shortfall"),
        (axes[1], "meal_miles", "Delivery burden (meal-miles)"),
    ):
        normal = summary[summary.scenario == "Normal roads"].set_index("policy").loc[policies]
        closed = summary[summary.scenario == "Eastern closure"].set_index("policy").loc[policies]
        ax.bar(x - 0.18, normal[column], width=0.36, label="Normal roads", color="#4c94ff")
        ax.bar(x + 0.18, closed[column], width=0.36, label="Eastern closure", color="#eb5b5b")
        ax.set_xticks(x, policies, rotation=20, ha="right")
        ax.set_title(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig("data/final_policy_comparison.png", dpi=160)
    print("Wrote data/final_policy_summary.csv and data/final_policy_comparison.png")




if __name__ == "__main__":
    main()


