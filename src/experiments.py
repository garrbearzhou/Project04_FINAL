"""Train two Q-learning rewards and compare them with simple allocation rules."""


from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


from src.agent import QAgent, reward_for
from src.env import AllocationEnv




WEEKS = 12
SEEDS = 10
EPISODES = 800




def select_counties(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["residual"] = work["oof_prediction"] - work["food_insecurity_pct"]
    chosen = []


    def add(row, reason):
        data = row.to_dict() if isinstance(row, pd.Series) else row._asdict()
        if data["county"] not in {item["county"] for item in chosen}:
            chosen.append({**data, "reason": reason})


    high = work[work["food_insecurity_pct"] >= work["food_insecurity_pct"].quantile(0.75)]
    add(high.sort_values("residual").iloc[0], "High need and most underpredicted")
    add(work.loc[work["residual"].abs().idxmax()], "Largest absolute model error")
    add(work.loc[work["food_insecurity_pct"].idxmax()], "Highest true food-insecurity rate")
    add(work.loc[work["food_insecurity_pct"].idxmin()], "Lowest true food-insecurity rate")
    add(work.loc[work["rural_pct"].idxmax()], "Most rural county")
    if len(chosen) < 5:
        add(work.loc[work["rural_pct"].idxmin()], "Least rural county")
    for row in work.sort_values("residual").itertuples(index=False):
        if len(chosen) == 5:
            break
        add(row, "Next most underpredicted county")
    return pd.DataFrame(chosen[:5])




def county_records(selected: pd.DataFrame) -> list[dict]:
    return [
        {
            "county": row.county,
            "population": float(row.population),
            "true_rate": float(row.food_insecurity_pct),
            "predicted_rate": float(row.oof_prediction),
            "rural_pct": float(row.rural_pct),
            "region": row.region,
            "reason": row.reason,
        }
        for row in selected.itertuples(index=False)
    ]




def make_env(counties, shocks, trucks, capacity) -> AllocationEnv:
    return AllocationEnv(counties, shocks, trucks, capacity)




def rollout(env: AllocationEnv, choose) -> np.ndarray:
    env.reset()
    done = False
    while not done:
        valid = env.valid()
        action = 0 if len(valid) == 0 else choose(env, valid)
        _, _, done = env.deliver(action)
    return env.coverage()




def sent_this_week(env: AllocationEnv) -> np.ndarray:
    """Restart the truck counts when a new simulated week begins."""
    if getattr(env, "_sent_week", None) != env.week:
        env.sent_this_week = np.zeros(env.n)
        env._sent_week = env.week
    return env.sent_this_week




def proportional_choice(env: AllocationEnv, valid: np.ndarray, weights: np.ndarray) -> int:
    desire = weights / max(float(weights.sum()), 1e-9)
    sent = sent_this_week(env)
    gap = desire - (sent / max(float(sent.sum()) + 1.0, 1.0))
    gap = np.where(np.isin(np.arange(env.n), valid), gap, -np.inf)
    choice = int(np.argmax(gap))
    sent[choice] += 1
    return choice




def policy_equal(env, valid):
    sent = sent_this_week(env)
    choice = int(valid[np.argmin(sent[valid])])
    sent[choice] += 1
    return choice




def policy_predicted(env, valid):
    return proportional_choice(env, valid, env.predicted_need)




def policy_true(env, valid):
    return proportional_choice(env, valid, env.true_need)




def policy_greedy(env, valid):
    score = env.ratios() * 1000 + env.remaining
    return int(valid[np.argmax(score[valid])])




def train_agent(counties, trucks, capacity, mode: str, seed: int) -> tuple[QAgent, list[float]]:
    agent = QAgent(len(counties), seed)
    rng = np.random.default_rng(1000 + seed)
    curve = []
    for episode in range(EPISODES):
        agent.epsilon = max(0.05, 1 - episode / EPISODES)
        shocks = rng.lognormal(0.0, 0.10, size=(WEEKS, len(counties)))
        env = make_env(counties, shocks, trucks, capacity)
        state = env.reset()
        done = False
        total = 0.0
        while not done:
            valid = env.valid()
            if len(valid) == 0:
                _, info, done = env.deliver(0)
                total += reward_for(info, mode)
                continue
            action = agent.choose(state, valid, explore=True)
            next_state, info, done = env.deliver(action)
            reward = reward_for(info, mode)
            agent.update(state, action, reward, next_state, env.valid(), done)
            state = next_state
            total += reward
        if episode % 100 == 0:
            curve.append(total)
    return agent, curve




def gini(values: np.ndarray) -> float:
    ordered = np.sort(np.asarray(values, dtype=float))
    if ordered.sum() <= 1e-9:
        return 0.0
    index = np.arange(1, len(ordered) + 1)
    return float(
        (2 * np.sum(index * ordered)) / (len(ordered) * ordered.sum())
        - (len(ordered) + 1) / len(ordered)
    )




def run_experiments(frame: pd.DataFrame) -> None:
    plt.switch_backend("Agg")
    selected = select_counties(frame)
    counties = county_records(selected)
    probe = AllocationEnv(counties, np.ones((1, len(counties))), trucks=1, capacity=1.0)
    capacity = float(np.median(probe.true_need) * 0.35)
    typical_delivery = capacity * float(probe.efficiency.mean())
    trucks = int(np.clip(round(0.60 * probe.true_need.sum() / typical_delivery), len(counties), 12))
    focus = min(counties, key=lambda county: county["predicted_rate"] - county["true_rate"])
    focus_index = counties.index(focus)


    records = []
    curves = {"utilitarian": [], "maximin": []}
    for seed in range(SEEDS):
        shocks = np.random.default_rng(seed).lognormal(0.0, 0.10, size=(WEEKS, len(counties)))
        trained = {}
        for mode in ("utilitarian", "maximin"):
            agent, curve = train_agent(counties, trucks, capacity, mode, seed)
            trained[mode] = agent
            curves[mode].append(curve)


        policies = {
            "Equal": policy_equal,
            "Proportional to prediction": policy_predicted,
            "Proportional to true rate": policy_true,
            "Greedy on shortfall": policy_greedy,
            "Q utilitarian": lambda env, valid, agent=trained["utilitarian"]: agent.choose(
                env.state(), valid, False
            ),
            "Q maximin": lambda env, valid, agent=trained["maximin"]: agent.choose(
                env.state(), valid, False
            ),
        }
        for name, policy in policies.items():
            env = make_env(counties, shocks, trucks, capacity)
            coverage = rollout(env, policy)
            records.append({
                "seed": seed,
                "policy": name,
                "total_meals": float(env.served.sum()),
                "worst_coverage": float(coverage.min()),
                "coverage_std": float(coverage.std()),
                "gini": gini(coverage),
                "focus_county": focus["county"],
                "focus_coverage": float(coverage[focus_index]),
            })
        print(f"Finished seed {seed + 1} of {SEEDS}")


    results = pd.DataFrame(records)
    summary = (
        results.groupby("policy")[["total_meals", "worst_coverage", "coverage_std", "gini", "focus_coverage"]]
        .agg(["mean", "std"])
        .round(3)
    )
    Path("results").mkdir(exist_ok=True)
    selected.to_csv("results/selected_counties.csv", index=False)
    results.to_csv("results/policy_results.csv", index=False)
    lines = [
        f"Counties in the allocation environment: {', '.join(selected.county)}",
        f"Trucks per week: {trucks}",
        f"Truck capacity before the county size adjustment: {capacity:.2f}",
        (
            "Approximate share of one typical week's need that the trucks can move: "
            f"{trucks * typical_delivery / probe.true_need.sum():.0%}"
        ),
        "",
        "Why these counties were selected:",
        selected[
            ["county", "reason", "food_insecurity_pct", "oof_prediction", "residual", "rural_pct", "region"]
        ].to_string(index=False),
        "",
        f"Focus county for the prediction-error test: {focus['county']}",
        (
            f"True rate {focus['true_rate']:.1f}%, out-of-fold prediction "
            f"{focus['predicted_rate']:.1f}%."
        ),
        "",
        "Mean and standard deviation over 10 training seeds:",
        summary.to_string(),
        "",
        "Read focus_coverage on the prediction rule and the true-rate rule first.",
        "That difference is the allocation effect of the model error.",
        "Then compare Q utilitarian with Q maximin on total_meals and worst_coverage.",
    ]
    report = "\n".join(lines)
    Path("results/allocation_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


    order = list(policies)
    means = results.groupby("policy").mean(numeric_only=True).loc[order]
    errors = results.groupby("policy").std(numeric_only=True).loc[order]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(order, means["total_meals"], yerr=errors["total_meals"], color="#4dc98c", capsize=3)
    axes[1].bar(order, means["worst_coverage"], yerr=errors["worst_coverage"], color="#4c94ff", capsize=3)
    for axis in axes:
        axis.tick_params(axis="x", rotation=30)
    axes[0].set_title("Total meals delivered")
    axes[1].set_title("Worst county coverage")
    axes[1].set_ylim(0, 1)
    figure.tight_layout()
    figure.savefig("results/policy_comparison.png", dpi=160)
    plt.close(figure)


    curve_figure, curve_axis = plt.subplots(figsize=(8, 4.5))
    for mode, color in (("utilitarian", "#d97706"), ("maximin", "#4c94ff")):
        stacked = np.vstack(curves[mode])
        curve_axis.plot(np.arange(len(stacked[0])) * 100, stacked.mean(axis=0), label=mode, color=color)
    curve_axis.set_xlabel("Training episode")
    curve_axis.set_ylabel("Training reward")
    curve_axis.set_title("Learning curves, averaged over seeds")
    curve_axis.legend()
    curve_figure.tight_layout()
    curve_figure.savefig("results/learning_curves.png", dpi=160)
    plt.close(curve_figure)


