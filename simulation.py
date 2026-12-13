"""Agent-based county simulation and improved tabular Q-learning allocator."""


from collections import defaultdict
from dataclasses import dataclass


import numpy as np
import pandas as pd




@dataclass
class HouseholdGroup:
    vulnerability: float
    base_need: float
    carryover: float = 0.0
    current_demand: float = 0.0


    def generate_demand(self, rng: np.random.Generator) -> float:
        shock = rng.lognormal(mean=0, sigma=0.15)
        self.current_demand = self.base_need * shock + 0.25 * self.carryover
        return self.current_demand


    def receive(self, amount: float) -> float:
        served = min(amount, self.current_demand)
        self.carryover = max(0.0, self.current_demand - served)
        return served




class CountyAgent:
    def __init__(
        self,
        name: str,
        prediction: float,
        rural_pct: float,
        base_demand: float,
        rng: np.random.Generator,
        group_count: int = 12,
    ):
        self.name = name
        self.prediction = prediction
        self.rural_pct = rural_pct


        vulnerabilities = np.clip(
            rng.beta(2, 3, group_count)
            + prediction / 100
            + rural_pct / 500,
            0.05,
            1.0,
        )
        weights = vulnerabilities / vulnerabilities.sum()
        self.groups = [
            HouseholdGroup(float(v), float(base_demand * weight))
            for v, weight in zip(vulnerabilities, weights)
        ]


    def generate_demand(self, rng: np.random.Generator) -> float:
        return sum(group.generate_demand(rng) for group in self.groups)


    def serve(self, allocation: float) -> float:
        remaining = allocation
        served = 0.0
        visited = set()


        for idx, group in sorted(
            enumerate(self.groups),
            key=lambda item: item[1].vulnerability,
            reverse=True,
        ):
            visited.add(idx)
            got = group.receive(remaining)
            served += got
            remaining -= got
            if remaining <= 0:
                break


        for idx, group in enumerate(self.groups):
            if idx not in visited:
                group.carryover = group.current_demand
        return served




def select_counties(frame: pd.DataFrame, count: int = 8) -> pd.DataFrame:
    ordered = frame.sort_values("predicted_food_insecurity_pct")
    positions = np.linspace(0, len(ordered) - 1, count).round().astype(int)
    return ordered.iloc[positions].drop_duplicates("county").reset_index(drop=True)




def allocate_equal(demands: np.ndarray, supply: float) -> np.ndarray:
    allocation = np.zeros_like(demands, dtype=float)
    remaining = float(supply)


    for _ in range(len(demands)):
        unmet = np.maximum(0.0, demands - allocation)
        active = unmet > 1e-6
        if not active.any() or remaining <= 0:
            break
        share = remaining / active.sum()
        addition = np.minimum(unmet, share) * active
        allocation += addition
        remaining -= addition.sum()
    return allocation




def allocate_proportional(demands: np.ndarray, supply: float) -> np.ndarray:
    if demands.sum() <= 0:
        return np.zeros_like(demands)
    return np.minimum(demands, supply * demands / demands.sum())




def _ratios(demands: np.ndarray, allocations: np.ndarray) -> np.ndarray:
    unmet = np.maximum(0.0, demands - allocations)
    return np.divide(unmet, demands, out=np.zeros_like(demands), where=demands > 1e-9)




class QAllocator:
    """Tabular Q-learning that always spends leftover supply."""


    def __init__(
        self,
        base_demands: np.ndarray,
        supply: float,
        reward_mode: str,
        seed: int = 42,
    ):
        self.base_demands = np.asarray(base_demands, dtype=float)
        self.supply = float(supply)
        self.reward_mode = reward_mode
        self.rng = np.random.default_rng(seed)
        self.n = len(self.base_demands)
        self.steps = max(24, 5 * self.n)
        self.chunk = self.supply / self.steps
        self.q = defaultdict(lambda: np.zeros(self.n))


    def _state(self, demands, allocations, remaining_steps) -> tuple:
        bins = np.digitize(_ratios(demands, allocations), [0.20, 0.45, 0.70])
        step_bin = min(3, remaining_steps // max(1, self.steps // 3))
        return tuple(bins.tolist() + [step_bin])


    def _valid(self, demands, allocations) -> np.ndarray:
        unmet = np.maximum(0.0, demands - allocations)
        return np.where(unmet > 1e-6)[0]


    def _choose(self, state, valid, epsilon) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid))
        values = self.q[state][valid]
        best = np.flatnonzero(values >= values.max() - 1e-12)
        return int(valid[int(self.rng.choice(best))])


    def _reward(self, amount, served, before, after) -> float:
        efficiency = served / max(amount, 1e-9)
        worst_drop = float(before.max() - after.max())
        starved = float((after >= 0.999).sum())


        if self.reward_mode == "equity":
            return (
                0.4 * efficiency
                + 6.0 * worst_drop
                - 2.5 * float(after.max())
                - 0.6 * float(after.std())
                - 3.0 * starved
            )
        return efficiency - 0.4 * float(after.max()) - 1.5 * starved


    def _finish(self, demands, allocations, supply, equity: bool) -> np.ndarray:
        """Use leftover supply. Equity mode fills the worst shortfall first."""
        remaining = max(0.0, supply - float(allocations.sum()))
        if remaining <= 1e-9:
            return allocations


        out = allocations.copy()
        if not equity:
            unmet = np.maximum(0.0, demands - out)
            if unmet.sum() <= 1e-9:
                return out
            extra = np.minimum(unmet, remaining * unmet / unmet.sum())
            return out + extra


        # Greedy: keep giving the next chunk to the current worst county.
        while remaining > 1e-6:
            unmet = np.maximum(0.0, demands - out)
            if unmet.sum() <= 1e-6:
                break
            ratios = _ratios(demands, out)
            action = int(np.argmax(ratios))
            give = min(remaining, unmet[action], max(self.chunk, remaining / self.n))
            out[action] += give
            remaining -= give
        return out


    def train(self, episodes: int = 6000) -> None:
        alpha = 0.18
        gamma = 0.92
        equity = self.reward_mode == "equity"


        for episode in range(episodes):
            demands = self.base_demands * self.rng.uniform(0.80, 1.25, self.n)
            allocations = np.zeros(self.n, dtype=float)
            epsilon = max(0.08, 0.9 * (1.0 - episode / episodes))


            for step in range(self.steps):
                valid = self._valid(demands, allocations)
                remaining_supply = self.supply - allocations.sum()
                if len(valid) == 0 or remaining_supply <= 1e-9:
                    break


                state = self._state(demands, allocations, self.steps - step)
                action = self._choose(state, valid, epsilon)
                before = _ratios(demands, allocations)
                unmet = np.maximum(0.0, demands - allocations)
                amount = min(self.chunk, remaining_supply, unmet[action])
                if amount <= 1e-9:
                    continue


                allocations[action] += amount
                after = _ratios(demands, allocations)
                reward = self._reward(amount, amount, before, after)


                next_valid = self._valid(demands, allocations)
                if len(next_valid) == 0:
                    next_max = 0.0
                else:
                    next_state = self._state(
                        demands, allocations, max(0, self.steps - step - 1)
                    )
                    next_max = float(self.q[next_state][next_valid].max())


                old = self.q[state][action]
                self.q[state][action] = old + alpha * (
                    reward + gamma * next_max - old
                )


            self._finish(demands, allocations, self.supply, equity=equity)


    def allocate(self, demands: np.ndarray) -> np.ndarray:
        demands = np.asarray(demands, dtype=float)
        allocations = np.zeros_like(demands, dtype=float)
        equity = self.reward_mode == "equity"


        for step in range(self.steps):
            valid = self._valid(demands, allocations)
            remaining_supply = self.supply - allocations.sum()
            if len(valid) == 0 or remaining_supply <= 1e-9:
                break


            state = self._state(demands, allocations, self.steps - step)
            values = self.q[state][valid]
            best = np.flatnonzero(values >= values.max() - 1e-12)
            action = int(valid[int(best[0])])
            unmet = np.maximum(0.0, demands - allocations)
            amount = min(self.chunk, remaining_supply, unmet[action])
            allocations[action] += amount


        return self._finish(demands, allocations, self.supply, equity=equity)




class AllocationWorld:
    def __init__(self, selected: pd.DataFrame, seed: int = 42):
        self.selected = selected.copy()
        self.rng = np.random.default_rng(seed)
        self.day = 0


        need = selected["predicted_food_insecurity_pct"].to_numpy(float)
        population = np.log1p(selected["population"].to_numpy(float))
        population = (population - population.min()) / (
            population.max() - population.min() + 1e-6
        )
        self.base_demands = 18 + 2.2 * need + 18 * population
        self.supply = 0.58 * self.base_demands.sum()


        self.counties = [
            CountyAgent(
                name=row["county"],
                prediction=float(row["predicted_food_insecurity_pct"]),
                rural_pct=float(row["rural_pct"]),
                base_demand=float(base),
                rng=self.rng,
            )
            for (_, row), base in zip(selected.iterrows(), self.base_demands)
        ]
        self.last_results = []


    def step(self, policy) -> list[dict]:
        self.day += 1
        demands = np.array(
            [county.generate_demand(self.rng) for county in self.counties],
            dtype=float,
        )
        allocations = np.asarray(policy(demands, self.supply), dtype=float)
        if allocations.sum() > self.supply + 1e-6:
            allocations *= self.supply / allocations.sum()


        results = []
        for county, demand, allocation in zip(self.counties, demands, allocations):
            served = county.serve(float(allocation))
            shortfall = max(0.0, demand - served)
            results.append(
                {
                    "county": county.name,
                    "predicted_need": county.prediction,
                    "demand": demand,
                    "allocated": float(allocation),
                    "served": served,
                    "shortfall": shortfall,
                    "shortfall_rate": shortfall / max(demand, 1e-6),
                }
            )
        self.last_results = results
        return results


