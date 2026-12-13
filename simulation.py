"""Agent-based county simulation and tabular Q-learning allocator."""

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
        self.carryover = self.current_demand - served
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
        """Serve the most vulnerable household groups first."""
        remaining = allocation
        served = 0.0

        for group in sorted(
            self.groups,
            key=lambda item: item.vulnerability,
            reverse=True,
        ):
            group_served = group.receive(remaining)
            served += group_served
            remaining -= group_served
            if remaining <= 0:
                break

        # Unvisited groups still carry their unmet demand forward.
        for group in self.groups:
            if group.current_demand > 0 and group.carryover == 0:
                group.carryover = max(0, group.current_demand)

        return served


def select_counties(frame: pd.DataFrame, count: int = 8) -> pd.DataFrame:
    """Select counties across the predicted-need distribution."""
    ordered = frame.sort_values("predicted_food_insecurity_pct")
    positions = np.linspace(0, len(ordered) - 1, count).round().astype(int)
    return ordered.iloc[positions].drop_duplicates("county").reset_index(drop=True)


def allocate_equal(demands: np.ndarray, supply: float) -> np.ndarray:
    """Water-filling allocation: equal shares without wasting leftovers."""
    allocation = np.zeros_like(demands, dtype=float)
    remaining = float(supply)

    for _ in range(len(demands)):
        unmet = np.maximum(0, demands - allocation)
        active = unmet > 0.0001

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


class QAllocator:
    """Tabular Q-learning over discretized county shortfalls."""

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
        self.steps = 12
        self.chunk = self.supply / self.steps
        self.q = defaultdict(lambda: np.zeros(len(self.base_demands)))

    def _state(
        self,
        demands: np.ndarray,
        allocations: np.ndarray,
        remaining_steps: int,
    ) -> tuple:
        ratios = np.divide(
            np.maximum(0, demands - allocations),
            demands,
            out=np.zeros_like(demands),
            where=demands > 0,
        )
        bins = np.digitize(ratios, [0.34, 0.67])
        return tuple(bins.tolist() + [remaining_steps])

    def train(self, episodes: int = 4000) -> None:
        alpha = 0.12
        gamma = 0.92

        for episode in range(episodes):
            demands = self.base_demands * self.rng.uniform(
                0.75, 1.25, len(self.base_demands)
            )
            allocations = np.zeros_like(demands)
            epsilon = max(0.04, 0.8 * (1 - episode / episodes))

            for step in range(self.steps):
                remaining_steps = self.steps - step
                state = self._state(demands, allocations, remaining_steps)

                if self.rng.random() < epsilon:
                    action = int(self.rng.integers(len(demands)))
                else:
                    action = int(np.argmax(self.q[state]))

                before = np.maximum(0, demands - allocations)
                before_ratio = before / demands

                amount = min(self.chunk, self.supply - allocations.sum())
                served = min(amount, before[action])
                allocations[action] += amount

                after = np.maximum(0, demands - allocations)
                after_ratio = after / demands

                efficiency = served / max(amount, 0.0001)

                if self.reward_mode == "equity":
                    reward = (
                        efficiency
                        + 3.0 * (before_ratio.max() - after_ratio.max())
                        - 0.15 * after_ratio.std()
                    )
                else:
                    reward = efficiency

                next_state = self._state(
                    demands,
                    allocations,
                    remaining_steps - 1,
                )
                old_value = self.q[state][action]
                target = reward + gamma * self.q[next_state].max()
                self.q[state][action] += alpha * (target - old_value)

    def allocate(self, demands: np.ndarray) -> np.ndarray:
        allocations = np.zeros_like(demands, dtype=float)

        for step in range(self.steps):
            remaining_steps = self.steps - step
            state = self._state(demands, allocations, remaining_steps)
            unmet = np.maximum(0, demands - allocations)
            valid = np.where(unmet > 0.0001)[0]

            if len(valid) == 0:
                break

            values = self.q[state][valid]
            action = int(valid[np.argmax(values)])
            remaining_supply = self.supply - allocations.sum()
            amount = min(self.chunk, remaining_supply, unmet[action])
            allocations[action] += amount

            if remaining_supply <= 0:
                break

        return allocations


class AllocationWorld:
    def __init__(self, selected: pd.DataFrame, seed: int = 42):
        self.selected = selected.copy()
        self.rng = np.random.default_rng(seed)
        self.day = 0

        need = selected["predicted_food_insecurity_pct"].to_numpy(float)
        population = np.log1p(selected["population"].to_numpy(float))
        population = (population - population.min()) / (
            population.max() - population.min() + 0.0001
        )

        base_demands = 18 + 2.2 * need + 18 * population
        self.base_demands = base_demands
        self.supply = 0.58 * base_demands.sum()

        self.counties = []
        for (_, row), base in zip(selected.iterrows(), base_demands):
            self.counties.append(
                CountyAgent(
                    name=row["county"],
                    prediction=float(row["predicted_food_insecurity_pct"]),
                    rural_pct=float(row["rural_pct"]),
                    base_demand=float(base),
                    rng=self.rng,
                )
            )

        self.last_results = []

    def step(self, policy) -> list[dict]:
        self.day += 1
        demands = np.array(
            [county.generate_demand(self.rng) for county in self.counties]
        )
        allocations = np.asarray(policy(demands, self.supply), dtype=float)

        if allocations.sum() > self.supply:
            allocations *= self.supply / allocations.sum()

        results = []
        for county, demand, allocation in zip(
            self.counties, demands, allocations
        ):
            served = county.serve(float(allocation))
            shortfall = max(0, demand - served)

            results.append(
                {
                    "county": county.name,
                    "predicted_need": county.prediction,
                    "demand": demand,
                    "allocated": allocation,
                    "served": served,
                    "shortfall": shortfall,
                    "shortfall_rate": shortfall / max(demand, 0.0001),
                }
            )

        self.last_results = results
        return results

