"""100-county allocation. Learned policies must spend the whole supply."""


from dataclasses import dataclass


import numpy as np


from routing import RoadNetwork




@dataclass
class County:
    name: str
    predicted: float
    actual: float
    rural: float
    population: float
    demand: float = 0.0
    carryover: float = 0.0


    def refresh(self, rng, shock: float) -> float:
        noise = float(rng.lognormal(0.0, 0.08))
        self.demand = max(1.0, self.population * self.predicted / 1000.0 * noise * shock)
        self.demand += 0.35 * self.carryover
        return self.demand


    def receive(self, amount: float) -> float:
        served = min(self.demand, amount)
        self.carryover = self.demand - served
        return served




def meals(frame):
    out = frame.copy()
    out["county"] = out["county"].str.replace(" County", "", regex=False)
    return out.reset_index(drop=True)




def _allocate_capped(weights, demands, supply) -> np.ndarray:
    """Give food in proportion to weights, never past demand, never past supply."""
    allocation = np.zeros(len(demands))
    remaining = float(supply)
    active = np.ones(len(demands), dtype=bool)
    for _ in range(len(demands)):
        unmet = np.maximum(0.0, demands - allocation)
        active &= unmet > 1e-6
        if remaining <= 1e-6 or not active.any():
            break
        usable = np.maximum(weights, 1e-6) * active
        give = np.minimum(unmet, remaining * usable / usable.sum())
        allocation += give
        remaining -= give.sum()
    return allocation




def policy_equal(demands, supply, _costs):
    return _allocate_capped(np.ones(len(demands)), demands, supply)




def policy_proportional(demands, supply, _costs):
    return _allocate_capped(demands, demands, supply)




def policy_logistics(demands, supply, costs):
    return _allocate_capped(demands / np.maximum(costs, 1.0), demands, supply)




class LinearAllocator:
    """Policy search: try a scoring rule, keep it only when the reward improves."""


    def __init__(self, mode: str, seed: int):
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        # bias, demand, inverse cost, rural share, log demand
        if mode == "equity":
            self.w = np.array([0.0, 1.5, 0.15, 0.25, 0.6])
        else:
            self.w = np.array([0.0, 0.7, 1.2, -0.1, 0.25])


    def _weights(self, demand, costs, rural) -> np.ndarray:
        demand_n = demand / np.median(demand)
        inv_cost = np.median(costs) / np.maximum(costs, 1.0)
        rural_n = rural / 100.0
        features = np.column_stack([
            np.ones(len(demand)),
            demand_n,
            inv_cost,
            rural_n,
            np.log1p(demand_n),
        ])
        scores = features @ self.w
        scores -= scores.max()
        return np.exp(np.clip(scores, -8, 0))


    def allocate(self, demand, supply, costs, carry=None, rural=None):
        if rural is None:
            rural = np.zeros(len(demand))
        # Yesterday's unmet need is part of today's claim.
        claim = demand + (0.0 if carry is None else 0.25 * carry)
        return _allocate_capped(self._weights(claim, costs, rural), demand, supply)


    def train(self, demands0, costs, rural, supply, episodes=60):
        def score(weights) -> float:
            saved = self.w
            self.w = weights
            rng = np.random.default_rng(123)
            total = 0.0
            for _ in range(8):
                demand = demands0 * rng.uniform(0.9, 1.15, len(demands0))
                trial_costs = costs * rng.uniform(0.85, 1.5, len(costs))
                served = np.minimum(
                    self.allocate(demand, supply, trial_costs, rural=rural),
                    demand,
                )
                short = (demand - served) / np.maximum(demand, 1e-6)
                miles_per_meal = np.sum(trial_costs * served) / max(served.sum(), 1.0)
                if self.mode == "equity":
                    total += -(short.max() + 0.4 * short.std())
                else:
                    total += -(miles_per_meal / 100.0 + 1.1 * short.max())
            self.w = saved
            return total / 8


        best = self.w.copy()
        best_score = score(best)
        spread = 0.25
        for _ in range(episodes):
            candidate = np.clip(best + self.rng.normal(0, spread, size=5), -3, 3)
            candidate_score = score(candidate)
            if candidate_score > best_score:
                best, best_score = candidate, candidate_score
                spread = min(0.4, spread * 1.04)
            else:
                spread = max(0.04, spread * 0.96)
        self.w = best




class World:
    def __init__(self, frame, seed: int = 7, supply_fraction: float = 0.62):
        self.rows = meals(frame)
        self.rng = np.random.default_rng(seed)
        self.day = 0
        self.eastern_closure = False
        self.counties = [
            County(
                row.county,
                float(row.predicted_food_insecurity_pct),
                float(row.food_insecurity_pct),
                float(row.rural_pct),
                float(row.population),
            )
            for row in self.rows.itertuples(index=False)
        ]
        self.network = RoadNetwork([c.name for c in self.counties])
        self.routes = [self.network.best_route(c.name) for c in self.counties]
        self.costs = np.array([r.miles for r in self.routes])
        base = np.array([
            max(1.0, c.population * c.predicted / 1000.0) for c in self.counties
        ])
        self.supply = supply_fraction * float(base.sum())
        self.last = []


    def reroute(self):
        self.routes = [
            self.network.best_route(c.name, self.eastern_closure) for c in self.counties
        ]
        self.costs = np.array([r.miles for r in self.routes])


    def step(self, policy) -> list[dict]:
        self.day += 1
        self.reroute()
        demands, carry, rural = [], [], []
        for county in self.counties:
            lon = self.network.nodes[county.name][0]
            shock = 1.45 if self.eastern_closure and lon > -78.2 else 1.0
            demands.append(county.refresh(self.rng, shock))
            carry.append(county.carryover)
            rural.append(county.rural)
        demand = np.array(demands)
        allocation = np.asarray(policy(demand, self.supply, self.costs), dtype=float)
        if allocation.sum() > self.supply:
            allocation *= self.supply / allocation.sum()


        rows = []
        for county, amount, route in zip(self.counties, allocation, self.routes):
            served = county.receive(float(amount))
            lon, lat = self.network.nodes[county.name]
            rows.append({
                "county": county.name,
                "predicted": county.predicted,
                "rural": county.rural,
                "population": county.population,
                "demand": county.demand,
                "served": served,
                "shortfall_rate": (county.demand - served) / county.demand,
                "miles": route.miles,
                "hub": route.hub,
                "lon": lon,
                "lat": lat,
            })
        self.last = rows
        return rows


