"""A small invented allocation environment.


Assumptions, stated here so the results are not mistaken for real deliveries:
- One action sends one truck.
- A larger county can distribute more meals from that truck.
- The same truck covers a larger share of a small county's weekly need.
- Twenty-five percent of unmet need carries into the next week.
- Weekly need wobbles around population times the annual food-insecurity rate.
"""


import numpy as np




class AllocationEnv:
    def __init__(self, counties: list[dict], shocks: np.ndarray, trucks: int, capacity: float):
        self.counties = counties
        self.n = len(counties)
        self.shocks = np.asarray(shocks, dtype=float)
        self.weeks = len(self.shocks)
        self.trucks_per_week = int(trucks)
        self.capacity = float(capacity)
        self.true_need = np.array(
            [county["population"] * county["true_rate"] / 1000.0 for county in counties]
        )
        self.predicted_need = np.array(
            [county["population"] * county["predicted_rate"] / 1000.0 for county in counties]
        )
        population = np.array([county["population"] for county in counties], dtype=float)
        scale = (population - population.min()) / (population.max() - population.min() + 1e-9)
        self.efficiency = 0.60 + 0.40 * scale
        self.reset()


    def reset(self):
        self.week = 0
        self.carry = np.zeros(self.n)
        self.served = np.zeros(self.n)
        self.generated = np.zeros(self.n)
        self._start_week()
        return self.state()


    def _start_week(self):
        shock_need = np.maximum(self.true_need * self.shocks[self.week], 1e-6)
        self.generated += shock_need
        self.need = shock_need + self.carry
        self.remaining = self.need.copy()
        self.trucks_left = self.trucks_per_week


    def ratios(self) -> np.ndarray:
        return self.remaining / np.maximum(self.need, 1e-6)


    def state(self) -> tuple:
        return tuple(np.digitize(np.clip(self.ratios(), 0, 1.5), [1 / 3, 2 / 3]).tolist())


    def valid(self) -> np.ndarray:
        return np.flatnonzero(self.remaining > 1e-6)


    def deliver(self, action: int):
        valid = self.valid()
        before = self.ratios()
        delivered = 0.0
        if len(valid) > 0:
            if action not in set(valid.tolist()):
                action = int(valid[0])
            delivered = min(self.remaining[action], self.capacity * self.efficiency[action])
            self.remaining[action] -= delivered
            self.served[action] += delivered
        after = self.ratios().copy()
        self.trucks_left -= 1
        week_finished = self.trucks_left <= 0 or len(self.valid()) == 0
        episode_finished = False
        if week_finished:
            self.carry = 0.25 * self.remaining
            self.week += 1
            episode_finished = self.week >= self.weeks
            if not episode_finished:
                self._start_week()
        return self.state(), {
            "delivered": delivered,
            "ratios_before": before.copy(),
            "ratios_after": after,
        }, episode_finished


    def coverage(self) -> np.ndarray:
        return self.served / np.maximum(self.generated, 1e-6)
