"""Five-county weeks with pantries, SNAP, and WIC.


Benefit reach is an estimate. The county file has median income, not a
household roster. Incomes are treated as lognormal around that median with
one shared spread, INCOME_SIGMA, which is not fit to these counties.
"""

# imports
import math


import numpy as np
import pandas as pd


from src.env import AllocationEnv
from src.experiments import (
    county_records,
    policy_equal,
    policy_greedy,
    policy_predicted,
    policy_true,
    select_counties,
)




WEEKS = 12


# HHS poverty guideline for a 3-person household, 48 states, 2026.
# 185% of this is the WIC annual line, $50,542.
# 130% and 200% match North Carolina's October 1, 2026 SNAP monthly lines
# ($2,960 and $4,554) after rounding to the nearest dollar.
POVERTY_ANNUAL_HOUSEHOLD_OF_3 = 27_320
INCOME_SIGMA = 0.75
# Pregnant women, infants, and children under 5 are roughly this share of
# the population. The file has no age or pregnancy counts.
WIC_CATEGORICAL_SHARE = 0.08




class InteractiveEnv(AllocationEnv):
    """Truck environment plus a price shock, pantries, SNAP, and WIC."""


    def __init__(
        self,
        counties,
        shocks,
        trucks,
        capacity,
        price_shock=0.0,
        snap_cover=None,
        wic_cover=None,
        pantry_indices=None,
        pantry_cover=None,
        rural_only=False,
    ):
        n = len(counties)
        self.price_shock = float(price_shock)
        self.snap_cover = np.zeros(n) if snap_cover is None else np.asarray(snap_cover, dtype=float)
        self.wic_cover = np.zeros(n) if wic_cover is None else np.asarray(wic_cover, dtype=float)
        self.pantry_indices = list(pantry_indices or [])
        self.pantry_cover = np.zeros(n) if pantry_cover is None else np.asarray(pantry_cover, dtype=float)
        self.rural_only = rural_only
        self.week_log = []
        self.snap_meals = np.zeros(n)
        self.wic_meals = np.zeros(n)
        self.pantry_meals = np.zeros(n)
        super().__init__(counties, shocks, trucks, capacity)

    # resetting the values
    def reset(self):
        self.snap_meals = np.zeros(self.n)
        self.wic_meals = np.zeros(self.n)
        self.pantry_meals = np.zeros(self.n)
        self.week_log = []
        return super().reset()

    # logging results
    def _log_completed_week(self, week_number):
        coverage = self.coverage()
        for index, county in enumerate(self.counties):
            self.week_log.append({
                "week": int(week_number),
                "county": county["county"],
                "coverage": float(coverage[index]),
                "meals": float(self.served[index]),
            })


    def _grant(self, index, amount, ledger):
        grant = min(float(self.remaining[index]), float(amount))
        if grant <= 0:
            return
        self.remaining[index] -= grant
        self.served[index] += grant
        ledger[index] += grant

    # starting the week for truck donations
    def _start_week(self):
        if self.week > 0:
            self._log_completed_week(self.week)
        self.sent_this_week = np.zeros(self.n)
        shock_need = np.maximum(self.true_need * self.shocks[self.week], 1e-6)
        if self.price_shock:
            multiplier = 1.0 + self.price_shock / 100.0
            if self.rural_only:
                rural = np.array([county["rural_pct"] >= 50 for county in self.counties])
                shock_need = shock_need * np.where(rural, multiplier, 1.0)
            else:
                shock_need = shock_need * multiplier
        self.generated += shock_need
        self.need = shock_need + self.carry
        self.remaining = self.need.copy()
        for index in range(self.n):
            snap_amount = self.snap_cover[index] * shock_need[index]
            wic_amount = self.wic_cover[index] * shock_need[index]
            total = snap_amount + wic_amount
            if total > shock_need[index]:
                scale = shock_need[index] / total
                snap_amount *= scale
                wic_amount *= scale
            self._grant(index, snap_amount, self.snap_meals)
            self._grant(index, wic_amount, self.wic_meals)
        for index in self.pantry_indices:
            self._grant(index, self.pantry_cover[index] * shock_need[index], self.pantry_meals)
        self.trucks_left = self.trucks_per_week


    def deliver(self, action):
        for index in self.pantry_indices:
            self.efficiency[index] = 1.0
        return super().deliver(action)




def _clean(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number or number < 0:
        return 0.0
    return number



# for SNAP, EBT and WIC
def income_cutoff(percent_of_poverty: float) -> tuple[int, int]:
    """Annual and monthly gross-income line for a 3-person household."""
    annual = int(round(POVERTY_ANNUAL_HOUSEHOLD_OF_3 * float(percent_of_poverty) / 100.0))
    monthly = int(round(annual / 12.0))
    return annual, monthly



# for the models
def income_share(median_annual: float, percent_of_poverty: float) -> float:
    """Estimated share of households under a percent-of-poverty line."""
    median_annual = _clean(median_annual)
    cutoff = POVERTY_ANNUAL_HOUSEHOLD_OF_3 * float(percent_of_poverty) / 100.0
    if median_annual <= 0 or cutoff <= 0:
        return 0.0
    z = (math.log(cutoff) - math.log(median_annual)) / INCOME_SIGMA
    share = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return float(min(1.0, max(0.0, share)))




def program_effects(counties, snap_limit, snap_allotment, wic_limit, wic_allotment) -> pd.DataFrame:
    rows = []
    for county in counties:
        snap_eligible = income_share(county["median_income"], snap_limit)
        wic_eligible = WIC_CATEGORICAL_SHARE * income_share(county["median_income"], wic_limit)
        rows.append({
            "county": county["county"],
            "median_income": county["median_income"],
            "snap_eligible": snap_eligible,
            "wic_eligible": wic_eligible,
            "snap_cover": min(1.0, snap_eligible * float(snap_allotment)),
            "wic_cover": min(1.0, wic_eligible * float(wic_allotment)),
        })
    return pd.DataFrame(rows)



# loading counties in the data
def load_counties(frame: pd.DataFrame) -> list[dict]:
    selected = select_counties(frame)
    if "median_household_income" not in selected.columns:
        raise ValueError(
            "data/processed/oof_predictions.csv has no median_household_income column. "
            "Run python run_project.py again."
        )
    records = county_records(selected)
    for record, row in zip(records, selected.itertuples(index=False)):
        record["median_income"] = _clean(getattr(row, "median_household_income"))
        record["child_poverty"] = _clean(getattr(row, "children_in_poverty_pct"))
    return records




def supply_settings(counties: list[dict]) -> tuple[float, float]:
    probe = AllocationEnv(counties, np.ones((1, len(counties))), trucks=1, capacity=1.0)
    capacity = float(np.median(probe.true_need) * 0.35)
    typical = capacity * float(probe.efficiency.mean())
    return capacity, typical




def choose_q(env, valid, table: dict):
    values = np.array(table.get(env.state(), np.zeros(env.n)), dtype=float)
    best = valid[np.flatnonzero(values[valid] >= values[valid].max() - 1e-12)]
    return int(best[0])




def make_chooser(truck_rule: str, qtables: dict):
    if truck_rule == "Equal":
        return policy_equal
    if truck_rule == "Proportional to prediction":
        return policy_predicted
    if truck_rule == "Proportional to true rate":
        return policy_true
    if truck_rule == "Greedy on shortfall":
        return policy_greedy
    mode = "utilitarian" if "utilitarian" in truck_rule.lower() else "maximin"
    table = qtables[mode]
    return lambda env, valid: choose_q(env, valid, table)



# the actual run
def run_scenario(
    counties,
    truck_rule,
    trucks,
    capacity,
    price_shock,
    snap_limit,
    snap_allotment,
    wic_limit,
    wic_allotment,
    pantry_percents,
    seed,
    rural_only,
    qtables,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    effects = program_effects(counties, snap_limit, snap_allotment, wic_limit, wic_allotment)
    names = [county["county"] for county in counties]
    pantry_indices = [index for index, name in enumerate(names) if name in pantry_percents]
    pantry_cover = np.array([
        float(pantry_percents.get(name, 0)) / 100.0 for name in names
    ])
    shocks = np.random.default_rng(int(seed)).lognormal(0.0, 0.10, size=(WEEKS, len(counties)))
    env = InteractiveEnv(
        counties,
        shocks,
        int(trucks),
        capacity,
        price_shock=price_shock,
        snap_cover=effects["snap_cover"].to_numpy(),
        wic_cover=effects["wic_cover"].to_numpy(),
        pantry_indices=pantry_indices,
        pantry_cover=pantry_cover,
        rural_only=rural_only,
    )
    chooser = make_chooser(truck_rule, qtables)
    done = False
    while not done:
        valid = env.valid()
        action = 0 if len(valid) == 0 else chooser(env, valid)
        _, _, done = env.deliver(action)
    env._log_completed_week(WEEKS)


    summary = pd.DataFrame({
        "county": names,
        "true_rate": [county["true_rate"] for county in counties],
        "predicted_rate": [county["predicted_rate"] for county in counties],
        "rural_pct": [county["rural_pct"] for county in counties],
        "need": env.generated,
        "meals": env.served,
        "coverage": env.coverage(),
        "snap_meals": env.snap_meals,
        "wic_meals": env.wic_meals,
        "pantry_meals": env.pantry_meals,
    })
    summary = summary.merge(
        effects[["county", "median_income", "snap_eligible", "wic_eligible"]],
        on="county",
    )
    return summary, pd.DataFrame(env.week_log)


