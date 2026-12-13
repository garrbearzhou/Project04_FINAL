"""Download county data, evaluate ML models, and predict NC food insecurity."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA_URL = (
    "https://raw.githubusercontent.com/countyhealthrankings/"
    "county_health_measure_calculations/"
    "29072c71e7e45b287cce3e444dd8e52fcf99c4b7/"
    "complete_datasets/analytic_data2025.csv"
)

FEATURES = [
    "children_in_poverty_pct",
    "median_household_income",
    "unemployment_pct",
    "limited_access_healthy_food_pct",
    "rural_pct",
    "log_population",
]

COLUMN_MAP = {
    "v024_rawvalue": "children_in_poverty_pct",
    "v063_rawvalue": "median_household_income",
    "v023_rawvalue": "unemployment_pct",
    "v083_rawvalue": "limited_access_healthy_food_pct",
    "v058_rawvalue": "rural_pct",
    "v051_rawvalue": "population",
    "v139_rawvalue": "food_insecurity_pct",
}


@dataclass
class AnalysisResult:
    data: pd.DataFrame
    chosen_model: str
    report: str
    used_demo_data: bool


def _convert_fraction_to_percent(series: pd.Series) -> pd.Series:
    """CHR stores some percentages as proportions between zero and one."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.dropna().median() <= 1.5:
        numeric *= 100
    return numeric


def make_demo_data(seed: int = 42, count: int = 60) -> pd.DataFrame:
    """Create labeled synthetic data only when the public download fails."""
    rng = np.random.default_rng(seed)

    poverty = rng.uniform(8, 36, count)
    income = rng.uniform(38_000, 105_000, count)
    unemployment = rng.uniform(2.5, 10, count)
    limited_access = rng.uniform(1, 25, count)
    rural = rng.uniform(0, 100, count)
    population = rng.integers(10_000, 1_100_000, count)

    target = (
        5
        + 0.25 * poverty
        - 0.000035 * (income - 38_000)
        + 0.35 * unemployment
        + 0.10 * limited_access
        + 0.015 * rural
        + rng.normal(0, 1.5, count)
    )

    return pd.DataFrame(
        {
            "county": [f"Synthetic County {i + 1:02d}" for i in range(count)],
            "fips": [f"99{i:03d}" for i in range(count)],
            "children_in_poverty_pct": poverty,
            "median_household_income": income,
            "unemployment_pct": unemployment,
            "limited_access_healthy_food_pct": limited_access,
            "rural_pct": rural,
            "population": population,
            "food_insecurity_pct": np.clip(target, 4, 30),
            "data_source": "SYNTHETIC DEMO DATA",
        }
    )


def load_county_data() -> tuple[pd.DataFrame, bool]:
    """Download and clean all 100 North Carolina county records."""
    cache = Path("data/analytic_data2025.csv")
    cache.parent.mkdir(exist_ok=True)

    try:
        if not cache.exists():
            response = requests.get(DATA_URL, timeout=60)
            response.raise_for_status()
            cache.write_bytes(response.content)

        # CHR analytic CSVs have a human-readable header on row 0
        # and the real machine-readable names on row 1.
        raw = pd.read_csv(cache, header=1, low_memory=False)

        # Be resilient if a future file flips header layout.
        if "countycode" not in raw.columns and "County FIPS Code" in raw.columns:
            raw = pd.read_csv(cache, header=0, low_memory=False)
            raw = raw.rename(
                columns={
                    "State FIPS Code": "statecode",
                    "County FIPS Code": "countycode",
                    "5-digit FIPS Code": "fipscode",
                    "State Abbreviation": "state",
                    "Name": "county",
                    "Children in Poverty raw value": "v024_rawvalue",
                    "Median Household Income raw value": "v063_rawvalue",
                    "Unemployment raw value": "v023_rawvalue",
                    "Limited Access to Healthy Foods raw value": "v083_rawvalue",
                    "% Rural raw value": "v058_rawvalue",
                    "Population raw value": "v051_rawvalue",
                    "Food Insecurity raw value": "v139_rawvalue",
                }
            )

        if "countycode" not in raw.columns:
            raise KeyError(
                f"Unexpected CSV columns. First columns: {list(raw.columns[:8])}"
            )

        county_codes = pd.to_numeric(raw["countycode"], errors="coerce")
        nc = raw[(raw["state"] == "NC") & (county_codes > 0)].copy()

        nc = nc.rename(columns=COLUMN_MAP)
        nc["fips"] = (
            pd.to_numeric(nc["fipscode"], errors="coerce")
            .astype("Int64")
            .astype(str)
            .str.zfill(5)
        )

        percent_columns = [
            "children_in_poverty_pct",
            "unemployment_pct",
            "limited_access_healthy_food_pct",
            "rural_pct",
            "food_insecurity_pct",
        ]
        for column in percent_columns:
            nc[column] = _convert_fraction_to_percent(nc[column])

        nc["median_household_income"] = pd.to_numeric(
            nc["median_household_income"], errors="coerce"
        )
        nc["population"] = pd.to_numeric(nc["population"], errors="coerce")

        required = list(COLUMN_MAP.values())
        nc = nc.replace([-9999, -8888], np.nan).dropna(subset=required)
        nc["data_source"] = "2025 County Health Rankings"

        if len(nc) < 80:
            raise ValueError(f"Only {len(nc)} complete NC counties were found.")

        return nc[
            [
                "county",
                "fips",
                *COLUMN_MAP.values(),
                "data_source",
            ]
        ].reset_index(drop=True), False

    except (requests.RequestException, OSError, ValueError, KeyError) as error:
        print(f"Public data unavailable: {error}")
        print("Using clearly labeled synthetic demo data.")
        return make_demo_data(), True


def analyze_models() -> AnalysisResult:
    frame, used_demo_data = load_county_data()
    frame["log_population"] = np.log1p(frame["population"])

    x = frame[FEATURES]
    y = frame["food_insecurity_pct"]

    models = {
        "Linear regression": make_pipeline(
            StandardScaler(),
            LinearRegression(),
        ),
        "Random forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=4,
            random_state=42,
        ),
    }

    repeated_cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    prediction_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    lines = [
        f"Rows: {len(frame)}",
        f"Source: {frame['data_source'].iloc[0]}",
        "Evaluation: repeated 5-fold cross-validation",
    ]
    mean_maes = {}

    for name, model in models.items():
        scores = cross_validate(
            model,
            x,
            y,
            cv=repeated_cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
        )

        mae = -scores["test_mae"].mean()
        rmse = -scores["test_rmse"].mean()
        r2 = scores["test_r2"].mean()
        mean_maes[name] = mae

        lines.append(
            f"{name}: MAE={mae:.2f} points, "
            f"RMSE={rmse:.2f}, R²={r2:.2f}"
        )

    chosen_name = min(mean_maes, key=mean_maes.get)
    chosen_model = models[chosen_name]

    out_of_fold = cross_val_predict(
        chosen_model,
        x,
        y,
        cv=prediction_cv,
    )

    rural_cutoff = frame["rural_pct"].median()
    rural_mask = frame["rural_pct"] >= rural_cutoff

    rural_mae = mean_absolute_error(y[rural_mask], out_of_fold[rural_mask])
    urban_mae = mean_absolute_error(y[~rural_mask], out_of_fold[~rural_mask])

    lines.extend(
        [
            f"Selected model: {chosen_name}",
            f"More-rural county MAE: {rural_mae:.2f}",
            f"Less-rural county MAE: {urban_mae:.2f}",
        ]
    )

    chosen_model.fit(x, y)
    frame["predicted_food_insecurity_pct"] = chosen_model.predict(x)
    frame["out_of_fold_prediction"] = out_of_fold
    frame["absolute_error"] = np.abs(y - out_of_fold)

    output = Path("data")
    output.mkdir(exist_ok=True)
    frame.to_csv(output / "model_predictions.csv", index=False)
    (output / "model_report.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return AnalysisResult(
        data=frame,
        chosen_model=chosen_name,
        report="\n".join(lines),
        used_demo_data=used_demo_data,
    )


if __name__ == "__main__":
    result = analyze_models()
    print(result.report)


