"""Compare county food-insecurity models and save out-of-fold predictions."""


from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


from src.data_prep import load_nc_counties




FEATURES = [
    "children_in_poverty_pct",
    "median_household_income",
    "unemployment_pct",
    "limited_access_healthy_food_pct",
    "rural_pct",
    "log_population",
]
TARGET = "food_insecurity_pct"




def _factories():
    return {
        "Mean baseline": lambda: DummyRegressor(strategy="mean"),
        "Linear regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge regression": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random forest": lambda: RandomForestRegressor(
            n_estimators=300,
            max_depth=4,
            min_samples_leaf=4,
            random_state=42,
        ),
    }




def _score_model(name, model, x, y, cv) -> dict:
    scores = cross_validate(
        model,
        x,
        y,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
    )
    return {
        "model": name,
        "mae_mean": float((-scores["test_mae"]).mean()),
        "mae_std": float((-scores["test_mae"]).std()),
        "rmse_mean": float((-scores["test_rmse"]).mean()),
        "r2_mean": float(scores["test_r2"].mean()),
        "r2_std": float(scores["test_r2"].std()),
    }




def _region_holdout(factory, frame) -> list[str]:
    lines = ["Region holdout (train on two regions, test on the third):"]
    y = frame[TARGET]
    for region in ("Mountains", "Piedmont", "Coastal Plain"):
        test = frame["region"] == region
        model = factory()
        model.fit(frame.loc[~test, FEATURES], y.loc[~test])
        predicted = model.predict(frame.loc[test, FEATURES])
        error = np.abs(y.loc[test] - predicted)
        lines.append(
            f"  {region}: {int(test.sum())} counties, MAE={error.mean():.2f}"
        )
    return lines




def run_model() -> pd.DataFrame:
    plt.switch_backend("Agg")
    frame = load_nc_counties()
    frame["log_population"] = np.log1p(frame["population"])
    x = frame[FEATURES]
    y = frame[TARGET]
    factories = _factories()
    repeated = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    rows = [
        _score_model(name, factory(), x, y, repeated)
        for name, factory in factories.items()
    ]
    comparison = pd.DataFrame(rows).sort_values("mae_mean")


    # A sensitivity check: limited food access is related to the target, so refit without it.
    reduced = [feature for feature in FEATURES if feature != "limited_access_healthy_food_pct"]
    reduced_scores = cross_validate(
        factories["Ridge regression"](),
        frame[reduced],
        y,
        cv=repeated,
        scoring="neg_mean_absolute_error",
    )


    chosen_name = comparison.iloc[0]["model"]
    if chosen_name == "Mean baseline":
        chosen_name = comparison.iloc[1]["model"]
    single_split = KFold(n_splits=5, shuffle=True, random_state=42)
    frame["oof_prediction"] = cross_val_predict(
        factories[chosen_name](), x, y, cv=single_split
    )
    frame["residual"] = frame["oof_prediction"] - frame[TARGET]
    frame["abs_error"] = frame["residual"].abs()


    importance_total = np.zeros(len(FEATURES))
    for train_index, test_index in single_split.split(x):
        model = factories[chosen_name]()
        model.fit(x.iloc[train_index], y.iloc[train_index])
        ranked = permutation_importance(
            model,
            x.iloc[test_index],
            y.iloc[test_index],
            n_repeats=8,
            random_state=42,
        )
        importance_total += ranked.importances_mean
    importance = pd.Series(importance_total / 5, index=FEATURES).sort_values()


    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(x, y)
    coefficients = pd.Series(ridge.named_steps["ridge"].coef_, index=FEATURES)


    high_need = frame[TARGET] >= frame[TARGET].quantile(0.75)
    rural = frame["rural_pct"] >= frame["rural_pct"].median()
    lines = [
        f"Counties: {len(frame)}",
        f"Source: {frame['data_source'].iloc[0]}",
        "Food Environment Index was excluded because it is partly calculated from food insecurity.",
        "Random-fold evaluation: repeated 5-fold cross-validation (5 repeats).",
        "",
        comparison.to_string(index=False),
        "",
        f"Chosen for out-of-fold predictions: {chosen_name}",
        (
            "Ridge MAE without limited food access: "
            f"{(-reduced_scores['test_score']).mean():.2f}"
        ),
        "",
        *_region_holdout(factories[chosen_name], frame),
        "",
        "Mean out-of-fold residual (prediction minus actual):",
        f"  More rural: {frame.loc[rural, 'residual'].mean():.2f}",
        f"  Less rural: {frame.loc[~rural, 'residual'].mean():.2f}",
        f"  Highest-need quartile: {frame.loc[high_need, 'residual'].mean():.2f}",
        "A negative residual means the model underpredicted need.",
        "",
        "Standardized ridge coefficients:",
    ]
    for feature, value in coefficients.sort_values().items():
        lines.append(f"  {feature}: {value:.3f}")
    lines.append("")
    lines.append("Permutation importance from held-out folds:")
    for feature, value in importance.items():
        lines.append(f"  {feature}: {value:.3f}")
    lines.extend(["", "Largest underpredictions (actual is higher than predicted):"])
    worst = frame.nsmallest(5, "residual")
    for row in worst.itertuples(index=False):
        lines.append(
            f"  {row.county}: actual {row.food_insecurity_pct:.1f}%, "
            f"predicted {row.oof_prediction:.1f}%"
        )


    Path("results").mkdir(exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines)
    Path("results/model_report.txt").write_text(report, encoding="utf-8")
    frame.to_csv("data/processed/oof_predictions.csv", index=False)
    comparison.to_csv("results/model_comparison.csv", index=False)
    print(report)


    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y, frame["oof_prediction"], c=np.where(rural, "#d97706", "#2563eb"), s=28)
    limits = [min(y.min(), frame["oof_prediction"].min()), max(y.max(), frame["oof_prediction"].max())]
    axes[0].plot(limits, limits, color="#9ca3af", linewidth=1)
    axes[0].set_xlabel("Actual food insecurity (%)")
    axes[0].set_ylabel("Out-of-fold prediction (%)")
    axes[0].set_title("Orange = more rural, blue = less rural")
    region_means = frame.groupby("region")["residual"].mean()
    axes[1].bar(region_means.index, region_means.values, color="#4c94ff")
    axes[1].axhline(0, color="#9ca3af", linewidth=1)
    axes[1].set_ylabel("Mean residual (prediction - actual)")
    axes[1].set_title("Region bias")
    figure.tight_layout()
    figure.savefig("results/model_diagnostics.png", dpi=160)
    plt.close(figure)
    return frame
