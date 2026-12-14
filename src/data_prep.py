"""Load the 2025 County Health Rankings file and keep North Carolina counties."""


from pathlib import Path


import numpy as np
import pandas as pd
import requests




DATA_URL = (
    "https://raw.githubusercontent.com/countyhealthrankings/"
    "county_health_measure_calculations/"
    "29072c71e7e45b287cce3e444dd8e52fcf99c4b7/"
    "complete_datasets/analytic_data2025.csv"
)


# Approximate physiographic groups for the region holdout.
# These are not legal boundaries. They are a harder test than a random split.
MOUNTAINS = {
    "Alleghany", "Ashe", "Avery", "Buncombe", "Burke", "Caldwell", "Cherokee",
    "Clay", "Graham", "Haywood", "Henderson", "Jackson", "Macon", "Madison",
    "McDowell", "Mitchell", "Polk", "Rutherford", "Swain", "Transylvania",
    "Watauga", "Wilkes", "Yancey",
}
COASTAL = {
    "Beaufort", "Bertie", "Bladen", "Brunswick", "Camden", "Carteret", "Chowan",
    "Columbus", "Craven", "Cumberland", "Currituck", "Dare", "Duplin", "Edgecombe",
    "Gates", "Greene", "Halifax", "Harnett", "Hertford", "Hoke", "Hyde", "Johnston",
    "Jones", "Lenoir", "Martin", "Nash", "New Hanover", "Northampton", "Onslow",
    "Pamlico", "Pasquotank", "Pender", "Perquimans", "Pitt", "Robeson", "Sampson",
    "Scotland", "Tyrrell", "Warren", "Washington", "Wayne", "Wilson",
}


COLUMN_MAP = {
    "v024_rawvalue": "children_in_poverty_pct",
    "v063_rawvalue": "median_household_income",
    "v023_rawvalue": "unemployment_pct",
    "v083_rawvalue": "limited_access_healthy_food_pct",
    "v058_rawvalue": "rural_pct",
    "v051_rawvalue": "population",
    "v139_rawvalue": "food_insecurity_pct",
}




def region_for(county: str) -> str:
    if county in MOUNTAINS:
        return "Mountains"
    if county in COASTAL:
        return "Coastal Plain"
    return "Piedmont"




def _as_percent(series: pd.Series) -> pd.Series:
    """County Health Rankings stores many rates as fractions between 0 and 1."""
    values = pd.to_numeric(series, errors="coerce")
    if values.dropna().median() <= 1.5:
        values = values * 100
    return values




def load_nc_counties() -> pd.DataFrame:
    raw_path = Path("data/raw/analytic_data2025.csv")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        response = requests.get(DATA_URL, timeout=60)
        response.raise_for_status()
        raw_path.write_bytes(response.content)


    # Row 0 is a human-readable header. Row 1 has names like countycode.
    frame = pd.read_csv(raw_path, header=1, low_memory=False)
    if "countycode" not in frame.columns:
        raise KeyError(
            "Expected machine-readable headers on row 2 of the County Health Rankings file."
        )


    codes = pd.to_numeric(frame["countycode"], errors="coerce")
    nc = frame[(frame["state"] == "NC") & (codes > 0)].copy()
    nc = nc.rename(columns=COLUMN_MAP)
    nc["county"] = nc["county"].str.replace(" County", "", regex=False)
    nc["fips"] = (
        pd.to_numeric(nc["fipscode"], errors="coerce")
        .astype("Int64")
        .astype(str)
        .str.zfill(5)
    )
    for column in (
        "children_in_poverty_pct",
        "unemployment_pct",
        "limited_access_healthy_food_pct",
        "rural_pct",
        "food_insecurity_pct",
    ):
        nc[column] = _as_percent(nc[column])
    nc["median_household_income"] = pd.to_numeric(nc["median_household_income"], errors="coerce")
    nc["population"] = pd.to_numeric(nc["population"], errors="coerce")
    nc = nc.replace([-9999, -8888], np.nan)
    required = ["county", "fips", *COLUMN_MAP.values()]
    nc = nc.dropna(subset=required)
    if len(nc) < 90:
        raise RuntimeError(f"Only {len(nc)} complete NC counties were found.")


    nc["region"] = nc["county"].map(region_for)
    nc["data_source"] = "2025 County Health Rankings analytic file"
    columns = [
        "county", "fips", "region", "population", "food_insecurity_pct",
        "children_in_poverty_pct", "median_household_income", "unemployment_pct",
        "limited_access_healthy_food_pct", "rural_pct", "data_source",
    ]
    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)
    nc[columns].sort_values("county").to_csv(output / "nc_counties.csv", index=False)
    return nc[columns].reset_index(drop=True)


