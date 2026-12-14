"""Interactive view of the prediction model, pantry sites, SNAP, and WIC."""


import pickle
import sys
from pathlib import Path


import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from src.interactive import (
    WEEKS,
    income_cutoff,
    load_counties,
    program_effects,
    run_scenario,
    supply_settings,
)
from src.locations import COUNTY_LATLON


TRUCK_RULES = [
    "Proportional to prediction",
    "Proportional to true rate",
    "Equal",
    "Greedy on shortfall",
    "Q utilitarian",
    "Q maximin",
]




def section(title, tip):
    safe = tip.replace('"', "&quot;")
    st.markdown(
        f'<h4 title="{safe}" style="cursor:help; margin-bottom:0;">{title} ⓘ</h4>',
        unsafe_allow_html=True,
    )
    st.caption(tip)




def coverage_color(value: float) -> str:
    if value >= 0.5:
        return "#15803d"
    if value >= 0.2:
        return "#d97706"
    return "#dc2626"




def residual_color(value: float) -> str:
    if value <= -1:
        return "#dc2626"
    if value >= 1:
        return "#2563eb"
    return "#65a30d"




def add_locations(frame: pd.DataFrame) -> pd.DataFrame:
    located = frame.copy()
    located["lat"] = located["county"].map(lambda name: COUNTY_LATLON.get(name, (None, None))[0])
    located["lon"] = located["county"].map(lambda name: COUNTY_LATLON.get(name, (None, None))[1])
    return located.dropna(subset=["lat", "lon"])



# no EBT, WIC, SNAP, or pantry placements
def trucks_only() -> dict:
    return {
        "pantries": {},
        "snap_limit": 200,
        "snap_allotment": 0.0,
        "wic_limit": 185,
        "wic_allotment": 0.0,
        "trucks": 12,
        "truck_rule": "Proportional to prediction",
        "shock": 0,
        "rural_only": False,
        "seed": 0,
    }



# placing the pantry on the UI
def place_pantry(name: str):
    allowed = set(st.session_state.get("study_names", []))
    if name not in allowed:
        st.session_state.map_message = (
            f"{name} is on the map, but the truck weeks only include "
            "Hyde, Robeson, Alleghany, Mecklenburg, and Union."
        )
        return
    if name in st.session_state.pantries:
        st.session_state.map_message = f"{name} already has a pantry. Its slider is under the map."
        return
    st.session_state.pantries[name] = 30
    st.session_state[f"impact_{name}"] = 30
    st.session_state.ignore_click = None
    st.session_state.map_message = f"Pantry placed in {name}."




def remove_pantry(name: str):
    st.session_state.pantries.pop(name, None)
    st.session_state.pop(f"impact_{name}", None)
    st.session_state.ignore_click = name
    st.session_state.last_map_click = None
    st.session_state.map_message = f"Removed the {name} pantry."




def pin_before():
    draft = st.session_state.draft
    st.session_state.before = {**draft, "pantries": dict(draft["pantries"])}




def click_name(output) -> str:
    if not output:
        return ""
    value = output.get("last_object_clicked_tooltip")
    if isinstance(value, dict):
        value = value.get("text") or value.get("tooltip") or ""
    if value is None:
        return ""
    return str(value).strip()




def pantry_map(frame, counties, pantries):
    import folium


    by_name = {county["county"]: county for county in counties}
    located = add_locations(frame)
    canvas = folium.Map(location=[35.55, -79.8], zoom_start=7, tiles="OpenStreetMap", control_scale=True)
    for row in located.itertuples(index=False):
        name = row.county
        record = by_name.get(name)
        has_pantry = name in pantries
        if has_pantry:
            color, fill, radius = "#14532d", "#16a34a", 14
        elif record is not None:
            color, fill, radius = "#1e3a8a", "#3b82f6", 12
        else:
            color, fill, radius = "#9ca3af", "#d1d5db", 5
        if record is not None:
            html = (
                f"<b>{name}</b><br>True rate {record['true_rate']:.1f}%"
                f"<br>Predicted {record['predicted_rate']:.1f}%"
                f"<br>Median income ${record['median_income']:,.0f}"
            )
        else:
            html = f"<b>{name}</b><br>Not in the five-county truck run."
        folium.CircleMarker(
            location=[row.lat, row.lon],
            radius=radius,
            color=color,
            weight=2,
            fill=True,
            fill_color=fill,
            fill_opacity=0.9 if record is not None else 0.45,
            tooltip=name,
            popup=folium.Popup(html, max_width=280),
        ).add_to(canvas)
    return canvas




@st.cache_data
def load_frame() -> pd.DataFrame:
    path = ROOT / "data" / "processed" / "oof_predictions.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)




@st.cache_resource
def load_qtables() -> dict:
    path = ROOT / "results" / "q_tables.pkl"
    if not path.exists():
        return {}
    return pickle.loads(path.read_bytes())




def truck_rules(qtables: dict) -> list[str]:
    rules = TRUCK_RULES[:4]
    if "utilitarian" in qtables:
        rules.append("Q utilitarian")
    if "maximin" in qtables:
        rules.append("Q maximin")
    return rules




def scenario_label(settings: dict) -> str:
    if settings["pantries"]:
        places = ", ".join(
            f"{name} {percent:.0f}%" for name, percent in sorted(settings["pantries"].items())
        )
    else:
        places = "none"
    where = "rural counties" if settings["rural_only"] else "every county"
    return (
        f"SNAP line {settings['snap_limit']}% of poverty, "
        f"EBT deposit {settings['snap_allotment']:.0%}, "
        f"WIC line {settings['wic_limit']}% of poverty, "
        f"WIC package {settings['wic_allotment']:.0%}. "
        f"Pantries: {places}. "
        f"{settings['trucks']} trucks via {settings['truck_rule']}, "
        f"{settings['shock']:.0f}% price shock on {where}."
    )




def coverage_chart(frame: pd.DataFrame, value: str, title: str):
    axis = alt.Axis(format="%") if value == "coverage" else alt.Axis()
    tooltip_format = ".0%" if value == "coverage" else ",.0f"
    return (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X("county:N", title=None),
            y=alt.Y(f"{value}:Q", title=title, axis=axis),
            color=alt.Color("scenario:N", title=None),
            xOffset="scenario:N",
            tooltip=["scenario", "county", alt.Tooltip(value, format=tooltip_format)],
        )
        .properties(height=320)
    )




def main():
    st.set_page_config(page_title="NC Food Allocation Explorer", layout="wide")
    frame = load_frame()
    if frame.empty:
        st.error("Run `python run_project.py` first so data/processed/oof_predictions.csv exists.")
        return


    try:
        counties = load_counties(frame)
    except ValueError as exc:
        st.error(str(exc))
        return


    qtables = load_qtables()
    capacity, typical = supply_settings(counties)
    rules = truck_rules(qtables)
    weekly_need = sum(county["population"] * county["true_rate"] / 1000 for county in counties)
    st.session_state.study_names = [county["county"] for county in counties]
    if "pantries" not in st.session_state:
        st.session_state.pantries = {}
    if "map_message" not in st.session_state:
        st.session_state.map_message = ""
    if "last_map_click" not in st.session_state:
        st.session_state.last_map_click = None
    if "ignore_click" not in st.session_state:
        st.session_state.ignore_click = None
    if "before" not in st.session_state or "snap_limit" not in st.session_state.before:
        st.session_state.before = trucks_only()
    if "draft" not in st.session_state:
        st.session_state.draft = trucks_only()


    st.title("NC Food Allocation Explorer")
    st.caption("Hover any heading marked ⓘ, or the ? on a control, for what that part means.")


    prediction_tab, lab_tab = st.tabs(["Prediction", "Allocation lab"])


    with prediction_tab:
        section(
            "Where the model misses",
            "Each dot is a county seat. Red means the model predicted at least 1 point too low. Blue means it predicted at least 1 point too high. Green means it was close.",
        )
        located = add_locations(frame)
        located["residual"] = located["oof_prediction"] - located["food_insecurity_pct"]
        located["color"] = located["residual"].map(residual_color)
        located["size"] = 8000
        st.map(located, latitude="lat", longitude="lon", color="color", size="size", zoom=5.6)
        st.caption("Red = need was underpredicted. Blue = need was overpredicted. Green = within 1 point.")


        region = st.multiselect(
            "Region",
            sorted(frame["region"].unique()),
            default=sorted(frame["region"].unique()),
            help="Mountains, Piedmont, and Coastal Plain are an approximate split used to test the model on a region it did not train on.",
        )
        shown = frame[frame["region"].isin(region)].copy()
        shown["residual"] = shown["oof_prediction"] - shown["food_insecurity_pct"]
        section(
            "Actual rate against the prediction",
            "A point on the dashed line was predicted exactly. A point below the line is a county whose need was underpredicted.",
        )
        points = (
            alt.Chart(shown)
            .mark_circle(size=70)
            .encode(
                x=alt.X("food_insecurity_pct:Q", title="Actual food insecurity (%)"),
                y=alt.Y("oof_prediction:Q", title="Out-of-fold prediction (%)"),
                color=alt.Color("region:N", title="Region"),
                tooltip=["county", "region", "food_insecurity_pct", "oof_prediction", "residual", "rural_pct"],
            )
        )
        limits = [
            float(shown[["food_insecurity_pct", "oof_prediction"]].min().min()),
            float(shown[["food_insecurity_pct", "oof_prediction"]].max().max()),
        ]
        line = alt.Chart(pd.DataFrame({"rate": limits})).mark_line(strokeDash=[4, 4]).encode(x="rate", y="rate")
        st.altair_chart((points + line).interactive(), use_container_width=True)
        section(
            "Largest underpredictions",
            "These are the counties where guessing from this model would most understate hunger. Hyde and Robeson are in the allocation lab for that reason.",
        )
        st.dataframe(
            shown.nsmallest(8, "residual")[["county", "region", "food_insecurity_pct", "oof_prediction", "residual"]],
            hide_index=True,
            use_container_width=True,
        )


    with lab_tab:
        st.markdown(
            "Place **food pantries** by clicking the map. **SNAP** and **WIC** are separate income lines. "
            "Food-bank trucks run after those programs pay."
        )


        st.sidebar.header("SNAP and WIC")
        snap_limit = st.sidebar.slider(
            "SNAP max income",
            min_value=100,
            max_value=200,
            value=200,
            step=5,
            format="%d%%",
            key="snap_limit_pct",
            help="Gross income limit as a percent of the federal poverty line for a 3-person household. 200% is North Carolina Food and Nutrition Services. 130% is the regular federal gross-income test.",
        )
        snap_annual, snap_monthly = income_cutoff(snap_limit)
        st.sidebar.caption(
            f"A 3-person household qualifies for SNAP up to snapannual:,ayear({snap_monthly:,} a month)."
        )
        st.sidebar.caption("North Carolina's line is 200% of poverty. The regular federal test is 130%.")
        snap_pct = st.sidebar.slider(
            "Amount loaded on the EBT card",
            min_value=0,
            max_value=100,
            value=40,
            step=5,
            format="%d%%",
            key="snap_allotment_pct",
            help="EBT is the card that delivers SNAP, not a separate program. This is the share of an eligible household's weekly food need paid onto the card. The real maximum for a 3-person household with no net income was $808 a month as of October 1, 2026. This slider is a share of modeled need, not that dollar figure.",
        )
        wic_limit = st.sidebar.slider(
            "WIC max income",
            min_value=100,
            max_value=200,
            value=185,
            step=5,
            format="%d%%",
            key="wic_limit_pct",
            help="WIC gross-income limit as a percent of the same poverty line. The federal WIC limit is 185%.",
        )
        wic_annual, wic_monthly = income_cutoff(wic_limit)
        st.sidebar.caption(
            f"A 3-person household qualifies for WIC up to wicannual:,ayear({wic_monthly:,} a month)."
        )
        st.sidebar.caption("The federal WIC limit is 185% of poverty: $50,542 a year for a 3-person household in 2026–27.")
        wic_pct = st.sidebar.slider(
            "WIC package size",
            min_value=0,
            max_value=100,
            value=50,
            step=5,
            format="%d%%",
            key="wic_package_pct",
            help="Share of weekly food need paid for the estimated WIC group: people under the income line who are pregnant, postpartum, infants, or under age 5. That group is assumed to be 8% of residents before the income test.",
        )
        shock = st.sidebar.slider(
            "Price shock (%)",
            0,
            50,
            0,
            help="Raises weekly food need. A 20% shock means affected counties need one fifth more food.",
        )
        rural_only = st.sidebar.checkbox(
            "Apply the price shock only to rural counties",
            help="Among these five, Hyde, Alleghany, and Robeson are rural. Union and Mecklenburg are not.",
        )
        seed = st.sidebar.slider(
            "Random seed for weekly need",
            0,
            9,
            0,
            help="Changes the random ups and downs in weekly need. It does not retrain anything.",
        )
        st.sidebar.header("Food-bank supply")
        trucks = st.sidebar.slider(
            "Trucks per week",
            4,
            24,
            12,
            help="Scarce supply that remains after SNAP, WIC, and pantries. The saved experiment used 12 trucks, about 37% of one week's need.",
        )
        truck_rule = st.sidebar.selectbox(
            "How the remaining trucks are divided",
            rules,
            help="Equal rotates trucks. Proportional follows a rate. Greedy feeds the current largest shortfall. The Q rules reuse the saved meal reward or shortfall reward.",
        )
        percent = trucks * typical / weekly_need
        st.sidebar.caption(f"{trucks} trucks cover about {percent:.0%} of a typical week's need before SNAP, WIC, and pantries.")
        st.sidebar.button(
            "Pin the current settings as BEFORE",
            help="Freezes the current pantries, benefit sliders, and trucks. Further changes are compared with that frozen setup.",
            on_click=pin_before,
        )


        section(
            "Place pantries on the map",
            "Blue counties are the five in the truck simulation. Click one to open a pantry. Green means a pantry is already open. Gray counties are the rest of North Carolina; clicking one does not add a pantry, because those counties are not in the truck run. A pantry county can unload a full food-bank truck.",
        )
        st.caption(
            "Highest true rates: Hyde, then Robeson. Highest predictions: Robeson, then Alleghany. "
            "Hyde is the county the model understates the most."
        )


        try:
            from streamlit_folium import st_folium
        except ImportError:
            st_folium = None
        if st_folium is None:
            st.error("Install the map packages, then restart Streamlit: python -m pip install folium==0.17.0 streamlit-folium==0.22.4")
        else:
            output = st_folium(
                pantry_map(frame, counties, st.session_state.pantries),
                key="pantry-map",
                height=520,
                use_container_width=True,
                returned_objects=["last_object_clicked_tooltip"],
            )
            clicked = click_name(output)
            if clicked and clicked != st.session_state.last_map_click:
                st.session_state.last_map_click = clicked
                if clicked == st.session_state.ignore_click:
                    st.session_state.ignore_click = None
                else:
                    place_pantry(clicked)
        if st.session_state.map_message:
            st.info(st.session_state.map_message)


        rank = {county["county"]: county["true_rate"] for county in counties}
        open_names = sorted(
            [name for name in st.session_state.study_names if name not in st.session_state.pantries],
            key=lambda name: -rank[name],
        )
        if open_names:
            st.caption("Or press a county name to place a pantry there.")
            place_cols = st.columns(len(open_names))
            for column, name in zip(place_cols, open_names):
                column.button(name, key=f"place_{name}", on_click=place_pantry, args=(name,))


        if not st.session_state.pantries:
            st.caption("No pantries yet. The weeks then rely on SNAP, WIC, and the trucks.")
        else:
            section(
                "Impact of each pantry",
                "Each slider is the share of that county's new weekly need the pantry covers, after SNAP and WIC. At 0% the pantry gives out no food of its own, and a food-bank truck can still unload a full load there.",
            )
            for name in sorted(st.session_state.pantries, key=lambda item: -rank.get(item, 0)):
                key = f"impact_{name}"
                if key not in st.session_state:
                    st.session_state[key] = int(st.session_state.pantries[name])
                left, right = st.columns([5, 1])
                with left:
                    st.session_state.pantries[name] = st.slider(
                        f"{name} pantry",
                        min_value=0,
                        max_value=100,
                        step=5,
                        format="%d%%",
                        key=key,
                        help=f"Share of {name}'s new weekly need this pantry covers.",
                    )
                with right:
                    st.button("Remove", key=f"remove_{name}", on_click=remove_pantry, args=(name,))


        current = {
            "pantries": dict(st.session_state.pantries),
            "snap_limit": int(snap_limit),
            "snap_allotment": snap_pct / 100.0,
            "wic_limit": int(wic_limit),
            "wic_allotment": wic_pct / 100.0,
            "trucks": int(trucks),
            "truck_rule": truck_rule,
            "shock": int(shock),
            "rural_only": bool(rural_only),
            "seed": int(seed),
        }
        st.session_state.draft = {**current, "pantries": dict(current["pantries"])}


        effects = program_effects(
            counties,
            current["snap_limit"],
            current["snap_allotment"],
            current["wic_limit"],
            current["wic_allotment"],
        )
        broad = effects.loc[effects["snap_eligible"].idxmax()]
        narrow = effects.loc[effects["snap_eligible"].idxmin()]
        st.write(
            f"At this SNAP line, about {broad['snap_eligible']:.0%} of households in {broad['county']} "
            f"fall under it, and about {narrow['snap_eligible']:.0%} in {narrow['county']}. "
            "WIC is smaller because only an assumed 8% of residents are pregnant, postpartum, infants, or under age 5, and then the income line is applied."
        )


        def run(settings):
            summary, weekly = run_scenario(
                counties,
                settings["truck_rule"],
                settings["trucks"],
                capacity,
                settings["shock"],
                settings["snap_limit"],
                settings["snap_allotment"],
                settings["wic_limit"],
                settings["wic_allotment"],
                settings["pantries"],
                settings["seed"],
                settings["rural_only"],
                qtables,
            )
            summary["scenario"] = scenario_label(settings)
            return summary, weekly


        now, weekly = run(current)
        before, _ = run(st.session_state.before)
        before_settings = st.session_state.before


        merged = now[[
            "county", "true_rate", "predicted_rate", "median_income", "snap_eligible", "wic_eligible",
            "coverage", "meals", "snap_meals", "wic_meals", "pantry_meals",
        ]].rename(columns={"coverage": "coverage_now", "meals": "meals_now"})
        merged = merged.merge(before[["county", "coverage", "meals"]], on="county")
        merged = merged.rename(columns={"coverage": "coverage_before", "meals": "meals_before"})
        merged["change_vs_before"] = merged["coverage_now"] - merged["coverage_before"]


        gained = merged.loc[merged["change_vs_before"].idxmax()]
        lost = merged.loc[merged["change_vs_before"].idxmin()]


        section(
            "The five counties on a map",
            "Dot color is coverage under the current pantries, SNAP, WIC, and trucks. Green means at least half of that county's need was met. Orange means some. Red means little or none.",
        )
        map_df = add_locations(now)
        map_df["color"] = map_df["coverage"].map(coverage_color)
        map_df["size"] = 18000
        st.map(map_df, latitude="lat", longitude="lon", color="color", size="size", zoom=5.8)
        st.caption("Green = at least 50% covered. Orange = 20% to 50%. Red = under 20%.")


        section(
            "Before and now",
            "BEFORE stays fixed until you pin a new setup. The opening BEFORE case is trucks only: the same income lines, with the EBT deposit and the WIC package at 0%, and no pantries. NOW uses the sliders and the pantries on the map.",
        )
        st.markdown(f"**BEFORE:** {scenario_label(before_settings)}")
        st.markdown(f"**NOW:** {scenario_label(current)}")
        if gained["change_vs_before"] == 0 and lost["change_vs_before"] == 0:
            st.info("Coverage matches the pinned setup in every county.")
        else:
            st.success(f"{gained['county']} gains the most coverage, {gained['change_vs_before']:+.0%}.")
            st.error(f"{lost['county']} loses the most coverage, {lost['change_vs_before']:+.0%}.")


        metric_cols = st.columns(5)
        metric_cols[0].metric(
            "Meals now",
            f"{now['meals'].sum():,.0f}",
            f"{now['meals'].sum() - before['meals'].sum():,.0f} vs before",
            help="SNAP, WIC, pantry food, and food-bank trucks combined.",
        )
        metric_cols[1].metric(
            "Worst coverage now",
            f"{now['coverage'].min():.0%}",
            f"{now['coverage'].min() - before['coverage'].min():+.0%} vs before",
            help="The smallest share of need met among the five counties.",
        )
        metric_cols[2].metric("SNAP meals", f"{now['snap_meals'].sum():,.0f}", help="Food paid onto the EBT card before trucks.")
        metric_cols[3].metric("WIC meals", f"{now['wic_meals'].sum():,.0f}", help="Food from the WIC package before trucks.")
        metric_cols[4].metric("Pantry meals", f"{now['pantry_meals'].sum():,.0f}", help="Food from the pantries you placed, before trucks.")


        section(
            "Same scarcity, different programs",
            "NOW against the pinned BEFORE setup. Hover a bar for the county and the value.",
        )
        long = pd.concat([
            now.assign(scenario="Now")[["county", "scenario", "coverage", "meals"]],
            before.assign(scenario="Before")[["county", "scenario", "coverage", "meals"]],
        ])
        chart_kind = st.radio(
            "Show",
            ["Coverage", "Meals"],
            horizontal=True,
            help="Coverage is the share of that county's need that was met. Meals are the amount delivered. A small county can be fully covered with few meals.",
        )
        value = "coverage" if chart_kind == "Coverage" else "meals"
        st.altair_chart(coverage_chart(long, value, chart_kind), use_container_width=True)


        section(
            "How the weeks add up",
            "Coverage is cumulative: food delivered so far divided by need so far. Later weeks include unmet need that carried forward.",
        )
        week = st.slider(
            "Show cumulative coverage through week",
            1,
            WEEKS,
            WEEKS,
            help="Week 12 is the full run. Earlier weeks show the result before later shocks and carryover.",
        )
        history = weekly[weekly["week"] == week].groupby("county", as_index=False).tail(1)
        if not history.empty:
            history = history.copy()
            history["scenario"] = "Now"
            st.altair_chart(coverage_chart(history, "coverage", f"Coverage through week {week}"), use_container_width=True)


        section(
            "County table",
            "snap_eligible is the estimated share of households under the SNAP line. wic_eligible is the estimated share who receive WIC. change_vs_before is current coverage minus the pinned setup.",
        )
        st.dataframe(
            merged.sort_values("change_vs_before", ascending=False),
            hide_index=True,
            use_container_width=True,
            column_config={
                "median_income": st.column_config.NumberColumn("Median income", format="dollar"),
                "snap_eligible": st.column_config.NumberColumn("Under SNAP line", format="percent"),
                "wic_eligible": st.column_config.NumberColumn("WIC estimate", format="percent"),
                "coverage_now": st.column_config.NumberColumn("Coverage now", format="percent"),
                "coverage_before": st.column_config.NumberColumn("Coverage before", format="percent"),
                "change_vs_before": st.column_config.NumberColumn("Change vs before", format="percent"),
                "snap_meals": st.column_config.NumberColumn("SNAP meals", format="%,.0f"),
                "wic_meals": st.column_config.NumberColumn("WIC meals", format="%,.0f"),
                "pantry_meals": st.column_config.NumberColumn("Pantry meals", format="%,.0f"),
                "true_rate": st.column_config.NumberColumn("True rate (%)", format="%.1f"),
                "predicted_rate": st.column_config.NumberColumn("Predicted rate (%)", format="%.1f"),
            },
        )
        st.download_button("Download this comparison", merged.to_csv(index=False), "allocation_comparison.csv", "text/csv")
        with st.expander("Assumptions behind the lab"):
            st.write(
                "The poverty line is the 2026 figure for a 3-person household, $27,320 a year. "
                "The county file has no household size, so every county uses that line. "
                "Household incomes are assumed lognormal, centered on the county median, with a spread of 0.75. "
                "That spread is not estimated from these counties. A lower median puts more households under the same dollar line. "
                "SNAP can reach any household under its line. WIC also requires the person to be pregnant, postpartum, an infant, or under age 5; "
                "the lab treats that group as 8% of residents, then applies the WIC income line. "
                "SNAP pays first, then WIC, then pantries, and the programs stop once they have covered that week's new need. "
                "A pantry also lets the county unload a full food-bank truck. "
                "The learned truck rules were trained without these programs, then reused here."
            )




if __name__ == "__main__":
    main()


