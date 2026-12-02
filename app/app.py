"""
Week 5 prototype: a vehicle advisor a person can actually use.

Run it from the repository root:

    streamlit run app/app.py

What it does, in one line each:

* asks the visitor which vehicles the household owns (and, only if it owns
  none, for an income bracket and whether it is urban or rural);
* serves the week 4 weighted hybrid - the model notebook 06 chose - through
  `src/serving.py`, so a visitor who exists nowhere in the NHTS survey is
  scored by the same equations as a survey household;
* gives a reason for every recommendation that names a vehicle, a feature or
  a household count, and shows the exact four-way decomposition of the score
  behind it;
* lets the visitor turn on the two interventions from the responsible
  recommendation analysis - a clean-fuel slate quota and a diversity
  re-rank - and states what each one costs, measured offline in notebook 07
  rather than guessed at here.

All modelling lives in `src/`. This file and `app/ui.py` are deliberately only
presentation: every number and sentence they display comes from
`VehicleAdvisor` (or from the measured cost table), so there is no second copy
of the scoring logic to drift out of step with the evaluated model.

The page is one column, in the order a visitor needs it: what you own, the
list, and - folded away - how the model works. The three list controls live in
the sidebar; it opens on a wide screen and folds behind an arrow on a phone.
"""

from __future__ import annotations

import pathlib
import re
import sys

import pandas as pd
import streamlit as st

APP_DIR = pathlib.Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _p in (ROOT, APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ui                                        # noqa: E402  (app/ui.py)
from src import config as C                      # noqa: E402
from src.serving import (COMPONENT_LABELS, COMPONENT_ORDER,  # noqa: E402
                         Household, VehicleAdvisor)

# No page_icon: the tab keeps Streamlit's own favicon.
st.set_page_config(page_title="Vehicle Advisor",
                   layout="centered", initial_sidebar_state="auto")

REPO_URL = "https://github.com/jpchawanda1/DSA4060XA-Recommender-Project"

# Measured in notebook 07 on the test split; stated here rather than
# recomputed, because a prototype should not be running an evaluation.
COST_NOTE_PATH = C.DATA_CLEANED / "week5_intervention_cost.csv"


# The model fitted ahead of time (see docs/DEPLOY.md). It is what a hosted copy
# runs, because the cleaned data is not in the repository.
SAVED_MODEL = ROOT / "model" / "advisor.pkl.xz"


@st.cache_resource(show_spinner="Loading the recommender...")
def load_advisor() -> VehicleAdvisor:
    """
    Get the advisor once per server process.

    With the cleaned data present - a checkout that has run the notebooks - it
    is fitted from that data, exactly as before: about 35 seconds, almost all
    of it ALS, and a 1.7 GB memory peak. Without it - a hosted copy, whose
    repository holds no data - it loads the saved model, which takes about a
    second and ~400 MB. Preferring the data when it exists means a re-run
    notebook can never be shadowed by a stale saved model.

    Scoring a household afterwards is roughly 10 milliseconds, so the cache is
    the difference between an interactive prototype and an unusable one.
    """
    if not C.CLEAN_INTERACTIONS.exists() and SAVED_MODEL.is_file():
        return VehicleAdvisor.load(SAVED_MODEL)
    return VehicleAdvisor.build(split="all")


@st.cache_data
def load_cost_note() -> pd.DataFrame | None:
    if COST_NOTE_PATH.exists():
        return pd.read_csv(COST_NOTE_PATH)
    return None


advisor = load_advisor()
catalogue = advisor.catalogue_table()
choices = catalogue["item_id"].tolist()
catalogue_size = len(choices)
n_records = int(advisor.owner_counts_.sum())

try:                                   # Streamlit >= 1.46; None where unavailable
    theme_type = st.context.theme.type
except Exception:
    theme_type = None
st.markdown(ui.stylesheet(theme_type), unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Example households and the measured-cost lookup
# --------------------------------------------------------------------------

DEFAULT_OWNED = ["Toyota Camry [Gas]", "Honda CR-V [Gas]"]

# Illustrative baskets, not real survey households. Filtered against the
# catalogue so a renamed vehicle can never put an invalid option in the picker.
EXAMPLES = {
    "Commuter pair": DEFAULT_OWNED,
    "Pickup household": ["Ford F-Series pickup [Gas]", "Toyota Tacoma [Gas]"],
    "Family and a hybrid": ["Toyota Sienna [Gas]", "Toyota Prius [Hybrid/Electric]"],
    "Hybrid owner": ["Toyota Prius [Hybrid/Electric]"],
    "Nothing yet": [],
}
EXAMPLES = {name: [v for v in vehicles if v in choices]
            for name, vehicles in EXAMPLES.items()}


def apply_example() -> None:
    """Pills act as one-shot buttons: fill the picker, then clear themselves."""
    pick = st.session_state.get("example")
    if pick in EXAMPLES:
        st.session_state["owned"] = list(EXAMPLES[pick])
    st.session_state["example"] = None


def parse_setting(label: str) -> tuple[int, float]:
    """(clean-fuel slots, diversity lambda) a row of the cost table measured."""
    if "as evaluated" in label:
        return 0, 0.0
    slots = re.search(r"(\d+)\s+(?:clean-fuel\s+)?slots?", label)
    lam = re.search(r"lambda\s+([0-9.]+)", label)
    return (int(slots.group(1)) if slots else 0,
            float(lam.group(1)) if lam else 0.0)


def measured_row(cost: pd.DataFrame, slots: int, lam: float):
    """The cost-table rows (baseline, chosen setting); the second is None if unmeasured."""
    keyed = {parse_setting(r["setting"]): r for r in cost.to_dict("records")}
    base = keyed.get((0, 0.0))
    return base, keyed.get((slots, round(lam, 1)))


if "owned" not in st.session_state:
    st.session_state["owned"] = [v for v in DEFAULT_OWNED if v in choices]

# --------------------------------------------------------------------------
# Input: what the household owns
# --------------------------------------------------------------------------

st.markdown(ui.hero_html(), unsafe_allow_html=True)

owned = st.multiselect(
    "Vehicles you own",
    options=choices,
    key="owned",
    placeholder=f"Search {catalogue_size} vehicles, e.g. Prius",
)
st.pills("Examples", options=list(EXAMPLES), key="example",
         on_change=apply_example, selection_mode="single")

# Income and area are asked only when there is nothing else to go on.
if owned:
    income_code, urbrur, cold_detail = None, None, None
else:
    col_inc, col_area = st.columns([3, 2])
    with col_inc:
        income_label = st.selectbox("Income", options=list(C.HHFAMINC_LABELS.values()),
                                    index=6)
    with col_area:
        urbrur = st.radio("Area", ["Urban", "Rural"], horizontal=True)
    income_code = {v: k for k, v in C.HHFAMINC_LABELS.items()}[income_label]
    cold_detail = f"{income_label}, {urbrur.lower()}"

household = Household(owned=tuple(owned), income_code=income_code, urbrur=urbrur)

# --------------------------------------------------------------------------
# Sidebar: how the list is tuned
# --------------------------------------------------------------------------

with st.sidebar:
    st.markdown(ui.side_heading_html("List"), unsafe_allow_html=True)
    n = st.slider("Show", min_value=5, max_value=10, value=10)

    st.markdown(ui.side_heading_html("Responsible options"),
                unsafe_allow_html=True)
    st.caption("Both off by default. Each costs some accuracy.")
    clean_slots = st.slider(
        "Hybrid/EV slots reserved", 0, 4, 0,
        help="Hybrids and EVs fill under 0.5% of recommendation slots, and "
             "that share rises with income.",
    )
    diversity_lambda = st.slider(
        "Diversity (λ)", 0.0, 0.6, 0.0, step=0.1,
        help="Maximal marginal relevance over the content features. Higher "
             "trades score for a less repetitive list.",
    )

    st.markdown(ui.side_heading_html("Legend"), unsafe_allow_html=True)
    st.markdown(ui.legend_html("side"), unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Output: the list
# --------------------------------------------------------------------------

slate = advisor.recommend(household, n=n, clean_fuel_slots=clean_slots,
                          diversity_lambda=diversity_lambda)
summary = advisor.slate_summary(slate)
cost = load_cost_note()

st.write("")
st.markdown(ui.heading_html(len(slate), summary, cold_detail),
            unsafe_allow_html=True)
st.markdown(ui.mobile_hint_html(), unsafe_allow_html=True)

if household.is_cold:
    st.caption("No vehicles added, so this is a rougher guess: about 80% of the warm "
               "model's hit rate, and below plain popularity (notebook 07). Add one "
               "for a better list.")

# What the chosen options cost, for exactly the options chosen.
if cost is not None and (clean_slots or diversity_lambda):
    base, row = measured_row(cost, clean_slots, diversity_lambda)
    if row is not None and base is not None:
        st.markdown(ui.cost_html(row, base), unsafe_allow_html=True)
    else:
        st.caption("This combination was not measured. See Details › Measured.")

st.markdown(ui.legend_html("main"), unsafe_allow_html=True)

for row in slate.itertuples():
    attr = advisor.attribution(household, row.item_id)
    with st.container(border=True, key=f"card{row.rank}"):
        st.markdown(ui.card_html(row, attr), unsafe_allow_html=True)
        with st.expander("Why this?"):
            for name, text in advisor.reasons(household, row.item_id).items():
                if text:
                    text = ui.plain_segment(text, C.HHFAMINC_LABELS)
                    st.markdown(f"- *{COMPONENT_LABELS[name]}*: {text}")
            table = attr[["component", "weight", "normalised_score", "share"]].copy()
            table["share"] = (100 * table["share"]).round(0).astype(int).astype(str) + "%"
            table["component"] = table["component"].map(ui.SHORT_NAMES)
            table.columns = ["Component", "Weight", "Normalised score", "Share"]
            st.dataframe(table, hide_index=True, width="stretch")
            st.caption(
                "The shares are the score itself, split exactly. The sentence on "
                "the card is the most concrete evidence, not always the largest "
                f"share: here {ui.SHORT_NAMES[row.largest_contribution]} at "
                f"{100 * row.contribution_share:.0f}%."
            )

# --------------------------------------------------------------------------
# Footer and details
# --------------------------------------------------------------------------

st.markdown(ui.foot_html(REPO_URL), unsafe_allow_html=True)

with st.expander("Details"):
    tab_names = ["This list", "Model"] + (["Measured"] if cost is not None else [])
    tabs = st.tabs(tab_names)

    with tabs[0]:
        stats = pd.DataFrame(
            [("Body types", f"{summary['body_types']}"),
             ("Makes", f"{summary['makes']}"),
             ("Hybrid/EV", f"{summary['clean_fuel']}"),
             ("From the 50 most owned", f"{summary['from_top_50_popular']}"),
             ("Median popularity rank",
              f"{summary['median_popularity_rank']:.0f} of {catalogue_size}"),
             ("Similarity within the list",
              f"{summary['intra_list_similarity']:.2f} (lower is more varied)")],
            columns=["Measure", "Value"])
        st.dataframe(stats, hide_index=True, width="stretch")

    with tabs[1]:
        st.markdown(
            f"Weighted hybrid (notebook 06) on {n_records:,} ownership records "
            f"from the 2017 US National Household Travel Survey."
        )
        for name in COMPONENT_ORDER:
            st.markdown(
                f'- <i class="vc-sw c-{name}"></i>**{ui.SHORT_NAMES[name]}** '
                f"(weight {advisor.weights[name]:g}): {COMPONENT_LABELS[name]}",
                unsafe_allow_html=True,
            )

    if cost is not None:
        with tabs[2]:
            st.caption("Notebook 07, 20,000 test households. Changes are in %.")
            st.dataframe(cost, hide_index=True, width="stretch")
