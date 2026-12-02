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

All modelling lives in `src/`. This file is deliberately only presentation:
every number it displays comes from `VehicleAdvisor`, so there is no second
copy of the scoring logic to drift out of step with the evaluated model.
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C                      # noqa: E402
from src.serving import (COMPONENT_LABELS, Household,  # noqa: E402
                         VehicleAdvisor)

st.set_page_config(page_title="Vehicle Advisor", page_icon="car", layout="wide")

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

st.title("Which vehicle next?")
st.caption(
    "Recommendations for a household, from what it already owns. "
    "Built on 220,185 real ownership records from the 2017 US National "
    "Household Travel Survey. The model is the weighted hybrid chosen in "
    "notebook 06: popularity, content similarity, item-item co-ownership and "
    "ALS latent factors, blended with weights tuned on a validation split."
)

# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Your household")
    owned = st.multiselect(
        "Vehicles you own",
        options=choices,
        default=["Toyota Camry [Gas]", "Honda CR-V [Gas]"],
        help="Ordered with the most commonly owned vehicles first. "
             "Leave empty to see what the cold-start path does.",
    )

    st.divider()
    if owned:
        st.caption(
            "Income and location are **not** requested: with at least one "
            "vehicle on file the model needs nothing else about you. "
            "See the privacy section of the responsible-recommendation note."
        )
        income_code, urbrur = None, None
    else:
        st.caption(
            "With no vehicles on file there is no profile to build, so the "
            "cold-start model falls back to households that look like yours. "
            "That is the only situation in which these two questions are asked."
        )
        income_label = st.selectbox(
            "Household income",
            options=list(C.HHFAMINC_LABELS.values()),
            index=6,
        )
        income_code = {v: k for k, v in C.HHFAMINC_LABELS.items()}[income_label]
        urbrur = st.radio("Where you live", ["Urban", "Rural"], horizontal=True)

    st.divider()
    st.header("How many to show")
    n = st.slider("Recommendations", min_value=5, max_value=10, value=10)

    st.header("Responsible-recommendation controls")
    st.caption(
        "Both are off by default, because both change what the system "
        "recommends and both cost accuracy. The analysis argues that the "
        "first one is worth its cost."
    )
    clean_slots = st.slider(
        "Slots reserved for hybrid or electric vehicles", 0, 4, 0,
        help="Measured harm: hybrids and EVs take under 0.5% of all "
             "recommendation slots, and that share rises with income.",
    )
    diversity_lambda = st.slider(
        "Diversity re-rank (lambda)", 0.0, 0.6, 0.0, step=0.1,
        help="Maximal marginal relevance over the content features. "
             "Higher values trade score for a less repetitive list.",
    )

household = Household(owned=tuple(owned), income_code=income_code, urbrur=urbrur)

# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

slate = advisor.recommend(household, n=n, clean_fuel_slots=clean_slots,
                          diversity_lambda=diversity_lambda)
summary = advisor.slate_summary(slate)

if household.is_cold:
    st.info(
        "**Cold start.** You have told the system nothing about what you own, "
        "so these blend overall popularity with the average vehicle owned by "
        "households in your income bracket and area. Notebook 07 measured this "
        "list at about 80% of the warm model's hit rate, and below popularity "
        "alone - treat it as a starting point and add a vehicle if you can."
    )

left, right = st.columns([3, 1])

with left:
    st.subheader(f"Top {len(slate)}")
    for row in slate.itertuples():
        flag = " · **reserved slot**" if row.reserved_slot else ""
        st.markdown(f"**{row.rank}. {row.vehicle}** — {row.body}, {row.fuel}{flag}")
        st.markdown(f"&nbsp;&nbsp;&nbsp;{row.reason}")
        price = f"${row.price_usd:,.0f}" if pd.notna(row.price_usd) else "not priced"
        mpg = f"{row.mpg_combined:.0f} mpg" if pd.notna(row.mpg_combined) else "mpg unknown"
        st.caption(
            f"{row.price_tier} price tier · {price} typical listing · {mpg} · "
            f"owned by {row.owners_in_survey:,} surveyed households "
            f"(#{row.popularity_rank} of 780)"
        )
        with st.expander("Why this one, in full"):
            attr = advisor.attribution(household, row.item_id)
            st.dataframe(
                attr[["component", "meaning", "weight", "normalised_score", "share"]],
                hide_index=True, width="stretch",
            )
            st.caption(
                "The blend is a weighted sum of per-household normalised "
                "scores, so these shares are the score itself broken apart, "
                "not an approximation of it. The sentence above is whichever "
                "component had the most concrete evidence to offer, which is "
                "often not the component contributing the largest share - "
                f"here that is **{row.largest_contribution}** at "
                f"{100 * row.contribution_share:.0f}%."
            )
            for name, text in advisor.reasons(household, row.item_id).items():
                if text:
                    st.markdown(f"- *{COMPONENT_LABELS[name]}*: {text}")
        st.divider()

with right:
    st.subheader("This list")
    st.metric("Body types", summary["body_types"])
    st.metric("Makes", summary["makes"])
    st.metric("Hybrid or electric", summary["clean_fuel"])
    st.metric("From the 50 most owned", summary["from_top_50_popular"])
    st.caption(
        f"Median popularity rank {summary['median_popularity_rank']:.0f} of 780. "
        f"Mean similarity within the list {summary['intra_list_similarity']:.2f} "
        "(lower is more varied)."
    )

    cost = load_cost_note()
    if cost is not None and (clean_slots or diversity_lambda):
        st.subheader("What this costs")
        st.caption(
            "Measured on a sample of 20,000 test households in notebook 07, "
            "not estimated from this one list."
        )
        st.dataframe(cost, hide_index=True, width="stretch")

    st.subheader("What this is not")
    st.caption(
        "Ownership is not preference: these are vehicles that households "
        "like yours own, which also reflects what they could afford and what "
        "was on the lot. The data is US, 2017. Nothing here is advice to buy, "
        "and no price shown is an offer."
    )
