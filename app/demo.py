"""
The same prototype, on the command line.

    python app/demo.py --examples
    python app/demo.py --own "Toyota Camry [Gas]" --own "Honda CR-V [Gas]"
    python app/demo.py --own "Toyota Prius [Hybrid/Electric]" --clean-fuel-slots 2
    python app/demo.py --income 02 --urbrur Rural          # cold start
    python app/demo.py --catalogue 20

Why both this and `app/app.py`: the Streamlit app is the interface a person
would use, and this is the one that runs anywhere the project's own
requirements are installed, with no web server and no extra dependency. It
calls exactly the same `VehicleAdvisor` methods, so it is a second front end
rather than a second model, and it is what the report's prototype figures and
the sample outputs in `docs/` are generated from.

`--examples` serves five real NHTS households chosen to span the cases the
evaluation found to behave differently - a single-vehicle household, a large
rural fleet, a hybrid owner, a top-income household, and a household with no
vehicles at all. The selection is a documented rule, not a hand-picked list;
`example_households` explains it.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import textwrap

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C                                   # noqa: E402
from src.serving import Household, VehicleAdvisor              # noqa: E402

RULE = 80 * "-"


def example_households(advisor: VehicleAdvisor) -> list:
    """
    Five households, picked by rule from the survey.

    The rule, in order: the most common single-vehicle profile; the largest
    fleet in the most rural-skewed body type; the most common hybrid owner's
    profile; the most common profile among households in the top income
    bracket; and an empty profile, which is the cold-start case. Ties are
    resolved by taking the first in catalogue order, so the same five come
    out of any clean clone.
    """
    inter = pd.read_parquet(C.CLEAN_INTERACTIONS)
    users = pd.read_parquet(C.CLEAN_USERS).set_index("user_id")
    owned = inter.groupby("user_id")["item_id"].apply(tuple)
    sizes = owned.str.len()

    def most_common(mask, label):
        pool = owned[mask]
        if pool.empty:
            return None
        key = pool.value_counts().index[0]
        uid = pool[pool == key].index[0]
        row = users.loc[uid]
        return (label, uid, Household(key, row["income_code"], row["urbrur"]))

    single = most_common(sizes == 1, "the most common one-vehicle household")

    pickups = {i for i in advisor.item_ids
               if advisor.features.loc[i, "body_type"] == "Pickup"}
    rural = users.index[users["urbrur"] == "Rural"]
    big = owned[(sizes >= 4) & owned.index.isin(rural)]
    big = big[big.apply(lambda t: any(i in pickups for i in t))]
    fleet = None
    if not big.empty:
        uid = big.index[0]
        row = users.loc[uid]
        fleet = ("a large rural fleet with a pickup", uid,
                 Household(big.loc[uid], row["income_code"], row["urbrur"]))

    clean = {i for i in advisor.item_ids
             if advisor.features.loc[i, "fuel_type"] == "Hybrid/Electric"}
    hybrid = most_common(owned.apply(lambda t: any(i in clean for i in t)),
                         "the most common hybrid or EV owner")

    top = users.index[users["income_code"] == "11"]
    rich = most_common(owned.index.isin(top),
                       "the most common $200,000-plus household")

    cold = ("a household that owns nothing yet (cold start)", None,
            Household((), "02", "Rural"))

    return [h for h in (single, fleet, hybrid, rich, cold) if h is not None]


def show(advisor: VehicleAdvisor, hh: Household, n: int,
         clean_fuel_slots: int, diversity: float, label: str = "",
         uid=None) -> pd.DataFrame:
    print(RULE)
    if label:
        print(label.upper())
    if uid is not None:
        print(f"household {uid}")
    if hh.owned:
        print("owns: " + ", ".join(advisor.label(i) for i in hh.owned))
    else:
        print(f"owns: nothing yet | income {C.HHFAMINC_LABELS.get(hh.income_code, '?')}"
              f" | {hh.urbrur}")
    if clean_fuel_slots or diversity:
        print(f"interventions: clean-fuel slots={clean_fuel_slots}, "
              f"diversity lambda={diversity}")
    print(RULE)

    slate = advisor.recommend(hh, n=n, clean_fuel_slots=clean_fuel_slots,
                              diversity_lambda=diversity)
    for row in slate.itertuples():
        mark = " [reserved]" if row.reserved_slot else ""
        price = f"${row.price_usd:,.0f}" if pd.notna(row.price_usd) else "unpriced"
        print(f"{row.rank:2d}. {row.vehicle}  ({row.body}, {row.fuel}, "
              f"{row.price_tier}, {price}){mark}")
        for line in textwrap.wrap(row.reason, 72):
            print(f"      {line}")
    s = advisor.slate_summary(slate)
    print(f"\n    {s['body_types']} body types | {s['makes']} makes | "
          f"{s['clean_fuel']} hybrid/electric | "
          f"{s['from_top_50_popular']}/{len(slate)} from the 50 most owned | "
          f"median popularity rank {s['median_popularity_rank']:.0f}/780")
    print()
    return slate


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Vehicle recommender prototype (week 5).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Why both")[0])
    p.add_argument("--own", action="append", default=[], metavar="ITEM_ID",
                   help="a vehicle the household owns; repeatable. "
                        "Use --catalogue to see valid ids.")
    p.add_argument("--income", default=None, metavar="CODE",
                   help="NHTS income code 01-11, used only when nothing is owned")
    p.add_argument("--urbrur", default=None, choices=["Urban", "Rural"])
    p.add_argument("-n", type=int, default=C.TOP_K, help="how many to show")
    p.add_argument("--clean-fuel-slots", type=int, default=0,
                   help="reserve this many slots for hybrid/electric vehicles")
    p.add_argument("--diversity", type=float, default=0.0, metavar="LAMBDA",
                   help="diversity re-rank strength, 0 to 1")
    p.add_argument("--examples", action="store_true",
                   help="serve the five example households")
    p.add_argument("--catalogue", type=int, nargs="?", const=30, default=None,
                   metavar="N", help="list the N most commonly owned vehicles")
    p.add_argument("--split", default="all", choices=["all", "train"],
                   help="fit on everything (default) or on the training split")
    args = p.parse_args(argv)

    advisor = VehicleAdvisor.build(split=args.split, verbose=True)

    if args.catalogue:
        cat = advisor.catalogue_table().head(args.catalogue)
        print(cat[["item_id", "body_type", "fuel_type", "price_tier",
                   "owners"]].to_string(index=False))
        return 0

    if args.examples:
        for label, uid, hh in example_households(advisor):
            show(advisor, hh, args.n, args.clean_fuel_slots, args.diversity,
                 label=label, uid=uid)
        return 0

    unknown = [i for i in args.own if i not in advisor.pos]
    if unknown:
        print("not in the catalogue: " + ", ".join(unknown), file=sys.stderr)
        print("try --catalogue to list valid ids", file=sys.stderr)
        return 2

    hh = Household(tuple(args.own), args.income, args.urbrur)
    if hh.is_cold and (args.income is None or args.urbrur is None):
        print("no vehicles given, so --income and --urbrur are needed for the "
              "cold-start path", file=sys.stderr)
        return 2
    show(advisor, hh, args.n, args.clean_fuel_slots, args.diversity,
         label="your household")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
