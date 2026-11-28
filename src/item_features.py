"""
Item content features (week 3).

The NHTS vehicle file describes an item with four attributes: make, model,
body type and fuel type. That is enough to tell a pickup from a hatchback,
but not enough to tell a $20,000 nameplate from a $90,000 one - and *budget*
is the first signal Project 37 names. So the catalogue is enriched from the
1.6M-listing cars.com scrape, which contributes three things NHTS does not
have: a price position, a finer body style, and fuel economy.

Three honesty constraints shape how that is done.

1. **The listings are a 2026 market snapshot, not 2017 transaction prices.**
   99.7% of listings are model-year 2000 or later and the median is 2026, so
   a raw median price per nameplate would mostly measure *whether the
   nameplate is still sold new*, not how expensive it is. Instead each
   listing is divided by the median price of all listings of the same model
   year, and the item's `price_index` is the median of those ratios. A
   price index of 1.8 means "this nameplate sells for 1.8x what a typical
   vehicle of its age sells for" - a vintage-free statement of price
   position, which is what the recommender actually needs.

2. **The match is reported, never assumed.** `price_source` records how each
   item got its number: an exact normalised make+model match, a curated
   crosswalk entry, a make-level median, or a body-type fallback. Notebook
   04 prints the distribution before using the feature.

3. **Lineage matches are deliberate and declared.** NHTS codes the whole
   Ford pickup line as "F-Series pickup"; cars.com lists F-150, F-250,
   F-350. CARSCOM_MODEL_MAP maps NHTS's historical label to the volume
   nameplate of that line. Every entry is a judgement, so every entry is
   written out below rather than produced by fuzzy string matching, which
   silently matched "BMW 750cc and over" (a miscoded motorcycle) to a car.

OpinRank owner reviews are loaded separately by `load_review_text`. They
cover 51% of items and 70% of ownership, so they are *not* used in the main
content feature matrix - a feature block present for only half the catalogue
would make cosine similarities between items incomparable. They are used for
the text ablation in notebook 04 and for owner-language explanations.
"""

from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from . import config as C

# --------------------------------------------------------------------------
# NHTS -> cars.com crosswalk
# --------------------------------------------------------------------------

# NHTS make labels carry historical baggage ("Nissan/Datsun") and cars.com
# uses its own casing ("INFINITI"). Normalisation removes case and
# punctuation, so only genuine name differences need an entry here.
CARSCOM_MAKE_MAP = {
    "Chrysler/Daimler Chrysler": "Chrysler",
    "Nissan/Datsun": "Nissan",
    "Jeep (Includes Willys/Kaiser-Jeep)": "Jeep",
    "Mercedes Benz": "Mercedes-Benz",
    "KIA": "Kia",
    "Fiat": "FIAT",
}

# (NHTS make, NHTS model) -> (cars.com make, cars.com model | None).
# None means "use this make's median": the nameplate itself is not in the
# listings, but the make still carries price information.
#
# Entries exist for two reasons:
#   * NHTS uses a line label where cars.com uses a nameplate
#     (F-Series pickup -> F-150, 3-series -> 330);
#   * NHTS puts a sub-brand under its parent make
#     (Toyota/Scion xB -> Scion xB, Other Import/Mini-Cooper -> MINI Cooper).
# Ordered by the number of owning households affected.
CARSCOM_MODEL_MAP = {
    # full-size pickup lines: NHTS keeps one code for the whole line
    ("Ford", "F-Series pickup"): ("Ford", "F-150"),
    ("Chevrolet", "C, K, R, V-Series pickup/Silverado"): ("Chevrolet", "Silverado 1500"),
    ("Dodge", "Ram Pickup"): ("Dodge", "Ram 1500"),
    ("GMC", "C, K, R, V-series pickup/Sierra"): ("GMC", "Sierra 1500"),
    ("Dodge", "D, W-Series pickup"): ("Dodge", "Ram 1500"),
    ("Toyota", "Pickup"): ("Toyota", "Tacoma"),
    ("Nissan/Datsun", "Datsun/Nissan Pickup (1955-1997)"): ("Nissan", "Frontier"),
    # German nameplates coded by series number
    ("BMW", "3-series"): ("BMW", "330"),
    ("BMW", "5-series"): ("BMW", "530"),
    ("BMW", "7-series"): ("BMW", "740"),
    ("BMW", "6-series"): ("BMW", "650"),
    ("BMW", "4-Series"): ("BMW", "430"),
    ("BMW", "1-Series"): ("BMW", "128"),
    ("BMW", "2-Series"): ("BMW", "230"),
    ("Mercedes Benz", "M/ML Class"): ("Mercedes-Benz", "M-Class"),
    ("Mercedes Benz", "200/220/230/240/ 250/260/280/300/ 320/420"): ("Mercedes-Benz", "E-Class"),
    ("Mercedes Benz", "300"): ("Mercedes-Benz", "E-Class"),
    ("Mercedes Benz", "SLK"): ("Mercedes-Benz", "SLK-Class"),
    ("Mercedes Benz", "CLK"): ("Mercedes-Benz", "CLK-Class"),
    ("Mercedes Benz", "190/C Class"): ("Mercedes-Benz", "C-Class"),
    ("Volvo", "70 Series (1998-2013)"): ("Volvo", "V70"),
    ("Volvo", "60 Series"): ("Volvo", "S60"),
    ("Volvo", "80 Series"): ("Volvo", "S80"),
    ("Volvo", "40 Series"): ("Volvo", "S40"),
    # minivans and vans
    ("Chrysler/Daimler Chrysler", "Town and Country"): ("Chrysler", "Town & Country"),
    ("Ford", "E-Series Van/Econoline"): ("Ford", "E250"),
    ("Chevrolet", "G-series van"): ("Chevrolet", "Express 2500"),
    ("GMC", "G-series van/Savana"): ("GMC", "Savana 2500"),
    ("Dodge", "B-Series Van/fRam Van/Ram Wagon"): ("Dodge", "Ram Van"),
    ("Dodge", "Ram C/V"): ("Dodge", "Ram Van"),
    ("Plymouth", "Voyager (minivan)"): ("Chrysler", "Voyager"),
    # sub-brands filed under a parent make in NHTS
    ("Toyota", "Scion xA"): ("Scion", "xA"),
    ("Toyota", "Scion xB (2004-2011)"): ("Scion", "xB"),
    ("Toyota", "Scion xB (2012 on)"): ("Scion", "xB"),
    ("Toyota", "Scion tC (2005-2011)"): ("Scion", "tC"),
    ("Toyota", "Scion tC (2012 on)"): ("Scion", "tC"),
    ("Toyota", "Scion xD"): ("Scion", "xD"),
    ("Toyota", "Scion iQ"): ("Scion", "iQ"),
    ("Toyota", "Scion FR-S"): ("Scion", "FR-S"),
    ("Other Import", "Mini-Cooper"): ("MINI", "Cooper"),
    ("BMW", "Mini-Cooper"): ("MINI", "Cooper"),
    ("Other Domestic", "Tesla"): ("Tesla", None),
    ("AM General", "Hummer H3"): ("Hummer", "H3"),
    # renamed or superseded nameplates
    ("Toyota", "Solara"): ("Toyota", "Camry Solara"),
    ("Mazda", "Miata/MX-5"): ("Mazda", "MX-5 Miata"),
    ("Mazda", "323/GLC/Protégé/ Protégé 5"): ("Mazda", "Protege"),
    ("Ford", "C-Max"): ("Ford", "C-Max Hybrid"),
    ("Ford", "Bronco-full-size (1978 on)"): ("Ford", "Bronco"),
    ("Chevrolet", "Captiva"): ("Chevrolet", "Captiva Sport"),
    ("Saturn", "LS"): ("Saturn", "L"),
    ("Isuzu", "Trooper/Trooper II"): ("Isuzu", None),
    ("Lexus", "LX450/470/570"): ("Lexus", "LX 570"),
    ("Lexus", "NX"): ("Lexus", "NX 300"),
    ("Nissan/Datsun", "Z-car, ZX"): ("Nissan", "Z"),
    ("Oldsmobile", "Delta 88/LSS"): ("Oldsmobile", None),
    ("Suzuki", "Grand Vitara/XL7"): ("Suzuki", "Grand Vitara"),
}

# NHTS model strings that cannot be matched to any nameplate, because they
# are not nameplates: catch-all codes, weight classes and body descriptions.
# Listed so the fallback is a decision rather than an accident.
UNIDENTIFIABLE_PATTERNS = (
    "unknown", "other (", "medium/heavy", "van derivative", "van-based",
    "motorcycle", "cc or greater", "cc and over", "0-50cc", "125-349cc",
    "350-449cc", "450-749cc", "motor home", "- cbe",
)


def normalise(s) -> str:
    """Lowercase, drop parentheticals and punctuation. 'MX-5 Miata' -> 'mx5miata'."""
    s = re.sub(r"\(.*?\)", " ", str(s).lower())
    return re.sub(r"[^a-z0-9]+", "", s)


def model_aliases(model: str) -> list[str]:
    """
    Candidate nameplates for one NHTS model string.

    NHTS packs alternatives into a single label ("Aveo/Aveo 5",
    "Golf/Cabriolet/Cabrio/GTI/GLI"), so the string is split on '/' and ','
    and each piece is tried in turn, longest-first form before first-token
    form. No substring matching: it produced wrong matches on short codes.
    """
    stripped = re.sub(r"\(.*?\)", " ", str(model))
    out = [stripped.strip()]
    for piece in re.split(r"[/,]", stripped):
        piece = piece.strip()
        if piece:
            out.append(piece)
            tokens = piece.split()
            if len(tokens) > 1:
                out.append(tokens[0])
    seen, res = set(), []
    for cand in out:
        key = normalise(cand)
        if key and key not in seen:
            seen.add(key)
            res.append(cand)
    return res


def _parse_mpg(s: pd.Series) -> pd.Series:
    """'23-30' (city-highway) -> 26.5. Blank or malformed -> NaN."""
    parts = s.astype(str).str.extract(r"^(\d{1,3})-(\d{1,3})$")
    return parts.astype(float).mean(axis=1)


# cars.com writes the fuel field a dozen ways; NHTS has four classes. The
# item key is make+model+fuel, so the enrichment is matched on fuel too -
# otherwise a Prius and a Camry Hybrid would inherit petrol fuel economy.
CARSCOM_FUEL_CLASS = {
    "gasoline": "Gas", "gas": "Gas", "regular gasoline": "Gas",
    "premium gasoline": "Gas", "e85 flex fuel": "Gas", "flexible fuel": "Gas",
    "diesel": "Diesel",
    "hybrid": "Hybrid/Electric", "electric": "Hybrid/Electric",
    "plug-in hybrid": "Hybrid/Electric",
}


# --------------------------------------------------------------------------
# Price index from the cars.com listings
# --------------------------------------------------------------------------

# Listings of model year 2018 or earlier are the vintages a 2017 NHTS
# household could actually own. Summaries are built twice - once on that
# subset, once on everything - because the subset is more faithful but
# thinner: restricting to it alone would drop a third of the matchable
# nameplates, and it matters most for fuel economy. The 2026 Camry is sold
# only as a hybrid, so its all-years median mpg is 46; the vintage median is
# 30, which is what a household owning a 2010 Camry has.
VINTAGE_MAX_YEAR = C.MAX_VEHYEAR + 1

SUMMARY_LEVELS = (
    ("fuel_vintage", ("mk", "md", "fuel_class"), True, True),
    ("model_vintage", ("mk", "md"), False, True),
    ("fuel_all", ("mk", "md", "fuel_class"), True, False),
    ("model_all", ("mk", "md"), False, False),
)


def load_carscom_summary(path=C.CARSCOM_PARQUET,
                         min_listings: int = 5) -> dict[str, pd.DataFrame]:
    """
    Reduce 1.6M listings to the five summaries the matcher looks through.

    `price_index` is the median of each listing's price divided by the median
    price of all listings of the same model year, so it measures price
    position rather than vintage. Listings under $500 are dropped: 0.6% of
    rows have price 0, which is "call for price", not a free car.

    Returns {level_name: indexed DataFrame} for the four nameplate levels in
    `SUMMARY_LEVELS` plus `"make"`.
    """
    cols = ["make", "model", "year", "price_usd", "body_type", "drivetrain", "mpg", "fuel"]
    cc = pd.read_parquet(path, columns=cols)
    cc = cc[cc["price_usd"] > 500].copy()

    year_median = cc.groupby("year")["price_usd"].transform("median")
    cc["price_ratio"] = cc["price_usd"] / year_median
    cc["mpg_combined"] = _parse_mpg(cc["mpg"])
    cc["is_awd"] = cc["drivetrain"].str.contains(
        "All-wheel|Four-wheel|AWD|4WD", case=False, na=False
    )
    cc["mk"] = cc["make"].map(normalise)
    cc["md"] = cc["model"].map(normalise)
    cc["fuel_class"] = cc["fuel"].str.strip().str.lower().map(CARSCOM_FUEL_CLASS)

    def _modal(s: pd.Series):
        m = s[s.astype(str).str.len() > 0].dropna()
        return m.mode().iloc[0] if len(m) else np.nan

    aggs = dict(
        n_listings=("price_usd", "size"),
        price_index=("price_ratio", "median"),
        price_usd=("price_usd", "median"),
        mpg_combined=("mpg_combined", "median"),
        awd_share=("is_awd", "mean"),
        cc_body=("body_type", _modal),
    )

    vintage = cc[cc["year"] <= VINTAGE_MAX_YEAR]
    out: dict[str, pd.DataFrame] = {}
    for name, keys, needs_fuel, is_vintage in SUMMARY_LEVELS:
        frame = vintage if is_vintage else cc
        if needs_fuel:
            frame = frame.dropna(subset=["fuel_class"])
        g = frame.groupby(list(keys)).agg(**aggs).reset_index()
        out[name] = g[g["n_listings"] >= min_listings].set_index(list(keys))

    out["make"] = (
        cc.groupby("mk")
        .agg(**{k: v for k, v in aggs.items() if k != "cc_body"})
        .reset_index()
        .set_index("mk")
    )
    return out


def match_catalogue(items: pd.DataFrame,
                    summaries: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Attach cars.com price position, fuel economy, AWD share and body style
    to every NHTS item, recording how each match was made.

    `price_source` is how the nameplate was found:
      curated        - CARSCOM_MODEL_MAP entry (declared lineage or sub-brand)
      exact          - normalised make+model matched a listing group directly
      alias          - one of the '/'-separated alternatives matched
      make           - no nameplate match; make-level median used
      unidentifiable - the NHTS label is a catch-all code, not a nameplate
      none           - the make is absent from the listings entirely

    `match_level` is which summary supplied the numbers, in preference order
    fuel_vintage > model_vintage > fuel_all > model_all > make. So
    `fuel_specific` (the item's own fuel class) and `vintage` (model year
    <= 2018 listings only) are both recoverable from it, and notebook 04
    prints the distribution before the features are used.
    """
    keysets = {name: set(summaries[name].index) for name, _, _, _ in SUMMARY_LEVELS}
    by_make = summaries["make"]
    rows = []

    for r in items.itertuples():
        nhts_make, nhts_model = r.make, r.model
        cc_make = CARSCOM_MAKE_MAP.get(nhts_make, nhts_make)
        rec = {"item_id": r.item_id, "price_source": "none",
               "matched_to": None, "match_level": "none"}

        # Each candidate nameplate carries where it came from, so the match
        # source is recorded rather than inferred from loop position.
        #   curated - CARSCOM_MODEL_MAP
        #   exact   - the NHTS model string itself
        #   alias   - one of its '/'-separated alternatives
        aliases = model_aliases(nhts_model)
        named = [(aliases[0], "exact")] + [(a, "alias") for a in aliases[1:]]

        curated = CARSCOM_MODEL_MAP.get((nhts_make, nhts_model))
        if curated is not None:
            c_make, c_model = curated
            cc_make = c_make  # may be a make-level redirect, e.g. Tesla
            if c_model:
                named = [(c_model, "curated")] + named

        # cars.com sells the hybrid as a separate nameplate ("Camry Hybrid",
        # "Highlander Hybrid"), not as a fuel variant of the petrol model, so
        # a hybrid item is offered the suffixed name first. Without this the
        # Camry Hybrid inherits the petrol Camry's 30 mpg.
        candidates = [(n, src, False) for n, src in named]
        if r.fuel_type == "Hybrid/Electric":
            candidates = [(f"{n} Hybrid", src, True) for n, src in named] + candidates

        name_key, hybrid_nameplate = None, False
        for cand, source, is_hybrid_name in candidates:
            probe = (normalise(cc_make), normalise(cand))
            if probe in keysets["model_all"]:
                name_key, hybrid_nameplate = probe, is_hybrid_name
                rec["price_source"] = source
                rec["matched_to"] = f"{cc_make} {cand}"
                break

        stats = None
        rec["hybrid_nameplate"] = hybrid_nameplate
        if name_key is not None:
            for name, keys, needs_fuel, _ in SUMMARY_LEVELS:
                probe = name_key + (r.fuel_type,) if needs_fuel else name_key
                if probe in keysets[name]:
                    stats = summaries[name].loc[probe]
                    rec["match_level"] = name
                    if needs_fuel:
                        rec["matched_to"] = f"{rec['matched_to']} [{r.fuel_type}]"
                    break

        if stats is None:
            low = str(nhts_model).lower()
            mk = normalise(cc_make)
            if any(p in low for p in UNIDENTIFIABLE_PATTERNS):
                rec["price_source"] = "unidentifiable"
            elif mk in by_make.index:
                rec["price_source"] = "make"
            if mk in by_make.index:
                stats = by_make.loc[mk]
                rec["match_level"] = "make"
                note = "label not a nameplate" if rec["price_source"] == "unidentifiable" else "make median"
                rec["matched_to"] = f"{cc_make} ({note})"

        if stats is not None:
            rec.update(
                price_index=float(stats["price_index"]),
                price_usd=float(stats["price_usd"]),
                mpg_combined=float(stats["mpg_combined"]) if pd.notna(stats["mpg_combined"]) else np.nan,
                awd_share=float(stats["awd_share"]),
                cc_body=stats["cc_body"] if "cc_body" in stats.index else np.nan,
                n_listings=int(stats["n_listings"]),
            )
        rows.append(rec)

    out = pd.DataFrame(rows)
    # Fuel-specific either because the listing group was filtered to the
    # item's fuel class, or because the hybrid is its own cars.com nameplate.
    out["fuel_specific"] = (out["match_level"].str.startswith("fuel")
                            | out["hybrid_nameplate"])
    out["vintage_priced"] = out["match_level"].str.endswith("vintage")
    return items.merge(out.drop(columns=["hybrid_nameplate"]), on="item_id", how="left")


def match_report(enriched: pd.DataFrame) -> pd.DataFrame:
    """Match quality by source, weighted both by item and by household."""
    tot_hh = enriched["n_households"].sum()
    g = enriched.groupby("price_source").agg(
        items=("item_id", "size"),
        households=("n_households", "sum"),
        median_listings=("n_listings", "median"),
        fuel_specific=("fuel_specific", "sum"),
        vintage_priced=("vintage_priced", "sum"),
    )
    g["pct_items"] = (100 * g["items"] / len(enriched)).round(1)
    g["pct_households"] = (100 * g["households"] / tot_hh).round(1)
    order = ["exact", "alias", "curated", "make", "unidentifiable", "none"]
    g = g.reindex([o for o in order if o in g.index])
    return g.reset_index()[
        ["price_source", "items", "pct_items", "households", "pct_households",
         "median_listings", "fuel_specific", "vintage_priced"]
    ]

def finalise_features(enriched: pd.DataFrame) -> pd.DataFrame:
    """
    Fill what is still missing, then derive the banded features.

    Anything with no cars.com evidence at all takes the median of its own
    body type - the weakest defensible guess - and keeps `price_source` so
    the imputation stays visible downstream.
    """
    df = enriched.copy()
    for col in ("price_index", "price_usd", "mpg_combined", "awd_share"):
        df[col] = df[col].fillna(df.groupby("body_type")[col].transform("median"))
        df[col] = df[col].fillna(df[col].median())

    # Price tiers from the whole catalogue's distribution, labelled so the
    # recommender's explanations can name them.
    df["price_tier"] = pd.qcut(
        df["price_index"], q=5,
        labels=["budget", "lower-mid", "mid", "upper-mid", "premium"],
    )
    df["era"] = pd.cut(
        df["median_year"],
        bins=[0, 1994, 2004, 2010, 2018],
        labels=["pre-1995", "1995-2004", "2005-2010", "2011-2017"],
    )
    df["usage_band"] = pd.qcut(
        df["median_annual_miles"], q=3, labels=["low-mileage", "medium-mileage", "high-mileage"]
    )
    # The finer cars.com body style (Sedan / Hatchback / Coupe / Minivan ...)
    # is left as "unspecified" where no nameplate matched, rather than being
    # back-filled from the 4-class NHTS body type. Guessing "Sedan" for every
    # unmatched "Car" would invent a distinction the data does not support;
    # the NHTS body type is a separate, complete feature block anyway.
    style = df["cc_body"].astype("object")
    df["body_style"] = style.where(style.astype(str).str.len() > 0).fillna("unspecified")
    return df


# --------------------------------------------------------------------------
# OpinRank review text
# --------------------------------------------------------------------------

def load_review_text(items: pd.DataFrame,
                     opinrank_dir=C.OPINRANK_DIR,
                     max_chars: int = 40_000) -> pd.DataFrame:
    """
    One concatenated owner-review document per item, where OpinRank has one.

    OpinRank files are named `<year>_<make>_<model>`, one review per block of
    blank-line-separated text, for model years 2007-2009 only. Reviews for
    the same nameplate across the three years are concatenated and truncated
    to `max_chars`, which keeps TF-IDF from being dominated by the handful of
    nameplates with thousands of reviews.
    """
    docs: dict[tuple[str, str], list[str]] = {}
    if not os.path.isdir(opinrank_dir):
        return pd.DataFrame(columns=["item_id", "review_text", "n_review_chars"])

    for year_dir in sorted(os.listdir(opinrank_dir)):
        sub = os.path.join(opinrank_dir, year_dir)
        if not os.path.isdir(sub):
            continue
        for fname in sorted(os.listdir(sub)):
            m = re.match(r"\d{4}_(.+?)_(.+)$", fname)
            if not m:
                continue
            mk, md = m.group(1), m.group(2).replace("_", " ")
            with open(os.path.join(sub, fname), "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            docs.setdefault((normalise(mk), normalise(md)), []).append(text)

    merged = {k: " ".join(v)[:max_chars] for k, v in docs.items()}

    # OpinRank spells makes plainly; NHTS does not.
    make_fix = {
        "chryslerdaimlerchrysler": "chrysler",
        "nissandatsun": "nissan",
        "jeepincludeswillyskaiserjeep": "jeep",
        "mercedesbenz": "mercedesbenz",
        "otherimport": "mini",
    }

    rows = []
    for r in items.itertuples():
        mk = make_fix.get(normalise(r.make), normalise(r.make))
        doc = None
        for cand in model_aliases(r.model):
            doc = merged.get((mk, normalise(cand)))
            if doc:
                break
        if doc is None:
            curated = CARSCOM_MODEL_MAP.get((r.make, r.model))
            if curated and curated[1]:
                doc = merged.get((normalise(curated[0]), normalise(curated[1])))
        rows.append({
            "item_id": r.item_id,
            "review_text": doc or "",
            "n_review_chars": len(doc or ""),
        })
    return pd.DataFrame(rows)
