"""
Loading and decoding the 2017 NHTS vehicle and household files.

NHTS ships every categorical variable as a numeric code, so a raw read is
unusable: `MAKE` is "49", not "Toyota". This module reads the files as
strings (so that zero-padded codes such as "01" survive), joins the make and
model lookup tables extracted from the codebook, and attaches readable labels.
"""

from __future__ import annotations

import pandas as pd

from . import config as C

# Columns actually needed from the vehicle file. The file has 60+ columns;
# reading only these keeps memory and load time down.
VEHICLE_COLUMNS = [
    "HOUSEID",      # user identifier
    "VEHID",        # vehicle number within the household
    "MAKE",         # item: manufacturer code
    "MODEL",        # item: model code
    "VEHYEAR",      # item: model year
    "VEHTYPE",      # signal: body type
    "FUELTYPE",     # signal: fuel type
    "HYBRID",       # signal: hybrid flag
    "ANNMILES",     # signal: usage (self-reported annual miles)
    "BESTMILE",     # signal: usage (ORNL-imputed best annual mileage estimate)
    "OD_READ",      # signal: odometer reading
    "VEHOWNED",     # owned longer than a year
    "VEHOWNMO",     # months of ownership
    "HHFAMINC",     # signal: budget proxy (household income bracket)
    "HHVEHCNT",     # household vehicle count
    "HHSIZE",       # household size
    "DRVRCNT",      # number of drivers
    "WRKCOUNT",     # number of workers
    "NUMADLT",      # number of adults
    "LIF_CYC",      # household life-cycle class
    "HOMEOWN",      # own / rent
    "HHSTATE",      # state
    "URBRUR",       # urban / rural
    "CENSUS_D",     # census division
    "WTHHFIN",      # household survey weight
]


def load_make_codes() -> pd.DataFrame:
    """Make code -> manufacturer name (54 rows, parsed from the codebook)."""
    df = pd.read_csv(C.NHTS_MAKE_CODES, dtype=str)
    df["make_code"] = df["make_code"].str.strip().str.zfill(2)
    df["make_name"] = df["make_name"].str.strip()
    return df[["make_code", "make_name"]]


def load_model_codes() -> pd.DataFrame:
    """Model code -> model name (460 rows, parsed from the codebook)."""
    df = pd.read_csv(C.NHTS_MODEL_CODES, dtype=str)
    df["model_code"] = df["model_code"].str.strip()
    df["model_name"] = df["model_name"].str.strip()
    return df[["model_code", "model_name"]]


def load_vehicles_raw() -> pd.DataFrame:
    """
    Read the NHTS vehicle file with no cleaning at all.

    Everything is read as string so that codes keep their leading zeros
    ("01" must not become 1). Numeric conversion happens later, after the
    negative sentinel codes have been dealt with explicitly.
    """
    return pd.read_csv(
        C.NHTS_VEHICLES,
        usecols=VEHICLE_COLUMNS,
        dtype=str,
        low_memory=False,
    )


def decode_vehicles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach readable make, model, body-type, fuel-type and income labels.

    Adds, but does not filter or drop anything: deciding what to remove is
    the job of `cleaning.clean_vehicles`, so that the two steps can be
    audited separately.
    """
    out = df.copy()

    # Normalise the join keys. MAKE is a 2-digit zero-padded code; MODEL is a
    # 4-5 digit code whose leading digits repeat the make.
    out["make_code"] = out["MAKE"].str.strip().str.zfill(2)
    out["model_code"] = out["MODEL"].str.strip()

    out = out.merge(load_make_codes(), on="make_code", how="left")
    out = out.merge(load_model_codes(), on="model_code", how="left")

    # Categorical labels
    vt = out["VEHTYPE"].str.strip().str.zfill(2)
    out["vehtype_code"] = vt
    out["vehtype_label"] = vt.map(C.VEHTYPE_LABELS)
    out["body_type"] = vt.map(C.BODY_TYPE_SHORT)

    ft = out["FUELTYPE"].str.strip().str.zfill(2)
    out["fueltype_code"] = ft
    out["fuel_type"] = ft.map(C.FUELTYPE_LABELS)

    inc = out["HHFAMINC"].str.strip().str.zfill(2)
    out["income_code"] = inc
    out["income_bracket"] = inc.map(C.HHFAMINC_LABELS)
    out["income_midpoint"] = inc.map(C.HHFAMINC_MIDPOINT)

    out["urbrur_label"] = out["URBRUR"].str.strip().str.zfill(2).map(C.URBRUR_LABELS)
    out["homeown_label"] = out["HOMEOWN"].str.strip().str.zfill(2).map(C.HOMEOWN_LABELS)
    out["lifecycle_label"] = out["LIF_CYC"].str.strip().str.zfill(2).map(C.LIF_CYC_LABELS)

    # Nameplate: the human-readable car identity
    out["nameplate"] = out["make_name"].str.cat(out["model_name"], sep=" ", na_rep="")
    out.loc[out["make_name"].isna() | out["model_name"].isna(), "nameplate"] = pd.NA
    out["nameplate"] = out["nameplate"].str.strip()

    return out


def to_numeric_with_sentinels(s: pd.Series) -> pd.Series:
    """
    Convert an NHTS numeric column to float, mapping every negative sentinel
    code (-1, -7, -8, -9, ...) to NaN.

    This is the correct handling: NHTS uses negatives for non-response, so a
    naive `mean()` over the raw column silently mixes "didn't answer" into
    the arithmetic.
    """
    num = pd.to_numeric(s, errors="coerce")
    return num.where(num >= 0)


def load_vehicles() -> pd.DataFrame:
    """Convenience wrapper: read + decode, no filtering."""
    return decode_vehicles(load_vehicles_raw())


def load_households(columns: list[str] | None = None) -> pd.DataFrame:
    """
    Read the NHTS household file.

    Not required for the interaction matrix (the vehicle file already carries
    the household attributes the project uses) but useful for checking
    household-level totals and for the cold-start work in week 5.
    """
    return pd.read_csv(C.NHTS_HOUSEHOLDS, usecols=columns, dtype=str, low_memory=False)
