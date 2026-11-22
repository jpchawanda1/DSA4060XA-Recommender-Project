"""
Project-wide configuration: paths, NHTS code maps, and modelling constants.

All NHTS value labels below are transcribed from the official codebook,
`data/raw/nhts2017/codebook_v1.2.pdf` (2017 NHTS Public Use Codebook v1.2,
August 2020). Nothing here is guessed.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_CLEANED = PROJECT_ROOT / "data" / "cleaned"
IMAGES = PROJECT_ROOT / "images"
DOCS = PROJECT_ROOT / "docs"

NHTS_DIR = DATA_RAW / "nhts2017"
NHTS_VEHICLES = NHTS_DIR / "vehpub.csv"
NHTS_HOUSEHOLDS = NHTS_DIR / "hhpub.csv"
NHTS_MAKE_CODES = NHTS_DIR / "nhts_make_codes.csv"
NHTS_MODEL_CODES = NHTS_DIR / "nhts_model_codes.csv"

CARSCOM_PARQUET = DATA_RAW / "carscom" / "usa_used_cars_carscom_1_6m.parquet"
OPINRANK_DIR = DATA_RAW / "opinrank" / "cars"

# Cleaned outputs produced by notebook 01
CLEAN_VEHICLES = DATA_CLEANED / "vehicles_clean.parquet"
CLEAN_INTERACTIONS = DATA_CLEANED / "interactions.parquet"
CLEAN_ITEMS = DATA_CLEANED / "items.parquet"
CLEAN_USERS = DATA_CLEANED / "users.parquet"
CLEAN_AUDIT = DATA_CLEANED / "cleaning_audit.csv"

for _d in (DATA_CLEANED, IMAGES, DOCS):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# NHTS missing-data sentinel codes
# --------------------------------------------------------------------------
# NHTS encodes non-response as negative integers rather than blanks. Treating
# these as real numbers (e.g. averaging ANNMILES = -9) is the single most
# common error when working with this survey.

MISSING_CODES = {
    -1: "Appropriate skip",
    -7: "I prefer not to answer",
    -8: "I don't know",
    -9: "Not ascertained",
    -88: "I don't know (3-digit field)",
    -77: "I prefer not to answer (3-digit field)",
}

# MODEL is masked with this literal string when make+model could re-identify
# a household. It is disclosure control, not a data error.
SUPPRESSED_MODEL = "XXXXX"

# --------------------------------------------------------------------------
# Value labels (codebook v1.2)
# --------------------------------------------------------------------------

VEHTYPE_LABELS = {
    "01": "Automobile/Car/Station Wagon",
    "02": "Van (Mini/Cargo/Passenger)",
    "03": "SUV",
    "04": "Pickup Truck",
    "05": "Other Truck",
    "06": "RV (Recreational Vehicle)",
    "07": "Motorcycle/Motorbike",
    "97": "Something Else",
}

# Body types that count as a "car" for a consumer vehicle recommender.
# Excludes other trucks (05), RVs (06) and motorcycles (07): these are not
# substitutable with passenger cars and would pollute the item catalogue.
CAR_VEHTYPES = ("01", "02", "03", "04")

# Short labels used as the body-type feature
BODY_TYPE_SHORT = {
    "01": "Car",
    "02": "Van",
    "03": "SUV",
    "04": "Pickup",
}

FUELTYPE_LABELS = {
    "01": "Gas",
    "02": "Diesel",
    "03": "Hybrid/Electric",
    "97": "Other",
}

HHFAMINC_LABELS = {
    "01": "Less than $10,000",
    "02": "$10,000 to $14,999",
    "03": "$15,000 to $24,999",
    "04": "$25,000 to $34,999",
    "05": "$35,000 to $49,999",
    "06": "$50,000 to $74,999",
    "07": "$75,000 to $99,999",
    "08": "$100,000 to $124,999",
    "09": "$125,000 to $149,999",
    "10": "$150,000 to $199,999",
    "11": "$200,000 or more",
}

# Bracket midpoints in USD, for a numeric "budget" feature.
# Top bracket is open-ended; $250k is a conventional stand-in and is flagged
# as an assumption in the report.
HHFAMINC_MIDPOINT = {
    "01": 5_000, "02": 12_500, "03": 20_000, "04": 30_000,
    "05": 42_500, "06": 62_500, "07": 87_500, "08": 112_500,
    "09": 137_500, "10": 175_000, "11": 250_000,
}

URBRUR_LABELS = {"01": "Urban", "02": "Rural"}

HOMEOWN_LABELS = {"01": "Own", "02": "Rent", "97": "Other"}

LIF_CYC_LABELS = {
    "01": "1 adult, no children",
    "02": "2+ adults, no children",
    "03": "1 adult, youngest child 0-5",
    "04": "2+ adults, youngest child 0-5",
    "05": "1 adult, youngest child 6-15",
    "06": "2+ adults, youngest child 6-15",
    "07": "1 adult, youngest child 16-21",
    "08": "2+ adults, youngest child 16-21",
    "09": "1 adult, retired, no children",
    "10": "2+ adults, retired, no children",
}

# --------------------------------------------------------------------------
# Modelling constants
# --------------------------------------------------------------------------

# Vehicle model years kept. Pre-1980 vehicles are a thin, unrepresentative
# tail of collectors' cars; 2017 is the survey year.
MIN_VEHYEAR = 1980
MAX_VEHYEAR = 2017

# Item granularity. Chosen in notebook 01 from a measured comparison of five
# candidates (see docs/DATA_FINDINGS.md section 2.5 and notebook 01).
#   make+model            -> 442 items  (below the brief's 500-item minimum)
#   make+model+fuel       -> 780 items  <-- CHOSEN
#   make+model+era(5yr)   -> 2,093 items (median 27 interactions/item)
#   make+model+year       -> 7,417 items (median 9 interactions/item)
# Fuel class is one of Project 37's four named signals, and a hybrid and a
# petrol version of the same nameplate are genuinely different products, so
# the split is substantive rather than a device to clear the threshold.
ITEM_GRANULARITY = ("nameplate", "fuel_type")

# Reproducibility
RANDOM_SEED = 42

# Top-N length used throughout
TOP_K = 10
K_VALUES = (5, 10, 20)
