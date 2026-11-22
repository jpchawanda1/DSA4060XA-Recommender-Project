"""
Building the user-item interaction representation.

The interaction here is **vehicle ownership**: a household (user) owns a
vehicle of a given make/model/fuel class (item). It is implicit, binary and
unary - there is no rating and no observed negative. That shapes everything
downstream, so it is stated once here and respected throughout:

  * confidence is 1 for every observed pair (we do not weight by how much
    the household drives it - that measures use, not preference);
  * an absent pair is *unlabelled*, not disliked;
  * therefore ranking metrics apply, and MAE/RMSE do not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from . import config as C
from .cleaning import build_item_key


# --------------------------------------------------------------------------
# Interaction table
# --------------------------------------------------------------------------

def build_interactions(clean: pd.DataFrame,
                       granularity: tuple[str, ...] = C.ITEM_GRANULARITY) -> pd.DataFrame:
    """
    Collapse vehicle records to unique (user, item) pairs.

    A household owning two Camrys is still one interaction with the item
    "Toyota Camry [Gas]". `n_owned` keeps the multiplicity for the EDA, but
    the matrix itself is binary.
    """
    df = clean.copy()
    df["item_id"] = build_item_key(df, granularity)

    agg = (
        df.groupby(["HOUSEID", "item_id"])
        .agg(
            n_owned=("VEHID", "size"),
            newest_year=("vehyear", "max"),
            mean_annual_miles=("annual_miles", "mean"),
        )
        .reset_index()
        .rename(columns={"HOUSEID": "user_id"})
    )
    return agg


def build_item_catalogue(clean: pd.DataFrame,
                         granularity: tuple[str, ...] = C.ITEM_GRANULARITY) -> pd.DataFrame:
    """
    One row per item, with the content attributes used by the content-based
    model in week 3 and by the prototype's filters.

    Body type and make are taken as the modal value for the item, because an
    item key can in principle span more than one body type (e.g. a nameplate
    sold as both a wagon and an SUV).
    """
    df = clean.copy()
    df["item_id"] = build_item_key(df, granularity)

    def modal(s: pd.Series):
        m = s.dropna()
        return m.mode().iloc[0] if len(m) else np.nan

    cat = (
        df.groupby("item_id")
        .agg(
            make=("make_name", modal),
            model=("model_name", modal),
            nameplate=("nameplate", modal),
            body_type=("body_type", modal),
            fuel_type=("fuel_type", modal),
            n_records=("VEHID", "size"),
            n_households=("HOUSEID", "nunique"),
            median_year=("vehyear", "median"),
            min_year=("vehyear", "min"),
            max_year=("vehyear", "max"),
            median_annual_miles=("annual_miles", "median"),
            median_owner_income=("income_midpoint", "median"),
        )
        .reset_index()
    )
    return cat


def build_user_profiles(clean: pd.DataFrame) -> pd.DataFrame:
    """One row per household, with the attributes used for cold start."""
    df = clean.copy()

    def first(s: pd.Series):
        m = s.dropna()
        return m.iloc[0] if len(m) else np.nan

    prof = (
        df.groupby("HOUSEID")
        .agg(
            n_vehicles=("VEHID", "size"),
            income_code=("income_code", first),
            income_bracket=("income_bracket", first),
            income_midpoint=("income_midpoint", first),
            hhsize=("hhsize", first),
            drvrcnt=("drvrcnt", first),
            wrkcount=("wrkcount", first),
            numadlt=("numadlt", first),
            lifecycle=("lifecycle_label", first),
            homeown=("homeown_label", first),
            state=("HHSTATE", first),
            urbrur=("urbrur_label", first),
            census_div=("CENSUS_D", first),
            weight=("wthhfin", first),
            median_annual_miles=("annual_miles", "median"),
        )
        .reset_index()
        .rename(columns={"HOUSEID": "user_id"})
    )
    return prof


# --------------------------------------------------------------------------
# Sparse matrix
# --------------------------------------------------------------------------

@dataclass
class InteractionMatrix:
    """A binary CSR matrix plus the id <-> index mappings."""

    matrix: sparse.csr_matrix
    user_ids: np.ndarray          # index -> user_id
    item_ids: np.ndarray          # index -> item_id
    user_index: dict              # user_id -> index
    item_index: dict              # item_id -> index

    @property
    def n_users(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_items(self) -> int:
        return self.matrix.shape[1]

    @property
    def nnz(self) -> int:
        return int(self.matrix.nnz)

    @property
    def density(self) -> float:
        return self.nnz / (self.n_users * self.n_items)

    @property
    def sparsity(self) -> float:
        return 1.0 - self.density

    def user_items(self, user_id) -> list:
        """Item ids owned by a household."""
        i = self.user_index[user_id]
        return [self.item_ids[j] for j in self.matrix[i].indices]


def to_sparse(interactions: pd.DataFrame,
              user_col: str = "user_id",
              item_col: str = "item_id") -> InteractionMatrix:
    """Build a binary CSR user-item matrix from the interaction table."""
    users = np.sort(interactions[user_col].unique())
    items = np.sort(interactions[item_col].unique())
    u_idx = {u: i for i, u in enumerate(users)}
    i_idx = {it: j for j, it in enumerate(items)}

    rows = interactions[user_col].map(u_idx).to_numpy()
    cols = interactions[item_col].map(i_idx).to_numpy()
    data = np.ones(len(interactions), dtype=np.float32)

    m = sparse.csr_matrix(
        (data, (rows, cols)), shape=(len(users), len(items)), dtype=np.float32
    )
    m.data[:] = 1.0  # enforce binary even if duplicates slipped through
    return InteractionMatrix(m, users, items, u_idx, i_idx)


def sparsity_report(im: InteractionMatrix) -> pd.DataFrame:
    """Headline matrix statistics, formatted for the report."""
    per_user = np.asarray(im.matrix.sum(axis=1)).ravel()
    per_item = np.asarray(im.matrix.sum(axis=0)).ravel()
    return pd.DataFrame(
        [
            ("users (households)", f"{im.n_users:,}"),
            ("items (make+model+fuel)", f"{im.n_items:,}"),
            ("interactions (ownership records)", f"{im.nnz:,}"),
            ("matrix cells", f"{im.n_users * im.n_items:,}"),
            ("density", f"{100 * im.density:.4f}%"),
            ("sparsity", f"{100 * im.sparsity:.4f}%"),
            ("mean items per user", f"{per_user.mean():.2f}"),
            ("median items per user", f"{np.median(per_user):.0f}"),
            ("max items per user", f"{per_user.max():.0f}"),
            ("users with >=2 items", f"{(per_user >= 2).sum():,} ({100 * (per_user >= 2).mean():.1f}%)"),
            ("mean users per item", f"{per_item.mean():.1f}"),
            ("median users per item", f"{np.median(per_item):.0f}"),
            ("items with >=20 users", f"{(per_item >= 20).sum():,} ({100 * (per_item >= 20).mean():.1f}%)"),
            ("items with 1 user (long tail)", f"{(per_item == 1).sum():,}"),
        ],
        columns=["statistic", "value"],
    )


# --------------------------------------------------------------------------
# Train / test split
# --------------------------------------------------------------------------

def leave_one_out_split(interactions: pd.DataFrame,
                        seed: int = C.RANDOM_SEED,
                        user_col: str = "user_id",
                        item_col: str = "item_id") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold out one random owned item per multi-item household.

    Why leave-one-out rather than a random split: ownership has no
    timestamps, so a temporal split is impossible, and a global random split
    would leave many households with nothing in training. Households owning a
    single vehicle cannot contribute a test case without becoming cold-start,
    so they stay wholly in training.

    Returns (train, test); `test` has exactly one row per evaluable household.
    """
    rng = np.random.default_rng(seed)
    counts = interactions.groupby(user_col)[item_col].transform("size")
    eligible = interactions[counts >= 2]

    # pick one row index per eligible user
    picked = (
        eligible.groupby(user_col, sort=False)
        .apply(lambda g: g.index[rng.integers(len(g))], include_groups=False)
        .to_numpy()
    )
    test = interactions.loc[picked]
    train = interactions.drop(index=picked)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def split_report(train: pd.DataFrame, test: pd.DataFrame,
                 user_col: str = "user_id", item_col: str = "item_id") -> pd.DataFrame:
    """Summary of a split, including items that appear only in test."""
    train_items = set(train[item_col])
    unseen = (~test[item_col].isin(train_items)).sum()
    return pd.DataFrame(
        [
            ("train interactions", f"{len(train):,}"),
            ("test interactions (1 per user)", f"{len(test):,}"),
            ("train users", f"{train[user_col].nunique():,}"),
            ("test users (evaluable)", f"{test[user_col].nunique():,}"),
            ("train items", f"{train[item_col].nunique():,}"),
            ("test items unseen in train", f"{unseen:,} ({100 * unseen / len(test):.2f}%)"),
        ],
        columns=["statistic", "value"],
    )
