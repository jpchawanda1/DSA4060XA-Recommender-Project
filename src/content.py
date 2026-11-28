"""
Content-based filtering (week 3).

The model builds one vector per vehicle out of its attributes, averages the
vectors of the vehicles a household already owns into a *taste profile*, and
ranks the catalogue by cosine similarity to that profile. It is the first of
the brief's two required personalised approaches, and it is the one that maps
directly onto Project 37's four named signals: budget (`price_tier`), fuel
type, body type and usage.

Two encoding decisions matter enough to state here.

**Ordered features get a thermometer encoding, not a one-hot.** Price tier,
era, mileage band and fuel-economy band are ordered. With a one-hot,
"budget" and "lower-mid" are exactly as dissimilar as "budget" and
"premium", which is wrong: a household shopping at the bottom of the market
is closer to the next tier up than to a Porsche. Encoding level k as ones in
positions 0..k makes cosine similarity fall off with distance along the
scale, which is the behaviour the feature is supposed to have.

**Every block is row-normalised before weighting.** Without it, `make` (47
columns) would dominate `fuel_type` (4 columns) purely by width, and the
model would quietly become a brand-loyalty recommender. After normalising,
each block contributes exactly its declared weight - so the weights in
`DEFAULT_BLOCK_WEIGHTS` are the model's real priorities, readable at a
glance and tunable on the validation split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from . import config as C
from .scoring import ScoreRecommender

# --------------------------------------------------------------------------
# Feature blocks
# --------------------------------------------------------------------------

# Nominal: no order, plain one-hot.
NOMINAL_BLOCKS = ("make", "body_type", "body_style", "fuel_type")

# Ordered: thermometer-encoded, so adjacent levels stay similar.
ORDINAL_BLOCKS = ("price_tier", "era", "usage_band", "mpg_band", "awd_band")

# Starting weights. The four signals Project 37 names - budget, fuel, body,
# usage - are weighted 1.0; the two attributes that refine them (the finer
# cars.com body style, fuel economy) are weighted 0.5; `make` is 0.75,
# because brand loyalty is real but a recommender that only ever suggests
# another Toyota is not useful. Era is 0.5: a 2017 household shopping for a
# newer vehicle should not be pushed towards 1990s nameplates, but vintage is
# not a preference either. Tuned on validation in notebook 05.
DEFAULT_BLOCK_WEIGHTS = {
    "make": 0.75,
    "body_type": 1.0,
    "body_style": 0.5,
    "fuel_type": 1.0,
    "price_tier": 1.0,
    "era": 0.5,
    "usage_band": 0.5,
    "mpg_band": 0.5,
    "awd_band": 0.5,
}


def add_derived_bands(features: pd.DataFrame) -> pd.DataFrame:
    """Band the two remaining numeric cars.com columns so they can be encoded."""
    df = features.copy()
    df["mpg_band"] = pd.qcut(
        df["mpg_combined"].rank(method="first"), q=4,
        labels=["thirsty", "average-mpg", "efficient", "very-efficient"],
    )
    df["awd_band"] = pd.cut(
        df["awd_share"], bins=[-0.01, 0.1, 0.6, 1.01],
        labels=["2WD", "mixed-drive", "AWD/4WD"],
    )
    return df


def _one_hot(values: pd.Series, name: str) -> tuple[np.ndarray, list[str]]:
    cats = pd.Index(sorted(values.astype(str).unique()))
    mat = np.zeros((len(values), len(cats)), dtype=np.float32)
    mat[np.arange(len(values)), cats.get_indexer(values.astype(str))] = 1.0
    return mat, [f"{name}={c}" for c in cats]


def _thermometer(values: pd.Series, name: str) -> tuple[np.ndarray, list[str]]:
    """Level k -> ones in columns 0..k. Needs an ordered categorical."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        levels = list(values.cat.categories)          # the binning order
    else:
        levels = sorted(values.dropna().astype(str).unique())
    codes = pd.Categorical(values, categories=levels, ordered=True).codes
    mat = np.zeros((len(values), len(levels)), dtype=np.float32)
    for row, k in enumerate(codes):
        if k >= 0:
            mat[row, : k + 1] = 1.0
        else:  # missing level: sit in the middle rather than at an extreme
            mat[row, : max(len(levels) // 2, 1)] = 0.5
    return mat, [f"{name}<={lv}" for lv in levels]


def _row_normalise(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return mat / norm


def build_feature_matrix(features: pd.DataFrame,
                         weights: dict | None = None,
                         nominal=NOMINAL_BLOCKS,
                         ordinal=ORDINAL_BLOCKS):
    """
    Encode the enriched catalogue into one unit-length vector per item.

    Returns (matrix, feature_names, block_slices). `block_slices` keeps the
    column range of each block so `explain` can attribute a score back to
    "body type" or "price tier" rather than to column 37.
    """
    weights = {**DEFAULT_BLOCK_WEIGHTS, **(weights or {})}
    blocks, names, slices = [], [], {}
    cursor = 0

    for col in list(nominal) + list(ordinal):
        if col not in features.columns:
            continue
        w = float(weights.get(col, 1.0))
        if w == 0:
            continue
        if col in nominal:
            mat, cols = _one_hot(features[col], col)
        else:
            mat, cols = _thermometer(features[col], col)
        mat = _row_normalise(mat) * w
        blocks.append(mat)
        names.extend(cols)
        slices[col] = slice(cursor, cursor + mat.shape[1])
        cursor += mat.shape[1]

    matrix = _row_normalise(np.hstack(blocks).astype(np.float32))
    return matrix, names, slices


# --------------------------------------------------------------------------
# The recommender
# --------------------------------------------------------------------------

class ContentBasedRecommender(ScoreRecommender):
    """
    Cosine similarity between a household's taste profile and every vehicle.

    `profile_weighting` controls how the owned vehicles are combined:

      equal    - plain mean. Every owned vehicle says the same amount.
      idf      - weight by log(n_users / n_owners), so owning a Prius shapes
                 the profile more than owning an F-150. Ownership of a very
                 common vehicle is weak evidence of taste: half the country
                 owns one.
      recency  - weight by model year, so the household's newest vehicle
                 counts most. NHTS has no purchase dates, but the newest
                 vehicle is the closest thing to the most recent decision.
    """

    def __init__(self, item_features: np.ndarray, item_ids: np.ndarray,
                 feature_names: list[str] | None = None,
                 block_slices: dict | None = None,
                 profile_weighting: str = "equal"):
        self.item_features = np.asarray(item_features, dtype=np.float32)
        self.item_ids = np.asarray(item_ids)
        self.feature_names = feature_names or []
        self.block_slices = block_slices or {}
        self.profile_weighting = profile_weighting

    # ------------------------------------------------------------------ fit

    def fit(self, train: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "ContentBasedRecommender":
        idx = {it: j for j, it in enumerate(self.item_ids)}
        df = train[train[item_col].isin(idx)].copy()

        if self.profile_weighting == "idf":
            n_users = df[user_col].nunique()
            owners = df.groupby(item_col)[user_col].nunique()
            w = np.log(n_users / owners.clip(lower=1)).clip(lower=0.0)
            df["w"] = df[item_col].map(w).fillna(0.0)
        elif self.profile_weighting == "recency":
            # linear in model year over the kept range, floored at 0.25 so an
            # old vehicle still contributes something
            yr = df["newest_year"].fillna(C.MIN_VEHYEAR)
            df["w"] = (0.25 + 0.75 * (yr - C.MIN_VEHYEAR)
                       / (C.MAX_VEHYEAR - C.MIN_VEHYEAR)).clip(0.25, 1.0)
        else:
            df["w"] = 1.0

        self.user_ids_ = np.sort(df[user_col].unique())
        self.user_index_ = {u: i for i, u in enumerate(self.user_ids_)}
        rows = df[user_col].map(self.user_index_).to_numpy()
        cols = df[item_col].map(idx).to_numpy()
        weights = sparse.csr_matrix(
            (df["w"].to_numpy(dtype=np.float32), (rows, cols)),
            shape=(len(self.user_ids_), len(self.item_ids)), dtype=np.float32,
        )
        profiles = np.asarray(weights @ self.item_features, dtype=np.float32)
        self.profiles_ = _row_normalise(profiles)
        self.seen_ = df.groupby(user_col)[item_col].apply(set).to_dict()

        # fallback for households with no usable training row: the catalogue
        # centroid, which ranks by average typicality rather than guessing
        self.mean_profile_ = _row_normalise(
            self.item_features.mean(axis=0, keepdims=True)
        )[0]
        return self

    # -------------------------------------------------------------- scoring

    def _profile_rows(self, user_ids) -> np.ndarray:
        out = np.empty((len(user_ids), self.item_features.shape[1]), dtype=np.float32)
        for row, u in enumerate(user_ids):
            i = self.user_index_.get(u)
            out[row] = self.mean_profile_ if i is None else self.profiles_[i]
        return out

    def _score_block(self, user_ids) -> np.ndarray:
        # both sides are unit-length, so the dot product *is* cosine
        return self._profile_rows(user_ids) @ self.item_features.T

    # ---------------------------------------------------------- explanation

    def explain(self, user_id, item_id, top_blocks: int = 3) -> str:
        """
        Why this vehicle, in the household's own terms.

        Cosine between a profile and an item is a sum of per-feature
        products, so it decomposes exactly: the contribution of a block is
        the sum of its columns' products. No surrogate model is needed - this
        is the score itself, broken apart.
        """
        j = {it: k for k, it in enumerate(self.item_ids)}.get(item_id)
        if j is None or not self.block_slices:
            return ""
        i = self.user_index_.get(user_id)
        profile = self.mean_profile_ if i is None else self.profiles_[i]
        item = self.item_features[j]

        contrib = {
            name: float(np.dot(profile[sl], item[sl]))
            for name, sl in self.block_slices.items()
        }
        total = sum(contrib.values()) or 1.0
        best = sorted(contrib.items(), key=lambda kv: -kv[1])[:top_blocks]

        parts = []
        for name, value in best:
            if value <= 0:
                continue
            sl = self.block_slices[name]
            # An ordered block is thermometer-encoded: level k is ones in
            # positions 0..k. `argmax` therefore returns position 0 for every
            # item and would label a premium vehicle "budget". The number of
            # non-zero positions is the level.
            if name in ORDINAL_BLOCKS:
                k = max(int((item[sl] > 0).sum()) - 1, 0)
            else:
                k = int(np.argmax(item[sl]))
            label = self.feature_names[sl.start + k] if self.feature_names else name
            level = label.split("=")[-1].split("<=")[-1]
            parts.append(f"{name.replace('_', ' ')} ({level}, {100 * value / total:.0f}% of the match)")
        return "matches your fleet on " + "; ".join(parts) if parts else ""

    def profile_table(self, user_id, top: int = 8) -> pd.DataFrame:
        """The household's strongest profile features, for the notebook."""
        i = self.user_index_.get(user_id)
        profile = self.mean_profile_ if i is None else self.profiles_[i]
        order = np.argsort(-profile)[:top]
        return pd.DataFrame({
            "feature": [self.feature_names[k] for k in order],
            "weight": profile[order].round(3),
        })


class SegmentCentroidRecommender(ScoreRecommender):
    """
    Cold-start content model: rank by similarity to the average vehicle owned
    by *households like this one*, using no ownership history at all.

    The segment is an interaction of household attributes (income bracket x
    urban/rural by default). The profile is the mean content vector of the
    vehicles owned by that segment in training, so a household that has just
    moved in and owns nothing can still be served.

    This is the honest cold-start option, and week 4 measures it against the
    warm models rather than assuming it is adequate. It is also the model to
    watch for the fairness problem noted in the README: a profile built from
    an income segment recommends to a household what its income group already
    owns, which can entrench rather than widen choice.
    """

    def __init__(self, item_features: np.ndarray, item_ids: np.ndarray,
                 segment_cols=("income_code", "urbrur"), min_segment: int = 50):
        self.item_features = np.asarray(item_features, dtype=np.float32)
        self.item_ids = np.asarray(item_ids)
        self.segment_cols = tuple(segment_cols)
        self.min_segment = min_segment

    def fit(self, train: pd.DataFrame, user_profiles: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "SegmentCentroidRecommender":
        idx = {it: j for j, it in enumerate(self.item_ids)}
        prof = user_profiles[[user_col, *self.segment_cols]].dropna()
        key = prof[list(self.segment_cols)].astype(str).agg(" | ".join, axis=1)
        self.user_segment_ = dict(zip(prof[user_col], key))

        df = train[train[item_col].isin(idx)].copy()
        df["segment"] = df[user_col].map(self.user_segment_)
        self.centroids_ = {}
        for seg, g in df.dropna(subset=["segment"]).groupby("segment"):
            if g[user_col].nunique() < self.min_segment:
                continue
            rows = g[item_col].map(idx).to_numpy()
            self.centroids_[seg] = _row_normalise(
                self.item_features[rows].mean(axis=0, keepdims=True)
            )[0]
        all_rows = df[item_col].map(idx).to_numpy()
        self.global_centroid_ = _row_normalise(
            self.item_features[all_rows].mean(axis=0, keepdims=True)
        )[0]
        self.seen_ = df.groupby(user_col)[item_col].apply(set).to_dict()
        return self

    def _score_block(self, user_ids) -> np.ndarray:
        prof = np.vstack([
            self.centroids_.get(self.user_segment_.get(u), self.global_centroid_)
            for u in user_ids
        ])
        return prof @ self.item_features.T
