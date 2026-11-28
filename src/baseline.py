"""
Popularity baselines (week 2).

A popularity recommender ignores who the user is: it ranks every item by how
many households own it and returns the top N the household does not already
own. It is the reference every personalised model must beat, and it is a
genuinely strong baseline in this domain because vehicle ownership is heavily
concentrated in a handful of nameplates.

`PopularityScorer` is the same ranking behind the `ScoreRecommender`
interface, so week 4's hybrid can blend it with the personalised models.

`SegmentedPopularity` is included as a second, stronger reference point. It
is still not personalised in the collaborative sense - it conditions only on
a single coarse household attribute - but it shows how much of the apparent
gain from personalisation can be had from a segment lookup alone, which is a
fair comparison the report should make.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .scoring import ScoreRecommender


class PopularityRecommender:
    """Global most-owned items."""

    def __init__(self, exclude_seen: bool = True):
        self.exclude_seen = exclude_seen
        self.ranking_: list = []
        self.scores_: dict = {}
        self.seen_: dict = {}

    def fit(self, train: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "PopularityRecommender":
        counts = train.groupby(item_col)[user_col].nunique().sort_values(ascending=False)
        self.ranking_ = counts.index.tolist()
        self.scores_ = counts.to_dict()
        self.seen_ = train.groupby(user_col)[item_col].apply(set).to_dict()
        self._n_users = train[user_col].nunique()
        return self

    def recommend(self, user_id, n: int = C.TOP_K) -> list:
        seen = self.seen_.get(user_id, set()) if self.exclude_seen else set()
        out = []
        for item in self.ranking_:
            if item not in seen:
                out.append(item)
                if len(out) == n:
                    break
        return out

    def recommend_batch(self, user_ids, n: int = C.TOP_K) -> dict:
        return {u: self.recommend(u, n) for u in user_ids}

    def explain(self, item_id) -> str:
        c = self.scores_.get(item_id, 0)
        share = 100 * c / self._n_users
        return f"Owned by {c:,} households ({share:.2f}% of the sample) - one of the most common vehicles overall."

    def top_table(self, n: int = 20) -> pd.DataFrame:
        rows = [
            {"rank": i + 1, "item_id": it, "n_households": self.scores_[it],
             "pct_of_users": round(100 * self.scores_[it] / self._n_users, 3)}
            for i, it in enumerate(self.ranking_[:n])
        ]
        return pd.DataFrame(rows)


class SegmentedPopularity:
    """
    Most-owned items within the household's own segment.

    `segment_col` is a column on the user profile table, e.g. income bracket,
    life-cycle class or urban/rural. Falls back to the global ranking when a
    segment is unknown or too small.
    """

    def __init__(self, segment_col: str = "income_code",
                 min_segment_size: int = 50, exclude_seen: bool = True):
        self.segment_col = segment_col
        self.min_segment_size = min_segment_size
        self.exclude_seen = exclude_seen

    def fit(self, train: pd.DataFrame, user_profiles: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "SegmentedPopularity":
        seg = user_profiles[[user_col, self.segment_col]].dropna()
        self.user_segment_ = dict(zip(seg[user_col], seg[self.segment_col]))

        merged = train.merge(seg, on=user_col, how="inner")
        self.segment_ranking_ = {}
        for s, g in merged.groupby(self.segment_col):
            if g[user_col].nunique() < self.min_segment_size:
                continue
            counts = g.groupby(item_col)[user_col].nunique().sort_values(ascending=False)
            self.segment_ranking_[s] = counts.index.tolist()

        counts = train.groupby(item_col)[user_col].nunique().sort_values(ascending=False)
        self.global_ranking_ = counts.index.tolist()
        self.seen_ = train.groupby(user_col)[item_col].apply(set).to_dict()
        return self

    def recommend(self, user_id, n: int = C.TOP_K) -> list:
        seg = self.user_segment_.get(user_id)
        ranking = self.segment_ranking_.get(seg, self.global_ranking_)
        seen = self.seen_.get(user_id, set()) if self.exclude_seen else set()
        out = []
        for item in ranking:
            if item not in seen:
                out.append(item)
                if len(out) == n:
                    break
        return out

    def recommend_batch(self, user_ids, n: int = C.TOP_K) -> dict:
        return {u: self.recommend(u, n) for u in user_ids}


class PopularityScorer(ScoreRecommender):
    """
    The same popularity ranking, exposed as a score vector so that week 4's
    hybrid can use it as a component.

    The score is log(1 + n_households), not the raw count: the counts span
    four orders of magnitude, and in a blend the log keeps the head of the
    distribution from flattening every other component to nothing. The
    ranking is identical either way, so this changes nothing about the
    baseline's own results in week 2.

    Including popularity *inside* a hybrid is not a way of smuggling the
    baseline back in. Week 3 measured exactly where the personalised models
    fail - households with one vehicle in training - and for those a
    popularity prior is the best available evidence. The blend weights are
    chosen on validation, so if the prior is not pulling its weight it is
    free to be given none.
    """

    def __init__(self, item_ids=None, seed: int = C.RANDOM_SEED):
        self.fixed_item_ids = None if item_ids is None else np.asarray(item_ids)
        self.seed = seed

    def fit(self, train: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "PopularityScorer":
        self.item_ids = (np.sort(train[item_col].unique())
                         if self.fixed_item_ids is None else self.fixed_item_ids)
        counts = train.groupby(item_col)[user_col].nunique()
        self.counts_ = counts.reindex(self.item_ids).fillna(0.0).to_numpy(dtype=np.float32)
        self.scores_vector_ = np.log1p(self.counts_).astype(np.float32)
        self.seen_ = train.groupby(user_col)[item_col].apply(set).to_dict()
        return self

    def _score_block(self, user_ids) -> np.ndarray:
        return np.tile(self.scores_vector_, (len(user_ids), 1))


class RandomRecommender:
    """
    Uniform random items - a sanity floor.

    Included because a metric is only interpretable against both a floor and
    a strong baseline: if popularity scores barely above random, the metric
    or the split is wrong.
    """

    def __init__(self, seed: int = C.RANDOM_SEED, exclude_seen: bool = True):
        self.seed = seed
        self.exclude_seen = exclude_seen

    def fit(self, train: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "RandomRecommender":
        self.items_ = train[item_col].unique()
        self.seen_ = train.groupby(user_col)[item_col].apply(set).to_dict()
        self._rng = np.random.default_rng(self.seed)
        return self

    def recommend(self, user_id, n: int = C.TOP_K) -> list:
        seen = self.seen_.get(user_id, set()) if self.exclude_seen else set()
        pool = self.items_
        pick = self._rng.choice(pool, size=min(len(pool), n + len(seen) + 5), replace=False)
        return [i for i in pick if i not in seen][:n]

    def recommend_batch(self, user_ids, n: int = C.TOP_K) -> dict:
        return {u: self.recommend(u, n) for u in user_ids}
