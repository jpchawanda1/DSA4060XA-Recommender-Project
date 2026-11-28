"""
The scoring interface every model from week 3 onwards implements.

Week 2's baselines only needed to return a ranked list. From week 3 the
models produce a *score per item*, and three things depend on having one
shared shape for that:

  * the hybrid in week 4 has to combine scores from models whose raw scales
    are completely different (a cosine sum, a dot product of latent factors,
    a count of households);
  * every model must exclude already-owned vehicles the same way, or the
    comparison is not fair;
  * 72,725 evaluation households x 780 items is 227 MB as float32, so
    scoring has to be batched rather than materialised in one array.

`ScoreRecommender` fixes all three. A subclass implements `_score_block`
for a block of users; the base class handles the seen-item mask, the
batching and the Top-N extraction.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from . import config as C

NEG = np.float32(-np.inf)


class ScoreRecommender(ABC):
    """
    Base class for models that score the whole item index for a user.

    Subclasses set `self.item_ids` (ordered array of item ids) and
    `self.seen_` ({user_id: set of owned items}) in `fit`, then implement
    `_score_block(user_ids) -> (len(user_ids), n_items) float32`.
    """

    item_ids: np.ndarray
    seen_: dict

    # ---------------------------------------------------------------- scoring

    @abstractmethod
    def _score_block(self, user_ids) -> np.ndarray:
        """Raw scores for a block of users, in `self.item_ids` order."""

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def _item_index(self) -> dict:
        if not hasattr(self, "_item_index_cache"):
            self._item_index_cache = {it: j for j, it in enumerate(self.item_ids)}
        return self._item_index_cache

    def score_users(self, user_ids) -> np.ndarray:
        """Scores for a small list of users, already masked for owned items."""
        scores = np.asarray(self._score_block(list(user_ids)), dtype=np.float32)
        self._mask_seen(scores, user_ids)
        return scores

    def _mask_seen(self, scores: np.ndarray, user_ids) -> None:
        """
        Remove vehicles the household already owns.

        A recommender that proposes a second Camry to a Camry owner is not
        wrong about preference, it is useless as a recommendation, and the
        held-out item is never an owned one, so masking cannot help accuracy
        artificially - it only prevents a model from spending slots.
        """
        idx = self._item_index()
        for row, u in enumerate(user_ids):
            for item in self.seen_.get(u, ()):
                j = idx.get(item)
                if j is not None:
                    scores[row, j] = NEG

    # ------------------------------------------------------------ Top-N lists

    def recommend(self, user_id, n: int = C.TOP_K) -> list:
        return self.recommend_batch([user_id], n=n)[user_id]

    def recommend_batch(self, user_ids, n: int = C.TOP_K,
                        batch_size: int = 4096) -> dict:
        """
        Top-N per user. Scores are computed in blocks and discarded, so peak
        memory is `batch_size x n_items` rather than everything at once.
        """
        user_ids = list(user_ids)
        out: dict = {}
        n = min(n, self.n_items)
        for start in range(0, len(user_ids), batch_size):
            block = user_ids[start:start + batch_size]
            scores = self.score_users(block)
            out.update(top_n_from_scores(scores, self.item_ids, block, n,
                                         tie_break=self.tie_break()))
        return out

    def tie_break(self) -> np.ndarray:
        """
        A fixed random priority over items, used to order equal scores.

        This is not cosmetic. Every model here leaves some households with no
        signal at all - a user-user model finds no neighbour, a neighbourhood
        model finds no co-ownership - and then every item ties on score 0. If
        ties were resolved by array position, those households would all be
        recommended the alphabetically first vehicles in the catalogue, and
        the measured hit rate would depend on whether "Acura CL" happens to
        be a common car. Breaking ties at random instead scores a model with
        no signal at the random floor, which is what it has earned.

        A deployed system would fall back to the popularity list for these
        households, and the week 4 switching hybrid does exactly that. Here
        each model is scored as itself, so the comparison measures the model
        and not a hidden fallback.
        """
        if not hasattr(self, "_tie_break"):
            rng = np.random.default_rng(getattr(self, "seed", C.RANDOM_SEED))
            self._tie_break = rng.permutation(self.n_items).astype(np.int64)
        return self._tie_break

    def signal_report(self, user_ids, k: int = C.TOP_K,
                      batch_size: int = 4096) -> pd.DataFrame:
        """
        How often the model actually has something to say.

        `has_k_signal` is the share of households with at least k items
        scoring strictly above the row's floor; `mean_nonzero_items` is how
        many items the model distinguishes at all. A model can only be as
        good as this number allows, and reporting it keeps a low hit rate
        from being blamed on the wrong thing.
        """
        user_ids = list(user_ids)
        have, nonzero = 0, 0.0
        for start in range(0, len(user_ids), batch_size):
            block = user_ids[start:start + batch_size]
            scores = self.score_users(block)
            for row in range(scores.shape[0]):
                finite = scores[row][np.isfinite(scores[row])]
                if finite.size == 0:
                    continue
                floor = finite.min()
                above = int((finite > floor).sum())
                nonzero += above
                have += int(above >= k)
        n = max(len(user_ids), 1)
        return pd.DataFrame([{
            "model": type(self).__name__,
            "users": len(user_ids),
            f"has_{k}_signal": round(have / n, 4),
            "mean_items_distinguished": round(nonzero / n, 1),
        }])

    def score_frame(self, user_id, n: int = C.TOP_K) -> pd.DataFrame:
        """Top-N for one user as a frame, for printing in a notebook."""
        scores = self.score_users([user_id])[0]
        order = np.argsort(-scores)[:n]
        return pd.DataFrame({
            "rank": np.arange(1, len(order) + 1),
            "item_id": self.item_ids[order],
            "score": scores[order],
        })


def top_n_from_scores(scores: np.ndarray, item_ids: np.ndarray,
                      user_ids, n: int,
                      tie_break: np.ndarray | None = None) -> dict:
    """
    Top-n item ids per row of a score block.

    Ties are resolved by `tie_break` (a fixed random priority over items)
    rather than by array position - see `ScoreRecommender.tie_break`. To make
    that work with `argpartition`, which only guarantees the n best, the
    partition is taken over n + the number of items tied at the n-th score;
    in practice the whole row is partitioned only when a model has no signal
    for that household, which is exactly the case the tie-break exists for.
    """
    n = min(n, scores.shape[1])
    if tie_break is None:
        tie_break = np.arange(scores.shape[1])
    out = {}
    for row, u in enumerate(user_ids):
        s = scores[row]
        finite = np.isfinite(s)
        idx = np.flatnonzero(finite)
        if idx.size == 0:
            out[u] = []
            continue
        take = min(n, idx.size)
        # lexsort orders by the last key first: score descending, then the
        # random priority, so equal scores come out in a fixed random order
        if idx.size > take:
            cut = np.partition(s[idx], idx.size - take)[idx.size - take]
            cand = idx[s[idx] >= cut]
        else:
            cand = idx
        order = np.lexsort((tie_break[cand], -s[cand]))[:take]
        out[u] = [item_ids[j] for j in cand[order]]
    return out


# --------------------------------------------------------------------------
# Score normalisation, for the week 4 hybrid
# --------------------------------------------------------------------------

def minmax_rows(scores: np.ndarray) -> np.ndarray:
    """
    Scale each user's finite scores to [0, 1]; masked items stay at -inf.

    Per user rather than globally: the absolute level of a user's scores
    depends on how many vehicles the household owns, which says nothing about
    which item should rank first for that user.

    Vectorised over rows. The weight search in week 4 calls this on every
    candidate blend, so a Python loop over 8,000 households per component per
    combination was the single slowest thing in the project.
    """
    scores = np.asarray(scores, dtype=np.float32)
    finite = np.isfinite(scores)
    big = np.where(finite, scores, np.float32(np.inf))
    small = np.where(finite, scores, np.float32(-np.inf))
    lo = big.min(axis=1, keepdims=True)
    hi = small.max(axis=1, keepdims=True)
    span = np.where(hi > lo, hi - lo, np.float32(1.0))
    out = (scores - lo) / span
    return np.where(finite, out, NEG).astype(np.float32)


def rank_rows(scores: np.ndarray) -> np.ndarray:
    """
    Replace each user's scores by 1/(60 + rank), the reciprocal-rank-fusion
    transform (Cormack et al., 2009).

    The alternative to min-max in the hybrid: immune to the *shape* of a
    model's score distribution, since only the order survives, which matters
    when blending a cosine sum with an ALS dot product. The constant 60 is
    the value from the original paper and damps the influence of the very top
    rank. Also vectorised over rows.
    """
    scores = np.asarray(scores, dtype=np.float32)
    finite = np.isfinite(scores)
    order = np.argsort(np.where(finite, -scores, np.float32(np.inf)),
                       axis=1, kind="stable")
    ranks = np.empty(scores.shape, dtype=np.int32)
    positions = np.broadcast_to(
        np.arange(1, scores.shape[1] + 1, dtype=np.int32), scores.shape
    )
    np.put_along_axis(ranks, order, positions, axis=1)
    out = (1.0 / (60.0 + ranks)).astype(np.float32)
    return np.where(finite, out, NEG)
