"""
Neighbourhood collaborative filtering (week 3).

The brief's second personalised option, and the one that uses evidence the
catalogue cannot supply: *co-occurrence*. Content-based filtering can only
say "this vehicle resembles what you own". Item-item CF says "households who
own what you own also own this" - which is how a Corolla owner ends up being
offered a RAV4 rather than another small saloon.

Both directions are implemented because they fail differently here:

* **Item-item** similarity is computed between 780 columns, so the full
  780x780 matrix fits in memory and is stable: every item has at least
  one owner and the popular ones have thousands.
* **User-user** similarity is computed between 120,829 rows, and each row
  has a mean of 1.2 training items. Two households that share one common
  vehicle get similarity 1.0, which is almost meaningless. The full
  similarity matrix would also be 58 GB, so neighbours are found per block
  of users and only the top k are kept. Measured in week 3: at the
  neighbourhood sizes a textbook would suggest it has no signal at all for
  almost every household, and it becomes accurate only once the neighbourhood
  grows to a sixth of the entire sample - at which point it is a smoothed
  popularity estimate rather than a personal one. That follows from the
  sparsity measured in week 2, not from a coding mistake, and
  `scoring.signal_report` is what makes the distinction visible.

Similarity measures: cosine and Pearson, as the brief asks. On binary unary
data cosine is the defensible choice and Pearson is close to a formality -
`pearson_note()` explains why in one paragraph, and both are measured so the
claim is evidence rather than assertion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from . import config as C
from .scoring import ScoreRecommender


# --------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------

def _l2_normalise_columns(X: sparse.csr_matrix) -> sparse.csr_matrix:
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
    norms[norms == 0] = 1.0
    return X @ sparse.diags(1.0 / norms)


def cosine_item_similarity(X: sparse.csr_matrix,
                           shrinkage: float = 0.0,
                           popularity_damping: float = 0.0) -> np.ndarray:
    """
    Item-item cosine similarity from a binary user-item matrix.

    `shrinkage` (Bell & Koren, 2007) multiplies each similarity by
    n_co / (n_co + shrinkage), where n_co is the number of households owning
    both vehicles. Without it, two obscure vehicles sharing their only owner
    have similarity 1.0 and would be recommended to each other's owners for
    ever; with it, a similarity has to be supported by co-ownership to count.

    `popularity_damping` divides similarities by the target item's ownership
    count raised to this power - the explicit accuracy/coverage dial for
    neighbourhood CF. Cosine already divides by sqrt(n_i * n_j), so 0 means
    plain cosine; a positive value pushes the long tail up and accuracy
    down, and a negative value restores popularity and buys accuracy back.
    Tuned on validation in notebook 04 and the trade-off is plotted, because
    "which end of that dial is right" is a product decision, not a
    mathematical one.
    """
    counts = np.asarray(X.sum(axis=0)).ravel()
    Xn = _l2_normalise_columns(X.tocsr())
    sim = np.asarray((Xn.T @ Xn).todense(), dtype=np.float32)

    if shrinkage > 0:
        co = np.asarray((X.T @ X).todense(), dtype=np.float32)
        sim *= co / (co + np.float32(shrinkage))

    if popularity_damping != 0:
        damp = np.power(np.maximum(counts, 1.0), popularity_damping).astype(np.float32)
        sim /= damp[np.newaxis, :]

    np.fill_diagonal(sim, 0.0)      # an item is not its own neighbour
    return sim


def pearson_item_similarity(X: sparse.csr_matrix) -> np.ndarray:
    """
    Pearson correlation between item columns, mean-centred over all users.

    Reported because the brief names Pearson. See `pearson_note`: on unary
    data this is a popularity-rescaled cosine, not new information.
    """
    dense = np.asarray(X.todense(), dtype=np.float32)
    dense -= dense.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(dense, axis=0)
    norms[norms == 0] = 1.0
    dense /= norms
    sim = (dense.T @ dense).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    del dense
    return sim


def pearson_note() -> str:
    return (
        "Pearson correlation subtracts each item's mean before correlating. On a "
        "rating matrix that removes the 'this user rates everything highly' effect, "
        "which is the point of it. Here every observed value is 1 and every "
        "unobserved value is treated as 0, so an item's mean is just its ownership "
        "rate: centring rescales each column by its popularity instead of removing "
        "a rating bias, and it turns 'both households do not own this' into positive "
        "evidence of similarity. Cosine on the raw binary matrix is the measure that "
        "matches the data; Pearson is measured alongside it to show the difference "
        "rather than to assert it."
    )


def top_k_per_row(sim: np.ndarray, k: int) -> np.ndarray:
    """Zero every similarity outside each row's k strongest neighbours."""
    if k is None or k >= sim.shape[1]:
        return sim
    out = np.zeros_like(sim)
    keep = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(sim.shape[0]), k)
    out[rows, keep.ravel()] = sim[rows, keep.ravel()]
    return out


# --------------------------------------------------------------------------
# Item-item
# --------------------------------------------------------------------------

class ItemItemCF(ScoreRecommender):
    """
    Score an item by its similarity to the vehicles the household owns.

        score(u, i) = sum over j owned by u of sim(i, j)

    With `normalise_by_profile=True` the sum is divided by the number of
    owned items, which stops large fleets from scoring everything highly and
    makes scores comparable between a one-vehicle and a five-vehicle
    household. It does not change the ranking for a single household - it
    matters for the hybrid, which blends across households.
    """

    def __init__(self, k: int | None = 50, metric: str = "cosine",
                 shrinkage: float = 10.0, popularity_damping: float = 0.0,
                 normalise_by_profile: bool = True,
                 item_ids: np.ndarray | None = None):
        self.fixed_item_ids = None if item_ids is None else np.asarray(item_ids)
        self.k = k
        self.metric = metric
        self.shrinkage = shrinkage
        self.popularity_damping = popularity_damping
        self.normalise_by_profile = normalise_by_profile

    def fit(self, train: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "ItemItemCF":
        # The catalogue order can be fixed from outside so that every model in
        # the week 4 hybrid scores the same 780 columns in the same order.
        # Items with no training interaction keep an all-zero column: no
        # neighbourhood model can ever retrieve them, which is the truth.
        self.item_ids = (np.sort(train[item_col].unique())
                         if self.fixed_item_ids is None else self.fixed_item_ids)
        self.user_ids_ = np.sort(train[user_col].unique())
        item_idx = {it: j for j, it in enumerate(self.item_ids)}
        train = train[train[item_col].isin(item_idx)]
        user_idx = {u: i for i, u in enumerate(self.user_ids_)}
        self.user_index_ = user_idx

        rows = train[user_col].map(user_idx).to_numpy()
        cols = train[item_col].map(item_idx).to_numpy()
        self.X_ = sparse.csr_matrix(
            (np.ones(len(train), dtype=np.float32), (rows, cols)),
            shape=(len(self.user_ids_), len(self.item_ids)), dtype=np.float32,
        )

        if self.metric == "pearson":
            sim = pearson_item_similarity(self.X_)
        else:
            sim = cosine_item_similarity(
                self.X_, shrinkage=self.shrinkage,
                popularity_damping=self.popularity_damping,
            )
        self.sim_ = top_k_per_row(sim, self.k)
        self.n_owned_ = np.asarray(self.X_.sum(axis=1)).ravel()
        self.seen_ = train.groupby(user_col)[item_col].apply(set).to_dict()
        self.item_popularity_ = dict(
            zip(self.item_ids, np.asarray(self.X_.sum(axis=0)).ravel())
        )
        return self

    def _score_block(self, user_ids) -> np.ndarray:
        rows = [self.user_index_.get(u, -1) for u in user_ids]
        known = np.array([r for r in rows if r >= 0], dtype=np.int64)
        scores = np.zeros((len(user_ids), len(self.item_ids)), dtype=np.float32)
        if known.size:
            block = np.asarray(self.X_[known] @ self.sim_, dtype=np.float32)
            if self.normalise_by_profile:
                denom = np.maximum(self.n_owned_[known], 1.0)[:, None]
                block /= denom
            out_rows = [i for i, r in enumerate(rows) if r >= 0]
            scores[out_rows] = block
        return scores

    def similar_items(self, item_id, n: int = 5) -> pd.DataFrame:
        """The n nearest vehicles to one vehicle - the model's own evidence."""
        j = int(np.flatnonzero(self.item_ids == item_id)[0])
        order = np.argsort(-self.sim_[j])[:n]
        return pd.DataFrame({
            "item_id": self.item_ids[order],
            "similarity": self.sim_[j, order].round(4),
            "n_households": [self.item_popularity_[i] for i in self.item_ids[order]],
        })

    def explain(self, user_id, item_id, top: int = 2) -> str:
        """Name the owned vehicles that pushed this item up."""
        i = self.user_index_.get(user_id)
        j = int(np.flatnonzero(self.item_ids == item_id)[0])
        if i is None:
            return ""
        owned = self.X_[i].indices
        if owned.size == 0:
            return ""
        contrib = self.sim_[j, owned]
        order = np.argsort(-contrib)[:top]
        named = [f"{self.item_ids[owned[o]]} ({contrib[o]:.3f})"
                 for o in order if contrib[o] > 0]
        if not named:
            return ""
        return "households that own " + " and ".join(named) + " often own this too"


# --------------------------------------------------------------------------
# User-user
# --------------------------------------------------------------------------

class UserUserCF(ScoreRecommender):
    """
    Score an item by how often the household's k nearest neighbours own it.

        score(u, i) = sum over v in N(u) of sim(u, v) * owns(v, i)

    Neighbours are found one block of households at a time. The similarity
    matrix is never materialised: with 120,829 households it would be 58 GB
    dense, and sparse row products are cheap here precisely because the
    matrix is 99.77% empty.
    """

    def __init__(self, k: int = 100, metric: str = "cosine",
                 min_overlap: int = 1, block_size: int = 1024,
                 item_ids: np.ndarray | None = None):
        self.fixed_item_ids = None if item_ids is None else np.asarray(item_ids)
        self.k = k
        self.metric = metric
        self.min_overlap = min_overlap
        self.block_size = block_size

    def fit(self, train: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "UserUserCF":
        self.item_ids = (np.sort(train[item_col].unique())
                         if self.fixed_item_ids is None else self.fixed_item_ids)
        self.user_ids_ = np.sort(train[user_col].unique())
        item_idx = {it: j for j, it in enumerate(self.item_ids)}
        train = train[train[item_col].isin(item_idx)]
        self.user_index_ = {u: i for i, u in enumerate(self.user_ids_)}

        rows = train[user_col].map(self.user_index_).to_numpy()
        cols = train[item_col].map(item_idx).to_numpy()
        X = sparse.csr_matrix(
            (np.ones(len(train), dtype=np.float32), (rows, cols)),
            shape=(len(self.user_ids_), len(self.item_ids)), dtype=np.float32,
        )
        self.X_ = X

        if self.metric == "pearson":
            # Centring a user's row by their own mean on unary data gives
            # 1 - mean for owned items and -mean elsewhere; the row norm then
            # scales with fleet size. Implemented for the comparison, with
            # the same caveat as the item-item case.
            n_items = X.shape[1]
            means = np.asarray(X.sum(axis=1)).ravel() / n_items
            self.row_means_ = means.astype(np.float32)
            self.norms_ = np.sqrt(
                np.asarray(X.multiply(X).sum(axis=1)).ravel()
                - n_items * means ** 2
            ).astype(np.float32)
        else:
            self.row_means_ = None
            self.norms_ = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()).astype(np.float32)
        self.norms_[self.norms_ == 0] = 1.0

        self.seen_ = train.groupby(user_col)[item_col].apply(set).to_dict()
        return self

    def _score_block(self, user_ids) -> np.ndarray:
        """
        Neighbours are searched only among households that share at least one
        vehicle, which is exact rather than approximate for both measures:

        * cosine of two non-negative rows with no shared item is exactly 0;
        * Pearson of such a pair is -n * m_u * m_v / (s_u s_v), strictly
          negative, while any shared vehicle gives a positive numerator
          (overlap >= 1 against a correction term of fleet_u * fleet_v / 780,
          which is below 0.05 for every household in this data).

        So the top k never contains a zero-overlap household, and the search
        can stay inside the sparse product. That is what makes a 120,829-row
        user-user model tractable at all.
        """
        n_items = self.X_.shape[1]
        scores = np.zeros((len(user_ids), n_items), dtype=np.float32)
        rows = np.array([self.user_index_.get(u, -1) for u in user_ids])
        present = np.flatnonzero(rows >= 0)

        for start in range(0, present.size, self.block_size):
            sel = present[start:start + self.block_size]
            src = rows[sel]
            raw = (self.X_[src] @ self.X_.T).tocsr()   # overlap counts, sparse

            sim_rows, sim_cols, sim_vals = [], [], []
            for r in range(sel.size):
                lo, hi = raw.indptr[r], raw.indptr[r + 1]
                cols = raw.indices[lo:hi]
                overlap = raw.data[lo:hi].astype(np.float32)
                if cols.size == 0:
                    continue
                if self.min_overlap > 1:
                    keep_mask = overlap >= self.min_overlap
                    cols, overlap = cols[keep_mask], overlap[keep_mask]
                    if cols.size == 0:
                        continue
                vals = overlap
                if self.row_means_ is not None:
                    vals = vals - n_items * self.row_means_[src[r]] * self.row_means_[cols]
                vals = vals / (self.norms_[src[r]] * self.norms_[cols])
                vals[cols == src[r]] = 0.0             # not your own neighbour

                if vals.size > self.k:
                    top = np.argpartition(-vals, self.k - 1)[:self.k]
                    cols, vals = cols[top], vals[top]
                positive = vals > 0
                if not positive.any():
                    continue
                cols, vals = cols[positive], vals[positive]
                sim_rows.append(np.full(cols.size, r, dtype=np.int32))
                sim_cols.append(cols)
                sim_vals.append(vals)

            if not sim_rows:
                continue
            sim = sparse.csr_matrix(
                (np.concatenate(sim_vals),
                 (np.concatenate(sim_rows), np.concatenate(sim_cols))),
                shape=(sel.size, self.X_.shape[0]), dtype=np.float32,
            )
            block = np.asarray((sim @ self.X_).todense(), dtype=np.float32)
            total = np.asarray(sim.sum(axis=1)).ravel()
            total[total == 0] = 1.0
            scores[sel] = block / total[:, None]
        return scores

    def neighbour_table(self, user_id, user_profiles: pd.DataFrame,
                        n: int = 5, user_col: str = "user_id") -> pd.DataFrame:
        """The n most similar households, with the attributes they share."""
        i = self.user_index_.get(user_id)
        if i is None:
            return pd.DataFrame()
        dots = np.asarray((self.X_[i] @ self.X_.T).todense(), dtype=np.float32).ravel()
        dots /= self.norms_[i] * self.norms_
        dots[i] = 0.0
        order = np.argsort(-dots)[:n]
        neigh = pd.DataFrame({
            user_col: self.user_ids_[order],
            "similarity": dots[order].round(3),
        })
        cols = [user_col, "n_vehicles", "income_bracket", "hhsize", "urbrur", "state"]
        have = [c for c in cols if c in user_profiles.columns]
        out = neigh.merge(user_profiles[have], on=user_col, how="left")
        out["owns"] = [
            ", ".join(sorted(self.seen_.get(u, set()))[:3]) for u in out[user_col]
        ]
        return out
