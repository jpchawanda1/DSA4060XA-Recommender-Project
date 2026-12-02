"""
Matrix factorisation (week 4): PureSVD and implicit-feedback ALS.

Both learn a low-dimensional description of households and vehicles instead
of comparing them directly. The reason to expect that to help here is
specific, not generic: week 2 measured a 99.77% empty matrix with a mean of
1.2 training items per household, and week 3 showed item-item CF beating
popularity only for households with two or more vehicles. Latent factors
pool evidence across the whole sample, so a household with one Corolla is
described by the *segment* that Corolla belongs to rather than by its single
column of co-ownership.

**PureSVD** (Cremonesi, Koren and Turrin, 2010) truncates the SVD of the
binary matrix and scores with `x_u V V^T`. Unobserved pairs are treated as
zero - a deliberate, well-known choice: on unary data the zeros are what
carry the negative signal, and PureSVD is a famously strong Top-N baseline
despite being the "wrong" loss function.

**ALS for implicit feedback** (Hu, Koren and Volinsky, 2008) treats the
zeros as *unlabelled rather than negative*: every cell gets a confidence
c_ui = 1 + alpha * r_ui, so owning a vehicle is strong evidence and not
owning it is weak evidence. On paper that is a far better description of
ownership data than PureSVD's loss; notebooks 05 and 06 measure whether the
better description produces a better recommender, which is not the same
question.

It is implemented here rather than taken from the `implicit` package. Two
reasons: the brief requires every algorithm to be explainable on demand, and
the standard per-user loop is unusably slow in Python. The implementation
below uses the Hu et al. factorisation

    A_u = Y^T Y + alpha * sum_{i owned} y_i y_i^T + reg * I
    b_u = (1 + alpha) * sum_{i owned} y_i

and gets the per-user sum of outer products with one sparse product: with
only 780 items, every y_i y_i^T is precomputed and flattened into a
780 x f^2 matrix, so `X_block @ outer_products` builds the Hessians for a
whole block of households at once and `np.linalg.solve` solves them batched.
That turns a 120,829-household iteration into a few seconds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

from . import config as C
from .scoring import ScoreRecommender


# --------------------------------------------------------------------------
# Shared plumbing
# --------------------------------------------------------------------------

def build_matrix(train: pd.DataFrame, item_ids: np.ndarray,
                 user_col: str = "user_id",
                 item_col: str = "item_id") -> tuple[sparse.csr_matrix, np.ndarray, dict]:
    """Binary CSR matrix over a fixed catalogue order."""
    item_idx = {it: j for j, it in enumerate(item_ids)}
    df = train[train[item_col].isin(item_idx)]
    user_ids = np.sort(df[user_col].unique())
    user_idx = {u: i for i, u in enumerate(user_ids)}
    rows = df[user_col].map(user_idx).to_numpy()
    cols = df[item_col].map(item_idx).to_numpy()
    X = sparse.csr_matrix(
        (np.ones(len(df), dtype=np.float32), (rows, cols)),
        shape=(len(user_ids), len(item_ids)), dtype=np.float32,
    )
    X.data[:] = 1.0
    return X, user_ids, user_idx


def apply_weighting(X: sparse.csr_matrix, scheme: str = "binary",
                    k1: float = 1.2, b: float = 0.75) -> sparse.csr_matrix:
    """
    Re-weight the binary matrix before factorising.

    binary - leave it alone.
    tfidf  - multiply each column by log(n_users / n_owners), so owning a
             rare vehicle counts for more than owning an F-150.
    bm25   - TF-IDF plus the BM25 length normalisation, which damps the
             influence of households with large fleets. Standard practice for
             implicit feedback, included so the choice is measured rather
             than assumed.
    """
    if scheme == "binary":
        return X.tocsr()

    X = X.tocsc().astype(np.float32)
    n_users = X.shape[0]
    counts = np.asarray(X.sum(axis=0)).ravel()
    idf = np.log1p(n_users / np.maximum(counts, 1.0)).astype(np.float32)

    if scheme == "tfidf":
        return (X @ sparse.diags(idf)).tocsr()

    if scheme == "bm25":
        length = np.asarray(X.sum(axis=1)).ravel()
        avg = length.mean() if length.mean() > 0 else 1.0
        X = X.tocoo()
        norm = k1 * (1.0 - b + b * length[X.row] / avg)
        data = X.data * (k1 + 1.0) / (norm + X.data)
        out = sparse.csr_matrix((data.astype(np.float32), (X.row, X.col)), shape=X.shape)
        return (out.tocsc() @ sparse.diags(idf)).tocsr()

    raise ValueError(f"unknown weighting scheme: {scheme}")


class _FactorModel(ScoreRecommender):
    """Scoring shared by both factorisation models: user factors x item factors."""

    user_factors_: np.ndarray
    item_factors_: np.ndarray

    def _user_rows(self, user_ids) -> np.ndarray:
        f = self.item_factors_.shape[1]
        out = np.zeros((len(user_ids), f), dtype=np.float32)
        for row, u in enumerate(user_ids):
            i = self.user_index_.get(u)
            if i is not None:
                out[row] = self.user_factors_[i]
            else:
                out[row] = self._fold_in(u)
        return out

    def _fold_in(self, user_id) -> np.ndarray:
        """Factors for a household that was not in training. Zero by default."""
        return np.zeros(self.item_factors_.shape[1], dtype=np.float32)

    def _score_block(self, user_ids) -> np.ndarray:
        return self._user_rows(user_ids) @ self.item_factors_.T

    def item_neighbours(self, item_id, n: int = 5) -> pd.DataFrame:
        """Nearest vehicles in latent space - what the factors actually learned."""
        j = int(np.flatnonzero(self.item_ids == item_id)[0])
        V = self.item_factors_
        norms = np.linalg.norm(V, axis=1)
        norms[norms == 0] = 1.0
        sim = (V @ V[j]) / (norms * norms[j])
        sim[j] = -np.inf
        order = np.argsort(-sim)[:n]
        return pd.DataFrame({"item_id": self.item_ids[order],
                             "cosine_in_latent_space": sim[order].round(3)})


# --------------------------------------------------------------------------
# PureSVD
# --------------------------------------------------------------------------

class PureSVDRecommender(_FactorModel):
    """
    Truncated SVD of the (optionally re-weighted) binary matrix.

    Scores are `x_u V V^T`, which is defined for any ownership row - training
    household or not - so cold-start folding-in is the same operation as
    scoring, with no refitting.
    """

    def __init__(self, n_components: int = 64, weighting: str = "binary",
                 item_ids: np.ndarray | None = None, seed: int = C.RANDOM_SEED):
        self.n_components = n_components
        self.weighting = weighting
        self.fixed_item_ids = None if item_ids is None else np.asarray(item_ids)
        self.seed = seed

    def fit(self, train: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "PureSVDRecommender":
        self.item_ids = (np.sort(train[item_col].unique())
                         if self.fixed_item_ids is None else self.fixed_item_ids)
        X, self.user_ids_, self.user_index_ = build_matrix(train, self.item_ids, user_col, item_col)
        self.X_ = X
        Xw = apply_weighting(X, self.weighting)

        rng = np.random.default_rng(self.seed)
        v0 = rng.standard_normal(min(Xw.shape)).astype(np.float64)
        k = min(self.n_components, min(Xw.shape) - 1)
        _, _, Vt = svds(Xw.astype(np.float64), k=k, v0=v0)
        # svds returns ascending singular values; order does not matter for
        # V V^T, but keeping it descending makes the factors readable
        self.V_ = np.ascontiguousarray(Vt[::-1].T.astype(np.float32))   # items x k

        self.user_factors_ = np.asarray(Xw @ self.V_, dtype=np.float32)
        self.item_factors_ = self.V_
        self.seen_ = train.groupby(user_col)[item_col].apply(set).to_dict()
        self.explained_ = None
        return self

    def _fold_in(self, user_id) -> np.ndarray:
        return np.zeros(self.V_.shape[1], dtype=np.float32)

    def fold_in(self, owned_items) -> np.ndarray:
        """Latent position of an arbitrary basket of owned vehicles."""
        idx = {it: j for j, it in enumerate(self.item_ids)}
        row = np.zeros(len(self.item_ids), dtype=np.float32)
        for it in owned_items:
            j = idx.get(it)
            if j is not None:
                row[j] = 1.0
        return row @ self.V_


# --------------------------------------------------------------------------
# Implicit-feedback ALS
# --------------------------------------------------------------------------

class ALSRecommender(_FactorModel):
    """
    Alternating least squares for implicit feedback (Hu et al., 2008).

    factors / regularisation / alpha / iterations are all tuned on the
    validation split in notebook 05. The objective is recorded each iteration
    in `history_` for the convergence figure; measured at under 2% of fitting
    time, so it is always on rather than behind a flag. `alpha` is the confidence multiplier on
    an observed interaction: at alpha = 0 every cell is equally trusted and
    the model collapses towards PureSVD; large alpha says "ownership is
    strong evidence, non-ownership is nearly no evidence".
    """

    def __init__(self, factors: int = 64, regularisation: float = 10.0,
                 alpha: float = 20.0, iterations: int = 15,
                 weighting: str = "binary",
                 item_ids: np.ndarray | None = None,
                 seed: int = C.RANDOM_SEED, user_block: int = 8192,
                 verbose: bool = False):
        self.factors = factors
        self.regularisation = regularisation
        self.alpha = alpha
        self.iterations = iterations
        self.weighting = weighting
        self.fixed_item_ids = None if item_ids is None else np.asarray(item_ids)
        self.seed = seed
        self.user_block = user_block
        self.verbose = verbose

    # -------------------------------------------------------------- fitting

    def fit(self, train: pd.DataFrame,
            user_col: str = "user_id", item_col: str = "item_id") -> "ALSRecommender":
        self.item_ids = (np.sort(train[item_col].unique())
                         if self.fixed_item_ids is None else self.fixed_item_ids)
        X, self.user_ids_, self.user_index_ = build_matrix(train, self.item_ids, user_col, item_col)
        self.X_ = apply_weighting(X, self.weighting).tocsr()
        Xt = self.X_.T.tocsr()

        rng = np.random.default_rng(self.seed)
        f = self.factors
        scale = 1.0 / np.sqrt(f)
        self.user_factors_ = (rng.standard_normal((self.X_.shape[0], f)) * scale).astype(np.float32)
        self.item_factors_ = (rng.standard_normal((self.X_.shape[1], f)) * scale).astype(np.float32)

        # iteration 0 is the random initialisation, recorded so the
        # convergence curve shows the drop the first alternation produces
        # rather than starting after it
        self.history_ = [{"iteration": 0, "loss": self.training_loss()}]
        for it in range(self.iterations):
            self.user_factors_ = self._solve_side(self.X_, self.item_factors_)
            self.item_factors_ = self._solve_side(Xt, self.user_factors_)
            loss = self.training_loss()
            self.history_.append({"iteration": it + 1, "loss": loss})
            if self.verbose:
                print(f"  ALS iteration {it + 1:2d}  loss {loss:,.1f}")

        self.seen_ = train.groupby(user_col)[item_col].apply(set).to_dict()
        return self

    def _solve_side(self, R: sparse.csr_matrix, Y: np.ndarray) -> np.ndarray:
        """
        Closed-form solve for every row of `R` given the other side's factors.

        Works in blocks of rows. For a block, the per-row Hessians are
        `YtY + alpha * (R_block @ outer)` where `outer` holds every
        y_i y_i^T flattened - one sparse product instead of one Python loop
        per row - and `np.linalg.solve` handles the block of linear systems
        in a single call.
        """
        n_rows, f = R.shape[0], Y.shape[1]
        YtY = (Y.T @ Y).astype(np.float32)
        eye = np.eye(f, dtype=np.float32) * np.float32(self.regularisation)
        base = YtY + eye
        # `copy=False`: Y is float32, so einsum already returns float32 and the
        # cast is a no-op on the values. Without it, the item-side solve (where
        # Y is the 120k user factors) held this 1.1 GB array twice, which made
        # the fit peak near 2.8 GB instead of ~1.7 GB. Same numbers either way.
        outer = (np.einsum("if,ig->ifg", Y, Y).reshape(Y.shape[0], f * f)
                 .astype(np.float32, copy=False))

        out = np.empty((n_rows, f), dtype=np.float32)
        alpha = np.float32(self.alpha)
        for start in range(0, n_rows, self.user_block):
            stop = min(start + self.user_block, n_rows)
            block = R[start:stop]
            A = base[None, :, :] + alpha * np.asarray(
                block @ outer, dtype=np.float32
            ).reshape(stop - start, f, f)
            b = (1.0 + alpha) * np.asarray(block @ Y, dtype=np.float32)
            out[start:stop] = np.linalg.solve(A, b[:, :, None])[:, :, 0]
        return out

    # ------------------------------------------------------------ diagnostics

    def training_loss(self, sample_users: int = 20_000) -> float:
        """
        The Hu et al. objective on a sample of households:

            sum_ui c_ui (p_ui - x_u . y_i)^2 + reg (||X||^2 + ||Y||^2)

        Computed on a sample because the full sum is over every one of the
        94 million cells. Used only to confirm the iterations are converging.
        """
        rng = np.random.default_rng(self.seed)
        n = self.X_.shape[0]
        rows = rng.choice(n, size=min(sample_users, n), replace=False)
        Xs = self.X_[rows]
        P = self.user_factors_[rows] @ self.item_factors_.T
        loss = float((P ** 2).sum())                      # all cells, p = 0
        coo = Xs.tocoo()
        pred = P[coo.row, coo.col]
        conf = 1.0 + self.alpha * coo.data
        loss += float((conf * (1.0 - pred) ** 2).sum() - (pred ** 2).sum())
        loss += self.regularisation * (
            float((self.user_factors_[rows] ** 2).sum())
            + float((self.item_factors_ ** 2).sum()) * len(rows) / n
        )
        return loss

    def _fold_in(self, user_id) -> np.ndarray:
        return np.zeros(self.factors, dtype=np.float32)

    def fold_in(self, owned_items) -> np.ndarray:
        """
        Solve one user's least-squares problem for an arbitrary basket.

        This is how the week 5 prototype serves a household that is not in
        the survey at all: no refitting, one f x f solve.
        """
        idx = {it: j for j, it in enumerate(self.item_ids)}
        rows = [idx[it] for it in owned_items if it in idx]
        Y = self.item_factors_
        f = Y.shape[1]
        A = (Y.T @ Y) + np.eye(f, dtype=np.float32) * self.regularisation
        b = np.zeros(f, dtype=np.float32)
        for j in rows:
            A += self.alpha * np.outer(Y[j], Y[j])
            b += (1.0 + self.alpha) * Y[j]
        return np.linalg.solve(A, b).astype(np.float32)

    def explain(self, user_id, item_id, top: int = 2) -> str:
        """
        Attribute a predicted score to the household's owned vehicles.

        For ALS the prediction is linear in the confidence-weighted owned
        items: x_u = A_u^-1 b_u with b_u a sum over owned vehicles, so
        y_i . A_u^-1 y_j is the contribution of owned vehicle j to the score
        of candidate i. That decomposition is exact, not a surrogate.
        """
        i = self.user_index_.get(user_id)
        j = int(np.flatnonzero(self.item_ids == item_id)[0])
        if i is None:
            return ""
        owned = self.X_[i].indices
        if owned.size == 0:
            return ""
        Y = self.item_factors_
        f = Y.shape[1]
        A = (Y.T @ Y) + np.eye(f, dtype=np.float32) * self.regularisation
        for o in owned:
            A += self.alpha * np.outer(Y[o], Y[o])
        Ainv_y = np.linalg.solve(A, Y[j])
        contrib = (1.0 + self.alpha) * (Y[owned] @ Ainv_y)
        order = np.argsort(-contrib)[:top]
        named = [f"{self.item_ids[owned[o]]} ({contrib[o]:+.3f})" for o in order]
        return "driven by the latent profile of " + " and ".join(named)
