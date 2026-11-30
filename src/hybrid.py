"""
Hybrid recommenders (week 4).

Week 3 produced models with complementary strengths, measured rather than
assumed:

* **item-item CF** is the most accurate single model on the test split and
  pulls furthest ahead on households owning several vehicles - but it needs
  at least one owned vehicle, and it shows under a third of the catalogue;
* **content-based filtering** is a quarter as accurate but reaches 99% of the
  catalogue and is the only model that can serve a household with no
  ownership history at all;
* **popularity** is a useful prior where a household's profile is a single
  common vehicle - 72% of test households have one vehicle in their training
  history.

A hybrid is therefore not a box to tick here - it is the obvious response to
three error profiles that fail in different places. Two kinds are
implemented, because they answer different questions:

`WeightedHybrid` blends scores from any number of fitted models. Scores from
a cosine sum, a latent dot product and a household count are not on
comparable scales, so each model's scores are normalised per household
first - either to [0, 1] or to reciprocal ranks - before the weighted sum.
Weights are tuned on the validation split.

`SwitchingHybrid` routes each household to one model by how much history it
has: the cold branch for thin or empty profiles, the warm branch for the
rest. It is more interpretable than a blend - every recommendation comes
from exactly one named model.

That interpretability argument is why this docstring originally expected the
switching hybrid to be what the week 5 prototype served. It is not what
happened. Notebook 06 measured the switching hybrid at 0.238 HitRate@10
against the weighted blend's 0.250, because routing single-vehicle households
to popularity costs accuracy for the 72% of test households with one training
vehicle rather than protecting it,
and notebook 07 then closed the explainability gap directly: the blend
decomposes exactly into component shares, so `src/serving.py` can name the
owned vehicle behind a recommendation without giving up the accuracy. The
prototype serves `WeightedHybrid`. This note is left here rather than
quietly deleted because the reasoning that pointed the other way is part of
the record.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import config as C
from .scoring import ScoreRecommender, minmax_rows, rank_rows


def _check_alignment(components: dict) -> np.ndarray:
    ids = None
    for name, model in components.items():
        mids = np.asarray(model.item_ids)
        if ids is None:
            ids = mids
        elif not np.array_equal(ids, mids):
            raise ValueError(
                f"component '{name}' scores a different item index; fit every "
                "component with the same item_ids so the blend lines up"
            )
    return ids


class WeightedHybrid(ScoreRecommender):
    """
    Weighted blend of already-fitted models.

        score(u, i) = sum over models m of w_m * normalise(score_m(u, i))

    `normalisation="minmax"` keeps the shape of each model's score
    distribution; `"rank"` keeps only the order (reciprocal rank fusion).
    Rank fusion is the safer default when one component has a heavy-tailed
    score distribution, which the neighbourhood model does.

    Already-owned vehicles are masked by each component *before*
    normalisation, so an owned vehicle cannot distort another model's scale.
    """

    def __init__(self, components: dict, weights: dict | None = None,
                 normalisation: str = "rank"):
        self.components = dict(components)
        self.weights = {k: 1.0 for k in self.components} if weights is None else dict(weights)
        self.normalisation = normalisation
        self.item_ids = _check_alignment(self.components)
        self.seen_ = {}
        for model in self.components.values():
            for u, owned in getattr(model, "seen_", {}).items():
                self.seen_.setdefault(u, set()).update(owned)

    def fit(self, *args, **kwargs) -> "WeightedHybrid":
        """Components arrive fitted; present for interface symmetry."""
        return self

    def _normalise(self, scores: np.ndarray) -> np.ndarray:
        if self.normalisation == "minmax":
            return minmax_rows(scores)
        if self.normalisation == "rank":
            return rank_rows(scores)
        raise ValueError(f"unknown normalisation: {self.normalisation}")

    def _score_block(self, user_ids) -> np.ndarray:
        total = None
        for name, model in self.components.items():
            w = float(self.weights.get(name, 0.0))
            if w == 0:
                continue
            part = self._normalise(model.score_users(user_ids)) * np.float32(w)
            total = part if total is None else total + part
        if total is None:
            return np.zeros((len(user_ids), len(self.item_ids)), dtype=np.float32)
        return total

    def weight_table(self) -> pd.DataFrame:
        total = sum(self.weights.values()) or 1.0
        return pd.DataFrame([
            {"component": k, "weight": round(v, 3), "share": round(v / total, 3)}
            for k, v in self.weights.items()
        ])


class SwitchingHybrid(ScoreRecommender):
    """
    Route each household to one model by how many vehicles it owns in
    training.

    `min_profile` is the number of owned vehicles at which the warm model
    takes over. The default of 2 is where validation put the crossover
    between a profile-free and a profile-dependent model.

    Note what notebook 06 then measured on the test split: item-item CF is
    ahead of popularity at *one* owned vehicle too, so routing the
    one-training-vehicle group to the cold branch costs accuracy rather than
    protecting it. The threshold is left at its validation-chosen value
    rather than re-fitted on test, and the cost is reported.
    """

    def __init__(self, cold_model: ScoreRecommender, warm_model: ScoreRecommender,
                 profile_size: dict, min_profile: int = 2):
        self.cold_model = cold_model
        self.warm_model = warm_model
        self.profile_size = profile_size
        self.min_profile = min_profile
        self.item_ids = _check_alignment({"cold": cold_model, "warm": warm_model})
        self.seen_ = {}
        for model in (cold_model, warm_model):
            for u, owned in getattr(model, "seen_", {}).items():
                self.seen_.setdefault(u, set()).update(owned)

    def fit(self, *args, **kwargs) -> "SwitchingHybrid":
        return self

    def route(self, user_id) -> str:
        return "warm" if self.profile_size.get(user_id, 0) >= self.min_profile else "cold"

    def _score_block(self, user_ids) -> np.ndarray:
        scores = np.zeros((len(user_ids), len(self.item_ids)), dtype=np.float32)
        warm_rows = [i for i, u in enumerate(user_ids) if self.route(u) == "warm"]
        cold_rows = [i for i, u in enumerate(user_ids) if self.route(u) == "cold"]
        if warm_rows:
            scores[warm_rows] = minmax_rows(
                self.warm_model.score_users([user_ids[i] for i in warm_rows])
            )
        if cold_rows:
            scores[cold_rows] = minmax_rows(
                self.cold_model.score_users([user_ids[i] for i in cold_rows])
            )
        return scores

    def routing_table(self, user_ids) -> pd.DataFrame:
        """Which branch served how many households - the model's own audit trail."""
        routes = pd.Series([self.route(u) for u in user_ids]).value_counts()
        return pd.DataFrame({
            "branch": routes.index,
            "model": [type(self.warm_model).__name__ if b == "warm"
                      else type(self.cold_model).__name__ for b in routes.index],
            "households": routes.to_numpy(),
            "share": (routes.to_numpy() / routes.sum()).round(4),
        })


# --------------------------------------------------------------------------
# Weight search
# --------------------------------------------------------------------------

def tune_weights(components: dict,
                 valid: pd.DataFrame,
                 grid: dict,
                 normalisation: str = "rank",
                 metric: str = "NDCG@K",
                 k_eval: int = C.TOP_K,
                 n_users: int | None = 10_000,
                 item_popularity: dict | None = None,
                 n_catalogue_items: int | None = None,
                 block_size: int = 4096,
                 seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    """
    Exhaustive search over a grid of component weights on validation.

    **Each component is scored once, not once per combination.** A grid of
    four components with three or four candidate weights each is 144
    combinations; re-running every component for each of them would mean
    scoring the same households 576 times to answer a question about
    arithmetic. Instead the loop walks blocks of households, normalises each
    component's scores for that block once, and then blends them for every
    candidate weight vector - which is a weighted sum of arrays already in
    memory.

    Returns every combination with its validation metrics, so the notebook
    can show the surface rather than just the winner.
    """
    from . import evaluation as ev
    from .scoring import top_n_from_scores

    rng = np.random.default_rng(seed)
    users = valid["user_id"].unique()
    if n_users and len(users) > n_users:
        users = rng.choice(users, size=n_users, replace=False)
    sub = valid[valid["user_id"].isin(set(users))]
    user_list = sub["user_id"].tolist()

    names = list(grid)
    combos = [c for c in itertools.product(*(grid[n] for n in names))
              if any(w != 0 for w in c)]
    item_ids = _check_alignment(components)
    template = WeightedHybrid(components, dict(zip(names, combos[0])),
                              normalisation=normalisation)
    recs_by_combo = {combo: {} for combo in combos}

    for start in range(0, len(user_list), block_size):
        block = user_list[start:start + block_size]
        normalised = {name: template._normalise(components[name].score_users(block))
                      for name in names}
        for combo in combos:
            total = None
            for name, w in zip(names, combo):
                if w == 0:
                    continue
                part = normalised[name] * np.float32(w)
                total = part if total is None else total + part
            recs_by_combo[combo].update(
                top_n_from_scores(total, item_ids, block, k_eval,
                                  tie_break=template.tie_break())
            )
        del normalised

    rows = []
    for combo in combos:
        res = ev.evaluate("hybrid", recs_by_combo[combo], sub, k_values=(k_eval,),
                          item_popularity=item_popularity,
                          n_catalogue_items=n_catalogue_items,
                          personalisation_pairs=2_000)
        row = {**dict(zip(names, combo)),
               f"HitRate@{k_eval}": res["HitRate@K"].iloc[0],
               f"NDCG@{k_eval}": res["NDCG@K"].iloc[0]}
        if "Coverage@K" in res.columns:
            row[f"Coverage@{k_eval}"] = res["Coverage@K"].iloc[0]
        if "Personalisation@K" in res.columns:
            row[f"Personalisation@{k_eval}"] = res["Personalisation@K"].iloc[0]
        rows.append(row)

    out = pd.DataFrame(rows)
    sort_col = metric.replace("@K", f"@{k_eval}")
    return out.sort_values(sort_col, ascending=False).reset_index(drop=True)
