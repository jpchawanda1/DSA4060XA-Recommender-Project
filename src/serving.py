"""
Week 5 serving layer: the chosen model, for a household that is not in the survey.

Weeks 3 and 4 score households *by id*. Every model stores a user index built
at fit time, and a household that was not in training gets whatever fallback
the model declares - the catalogue centroid for content, a zero vector for
item-item and ALS. That is the right behaviour for an offline comparison,
where every evaluated household is a real NHTS respondent, and the wrong
behaviour for a prototype, where the visitor has just typed two cars into a
form and exists nowhere in `train.parquet`.

This module closes that gap. `VehicleAdvisor` scores an arbitrary *basket* of
owned vehicles by evaluating each component's own scoring equation against the
basket rather than against a stored row:

    popularity   log(1 + households owning i)                      - basket-free
    content      cosine(normalise(mean of F[basket]), F[i])         - F is the item matrix
    item-item    sum over j in basket of sim(i, j) / |basket|       - sim is the fitted matrix
    ALS          y_i . x  where x = fold_in(basket)                 - one f x f solve

Three of the four are exactly the expression the fitted model evaluates, with
the stored interaction row replaced by the basket indicator; ALS reuses
`ALSRecommender.fold_in`, which is the model's own method. Nothing is refitted
per visitor, so a recommendation is a few hundred microseconds of linear
algebra.

Because that is a second code path to the same arithmetic, it is checked
rather than asserted: `verify_against_models` replays real training
households through the basket path and compares the result with
`score_users`. Notebook 07 runs it and reports the numbers. See the docstring
there for why ALS agrees closely but not exactly.

Two things the prototype needs that the offline models do not provide are also
here, and both are deliberate week 5 refinements rather than retuning:

* **per-item explanations that name a vehicle.** Notebook 06 section 9 records
  a real weakness of the weighted hybrid against plain item-item CF - it can
  say which component liked an item but not which of your cars is responsible.
  `explain` fixes that by decomposing the blend into component shares and then
  asking the dominant component for its own evidence, so the headline
  sentence names a vehicle, a feature or a household count.
* **a clean-fuel slate quota**, which addresses the measured harm in the
  README: hybrids and EVs occupy under 0.5% of recommendation slots and that
  share rises with income. `recommend(clean_fuel_slots=k)` reserves up to k of
  the N slots for the best-scoring hybrid or electric candidates and records
  what each reserved slot displaced, so the accuracy cost is visible per
  household and measurable in aggregate.

Neither changes any model's parameters, and neither is switched on by default.
"""

from __future__ import annotations

import json
import lzma
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from . import baseline as bl
from . import config as C
from . import content as cb
from . import mf
from . import neighbourhood as nb
from .scoring import NEG, minmax_rows, top_n_from_scores

CLEAN_FUEL = "Hybrid/Electric"

# The component order the blend is reported in. Matches week4_config.json.
COMPONENT_ORDER = ("popularity", "content", "item_item", "als")

COMPONENT_LABELS = {
    "popularity": "what most households own",
    "content": "how similar a vehicle is to your fleet",
    "item_item": "what co-owners of your vehicles own",
    "als": "latent taste factors",
}


# --------------------------------------------------------------------------
# The household a visitor describes
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Household:
    """
    What the prototype asks a visitor for.

    `owned` is the only field the warm models use. `income_code` and `urbrur`
    are used for the cold path only - when `owned` is empty there is no
    profile to build, and the segment centroid from week 4 is the honest
    fallback. They are NHTS codes (see `config.HHFAMINC_LABELS`,
    `config.URBRUR_LABELS`), kept as codes so the same keys work against the
    fitted segment model.

    Note what this means for privacy, which is argued in
    docs/RESPONSIBLE_RECOMMENDATION.md: a household that types in its
    vehicles needs to disclose nothing else, and income is requested *only*
    when it is the only signal available.
    """

    owned: tuple = ()
    income_code: str | None = None
    urbrur: str | None = None

    def with_owned(self, owned: Iterable) -> "Household":
        return Household(tuple(owned), self.income_code, self.urbrur)

    @property
    def is_cold(self) -> bool:
        return len(self.owned) == 0

    def segment_key(self) -> str | None:
        if self.income_code is None or self.urbrur is None:
            return None
        return f"{self.income_code} | {self.urbrur}"


# --------------------------------------------------------------------------
# The advisor
# --------------------------------------------------------------------------

class VehicleAdvisor:
    """
    The week 4 weighted hybrid, served for arbitrary baskets.

    Build it with `VehicleAdvisor.build()`, which fits every component on the
    full interaction set - all 220,185 ownership records, not the training
    split. The split exists to measure the model honestly; a deployed system
    has no reason to throw away a third of its evidence. `build(split="train")`
    fits on the training split instead, which is what the equivalence check
    and the offline cost measurement in notebook 07 need.
    """

    def __init__(self, item_ids: np.ndarray, features: pd.DataFrame,
                 F: np.ndarray, feature_names: list, blocks: dict,
                 models: dict, weights: dict, normalisation: str,
                 segment: cb.SegmentCentroidRecommender,
                 fitted_on: str = "all", seed: int = C.RANDOM_SEED):
        self.item_ids = np.asarray(item_ids)
        self.features = features.set_index("item_id", drop=False)
        self.F = np.asarray(F, dtype=np.float32)
        self.feature_names = list(feature_names)
        self.blocks = dict(blocks)
        self.models = dict(models)
        self.weights = dict(weights)
        self.normalisation = normalisation
        self.segment = segment
        self.fitted_on = fitted_on
        self.seed = seed

        self.pos = {it: j for j, it in enumerate(self.item_ids)}
        self.is_clean_ = (self.features.loc[self.item_ids, "fuel_type"]
                          .to_numpy() == CLEAN_FUEL)
        pop = self.models["popularity"]
        self.owner_counts_ = pop.counts_.astype(np.int64)
        order = np.argsort(-self.owner_counts_)
        self.pop_rank_ = np.empty(len(self.item_ids), dtype=np.int64)
        self.pop_rank_[order] = np.arange(1, len(self.item_ids) + 1)
        self._tie_break = np.random.default_rng(seed).permutation(len(self.item_ids))

    # ------------------------------------------------------------------ build

    @classmethod
    def build(cls, split: str = "all", config_path=None,
              verbose: bool = False) -> "VehicleAdvisor":
        """
        Fit every component from the cleaned artefacts and the saved week 4
        configuration. No hyperparameter here is chosen in week 5: they are
        read from `week4_config.json`, which notebook 05 wrote from the
        validation sweeps.
        """
        cfg_path = config_path or (C.DATA_CLEANED / "week4_config.json")
        with open(cfg_path) as fh:
            cfg = json.load(fh)
        w3 = cfg["week3"]

        items = pd.read_parquet(C.CLEAN_ITEMS)
        users = pd.read_parquet(C.CLEAN_USERS)
        features = pd.read_parquet(C.DATA_CLEANED / "item_features.parquet")
        catalogue = np.sort(items["item_id"].to_numpy())

        if split == "all":
            inter = pd.read_parquet(C.CLEAN_INTERACTIONS)
        elif split == "train":
            inter = pd.read_parquet(C.DATA_CLEANED / "train.parquet")
        else:
            raise ValueError("split must be 'all' or 'train'")

        # Rebuild the content matrix rather than loading the saved .npy: the
        # prototype needs `feature_names` and `blocks` to explain a match, and
        # those are not serialisable into a bare array. Same weights, so the
        # matrix is identical - notebook 07 checks that against the saved file.
        F, names, blocks = cb.build_feature_matrix(
            cb.add_derived_bands(features),
            weights={"make": w3["content"]["make_weight"]},
        )

        models = {
            "popularity": bl.PopularityScorer(item_ids=catalogue).fit(inter),
            "content": cb.ContentBasedRecommender(
                F, catalogue, names, blocks,
                profile_weighting=w3["content"]["profile_weighting"]).fit(inter),
            "item_item": nb.ItemItemCF(
                k=w3["item_item"]["k"],
                shrinkage=w3["item_item"]["shrinkage"],
                popularity_damping=w3["item_item"]["popularity_damping"],
                item_ids=catalogue).fit(inter),
            "als": mf.ALSRecommender(item_ids=catalogue, **cfg["als"]).fit(inter),
        }
        segment = cb.SegmentCentroidRecommender(F, catalogue).fit(inter, users)

        if verbose:
            print(f"advisor fitted on {len(inter):,} interactions "
                  f"({split}) | {len(catalogue)} items")
        return cls(catalogue, features, F, names, blocks, models,
                   cfg["hybrid"]["weights"], cfg["hybrid"]["normalisation"],
                   segment, fitted_on=split)

    # ----------------------------------------------------------- persistence

    def save(self, path) -> int:
        """
        Write the fitted advisor to `path` (xz-compressed pickle); returns bytes.

        Why this exists: fitting takes 35-95 s and peaks near 1.7 GB of memory,
        almost all of it in the ALS solve. A hosted copy cannot rely on either,
        so it loads a model fitted ahead of time - the same object `build`
        returns, not a re-implementation of it. Loading takes about a second
        and ~400 MB. The file is 11 MB compressed (87 MB raw), small enough to
        keep in git.

        Written to a temporary name and renamed, so an interrupted save never
        leaves half a model where a server would find it.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with lzma.open(tmp, "wb", preset=9) as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
        return path.stat().st_size

    @classmethod
    def load(cls, path) -> "VehicleAdvisor":
        """
        Read an advisor written by `save`.

        A pickle can execute code when it is loaded, so only load a file this
        project wrote itself. It also records the library versions' array
        layouts, so use the versions pinned in `requirements-api.txt` /
        `app/requirements.txt`; `build` is the fallback when they differ.
        """
        with lzma.open(Path(path), "rb") as fh:
            advisor = pickle.load(fh)
        if not isinstance(advisor, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__}")
        return advisor

    # ------------------------------------------------------------- catalogue

    def catalogue_table(self) -> pd.DataFrame:
        """What the prototype offers as choices, newest and most common first."""
        cols = ["item_id", "make", "model", "body_type", "fuel_type",
                "price_tier", "price_usd", "mpg_combined", "n_households"]
        out = self.features[cols].copy()
        out["owners"] = self.owner_counts_[[self.pos[i] for i in out["item_id"]]]
        return out.sort_values("owners", ascending=False).reset_index(drop=True)

    def label(self, item_id) -> str:
        row = self.features.loc[item_id]
        return f"{row['nameplate']} [{row['fuel_type']}]"

    def rows_for(self, owned: Sequence) -> list:
        return [self.pos[i] for i in owned if i in self.pos]

    # -------------------------------------------------------------- scoring

    def content_profile(self, hh: Household):
        """
        The household's taste vector, and where it came from.

        Warm: the unit-normalised mean of the owned vehicles' feature rows,
        which is exactly what `ContentBasedRecommender.fit` stores for a real
        household under `profile_weighting="equal"`.
        Cold: the centroid of the household's income x urban/rural segment, or
        the global centroid if that segment was too thin to fit.
        """
        rows = self.rows_for(hh.owned)
        if rows:
            prof = self.F[rows].mean(axis=0)
            norm = np.linalg.norm(prof) or 1.0
            return (prof / norm).astype(np.float32), "your fleet"
        key = hh.segment_key()
        if key is not None and key in self.segment.centroids_:
            return self.segment.centroids_[key], f"households like yours ({key})"
        return self.segment.global_centroid_, "the average US household"

    def component_scores(self, hh: Household) -> dict:
        """
        Each component's raw score over the whole catalogue, owned vehicles
        masked to -inf before anything is normalised.

        Masking first matters for the blend and not just for the output: a
        household's own Camry would otherwise sit at the top of the
        item-item scale and compress every genuine candidate into the bottom
        of the [0, 1] range.
        """
        n = len(self.item_ids)
        rows = self.rows_for(hh.owned)
        out = {}

        out["popularity"] = self.models["popularity"].scores_vector_.astype(np.float32).copy()

        profile, _ = self.content_profile(hh)
        out["content"] = (profile @ self.F.T).astype(np.float32)

        ii = self.models["item_item"]
        if rows:
            s = ii.sim_[rows].sum(axis=0) / float(len(rows))
        else:
            s = np.zeros(n, dtype=np.float32)
        out["item_item"] = s.astype(np.float32)

        als = self.models["als"]
        if rows:
            x = als.fold_in([self.item_ids[r] for r in rows])
            out["als"] = (x @ als.item_factors_.T).astype(np.float32)
        else:
            out["als"] = np.zeros(n, dtype=np.float32)

        for name in out:
            out[name][rows] = NEG
        return out

    def blended_scores(self, hh: Household):
        """
        The weighted hybrid's score vector, plus the normalised component
        scores it was built from (kept so `explain` does not recompute them).
        """
        raw = self.component_scores(hh)
        normalised, total = {}, None
        for name in COMPONENT_ORDER:
            w = float(self.weights.get(name, 0.0))
            z = minmax_rows(raw[name][None, :])[0]
            normalised[name] = z
            if w == 0:
                continue
            part = z * np.float32(w)
            total = part if total is None else total + part
        return total, normalised, raw

    # ----------------------------------------------------------- Top-N slate

    def recommend(self, hh: Household, n: int = C.TOP_K,
                  clean_fuel_slots: int = 0,
                  diversity_lambda: float = 0.0,
                  explain: bool = True) -> pd.DataFrame:
        """
        Top-n vehicles for this household, with a reason per row.

        `clean_fuel_slots` reserves up to that many slots for the
        best-scoring hybrid or electric candidate (the mitigation measured in
        notebook 07). `diversity_lambda` re-ranks with maximal marginal
        relevance over the content features, trading score for a less
        repetitive slate; 0 leaves the ranking alone.
        """
        scores, normalised, raw = self.blended_scores(hh)

        if diversity_lambda > 0:
            chosen = self._mmr(scores, n, diversity_lambda)
        else:
            chosen = self._top(scores, n)

        reserved = []
        if clean_fuel_slots > 0:
            chosen, reserved = self._apply_clean_fuel_quota(
                scores, chosen, clean_fuel_slots)

        rows = []
        for rank, j in enumerate(chosen, start=1):
            item = self.item_ids[j]
            feat = self.features.loc[item]
            row = {
                "rank": rank,
                "item_id": item,
                "vehicle": feat["nameplate"],
                "fuel": feat["fuel_type"],
                "body": feat["body_type"],
                "price_tier": feat["price_tier"],
                "price_usd": feat["price_usd"],
                "mpg_combined": feat["mpg_combined"],
                "owners_in_survey": int(self.owner_counts_[j]),
                "popularity_rank": int(self.pop_rank_[j]),
                "score": float(scores[j]),
                "reserved_slot": j in reserved,
            }
            if explain:
                attr = self.attribution(hh, item, normalised=normalised)
                source, text = self.headline(hh, item, normalised=normalised,
                                             attribution=attr)
                row["reason"] = text
                row["reason_from"] = source
                row["largest_contribution"] = attr["component"].iloc[0]
                row["contribution_share"] = float(attr["share"].iloc[0])
            rows.append(row)
        return pd.DataFrame(rows)

    def _top(self, scores: np.ndarray, n: int) -> list:
        picked = top_n_from_scores(scores[None, :], np.arange(len(scores)),
                                   [0], n, tie_break=self._tie_break)[0]
        return [int(j) for j in picked]

    def _mmr(self, scores: np.ndarray, n: int, lam: float) -> list:
        return mmr_slate(scores, self.content_sim(), n, lam)

    def content_sim(self) -> np.ndarray:
        """Item-item content similarity, computed once and kept."""
        if not hasattr(self, "_content_sim"):
            self._content_sim = (self.F @ self.F.T).astype(np.float32)
        return self._content_sim

    def _apply_clean_fuel_quota(self, scores: np.ndarray, chosen: list,
                                slots: int):
        return clean_fuel_quota(scores, chosen, self.is_clean_, slots)

    # ---------------------------------------------------------- explanation

    def attribution(self, hh: Household, item_id,
                    normalised: dict | None = None) -> pd.DataFrame:
        """
        Split one item's blended score into its four component shares.

        The blend is a weighted sum of per-household normalised scores, so
        the decomposition is exact: component m contributes
        w_m * z_m(i) out of the total. This is the number the prototype shows
        as a bar, and the reason the headline sentence can say which part of
        the model is speaking.
        """
        if normalised is None:
            _, normalised, _ = self.blended_scores(hh)
        j = self.pos[item_id]
        rows = []
        for name in COMPONENT_ORDER:
            w = float(self.weights.get(name, 0.0))
            z = float(normalised[name][j])
            rows.append({"component": name,
                         "meaning": COMPONENT_LABELS[name],
                         "weight": w,
                         "normalised_score": round(z, 4),
                         "contribution": w * z})
        out = pd.DataFrame(rows)
        total = out["contribution"].sum() or 1.0
        out["share"] = (out["contribution"] / total).round(4)
        return out.sort_values("contribution", ascending=False).reset_index(drop=True)

    def reasons(self, hh: Household, item_id) -> dict:
        """
        Every component's own evidence for this item, in its own terms.

        Each string is produced from the fitted model's stored arrays, not
        from a surrogate: the item-item sentence names the owned vehicles
        whose similarity rows pushed the item up, the content sentence names
        the feature blocks that matched, and the ALS sentence uses the exact
        linear decomposition from `ALSRecommender.explain`.
        """
        j = self.pos[item_id]
        rows = self.rows_for(hh.owned)
        out = {}

        count = int(self.owner_counts_[j])
        out["popularity"] = (f"owned by {count:,} households in the survey "
                             f"(#{int(self.pop_rank_[j])} of {len(self.item_ids)})")

        profile, source = self.content_profile(hh)
        item_vec = self.F[j]
        contrib = {name: float(np.dot(profile[sl], item_vec[sl]))
                   for name, sl in self.blocks.items()}
        total = sum(v for v in contrib.values() if v > 0) or 1.0
        best = [kv for kv in sorted(contrib.items(), key=lambda kv: -kv[1])[:3]
                if kv[1] > 0]
        parts = []
        for name, value in best:
            # Read the level off the catalogue rather than off the encoded
            # matrix. The ordered blocks are thermometer-encoded - level k is
            # ones in positions 0..k - so argmax over the block returns
            # position 0 for every item and would label a premium vehicle
            # "budget". The feature frame has the real level in a column of
            # the block's own name.
            level = self.features.loc[item_id, name] if name in self.features.columns else name
            parts.append(f"{name.replace('_', ' ')} ({level}, "
                         f"{100 * value / total:.0f}% of the match)")
        out["content"] = (f"matches {source} on " + "; ".join(parts)) if parts else ""

        if rows:
            # Both of the next two blocks report each owned vehicle's share of
            # its component's evidence, not the raw quantity. The raw numbers
            # are an undamped cosine sum and a latent dot product; neither has
            # a scale a visitor could interpret, and showing "(273.211)" next
            # to a car name is worse than showing nothing. The shares are
            # exact - each component's score for this item is a sum over the
            # owned vehicles, so the parts do add to the whole.
            ii = self.models["item_item"]
            sims = ii.sim_[j, rows]
            positive = sims > 0
            if positive.any():
                shares = sims / sims[positive].sum()
                # A contributor worth naming: positive, and at least 5% of
                # the evidence. Below that it is noise in a sentence.
                order = [o for o in np.argsort(-sims)[:2]
                         if sims[o] > 0 and shares[o] >= 0.05]
                order = order or [int(np.argmax(sims))]
                # With a single contributing vehicle the share is 100% by
                # construction and says nothing, so it is left off.
                if len(order) == 1:
                    named = [self.label(self.item_ids[rows[order[0]]])]
                else:
                    named = [f"{self.label(self.item_ids[rows[o]])} "
                             f"({100 * shares[o]:.0f}% of the evidence)"
                             for o in order]
                out["item_item"] = ("households that own " + " and ".join(named)
                                    + " often own this too")
            else:
                out["item_item"] = ""

            als = self.models["als"]
            Y = als.item_factors_
            f = Y.shape[1]
            A = (Y.T @ Y) + np.eye(f, dtype=np.float32) * als.regularisation
            for r in rows:
                A += als.alpha * np.outer(Y[r], Y[r])
            Ainv_y = np.linalg.solve(A, Y[j])
            al = (1.0 + als.alpha) * (Y[rows] @ Ainv_y)
            denom = np.abs(al).sum() or 1.0
            order = [o for o in np.argsort(-al)[:2]
                     if abs(al[o]) / denom >= 0.05]
            order = order or [int(np.argmax(al))]
            if len(order) == 1:
                named = [self.label(self.item_ids[rows[order[0]]])]
            else:
                named = [f"{self.label(self.item_ids[rows[o]])} "
                         f"({100 * al[o] / denom:+.0f}%)" for o in order]
            out["als"] = ("fits the taste pattern the model learned from your "
                          + " and ".join(named))
        else:
            out["item_item"] = ""
            out["als"] = ""
        return out

    def explain(self, hh: Household, item_id,
                normalised: dict | None = None,
                attribution: pd.DataFrame | None = None,
                tolerance: float = 0.05) -> str:
        """The headline sentence alone - see `headline` for the rule."""
        return self.headline(hh, item_id, normalised=normalised,
                             attribution=attribution, tolerance=tolerance)[1]

    def headline(self, hh: Household, item_id,
                 normalised: dict | None = None,
                 attribution: pd.DataFrame | None = None):
        """
        One sentence a visitor can act on, and the component that said it.

        The sentence is chosen for how concrete its evidence is, in this
        order: co-ownership, then feature match, then latent factors, then raw
        popularity. The first component with something household-specific to
        say gets the headline - popularity never has anything, and the
        neighbourhood and ALS models are both silent for a cold visitor, so
        the order also doubles as a fallback chain.

        This is a presentation choice, and it is worth being exact about what
        it does and does not claim. It is **not** a claim about which
        component drove the score. ALS carries weight 2.0 out of 3.5, so for
        most items it is in fact the largest single contributor, and the
        sentence shown will usually be the co-ownership one instead, because
        "households that own your CR-V often own this too" is something a
        person can check and "the latent factors like it" is not. Both
        statements are true of the same item: every component in the band
        contributed, and the shares are exact. The prototype therefore shows
        the full decomposition from `attribution` beside the sentence, and
        `recommend` returns `reason_from` and `largest_contribution` as
        separate columns so the two are never confused in the output.
        """
        attr = attribution if attribution is not None else \
            self.attribution(hh, item_id, normalised=normalised)
        why = self.reasons(hh, item_id)
        order = ["item_item", "content", "als", "popularity"]
        for name in order:
            if float(attr.loc[attr["component"] == name, "contribution"].iloc[0]) <= 0:
                continue
            text = why.get(name, "")
            if text:
                return name, text
        return "popularity", why["popularity"]

    # -------------------------------------------------------- slate summary

    def slate_summary(self, slate: pd.DataFrame) -> dict:
        """
        What the prototype shows under the list: the properties the report
        argues about, computed for this one slate.
        """
        rows = [self.pos[i] for i in slate["item_id"]]
        head = self.pop_rank_[rows] <= 50
        sim = self.F[rows] @ self.F[rows].T
        iu = np.triu_indices(len(rows), k=1)
        return {
            "items": len(rows),
            "clean_fuel": int(self.is_clean_[rows].sum()),
            "body_types": int(slate["body"].nunique()),
            "makes": int(slate["vehicle"].str.split().str[0].nunique()),
            "from_top_50_popular": int(head.sum()),
            "median_popularity_rank": float(np.median(self.pop_rank_[rows])),
            "intra_list_similarity": float(sim[iu].mean()) if len(rows) > 1 else 0.0,
        }


# --------------------------------------------------------------------------
# Does the basket path agree with the fitted models?
# --------------------------------------------------------------------------

def verify_against_models(advisor: "VehicleAdvisor", interactions: pd.DataFrame,
                          n_users: int = 200, k: int = C.TOP_K,
                          seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    """
    Replay real households through the basket path and compare.

    For each sampled household the basket is its actual owned set, so
    `component_scores` and the fitted model's `score_users` should be scoring
    the same thing. Reported per component: mean absolute difference over the
    catalogue, Spearman rank correlation, and Top-k overlap.

    Expect exact agreement (to float32) for popularity, content and item-item.
    ALS agrees closely but not exactly, and for a stated reason: `fit`
    alternates and ends on the *item* step, so the stored user factors are one
    half-iteration behind the solve that `fold_in` performs against the final
    item factors. Fold-in is the more current of the two, which is why it is
    what a deployed system would use.
    """
    rng = np.random.default_rng(seed)
    owned = interactions.groupby("user_id")["item_id"].apply(list)
    known = [u for u in owned.index if u in advisor.models["item_item"].user_index_]
    sample = rng.choice(known, size=min(n_users, len(known)), replace=False)

    rows = []
    for name in COMPONENT_ORDER:
        model = advisor.models[name]
        diffs, rhos, overlaps = [], [], []
        for u in sample:
            hh = Household(tuple(owned.loc[u]))
            basket = advisor.component_scores(hh)[name]
            ref = model.score_users([u])[0]
            m = np.isfinite(basket) & np.isfinite(ref)
            diffs.append(float(np.abs(basket[m] - ref[m]).mean()))
            a = pd.Series(basket[m]).rank().to_numpy()
            b = pd.Series(ref[m]).rank().to_numpy()
            rhos.append(float(np.corrcoef(a, b)[0, 1]))
            top_a = set(np.argsort(-np.where(m, basket, -np.inf))[:k])
            top_b = set(np.argsort(-np.where(m, ref, -np.inf))[:k])
            overlaps.append(len(top_a & top_b) / k)
        rows.append({
            "component": name,
            "households": len(sample),
            "mean_abs_difference": float(np.mean(diffs)),
            "spearman_rho": round(float(np.mean(rhos)), 6),
            f"top_{k}_overlap": round(float(np.mean(overlaps)), 4),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# The two interventions, as functions over one household's score vector
# --------------------------------------------------------------------------
# These are module-level and take plain arrays on purpose. The prototype
# calls them for one visitor; notebook 07 calls them for 20,000 sampled test
# households to price what they cost. If they lived only on the advisor, the
# measured cost and the served behaviour would be two implementations of the
# same intention, and the report would be quoting a number about code the
# prototype does not run.


def clean_fuel_quota(scores: np.ndarray, chosen: list, is_clean: np.ndarray,
                     slots: int):
    """
    Reserve up to `slots` places in a slate for hybrid or electric vehicles.

    Returns `(new_slate, reserved)`. The slate gives up its *lowest*-scoring
    conventional vehicles, so the quota costs the weakest recommendations
    rather than the best ones, and the promoted items are returned so the
    displacement can be audited. If the slate already satisfies the quota, or
    no clean-fuel candidate is available, the slate is returned unchanged.
    """
    have = [j for j in chosen if is_clean[j]]
    need = max(0, min(slots, len(chosen)) - len(have))
    if need == 0:
        return list(chosen), []
    in_slate = set(chosen)
    pool = []
    for j in np.argsort(-scores):
        if len(pool) >= need:
            break
        if is_clean[j] and j not in in_slate and np.isfinite(scores[j]):
            pool.append(int(j))
    if not pool:
        return list(chosen), []
    droppable = [j for j in chosen if not is_clean[j]][::-1][:len(pool)]
    survivors = [j for j in chosen if j not in set(droppable)]
    merged = survivors + pool
    merged.sort(key=lambda j: -scores[j])
    return merged, pool


def mmr_slate(scores: np.ndarray, content_sim: np.ndarray, n: int,
              lam: float) -> list:
    """
    Maximal marginal relevance over the content feature space.

    Relevance is the score rescaled to [0, 1] per household so that it is
    comparable with a cosine; the penalty is the highest content similarity
    to anything already in the slate. `lam = 0` returns the plain ranking.
    """
    rel = minmax_rows(np.asarray(scores, dtype=np.float32)[None, :])[0]
    finite = np.isfinite(rel)
    chosen: list = []
    while len(chosen) < n:
        if chosen:
            penalty = content_sim[:, chosen].max(axis=1)
        else:
            penalty = np.zeros(len(rel), dtype=np.float32)
        obj = np.where(finite, (1 - lam) * rel - lam * penalty, -np.inf)
        if chosen:
            obj[chosen] = -np.inf
        j = int(np.argmax(obj))
        if not np.isfinite(obj[j]):
            break
        chosen.append(j)
    return chosen
