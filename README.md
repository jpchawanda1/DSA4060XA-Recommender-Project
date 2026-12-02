# Vehicle Recommender System

**DSA 4060XA — Recommender Systems · Individual Project · Option 37: Vehicle Recommender (Cars)**

> [!IMPORTANT]
> ### Live prototype: **[dsa4060-recommender-670444-justice.streamlit.app](https://dsa4060-recommender-670444-justice.streamlit.app/)**
> Pick the vehicles a household owns and get a ranked list with the reason for each. If the app has
> been idle it may take a few seconds to wake.

A recommender that suggests vehicles to a household from what it already owns and its budget,
body-type, fuel and usage profile — built on **real household vehicle-ownership data**, not
synthetic users.

---

## Problem definition

| Concept | In this project |
| --- | --- |
| **User** | A household (`HOUSEID`) — the real decision unit for a car purchase |
| **Item** | A vehicle nameplate + fuel class, e.g. *Toyota Prius [Hybrid/Electric]* |
| **Interaction** | Ownership — implicit, binary, unary |
| **Objective** | Rank the catalogue and return Top-N vehicles the household does not own |

Ownership is *revealed preference under a budget constraint*: stronger than a click, weaker than
a considered rating. Its limits are carried through the analysis rather than glossed over.

---

## Dataset at a glance

Measured directly from the cleaned data, not quoted from a dataset description:

| Metric | Value | Brief's minimum |
| --- | --- | --- |
| Interactions | **220,185** | 10,000 ✓ |
| Users (households) | **120,829** | 500 ✓ |
| Items (make+model+fuel) | **780** | 500 ✓ |
| Sparsity | **99.77%** | — |
| Households owning ≥2 items | **60.2%** | — |

Project 37's four signals all map to real columns: `HHFAMINC` (budget), `FUELTYPE`, `VEHTYPE`
(body type), `ANNMILES` (usage).

### Sources

| Dataset | Role | Licence |
| --- | --- | --- |
| [NHTS 2017](https://nhts.ornl.gov/downloads) (US DOT / FHWA, ORNL) | **Primary** — the interaction matrix | US public-domain |
| [cars.com catalogue](https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars-com) — 1.6M listings | Item enrichment: price position, body style, fuel economy, drivetrain (678 of 780 nameplates matched; 97% of ownership) | CC BY 4.0 |
| [OpinRank](https://archive.ics.uci.edu/dataset/205/opinrank+review+dataset) — 42,288 Edmunds reviews | Item text — tested as a content feature, did not help, not used by the final system | CC BY 4.0 |
| NHTS 2022 | Optional temporal comparison | US public-domain |

---

## Quick start

```bash
git clone https://github.com/jpchawanda1/DSA4060XA-Recommender-Project.git
cd DSA4060XA-Recommender-Project

python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter lab                                            # then run notebooks in order
```

The raw data (~290 MB, public, no accounts needed) is fetched separately — see
[`data/README.md`](data/README.md) for every source URL and what to extract where.

Once notebooks 01, 03 and 04 have been run (they write the cleaned data, the split and the
item features), the prototype runs on its own:

```bash
python3 -m streamlit run app/app.py                    # the web prototype
python app/demo.py --examples                          # the same thing on the command line
python app/demo.py --own "Toyota Camry [Gas]" --own "Honda CR-V [Gas]"
python app/demo.py --own "Toyota Prius [Hybrid/Electric]" --clean-fuel-slots 1
python app/demo.py --catalogue 30                      # list valid vehicle ids
```

`python3 -m streamlit` rather than a bare `streamlit`, because a `pip install --user` puts the
`streamlit` launcher somewhere that is often not on `PATH`. The app is a Streamlit script, so it
cannot be run with `python app/app.py` — it needs Streamlit's runtime driving it. The first page
load takes about 35 seconds while the model fits; it is cached from then on.

`app/demo.py` needs nothing beyond the project's own requirements, so it works where Streamlit
cannot be installed.

There is also an HTTP API, for testing the recommender or calling it from another program:

```bash
python app/api.py                                      # http://127.0.0.1:8000

curl -s localhost:8000/health
curl -s 'localhost:8000/catalogue?q=prius&limit=5'
curl -s -X POST localhost:8000/recommend -H 'Content-Type: application/json' \
  -d '{"owned": ["Toyota Camry [Gas]", "Honda CR-V [Gas]"], "n": 10, "clean_fuel_slots": 1}'
```

It is standard library only — no Flask, no FastAPI, nothing added to `requirements.txt`. The
model is fitted once in a background thread, so the socket binds immediately, `/health` reports
`loading` for about 35 seconds and then `ready`, and `/recommend` answers 503 with a retry hint
until it is. A request then costs about 15 ms. Each response carries the ranked slate with a
reason per row, the exact four-way score decomposition, every component's evidence, and the
slate's own properties.

To run it online rather than locally, the model is saved ahead of time in
[`model/advisor.pkl.xz`](model/advisor.pkl.xz) (11 MB), so a hosted copy loads in about a second
instead of fitting for 35–95 seconds and 1.7 GB of memory. The Streamlit app can be hosted free on
Streamlit Community Cloud straight from this repository, and the [`Dockerfile`](Dockerfile)
packages the HTTP API. [`docs/DEPLOY.md`](docs/DEPLOY.md) covers what was verified and how to
deploy each. The live copy is linked at the top of this page.

All three front ends call the same `src/serving.py`, so none of them can drift from the
evaluated model.

[`project-report.pdf`](project-report.pdf) and [`docs/PRESENTATION.pdf`](docs/PRESENTATION.pdf)
are generated by script: their figures and main tables are read from `images/` and
`data/cleaned/`, though some numbers quoted in the text are typed in. Both are committed, so a
reader never has to rebuild them.

`data/raw/` and `data/cleaned/` are **not committed** — 290 MB of redistributable but bulky
public data, plus 15 MB of artefacts that are fully reproducible from it. The folders themselves
are in the repository so a clean clone has the expected structure.
[`data/README.md`](data/README.md) documents every source with its URL and licence, what to
extract where, and which notebook writes which artefact.

Run the notebooks in numerical order. Notebook 01 writes the cleaned interaction data, notebook 03
writes the fixed train/test split, and notebook 04 writes the enriched item features — notebooks
05, 06 and 07 read all three, so they cannot be run first from a clean clone.

Runtimes on a laptop: notebooks 01–04 are a few minutes each; notebook 05 is about fifteen, almost
all of it the 48-model ALS hyperparameter sweep; notebook 06 is about five; notebook 07 is about
ten, most of it fitting the components three times and scoring 20,000 households through seven
re-ranking settings.

---

## Repository layout

```
vehicle-recommender-systems/
├── README.md
├── requirements.txt
├── data/               # see data/README.md — contents gitignored, folders kept
│   ├── raw/            # the four public datasets (~290 MB)
│   │   ├── nhts2017/   # vehpub.csv, hhpub.csv, codebook, make/model lookups
│   │   ├── nhts2022/   # optional temporal comparison
│   │   ├── carscom/    # 1.6M listing catalogue
│   │   └── opinrank/   # 42,288 Edmunds reviews over 597 models
│   └── cleaned/        # written by the notebooks in order (~15 MB)
├── notebooks/
│   ├── 01_data_understanding.ipynb   # week 1 — problem, provenance, cleaning, modelling plan
│   ├── 02_eda.ipynb                  # week 2 — sparsity, long tail, the four signals
│   ├── 03_baseline.ipynb             # week 2 — popularity baseline + Top-N
│   ├── 04_personalized_model.ipynb   # week 3 — item features, content-based, item-item + user-user CF
│   ├── 05_advanced_model.ipynb       # week 4 — PureSVD, ALS, weighted + switching hybrids
│   ├── 06_evaluation.ipynb           # week 4 — model comparison, segments, cold start
│   └── 07_prototype_and_responsibility.ipynb  # week 5 — serving check, interventions priced
├── src/
│   ├── config.py         # paths, NHTS code maps, modelling constants
│   ├── data_loading.py   # read + decode NHTS codes
│   ├── cleaning.py       # filtering with an audit trail
│   ├── interactions.py   # matrix, sparsity, leave-one-out split
│   ├── baseline.py       # popularity / segmented / random recommenders
│   ├── item_features.py  # cars.com + OpinRank enrichment, with a match audit
│   ├── scoring.py        # the score/Top-N interface every model implements
│   ├── content.py        # content-based filtering + cold-start segment model
│   ├── neighbourhood.py  # item-item and user-user CF, cosine and Pearson
│   ├── mf.py             # PureSVD and implicit-feedback ALS, from scratch
│   ├── hybrid.py         # weighted blend and switching hybrid
│   ├── evaluation.py     # ranking + beyond-accuracy metrics, selection rule
│   ├── serving.py        # week 5 — basket scoring, explanations, the two interventions
│   └── viz.py            # one chart style for the whole report
├── app/
│   ├── app.py            # week 5 — Streamlit prototype
│   ├── demo.py           # week 5 — the same prototype on the command line
│   └── api.py            # week 5 — HTTP API (standard library only)
├── images/              # figures used by the report
├── docs/
│   ├── DATA_FINDINGS.md
│   ├── RESPONSIBLE_RECOMMENDATION.md   # week 5 — the six issues, measured
│   └── PRESENTATION.pdf                # generated
└── project-report.pdf                  # generated
```

---

## Progress

- [x] **Week 1** — problem definition, dataset choice and provenance, missing-value and duplicate
      audit, item-granularity decision, cleaning with audit trail, modelling plan
- [x] **Week 2** — interaction matrix and sparsity analysis, EDA on all four signals, popularity
      baseline with Top-N output and measured evaluation
- [x] **Week 3** — item features built from the cars.com catalogue, content-based filtering,
      item-item and user-user CF with cosine and Pearson, Top-N for example households, and a
      validation split so nothing is tuned on test
- [x] **Week 4** — PureSVD and implicit-feedback ALS written from scratch, weighted and switching
      hybrids, full model comparison with ranking and beyond-accuracy metrics, segment and
      cold-start analysis, bootstrap confidence intervals
- [x] **Week 5** — basket-based serving layer checked against the evaluated models, Streamlit
      and CLI prototypes with a reason per recommendation, two responsible-recommendation
      interventions implemented and priced, the responsible analysis, the final report and the
      defence deck

### Results (test split, K = 10, 72,725 evaluable households)

Every model fitted on the training split, hyperparameters chosen on a separate validation split,
no setting chosen on test. Full table in `notebooks/06_evaluation.ipynb`.

| Model | Week | HitRate@10 | NDCG@10 | vs baseline | Coverage@10 | Personalisation@10 | Serendipity@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random (floor) | 2 | 0.014 | 0.006 | −95% | 0.926 | 0.986 | 0.011 |
| Popularity | 2 | 0.228 | 0.120 | — | 0.018 | 0.051 | 0.000 |
| Popularity by income | 2 | 0.234 | 0.122 | +1.6% | 0.040 | 0.267 | 0.029 |
| Content-based | 3 | 0.074 | 0.039 | −67% | **0.994** | **0.969** | 0.053 |
| User-user CF | 3 | 0.244 | 0.133 | +10.6% | 0.528 | 0.607 | **0.077** |
| **Item-item CF** | 3 | **0.250** | **0.135** | **+12.5%** | 0.315 | 0.460 | 0.062 |
| Segment centroid (cold start) | 4 | 0.108 | 0.055 | −55% | 0.062 | 0.491 | 0.026 |
| PureSVD (4 factors) | 4 | 0.228 | 0.120 | +0.3% | 0.049 | 0.234 | 0.027 |
| ALS (48 factors) | 4 | 0.238 | 0.130 | +8.2% | 0.112 | 0.164 | 0.022 |
| Switching hybrid | 4 | 0.238 | 0.125 | +4.4% | 0.165 | 0.181 | 0.017 |
| **Weighted hybrid** | 4 | **0.250** | **0.135** | **+12.0%** | 0.344 | 0.361 | 0.054 |

**Popularity is beaten, and the win is not only on accuracy.** Week 2 called it hard to beat; it
finishes eighth of eleven. Item-item CF and the weighted hybrid are ~12% above it on NDCG@10 with
bootstrap confidence intervals clear of zero — while showing 18–19× as much of the catalogue.

**The two leaders are statistically tied with each other** (paired bootstrap over households:
−0.0003, 95% CI [−0.0022, +0.0018]), which is why the final model is argued on coverage,
personalisation, cold start and explainability rather than on a third decimal place.

**Popularity gets worse as the training history grows** (23.3% with one vehicle to 19.6% with
four or more; the history is one fewer than the household owns, because one is held out), so the
baseline is weakest on the households that own the most vehicles. The weighted hybrid is the best
model for the 72% of test households with one vehicle in training. For the other 28%, user-user CF
has the highest hit rate in every band.

**Cold start is weak, and it is not neutral.** The prototype's list for a household with no
history blends popularity with the average vehicle of its income and urban/rural segment. It reaches
0.203 HitRate@10, **below plain popularity's 0.232**, which asks the visitor nothing. The part that
varies by segment works *because* income and geography predict what people own, which is the same
mechanism behind the fuel-type problem in the limitations below. Serving popularity instead is the
recommended fix; it has not yet been made.

**Chosen model: the weighted hybrid** — weights chosen on validation before it was scored on test, tied
for best accuracy on test, best on households with one vehicle in training, broader than the other
leader, and of the two leaders the only one that can serve a household with no history. What it gives
up against item-item CF is stated in notebook 06, section 9: less personalisation, less serendipity,
a lower hit rate on longer histories, and an explanation that names a component rather than a vehicle
(closed in week 5).

---

## The prototype

`app/app.py` (Streamlit) and `app/demo.py` (command line) are two front ends over one serving
layer, `src/serving.py`. A visitor names the vehicles the household owns and gets a Top-10, each
row carrying a reason that names a vehicle, a feature or a household count. Two of the ten rows for
a household owning a Toyota Camry and a Honda CR-V:

```
 1. Honda Accord  (Car, Gas, upper-mid, $11,126)
      households that own Honda CR-V [Gas] (57% of the evidence) and Toyota Camry [Gas]
      (43% of the evidence) often own this too
 3. Toyota Corolla  (Car, Gas, mid, $10,919)
      households that own Toyota Camry [Gas] (76% of the evidence) and Honda CR-V [Gas]
      (24% of the evidence) often own this too
```

**The problem the serving layer solves.** Every model in weeks 3–4 scores households *by survey
id* — each stores a user index built at fit time, and a household that was not in training gets a
fallback. That is right for offline evaluation and useless for a visitor who has just typed two
cars into a form. `serving.py` evaluates each component's own scoring equation against an
arbitrary *basket* instead: popularity is basket-free, content takes the normalised mean of the
basket's feature rows, item-item sums the fitted similarity rows, and ALS folds the basket in with
one *f*×*f* solve. Nothing refits per visitor — about 10 ms to recommend against about 35 s to fit.

**It is checked, not assumed.** Notebook 07 replays real training households through the basket
path and compares against each fitted model's own `score_users`:

| Component | Mean abs. difference | Spearman rho | Top-10 overlap |
| --- | --- | --- | --- |
| Popularity | 0 | 1.000000 | 1.00 |
| Content | 4.6e-09 | 0.999999 | 0.997 |
| Item-item | 0 | 1.000000 | 1.00 |
| ALS | 3.8e-07 | 0.999869 | 1.00 |

ALS is the only one that cannot agree exactly: `fit` alternates and ends on the *item* step, so
the stored user factors are half an iteration behind the solve `fold_in` performs against the
final item factors. Fold-in is the more current of the two and the only option for a household
that was never fitted, so the prototype uses it knowingly and the difference is reported.

**Explainability, a weakness of the chosen model.** A weighted blend of per-household
normalised scores decomposes *exactly* into component shares, so no surrogate model is needed. The
prototype shows that decomposition and gives the headline sentence to whichever component has
concrete evidence to offer. No weight changed, so nothing in notebook 06 changed.

---

## Responsible recommendation

Full analysis in [`docs/RESPONSIBLE_RECOMMENDATION.md`](docs/RESPONSIBLE_RECOMMENDATION.md);
measurements in notebook 07. Six issues, four of them measured.

**Hybrids and electrics are 19% of the catalogue and 0.35% of the recommendation slots**, and the
share is 2.0× higher for the top income bracket than the bottom — in models that are never given
income as an input. Reserving slots for the best-scoring clean-fuel candidate fixes the output
cheaply:

| Intervention | Clean-fuel share of slots | NDCG@10 | Cost |
| --- | --- | --- | --- |
| As evaluated | 0.35% | 0.1370 | — |
| **1 slot of 10 (recommended)** | **10.0%** | 0.1350 | **−1.5%** |
| 2 slots of 10 | 20.0% | 0.1301 | −5.1% |
| 3 slots of 10 | 30.0% | 0.1236 | −9.8% |

The second slot costs about 2.4 times as much as the first for the same gain, so one slot is the
recommended setting. The prototype leaves the control off until a user turns it on.

**Privacy is a measurement here, not a promise.** To an attribute-only model, a household's income
bracket is worth **+2.3% of NDCG@10** over knowing only whether it is urban or rural, and the list
built from both questions is less accurate than plain popularity. The prototype asks them *only* when
the household owns nothing, says so on screen, and stores nothing; the evidence says it should not
need to ask at all. **Ask for a car, not a salary.**

**A diversity re-rank was priced and rejected as a default**: at λ = 0.2 it costs 1.8% of NDCG@10
and *reduces* catalogue coverage (0.276 → 0.249 on the sweep sample). Varying each list is not the
same as widening the catalogue.

---

## Key design decisions

1. **Item = make + model + fuel class (780 items).** Five granularities were compared on measured
   density (notebook 01). `make+model` alone gives 442 items — below the brief's 500 minimum —
   while `make+model+year` leaves a median of only 9 interactions per item. Fuel class is one of
   Project 37's named signals and a hybrid genuinely differs from its petrol twin, so the split is
   substantive rather than a device to clear the threshold.

2. **Leave-one-out split.** NHTS has no acquisition timestamps, so a temporal split is impossible;
   with a mean of 1.8 items per household a random split would strand many users with an empty
   training profile. Single-vehicle households stay wholly in training, so evaluation covers the
   60% of households owning 2+ vehicles.

3. **No MAE/RMSE.** Ownership is binary with no rating, so there is no rating to predict. The
   brief requires rating metrics only "where the model predicts ratings".

4. **NHTS sentinel codes handled explicitly.** The survey encodes non-response as `-1/-7/-8/-9`
   and suppresses `MODEL` as `XXXXX` where make+model could re-identify a household. Every numeric
   column is converted through a helper that maps these to `NaN` first — a naive `mean()` on the
   raw column silently averages in `-9`.

5. **Price is a within-model-year ratio, not a median listing price.** The cars.com scrape is a
   2026 snapshot — median model year 2026, only 0.3% pre-2000 — so a per-nameplate median price
   would mostly measure whether the nameplate is still sold new. Dividing each listing by the
   median price of its own model year gives a vintage-free price position. It validates against
   NHTS: the index correlates with the median income of each vehicle's owners, computed from the
   survey and never touching cars.com, at Spearman ρ = 0.37.

6. **Ordered item features are thermometer-encoded.** With a one-hot, "budget" is exactly as far
   from "lower-mid" as from "premium". Encoding level *k* as ones in positions 0..*k* makes
   similarity decay along the scale, which is what a price tier or an era should do. Every feature
   block is row-normalised before weighting, so a block's declared weight is its real influence
   rather than a function of how many columns it happens to have.

7. **One selection rule, declared before the first sweep.** Among settings within 2% of the best
   validation NDCG@10, take the highest catalogue coverage. It lives in
   `evaluation.select_by_rule` and every hyperparameter in weeks 3–4 goes through it, so no choice
   can drift towards whatever a particular table favours. No setting is chosen on the test split.

8. **Ties are broken at random, and the lack of signal is reported.** Every model leaves some
   households with no signal at all, and then all 780 items tie on one score. Resolved by array
   position, those households would all be shown the alphabetically first vehicles, and the hit
   rate would measure whether "Acura CL" is a common car. `ScoreRecommender.signal_report` reports
   how often a model can distinguish anything — for user-user CF at 50 neighbours, the answer is
   0.4 vehicles out of 780.

9. **ALS implemented directly rather than imported.** The brief requires every algorithm to be
   explainable on demand. With only 780 items, every `yᵢyᵢᵀ` can be precomputed and flattened, so
   the per-household Hessians for a whole block come from one sparse product and a batched
   `np.linalg.solve` — a full pass over 120,829 households takes seconds. It also needs the
   *opposite* hyperparameters to the Hu et al. paper: low α and heavy regularisation, because a
   household owns each vehicle exactly once and a large α just memorises single observations.

---

## Known limitations

- Ownership is not preference: a household may have inherited a car or bought the only one it
  could afford.
- Severe popularity bias — the top 50 of 780 items carry most of all ownership (Gini in notebook 02).
- **The system almost never recommends a cleaner vehicle, and what little it does tilts upward
  with income.** Measured in notebook 06 on the chosen model: hybrid and electric vehicles
  make up under 0.5% of its recommendation slots, and that share rises by roughly three quarters
  from the $10,000–$14,999 bracket to the $200,000-plus bracket — in models that are never given
  income as an input. Notebook 07 isolates the same effect on the chosen model alone: 0.35% of
  slots against 19% of the catalogue, with the top income bracket 2.0× the bottom. Both effects
  are inherited from the training signal: the popularity-weighted head of the distribution
  suppresses the category for everyone, and lower-income households own fewer hybrids, so
  co-ownership and latent factors learn to offer them fewer still. Week 5 mitigates it with a
  clean-fuel slate quota rather than by retuning — one reserved slot of ten moves exposure to 10%
  of slots for 1.5% of NDCG@10 — but the mitigation changes the output, not the belief: the model
  still thinks hybrids are unlikely, and it is right about the 2017 data. Fixing the belief needs
  different training data.
- Accuracy is otherwise flat across income brackets, with one exception: every model drops sharply
  for households earning $200,000 or more, whose vehicles are the least like anyone else's.
- **The two best models are not distinguishable from each other on accuracy.** Item-item CF and the
  weighted hybrid differ by 0.0003 of HitRate@10, with a paired bootstrap interval over the 72,725
  test households spanning zero. Every other model is significantly behind both. So the choice
  between the top two rests on coverage, personalisation, cold start and explainability, and
  "best NDCG" between them would have been a claim about noise.
- Hyperparameters are chosen on validation households owning three or more vehicles, because
  holding out a second item requires it — a slightly different population from the test set.
- Households owning a single vehicle (39.8%) are never evaluated: holding it out leaves no history.
- The test split was not unseen when week 4 was designed: week 3 reported on it, and notebook 05
  broke PureSVD and ALS down by profile size on it before the blend weights were searched on
  validation. No setting was chosen on it.
- The prototype's cold-start list is less accurate than popularity alone (0.203 against 0.232
  HitRate@10).
- Item features come from a 2026 cars.com snapshot matched at *nameplate* level, not vehicle level:
  678 of 780 items match a nameplate (97% of ownership) and the rest fall back to a make or
  body-type median, flagged in `price_source`.
- User-user CF only becomes accurate at ~5,000 neighbours, where it is a smoothed popularity model
  rather than a personal one. "Most active household" also means large and rural, not enthusiast,
  so user-user similarity partly encodes household size and geography.
- Owner review text (OpinRank) was built as a content feature and **measured to be no help**; the
  final system does not use it.
- US-specific and 2017-vintage; the US fleet skews far more to pickups and large SUVs than Kenya's.

---

## Acknowledgements

- **NHTS 2017** — US Department of Transportation, Federal Highway Administration; distributed by
  Oak Ridge National Laboratory. Citation in `data/raw/nhts2017/Citation.docx`.
- **OpinRank** — Ganesan, K. and Zhai, C. *Opinion-Based Entity Ranking*, UCI ML Repository
  dataset 205.
- **cars.com catalogue** — `KTHESAT/usa-used-car-market-cars-com` on Hugging Face (CC BY 4.0).
- Built with pandas, NumPy, SciPy, scikit-learn and Matplotlib.

Individual project. All modelling decisions, analysis and code are my own work; external datasets
and libraries are credited above.
