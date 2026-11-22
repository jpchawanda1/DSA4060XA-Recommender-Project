# Vehicle Recommender System

**DSA 4060XA — Recommender Systems · Individual Project · Option 37: Vehicle Recommender (Cars)**

A recommender that suggests vehicles to a household from what it already owns and its budget,
body-type, fuel and usage profile — built on **real household vehicle-ownership data**, not
synthetic users.

---

## The problem this project had to solve first

Project 37 asks for a recommender over cars. The obvious data sources all fail, because buying a
car is a once-every-several-years event:

| Source | Users | Items are cars | Car attributes | Verdict |
| --- | --- | --- | --- | --- |
| cars.com / CarGurus / Craigslist listings | ✗ none | ✓ | ✓ | catalogue only |
| Edmunds / OpinRank reviews | ✗ name collisions | ✓ | text only | no usable user matrix |
| Amazon Reviews "Automotive" | ✓ 8.0M | ✗ *parts* | ✓ | wrong items |
| FINN.no Slates | ✓ 2.3M | ✓ listings | ✗ anonymised | no content features |

The resolution is the **2017 National Household Travel Survey**, where each record is *one vehicle
owned by one household*. The household is the user, the vehicle is the item, and ownership is the
interaction — all real and observed. The full survey of ~15 candidate datasets, with measured
numbers and the reason each was rejected, is in **[`docs/DATA_FINDINGS.md`](docs/DATA_FINDINGS.md)**.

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
| Interactions | **220,185** | 10,000 ✅ |
| Users (households) | **120,829** | 500 ✅ |
| Items (make+model+fuel) | **780** | 500 ✅ |
| Sparsity | **99.77%** | — |
| Households owning ≥2 items | **60.2%** | — |

Project 37's four signals all map to real columns: `HHFAMINC` (budget), `FUELTYPE`, `VEHTYPE`
(body type), `ANNMILES` (usage).

### Sources

| Dataset | Role | Licence |
| --- | --- | --- |
| [NHTS 2017](https://nhts.ornl.gov/downloads) (US DOT / FHWA, ORNL) | **Primary** — the interaction matrix | US public-domain |
| [cars.com catalogue](https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars-com) — 1.6M listings | Item enrichment: real prices and specs | CC BY 4.0 |
| [OpinRank](https://archive.ics.uci.edu/dataset/205/opinrank+review+dataset) — 42,288 Edmunds reviews | Item text for content profiles and explanations | CC BY 4.0 |
| NHTS 2022 | Optional temporal comparison | US public-domain |

---

## Quick start

```bash
git clone <your-repo-url>
cd vehicle-recommender-systems

python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_data.py                        # ~290 MB, public, no accounts needed
jupyter lab                                            # then run notebooks in order
```

`data/raw/` is **not committed** — it is 290 MB of redistributable but bulky public data.
`scripts/download_data.py` fetches every file and rebuilds the NHTS make/model lookups by parsing
the official codebook PDF, so the pipeline reproduces from a clean clone.

Run the notebooks in numerical order; notebook 01 writes the cleaned artefacts the rest depend on.

---

## Repository layout

```
vehicle-recommender-systems/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/            # downloaded by scripts/download_data.py (gitignored)
│   │   ├── nhts2017/   # vehpub.csv, hhpub.csv, codebook, make/model lookups
│   │   ├── nhts2022/   # optional temporal comparison
│   │   ├── carscom/    # 1.6M listing catalogue
│   │   └── opinrank/   # 42,288 Edmunds reviews over 597 models
│   └── cleaned/        # written by notebook 01 (gitignored)
├── notebooks/
│   ├── 01_data_understanding.ipynb   # week 1 — problem, provenance, cleaning, modelling plan
│   ├── 02_eda.ipynb                  # week 2 — sparsity, long tail, the four signals
│   ├── 03_baseline.ipynb             # week 2 — popularity baseline + Top-N
│   ├── 04_personalized_model.ipynb   # week 3 — content-based + neighbourhood CF
│   ├── 05_advanced_model.ipynb       # week 4 — matrix factorisation / hybrid
│   └── 06_evaluation.ipynb           # week 4 — model comparison
├── src/
│   ├── config.py        # paths, NHTS code maps, modelling constants
│   ├── data_loading.py  # read + decode NHTS codes
│   ├── cleaning.py      # filtering with an audit trail
│   ├── interactions.py  # matrix, sparsity, leave-one-out split
│   ├── baseline.py      # popularity / segmented / random recommenders
│   ├── evaluation.py    # ranking + beyond-accuracy metrics
│   └── viz.py           # one chart style for the whole report
├── scripts/download_data.py
├── app/                 # week 5 prototype
├── images/              # figures used by the report
└── docs/DATA_FINDINGS.md
```

---

## Progress

- [x] **Week 1** — problem definition, dataset choice and provenance, missing-value and duplicate
      audit, item-granularity decision, cleaning with audit trail, modelling plan
- [x] **Week 2** — interaction matrix and sparsity analysis, EDA on all four signals, popularity
      baseline with Top-N output and measured evaluation
- [ ] **Week 3** — content-based filtering and neighbourhood collaborative filtering
- [ ] **Week 4** — matrix factorisation / hybrid, full model comparison
- [ ] **Week 5** — prototype, responsible-recommendation analysis, final report

### Results so far (K = 10, leave-one-out, 72,725 evaluable households)

| Model | HitRate@10 | NDCG@10 | Coverage@10 | Items ever shown |
| --- | --- | --- | --- | --- |
| Random (floor) | 0.014 | 0.006 | 0.926 | — |
| **Popularity** | **0.228** | **0.120** | 0.018 | **13 of 780** |
| Popularity by income | 0.234 | 0.122 | 0.040 | — |
| Popularity by life-cycle | 0.235 | 0.122 | 0.036 | — |

Popularity is a strong accuracy baseline and a terrible recommender: across 20,000 households it
only ever shows **13 of the 780 vehicles**. Segmenting it by income or life-cycle barely moves
accuracy, because the same handful of vehicles heads every segment. Beating popularity on
accuracy *while* improving coverage is the bar for weeks 3–4.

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

---

## Known limitations

- Ownership is not preference: a household may have inherited a car or bought the only one it
  could afford.
- Severe popularity bias — the top 50 of 780 items carry most of all ownership (Gini in notebook 02).
- Hybrid/electric ownership rises from 0.8% to 5.7% across income brackets, so a model
  conditioning on income risks steering lower-income households away from cleaner vehicles.
- US-specific and 2017-vintage; the US fleet skews far more to pickups and large SUVs than Kenya's.
- "Most active household" means large and rural, not enthusiast — user-user similarity partly
  encodes household size and geography.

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
