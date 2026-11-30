# Project 37 — Vehicle Recommender: Data Survey

**DSA 4060XA Individual Recommender Systems Project**
Dataset search and verification, 22 November 2026.

> **Outcome: solved.** The 2017 **NHTS** vehicle file gives real users, real cars, and all four
> of Project 37's signals, and clears every minimum in the brief by a wide margin — with no
> synthetic data and no lecturer approval required. Details in §2.

---

## 1. What Project 37 asks for

| Field | Value |
| --- | --- |
| Option | **#37 Vehicle Recommender** |
| What is recommended | Cars |
| Possible signals | Budget, fuel type, body type, usage |

Relevant minimums from §3–§4 of the brief:

- **Dataset:** "Aim for at least 10,000 user–item interactions, 500 users, and 500 items."
- Needs a clear **user identifier**, **item identifier**, and **interaction signal**.
- Popularity baseline + personalised model (content-based OR neighbourhood CF) + advanced
  model (MF/SVD/latent factor OR justified hybrid).
- Evaluation: ≥2 Top-K ranking metrics, ≥2 beyond-accuracy measures; MAE/RMSE *where the
  model predicts ratings*.
- §12: "**Do not fabricate users, results or evaluation scores.**"

The difficulty of #37 is that buying a car is a once-every-few-years event, so the obvious
sources (listing sites, review sites) have either no users or no repeat users. The answer is
not a listings or review dataset at all — it is a **national travel survey**, where the
household is the user and the vehicles it owns are the items.

---

## 2. Recommended primary dataset — 2017 NHTS vehicle file

| | |
| --- | --- |
| Source | **US DOT / FHWA National Household Travel Survey 2017**, public use v1.2 (Aug 2020) |
| Host | Oak Ridge National Laboratory — https://nhts.ornl.gov/downloads |
| Cost / access | Free, public, no registration |
| Local path | `data/raw/nhts2017/vehpub.csv` (91 MB), `hhpub.csv` (39 MB) |
| Codebook | `data/raw/nhts2017/codebook_v1.2.pdf` (104 pp.) |
| Citation | `data/raw/nhts2017/Citation.docx` |

### 2.1 Structure

Each row of `vehpub.csv` is **one vehicle owned by one household** — a genuine, observed
user–item interaction (ownership), not a rating and not a proxy.

- **User** = `HOUSEID`
- **Item** = `MAKE` + `MODEL` (+ `VEHYEAR`)
- **Interaction** = ownership (implicit, binary, revealed preference)

### 2.2 Measured scale — all figures computed from the downloaded file

| Metric | Raw file | Cars only, decoded<sup>†</sup> | Brief minimum |
| --- | --- | --- | --- |
| Interactions | **256,115** | **230,200** | 10,000 ✓ |
| Users (households) | **123,447** | **121,130** | 500 ✓ |
| Items (make+model) | 592 | 444 | 500 — see §2.5 |
| Items (make+model+year) | 11,348 | **7,749** | 500 ✓ |
| Mean items per user | 2.07 | 1.90 | — |
| Users with ≥2 items | 81,913 (66.4%) | 75,725 (62.5%) | — |
| Matrix sparsity | — | **99.572%** | — |

<sup>†</sup> `VEHTYPE` 01–04 only (car/van/SUV/pickup), with make and model successfully decoded.

Sparsity of 99.57% is in the same range as MovieLens, so the matrix behaves like a normal
CF problem. **62.5% of households own two or more vehicles**, which is what makes genuine
co-occurrence — and therefore collaborative filtering and matrix factorisation — possible.
This is the property every other car dataset lacks.

Most-owned items are plausible and interpretable, a good sign for the popularity baseline:

```
Ford F-Series pickup                          11,041
Chevrolet C, K, R, V-Series pickup/Silverado   7,541
Toyota Camry                                   7,065
Honda Accord                                   6,463
Honda Civic/CRX, del Sol                       5,072
Dodge Ram Pickup                               4,781
Honda CR-V                                     4,690
Toyota Corolla                                 4,395
Toyota Prius                                   3,687
```

### 2.3 All four of #37's signals are present

| Brief signal | NHTS variable | Coding |
| --- | --- | --- |
| **Budget** | `HHFAMINC` | 11 household income brackets (+ `GSCOST`, `GSTOTCST` annual fuel cost) |
| **Fuel type** | `FUELTYPE` | 01=Gas, 02=Diesel, 03=Hybrid/electric/alternative, 97=Other; plus `HYBRID`, `HFUEL` |
| **Body type** | `VEHTYPE` | 01=Car/Station Wagon, 02=Van, 03=SUV, 04=Pickup, 05=Other truck, 06=RV, 07=Motorcycle |
| **Usage** | `ANNMILES`, `OD_READ`, `BESTMILE` | self-reported annual miles, odometer, ORNL-imputed best estimate |

Extra context features, usable for cold start and for the fairness/bias discussion:
`HHSIZE`, `HHVEHCNT`, `DRVRCNT`, `WRKCOUNT`, `NUMADLT`, `LIF_CYC` (life-cycle class),
`HOMEOWN`, `HHSTATE`, `URBRUR`, `URBANSIZE`, `MSACAT`, `CENSUS_D`, `HH_RACE`, `HH_HISP`,
`VEHOWNED`/`VEHOWNMO` (ownership duration), `WTHHFIN` (survey weight).

### 2.4 Make/model decoding — already done

`MAKE` and `MODEL` ship as numeric codes (`49`, `49032`), decodable only from the 104-page
codebook PDF. I parsed the codebook's code tables into two lookup CSVs:

- `data/raw/nhts2017/nhts_make_codes.csv` — **54 makes** (`49` → Toyota, `20` → Chevrolet, …)
- `data/raw/nhts2017/nhts_model_codes.csv` — **460 models** (`49032` → Prius, `2403` → Wrangler, …)

Measured join coverage against the 256,115 records:

| | Records | Share |
| --- | --- | --- |
| `MAKE` decoded | 254,064 | 99.20% |
| `MODEL` decoded | 240,471 | 93.89% |
| `MODEL` = `-8`/`-88` ("I don't know") | 4,544 | 1.77% |
| `MODEL` = `XXXXX` (suppressed for confidentiality) | 10,505 | 4.10% |
| Genuinely unparsed codes (`12880`, `42036`) | 595 | 0.23% |

So ~94% decodes cleanly, and nearly all the remainder is *legitimate* missingness that the
survey itself introduced — which is exactly the kind of thing the brief wants justified in
Week 2 rather than hidden.

### 2.5 Honest caveats to state in the report

1. **Item granularity is a real design decision.** At make+model, cars-only gives **444
   items — just under the 500 bar**. Three defensible resolutions, and the trade-off is worth
   defending in the oral exam (3 marks):
   - make+model+year → 7,749 items, but much sparser and splits a nameplate across years;
   - make+model over *all* `VEHTYPE` → 592 items, but includes motorcycles and RVs;
   - make+model+era bucket (e.g. 5-year generations) → a middle ground.
2. **Ownership is not preference.** A household may own a car it inherited, or that it can
   merely afford. Ownership is revealed preference under budget constraint — weaker than a
   rating, stronger than a click. Say so explicitly.
3. **No ratings**, so MAE/RMSE do not apply. The brief permits this: rating metrics are
   required only "where the model predicts ratings." Use Precision@K, Recall@K, NDCG@K, MAP@K
   plus coverage, novelty, diversity and popularity bias — all computable here.
4. **Popularity bias is severe and real.** Pickups and a few sedans dominate. This is an
   asset: it gives the 6-mark responsible-recommendation section genuine substance.
5. **Survey weights.** `WTHHFIN` exists because the sample is not self-weighting. Unweighted
   analysis is fine for a recommender, but state that you are modelling the *sample*.
6. **US-specific and 2017-vintage.** Worth naming as a limitation, especially from a Kenyan
   vantage point — the US fleet skews far more to pickups and large SUVs than Kenya's.
7. **Privacy.** `MODEL` is suppressed (`XXXXX`) for 4% of records precisely because
   vehicle + geography can re-identify a household. That is a concrete, real example for the
   privacy discussion, not a hypothetical one.

### 2.6 Optional extension — 2022 NHTS

Staged at `data/raw/nhts2022/` (`vehv2pub.csv`, `hhv2pub.csv`). Much smaller:
**7,893 households, 14,684 vehicles.** Still clears the 10,000-interaction bar on its own,
but its real value is as a **temporal comparison** — e.g. how hybrid/EV ownership shifted
between 2017 and 2022, or whether a model trained on 2017 still ranks well in 2022.

---

## 3. Recommended secondary dataset — cars.com catalogue

Use this to enrich NHTS items with real prices and specs, which turns "budget" from an
income bracket into actual dollars and enables content-based filtering and attribute-based
explanations.

| | |
| --- | --- |
| Source | `KTHESAT/usa-used-car-market-cars-com` (Hugging Face), scraped from cars.com |
| Licence | **CC BY 4.0** |
| Rows | **1,614,161 listings**, 30 columns |
| Local path | `data/raw/carscom/usa_used_cars_carscom_1_6m.parquet` (132 MB) |

| Grouping | Distinct |
| --- | --- |
| make | 99 |
| make + model | 1,780 |
| make + model + year | 11,942 |
| make + model + trim | 20,967 |

| Brief signal | Column | Measured |
| --- | --- | --- |
| Budget | `price_usd` | median $38,222; 5–95% $10,599–$97,160; max $21,996,000 (outlier) |
| Fuel type | `fuel` | Gasoline 1.34M · Hybrid 79k · Electric 53k · Diesel 52k |
| Body type | `body_type` | SUV 996,805 · Sedan 233,048 · Truck 218,701 · Hatchback 45,970 · Coupe 38,114 |
| Usage | `mileage_miles`, `drivetrain`, `transmission`, `mpg` | mileage median 10,436 |

**Cleaning work this justifies (10 marks):** `fuel` has overlapping labels
(`Gasoline`/`Gas`/`Regular gasoline`/`Premium gasoline`, `E85 Flex Fuel`/`Flexible Fuel`,
a literal `"null"`); missing rates are `mpg` 59.17%, `transmission` 48.07%, `msrp_usd`
50.06%, `mileage_miles` 12.27%; `price_usd` spans $1 to $22M. Note also that `year` has a
median of 2026 and mileage a 5th percentile of 2 miles — this is largely **current dealer
inventory**, not a historical used-car set, so joining it to 2017 NHTS matches *nameplates*,
not individual vehicles. Say that explicitly.

**Join key:** normalised make + model (+ year where available). Expect partial coverage —
NHTS includes nameplates discontinued before 2026.

### 3.1 What the join actually produced (built in week 3)

Implemented in `src/item_features.py` and reported in notebook 04. Recorded here because the
coverage and the failure modes are data findings, not modelling choices.

| Match level | Items | Share of items | Share of all ownership |
| --- | --- | --- | --- |
| exact normalised make+model | 453 | 58.1% | 63.1% |
| one of the `/`-separated aliases | 136 | 17.4% | 18.3% |
| curated crosswalk entry | 89 | 11.4% | 15.8% |
| **nameplate level (the three above)** | **678** | **86.9%** | **97.2%** |
| make-level median only | 47 | 6.0% | 1.6% |
| NHTS label is not a nameplate | 55 | 7.1% | 1.2% |

Three findings worth carrying into the report:

1. **Automatic fuzzy matching had to be abandoned.** Substring matching inside a make
   produced wrong joins — a miscoded `BMW / 750cc and over` motorcycle matched a car, and
   `BMW / 1-Series` matched a five-listing group at $90,390. It was replaced by alias
   splitting plus a hand-written 56-entry crosswalk, every entry a declared judgement
   (`Ford / F-Series pickup` → `F-150`, `Toyota / Scion xB` → `Scion / xB`).
2. **Raw listing price is the wrong feature; a within-year price ratio is the right one.**
   The listings' median model year is 2026 and only 0.3% are pre-2000, so a per-nameplate
   median price mostly measures *whether the nameplate is still sold new*. Dividing each
   listing by the median price of its own model year gives a vintage-free price position.
3. **Fuel economy must be matched on vintage and fuel class, not just on the nameplate.**
   All-years median mpg for `Toyota / Camry` is 46, because the 2026 Camry is hybrid-only;
   restricted to model year ≤ 2018 it is 30, which is what a 2017 household actually owns.
   cars.com also sells hybrids as separate nameplates (`Camry Hybrid`), so hybrid items are
   matched to the suffixed name first.

**The price feature validates against NHTS externally.** The cars.com price index correlates
with the median income of the households that own each vehicle — computed from the survey and
never touching cars.com — at Spearman ρ = 0.37 (p ≈ 2e-22) on the nameplate-matched items.

---

## 4. Optional third dataset — OpinRank Edmunds reviews

| | |
| --- | --- |
| Source | UCI ML Repository dataset 205 (Ganesan & Zhai) · CC BY 4.0 |
| Local path | `data/raw/opinrank/cars/{2007,2008,2009}/` (598 files, 29 MB) |
| Content | **42,288 reviews** over **597 car models**, fields `DOCNO`/`DATE`/`AUTHOR`/`TEXT`/`FAVORITE` |

Useful as **item-side text** for TF-IDF content profiles and for generating human-readable
explanations ("owners of this model mention reliability and fuel economy").

**It cannot be used as a user–item matrix, and this is worth writing up as a rejected
alternative** — it demonstrates exactly the judgement the rubric rewards:

- **No rating field** at all; only date, author, free text and a "favorite" blurb.
- **`AUTHOR` is a display name, not an identity.** 41,748 authored records over 28,947
  distinct strings, topped by bare first names: `Mike` ×288, `John` ×225, `Dave` ×224,
  `Chris` ×164, `Steve` ×148. Treating `Mike` as one user merges hundreds of people — the
  fabrication §12 forbids.
- Filtering to plausibly-unique names does not rescue it:

| Keep names appearing ≤N times | Users with ≥2 distinct cars | (user, car) pairs |
| --- | --- | --- |
| 2 | 1,150 | 2,300 |
| 3 | 1,541 | 3,367 |
| 5 | 1,846 | 4,632 |
| 8 | 2,017 | 5,729 |

  The best case is ~1,850 users / ~4,632 interactions — **below the 10,000 bar** — and the
  survivors include `jt`, `rg`, `kg`, `CD`, `AB` and `GREAT CAR`, i.e. people typing anything
  into the name box. Keeping all names with ≤5 reviews gives 28,500 users over 596 items at
  **1.1 interactions per user**, so there is almost no co-occurrence and CF is meaningless.

### 4.1 Outcome: tested as a content feature in week 3, and rejected

The plan in notebook 01 was to use the review text as a content feature block. It was built
(TF-IDF, 4,000 terms, `src/item_features.load_review_text`) and measured on the validation
split in notebook 04 — and it does not work:

| Content features | HitRate@10 | NDCG@10 | Coverage@10 |
| --- | --- | --- | --- |
| structured attributes only | 0.063 | 0.0332 | 98.5% |
| review text only | 0.033 | 0.0138 | 55.6% |
| attributes + 0.5 × text | 0.060 | 0.0321 | 98.8% |

Two reasons, both measurable. Coverage: after alias matching, the reviews reach 57.8% of
items (81% of ownership), so for the rest the text block is all zeros and item-to-item
similarities are no longer comparable across the catalogue. Content: owner reviews are mostly
about *ownership experience* — reliability, dealers, mileage — which barely separates a
minivan from a sports car, while the structured blocks already carry the distinctions that do.

The text is therefore left out of the model. It could support explanations ("owners of this model
talk about …"), but the week 5 prototype does not use it: its reasons come from the four model
components.

---

## 5. Full repository sweep — everything checked

### 5.1 Considered seriously, then rejected

| Dataset | Scale | Why rejected |
| --- | --- | --- |
| **Amazon Reviews 2023 "Automotive"** (McAuley Lab, UCSD) | 8.0M users / 2.0M items / 20.0M ratings | Real `user_id`, 1–5 stars, timestamps, price metadata — meets every minimum. But items are **parts and accessories, not cars**; closer to option #17, and "fuel type / body type" are meaningless for a wiper blade. Landing page states no licence. |
| **FINN.no Slates** (RecSys '21, arXiv:2111.03340) | 2.3M users / 1.3M items / 37.5M interactions | Real repeat users on a genuine **vehicle** marketplace; vehicles isolable via a `MOTOR` group prefix. But items are **anonymised integers with no attributes** (no price/fuel/body, withheld for privacy) and **timestamps are excluded** — kills content-based filtering, the hybrid, and attribute explanations. |
| **DVM-CAR** (Glasgow/USC/Lincoln) | 1,451,784 images, 899 UK models, 6 CSV tables | Rich UK catalogue with DVLA sales, but sales are **aggregate by model/year — no individual users**. Licence **CC BY-NC**. |
| **mlogit / Ecdat `Car`** (McFadden & Train 2000) | 4,654 respondents × 6 alternatives | Real stated-preference choice data with price, **fuel type and body type** — exactly #37's signals. But alternatives are **hypothetical profiles, not real models**, so it fails the 500-item bar. Good as a validation sidebar on preference weights. |
| **Kaggle `vatsalvaghasiya/user-car-ratings-dataset`** | ~27 kB | Orders of magnitude below 10,000 interactions. |
| **HF `florentgbelidji/edmunds-car-ratings`** | tagged 1K–10K rows | Has `Author_Name` + `Rating` + `Vehicle_Title`, but too small, viewer broken, no licence stated, and the same name-collision flaw as OpinRank. |
| **HF `rebrowser/carguruscom-dataset`** | daily listing snapshots | Listings only, no users. **CC BY-NC 4.0** (non-commercial). |
| **Craigslist used cars** (Kaggle) | 426,880 listings | Item-only, no users. |
| **Cars.com used-cars (Novikov)** | 762,091 listings | Has `driver_rating` / `driver_reviews_num` but **aggregated per listing**, not per-user. |
| **UCI Car Evaluation** | 1,728 rows | Specs only; no users, no interactions. |
| **Avito Context Ad Clicks** (Kaggle) | ~20.7M rows / ~50 GB | Real `UserID`/`AdID` implicit feedback, but ad-click prediction, not car-specific, and competition-licensed. |
| **Car-sharing / Turo / Zipcar / car2go** | — | No public release with per-user IDs. Academic studies (e.g. ~220,000 bookings / ~13,000 members) keep booking data private. |
| **Tianchi / Taobao / Alibaba behaviour sets** | 23M+ interactions | Large and real, but **no vehicle vertical**. |
| **Zenodo 7962127 / 8133640 / 5608503** | small | A paper record, a bare "Car Data Set", and a 40 kB Spanish listings CSV with dealer (not user) ratings. |

### 5.2 Repositories and indexes swept

Kaggle · Hugging Face Hub (queried the datasets API directly across `used-cars`,
`car-prices`, `vehicle`, `cargurus`, `car specs`, `automobile`) · UCI ML Repository ·
Zenodo · Figshare · Harvard Dataverse · Mendeley Data · OpenML · data.world ·
Google Dataset Search · Papers-with-Code · McAuley Lab recommender datasets index ·
Tianchi (Alibaba) · AWS Open Data · RecSys Challenge archives · ORNL/NHTS · US DOT ·
R package datasets (`mlogit`, `Ecdat`).

### 5.3 Not pursued, but viable if a non-US angle is wanted

- **UK National Travel Survey** (DfT) — same household/vehicle structure as NHTS.
- **California Vehicle Survey** — stated + revealed vehicle choice.
- **German Mobility Panel (MOP)**, Dutch and other European household travel panels.
- **Kenya/Africa:** no equivalent public household vehicle panel was found. A Kenyan framing
  would mean scraping a local marketplace (Jiji, Cheki, Kai & Karo) for the **item** side and
  relying on NHTS for interaction structure — worth raising with the lecturer only if a local
  angle is explicitly wanted, since scraped listings still have no users.

---

## 6. Summary

| Dataset | Interactions | Real users? | Items are cars? | Car attributes? | Verdict |
| --- | --- | --- | --- | --- | --- |
| **NHTS 2017** | **256,115** | ✓ 123,447 households | ✓ 444–7,749 | ✓ fuel/body/usage/income | **PRIMARY** |
| cars.com 1.6M | — | ✗ | ✓ 1,780 models | ✓ **price + specs** | SECONDARY (item enrichment) |
| OpinRank Edmunds | 42,288 | ✗ name collisions | ✓ 597 models | review text | OPTIONAL (text/explanations) |
| NHTS 2022 | 14,684 | ✓ 7,893 | ✓ | ✓ | OPTIONAL (temporal check) |
| Amazon Automotive | 20M | ✓ | ✗ parts | ✓ | rejected |
| FINN.no MOTOR | 37.5M | ✓ | ✓ listings | ✗ anonymised | rejected |

**Bottom line.** NHTS 2017 supplies real users, real cars, real interactions and all four
of #37's signals, and clears all three minimums (256,115 / 123,447 / 7,749) with no synthetic
data and no approval needed. cars.com adds real prices and specs for content-based filtering
and explanations. OpinRank adds review text. All three are CC BY 4.0 or public-domain US
government data, and all are already downloaded under `data/raw/`.

---

## 7. Sources

- Brief: `DSA4060XA_Individual_Recommender_Systems_Project_Brief.pdf`
- NHTS downloads — https://nhts.ornl.gov/downloads · codebook https://nhts.ornl.gov/assets/codebook_v1.2.pdf
- NHTS on data.gov — https://catalog.data.gov/dataset/national-household-travel-survey
- cars.com catalogue — https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars-com
- OpinRank — https://archive.ics.uci.edu/dataset/205/opinrank+review+dataset
- Amazon Reviews 2023 — https://amazon-reviews-2023.github.io/
- FINN.no Slates — https://github.com/finn-no/recsys-slates-dataset · https://arxiv.org/abs/2111.03340
- DVM-CAR — https://deepvisualmarketing.github.io · https://arxiv.org/abs/2109.00881
- mlogit `Car` — https://search.r-project.org/CRAN/refmans/mlogit/html/Car.html
- CarGurus listings — https://huggingface.co/datasets/rebrowser/carguruscom-dataset
