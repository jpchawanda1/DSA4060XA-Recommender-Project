# `data/`

Both subdirectories are **empty in this repository and populated by running the
project**. Nothing in here is committed: the raw downloads are about 290 MB and
the derived artefacts about 15 MB, and both are fully reproducible from the
code. The folders themselves are tracked (via `.gitkeep`) so that a clean clone
has the structure the rest of the project expects.

```
data/
├── raw/        <- downloaded by scripts/download_data.py   (~290 MB)
└── cleaned/    <- written by the notebooks, in order       (~15 MB)
```

---

## `data/raw/` — the downloads

```bash
python scripts/download_data.py
```

Public, free, no accounts, keys or logins. The script skips anything already
present, so it is safe to re-run after an interrupted download.

| Folder | Contents | Source | Licence |
| --- | --- | --- | --- |
| `nhts2017/` | `vehpub.csv`, `hhpub.csv`, `codebook_v1.2.pdf`, `Citation.docx`, and `nhts_make_codes.csv` / `nhts_model_codes.csv` | [NHTS 2017](https://nhts.ornl.gov/downloads), US DOT / FHWA, distributed by Oak Ridge National Laboratory | US public domain |
| `nhts2022/` | `vehv2pub.csv`, `hhv2pub.csv` | NHTS 2022 — optional temporal comparison | US public domain |
| `carscom/` | `usa_used_cars_carscom_1_6m.parquet`, 1.6M listings | [KTHESAT/usa-used-car-market-cars-com](https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars-com) on Hugging Face | CC BY 4.0 |
| `opinrank/` | `cars/` — 42,288 Edmunds reviews over 597 models | [OpinRank](https://archive.ics.uci.edu/dataset/205/opinrank+review+dataset), UCI ML Repository dataset 205 | CC BY 4.0 |

Two things the script does beyond downloading, both of which matter for
reproducibility:

- **It extracts only what the project uses.** The NHTS 2017 archive also holds
  `trippub.csv` and `perpub.csv`, together about 700 MB, which no notebook
  reads. They are skipped rather than downloaded and ignored.
- **It rebuilds the make and model lookups by parsing the official codebook
  PDF.** NHTS stores `MAKE` and `MODEL` as numeric codes, and the value labels
  exist only in `codebook_v1.2.pdf`. `nhts_make_codes.csv` and
  `nhts_model_codes.csv` are therefore derived, not hand-typed, so the
  decoding is reproducible and auditable rather than being a transcription
  anyone has to trust.

## `data/cleaned/` — what the notebooks write

Run the notebooks in numerical order; each one depends on the artefacts the
earlier ones wrote.

| Written by | Artefacts | Read by |
| --- | --- | --- |
| **01** data understanding | `vehicles_clean.parquet`, `interactions.parquet`, `items.parquet`, `users.parquet`, `cleaning_audit.csv` | everything downstream |
| **03** baseline | `train.parquet`, `test.parquet`, `week2_baseline_results.csv` | 04, 05, 06, 07 |
| **04** personalised model | `item_features.parquet`, `item_content_matrix.npy`, `week3_results.csv`, `week3_by_profile.csv`, `week3_config.json` | 05, 06, 07, `src/serving.py` |
| **05** advanced model | `week4_config.json`, `week4_als_sweep.csv`, `week4_svd_sweep.csv`, `week4_hybrid_search.csv`, `week4_validation_leaderboard.csv` | 06, 07, `src/serving.py` |
| **06** evaluation | `week4_test_results.csv`, `week4_headline.csv` | the report and deck builders |
| **07** prototype and responsibility | `week5_intervention_cost.csv`, `week5_privacy_cold_start.csv`, `week5_clean_fuel_by_income.csv` | the prototype and the report |

The split is the fixed one: `train.parquet` and `test.parquet` are written once
by notebook 03 and never regenerated, so every model in weeks 3–5 is fitted and
scored on exactly the same data.

### Three consequences worth knowing

1. **`week4_config.json` is the hyperparameter record.** Every setting it holds
   was chosen on a validation split in notebooks 04 and 05, and
   `src/serving.py` reads it rather than hard-coding anything. The prototype
   cannot drift from the evaluated model by accident.
2. **The report and the deck need `data/cleaned/`.** `scripts/build_report.py`
   and `scripts/build_presentation.py` read the CSVs above so that no number in
   either PDF is typed in by hand. Both generated PDFs *are* committed, so a
   reader does not need to rebuild them — but regenerating them does require
   the notebooks to have been run first.
3. **Nothing here is an input you can edit.** Every file in `cleaned/` is
   derived. To change a result, change the code that produces it and re-run the
   notebook, not the artefact.
