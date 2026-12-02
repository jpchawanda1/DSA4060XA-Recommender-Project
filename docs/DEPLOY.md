# Hosting the prototype online

There are two things to host, and they need different platforms:

| What | Where it can run | Files |
| --- | --- | --- |
| **The Streamlit app** (`app/app.py`) | Streamlit Community Cloud, free, deploys from this GitHub repository | `app/requirements.txt`, `model/advisor.pkl.xz` |
| **The HTTP API** (`app/api.py`) | Any host that runs a Docker image (Cloud Run, Fly.io, Railway, ...) | `Dockerfile`, `requirements-api.txt` |

Streamlit Community Cloud runs Streamlit apps only; it cannot serve `app/api.py`. Both load the
**same saved model**, `model/advisor.pkl.xz`, so they cannot disagree with each other.

## Why the model is saved ahead of time

Fitting the model takes 35 s on a laptop (about 95 s on one CPU) and peaks near **1.7 GB** of
memory, almost all of it in the ALS item-side solve. Streamlit Community Cloud documents roughly
1 GB per app, with more only when capacity allows, so fitting there risks an out-of-memory kill and
would show a loading spinner for a minute or more after every wake-up. So the model is fitted once,
here, and saved (`VehicleAdvisor.save`, in `src/serving.py`). A hosted copy loads it in about a
second using about 400 MB. The file is 11 MB (xz-compressed; 87 MB raw), small enough to keep in git.

The saved model is the object `VehicleAdvisor.build` returns, not a reimplementation of it. Running
locally with the cleaned data present still fits from the data exactly as before: the app only
loads the saved model when `data/cleaned/interactions.parquet` is absent, so a re-run notebook can
never be shadowed by a stale file.

One code change was needed to make the fit itself leaner: `src/mf.py` was copying a 1.1 GB float32
array into float32 again. Removing the copy lowers the fit's peak from 2.8 GB to 1.7 GB. It changes
no value: the item and user factors from the old and new code are exactly equal (`np.array_equal`,
maximum difference 0.0), and so is the loss history.

## What was checked, and what was not

Checked on 2 December 2026, on a laptop with Docker Desktop:

| Check | Result |
| --- | --- |
| Streamlit app in a clean Python 3.11 container, 1 GB memory, 1 CPU, **no cleaned data**, only the files git would hold, installed from `app/requirements.txt` | first render in 2.5 s, 504 MiB peak, no exceptions with the controls at default, with two vehicles, with a clean-fuel slot, with diversity re-ranking, and with no vehicles (cold start) |
| "What this costs" table in that environment | appears when a control is on, absent when both are off, as designed |
| HTTP API in a container limited to 1 CPU and 768 MB | ready in 4 s, 375 MiB after 40 concurrent requests |
| API against the laptop's model | identical rankings on 4 test baskets; largest score difference 1e-5 (float32 rounding across platforms) |
| API error handling | 404, 400 (bad JSON, unknown vehicle, out-of-range `n`), 413 (oversized body) all as designed |
| API container runs unprivileged | user `app`, not root |

Checked on the live deployment, <https://dsa4060-recommender-670444-justice.streamlit.app/>, in
headless Chromium after pushing, on 2 December 2026:

| Check | Result |
| --- | --- |
| Page loads | rendered in 8 s with the app already awake; no Streamlit exception on screen |
| Recommendations | Camry + CR-V gives Honda Accord, Honda Civic/CRX and Toyota Corolla, the same ranking as the local model and the API |
| Clean-fuel slider set to 1 | the list contains 1 hybrid or electric vehicle, and the "What this costs" panel appears with the measured table, so the committed cost CSV is deployed |
| Both controls off | the "What this costs" panel is absent, as designed |

**Not checked:** the time taken to wake from sleep, the no-vehicles (cold-start) path on the live
app, and any deployment of the HTTP API, which has only been run in Docker locally.

## Deploying the Streamlit app

1. Commit and push to the public repository `jpchawanda1/DSA4060XA-Recommender-Project`: the new
   `model/advisor.pkl.xz`, `app/requirements.txt`, `data/cleaned/week5_intervention_cost.csv` (the
   app silently drops its "What this costs" table without it) and the code changes.
2. Go to <https://share.streamlit.io>, sign in with the GitHub account that owns the repository, and
   choose **Create app**, then deploy from GitHub.
3. Repository `jpchawanda1/DSA4060XA-Recommender-Project`, branch `main`, main file path
   `app/app.py`.
4. Under **Advanced settings**, set **Python 3.11**. This matters: `requirements.txt` pins
   numpy 2.0.2 and scipy 1.13.1, which have no wheels for Python 3.13 or later, and Community
   Cloud's default moves to the newest Python it supports.
5. Deploy. The URL it gives, `https://<name>.streamlit.app`, is the live test link.

Community Cloud puts an app to sleep after a period without visits (documented as 12 hours at the
time of writing); the next visitor waits a few seconds while it wakes, not minutes, because the
model loads instead of fitting.

`app/requirements.txt` is used in preference to the root `requirements.txt`, which lists the whole
notebook stack (JupyterLab, plotting, PDF tools) that the app does not need.

## Regenerating the saved model

If you re-run notebook 05 or change anything in `src/`, regenerate it, or the hosted copy will keep
serving the old model. Build it in the same environment the host uses (Python 3.11, the pinned
libraries) by taking it from the Docker build:

```bash
docker build -t vehicle-recsys-api .
docker create --name extract vehicle-recsys-api
docker cp extract:/app/model/advisor.pkl.xz model/advisor.pkl.xz
docker rm extract
```

Each regenerated file adds about 11 MB to the repository's history, so do it only when the model
has actually changed.

## Deploying the HTTP API (optional)

```bash
docker build -t vehicle-recsys-api .          # ~2 min; the model is fitted here
docker run --rm -p 8080:8080 vehicle-recsys-api
curl localhost:8080/health
```

The build reads five files from `data/cleaned/` (see `.dockerignore`), which are not in git, so it
only builds on a machine that has run the notebooks. For Google Cloud Run, use **your own** Google
account and project: check `gcloud config list` first, because the command line may be signed into
a different one.

```bash
gcloud auth login                                   # the account that should own this
gcloud config set project YOUR_PROJECT_ID           # billing must be enabled
gcloud services enable run.googleapis.com artifactregistry.googleapis.com
gcloud artifacts repositories create recsys --repository-format=docker --location=us-central1
gcloud auth configure-docker us-central1-docker.pkg.dev

# --platform matters: Apple-silicon Macs build arm64 by default, and Cloud Run needs amd64.
docker buildx build --platform linux/amd64 \
  -t us-central1-docker.pkg.dev/YOUR_PROJECT_ID/recsys/api:1 --push .

gcloud run deploy vehicle-recsys-api \
  --image us-central1-docker.pkg.dev/YOUR_PROJECT_ID/recsys/api:1 \
  --region us-central1 --memory 1Gi --cpu 1 \
  --max-instances 2 --allow-unauthenticated
```

`--max-instances 2` caps cost and load, since the endpoint is public with no authentication or rate
limit. It is safe to leave open because it is read-only, stores nothing (a basket is scored and
discarded), and serves only public data.
