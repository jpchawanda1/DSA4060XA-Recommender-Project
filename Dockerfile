# The vehicle recommender's HTTP API (app/api.py), for hosting online.
# See docs/DEPLOY.md.
#
#   docker build -t vehicle-recsys-api .
#   docker run --rm -p 8080:8080 vehicle-recsys-api
#   curl localhost:8080/health          # "ready" within a couple of seconds
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Everything from here runs as an unprivileged user. src/config.py creates
# data/cleaned, images and docs on import, so that user owns /app.
RUN useradd --create-home --uid 1000 app && chown app:app /app
USER app

COPY --chown=app:app src/ src/
COPY --chown=app:app app/api.py app/api.py

# The only data the served model reads: the item catalogue, the household table
# (for the cold-start segment centroids), the ownership interactions, the item
# features, and the saved week 4 configuration. Everything else in data/ stays
# out of the image - see .dockerignore.
COPY --chown=app:app data/cleaned/items.parquet \
                     data/cleaned/users.parquet \
                     data/cleaned/interactions.parquet \
                     data/cleaned/item_features.parquet \
                     data/cleaned/week4_config.json \
                     data/cleaned/

# Fit the model once, here, rather than every time the container starts. Fitting
# takes ~90 s on one CPU and peaks near 1.7 GB; loading the saved model takes
# under a second and ~400 MB (the same file, model/advisor.pkl.xz, is what the
# Streamlit app loads when it is hosted). So a host that sleeps when idle wakes straight
# into "ready" instead of minutes of "loading", and a small host never has to
# survive the fit. The saved model is exactly the one api.py would have fitted.
RUN python app/api.py --save-model /app/model/advisor.pkl.xz

# Platforms override PORT; 0.0.0.0 is required for the port to be reachable.
ENV HOST=0.0.0.0 \
    PORT=8080 \
    MODEL_PATH=/app/model/advisor.pkl.xz
EXPOSE 8080

# --cors lets a browser-based test page call the API. Safe here: it is
# read-only, unauthenticated, and holds no per-visitor state.
CMD ["python", "app/api.py", "--cors"]
