"""
A small HTTP API over the recommender, for testing and for other programs.

    python app/api.py                      # http://127.0.0.1:8000
    python app/api.py --port 9000 --split train

To host it online, build the Dockerfile at the repository root; see
`docs/DEPLOY.md`. Hosting platforms say which port to use through the PORT
environment variable and expect the server on 0.0.0.0, so `--port` defaults to
$PORT and `--host` to $HOST when those are set. Nothing changes when they are
not.

Endpoints:

    GET  /                 what this serves, as JSON
    GET  /health           readiness, and what the model was fitted on
    GET  /catalogue        valid item ids (input must match these exactly)
    POST /recommend        a basket in, a ranked slate with reasons out
    GET  /recommend        the same thing via query string, for quick curl tests

Why the standard library rather than Flask or FastAPI: this adds no dependency
to a project whose requirements are already the thing a marker has to install,
and `http.server` is entirely adequate for one read-only endpoint that does a
few hundred microseconds of linear algebra per call. It is a testing server,
not a production one - single process, no auth, no rate limiting, and bound to
localhost unless told otherwise. That is acceptable when hosted for a demo
because it is read-only, stores nothing (a basket is scored and discarded),
and serves public data; the hosting platform supplies TLS and caps concurrency.

**The model is fitted once, in a background thread.** Fitting takes about 35
seconds, almost all of it ALS; scoring a household afterwards takes about 10
milliseconds. So the socket binds immediately, `/health` reports `loading`
until the fit finishes, and `/recommend` answers 503 with a `retry_after_s`
hint in the meantime. A server that blocked for 35 seconds before accepting
connections would look broken rather than busy.

Like `app/app.py` and `app/demo.py`, this file is only an interface: every
number it returns comes from `src/serving.py`, so there is no second copy of
the scoring logic to drift away from the evaluated model.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C                                      # noqa: E402
from src.serving import (COMPONENT_LABELS, Household,            # noqa: E402
                         VehicleAdvisor)

MAX_BODY = 64 * 1024          # a basket is a handful of strings; cap the rest
MAX_N = 50

DISCLAIMER = (
    "Ownership is not preference: these are vehicles that households like this "
    "one own, which also reflects what they could afford and what was "
    "available. The data is US and 2017. Nothing here is advice to buy, and no "
    "price is an offer."
)

STATE = {
    "advisor": None,
    "status": "loading",
    "error": None,
    "split": "all",
    "started": time.time(),
    "ready_at": None,
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_model(split: str, model_path: str | None = None) -> None:
    """
    Get a ready advisor in the background so the socket can bind immediately.

    With a saved model (`--model`, written by `--save-model`) this is a
    sub-second unpickle. Without one it fits from the cleaned data, which takes
    about 35 seconds on a laptop and peaks near 1.7 GB of memory - the reason a
    hosted deployment saves the model at build time instead.
    """
    try:
        t0 = time.time()
        if model_path and pathlib.Path(model_path).is_file():
            # Only ever point this at a file this project wrote itself - here,
            # the Docker build step. See VehicleAdvisor.load.
            advisor = VehicleAdvisor.load(model_path)
            STATE["split"] = advisor.fitted_on
            how = f"loaded from {model_path}, fitted on {advisor.fitted_on}"
        else:
            if model_path:
                print(f"  no saved model at {model_path}; fitting instead", flush=True)
            advisor = VehicleAdvisor.build(split=split)
            how = f"fitted on {split}"
        STATE["advisor"] = advisor
        STATE["ready_at"] = time.time()
        STATE["status"] = "ready"
        print(f"  model ready in {time.time() - t0:.1f}s "
              f"({len(advisor.item_ids)} items, {how})", flush=True)
    except Exception as exc:                       # pragma: no cover - startup
        STATE["status"] = "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------

def jsonable(value):
    """
    Make numpy and pandas values safe to serialise.

    Two traps this closes. `json.dumps` happily writes a bare `NaN`, which is
    not valid JSON and which strict parsers reject - a missing price has to
    become `null`. And numpy scalars are not instances of `int` or `float`, so
    they raise `TypeError` unless they are unwrapped first.
    """
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return None if (pd.isna(value) or value in (float("inf"), float("-inf"))) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if pd.isna(value):
        return None
    return str(value)


class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status = status
        self.payload = {"error": message, **extra}


# --------------------------------------------------------------------------
# Request handling
# --------------------------------------------------------------------------

def require_advisor() -> VehicleAdvisor:
    if STATE["status"] == "error":
        raise ApiError(500, "the model failed to load", detail=STATE["error"])
    advisor = STATE["advisor"]
    if advisor is None:
        raise ApiError(503, "the model is still being fitted", retry_after_s=10)
    return advisor


def parse_request(payload: dict, advisor: VehicleAdvisor):
    """Validate a recommendation request and turn it into a Household."""
    owned = payload.get("owned", [])
    if isinstance(owned, str):
        owned = [owned]
    if not isinstance(owned, list) or not all(isinstance(i, str) for i in owned):
        raise ApiError(400, "'owned' must be a list of item_id strings")

    unknown = [i for i in owned if i not in advisor.pos]
    if unknown:
        # An exact-match catalogue is unforgiving, so say what was probably
        # meant rather than only that it was wrong.
        suggestions = {}
        for miss in unknown[:5]:
            needle = miss.lower().split("[")[0].strip()
            hits = [i for i in advisor.item_ids if needle and needle in i.lower()]
            suggestions[miss] = hits[:5]
        raise ApiError(400, "unknown item_id - see /catalogue for valid values",
                       unknown=unknown, suggestions=suggestions)

    def number(name, default, lo, hi, cast):
        raw = payload.get(name, default)
        try:
            value = cast(raw)
        except (TypeError, ValueError):
            raise ApiError(400, f"'{name}' must be a number, got {raw!r}")
        if not (lo <= value <= hi):
            raise ApiError(400, f"'{name}' must be between {lo} and {hi}, got {value}")
        return value

    n = number("n", C.TOP_K, 1, min(MAX_N, len(advisor.item_ids)), int)
    slots = number("clean_fuel_slots", 0, 0, n, int)
    lam = number("diversity_lambda", 0.0, 0.0, 1.0, float)

    income = payload.get("income_code")
    urbrur = payload.get("urbrur")
    if income is not None and str(income) not in C.HHFAMINC_LABELS:
        raise ApiError(400, "'income_code' must be an NHTS code 01-11",
                       valid=sorted(C.HHFAMINC_LABELS))
    if urbrur is not None and urbrur not in ("Urban", "Rural"):
        raise ApiError(400, "'urbrur' must be 'Urban' or 'Rural'")

    household = Household(tuple(owned),
                          None if income is None else str(income),
                          urbrur)
    return household, {"n": n, "clean_fuel_slots": slots, "diversity_lambda": lam}


def recommend_payload(advisor: VehicleAdvisor, household: Household,
                      settings: dict) -> dict:
    t0 = time.time()
    slate = advisor.recommend(household, n=settings["n"],
                              clean_fuel_slots=settings["clean_fuel_slots"],
                              diversity_lambda=settings["diversity_lambda"])
    _, profile_source = advisor.content_profile(household)

    items = []
    for row in slate.itertuples():
        attribution = advisor.attribution(household, row.item_id)
        items.append({
            "rank": row.rank,
            "item_id": row.item_id,
            "vehicle": row.vehicle,
            "fuel": row.fuel,
            "body": row.body,
            "price_tier": row.price_tier,
            "price_usd": row.price_usd,
            "mpg_combined": row.mpg_combined,
            "owners_in_survey": row.owners_in_survey,
            "popularity_rank": row.popularity_rank,
            "score": row.score,
            "reserved_slot": row.reserved_slot,
            "reason": row.reason,
            "reason_from": row.reason_from,
            "largest_contribution": row.largest_contribution,
            "contribution_share": row.contribution_share,
            "attribution": attribution[["component", "meaning", "weight",
                                        "normalised_score", "share"]]
                           .to_dict(orient="records"),
            "evidence": {k: v for k, v in advisor.reasons(household, row.item_id).items() if v},
        })

    return {
        "household": {
            "owned": list(household.owned),
            "cold_start": household.is_cold,
            "income_code": household.income_code,
            "urbrur": household.urbrur,
            "profile_source": profile_source,
        },
        "settings": settings,
        "model": {
            "name": "weighted hybrid",
            "weights": advisor.weights,
            "normalisation": advisor.normalisation,
            "components": COMPONENT_LABELS,
            "fitted_on": advisor.fitted_on,
            "catalogue_items": len(advisor.item_ids),
        },
        "recommendations": items,
        "slate_summary": advisor.slate_summary(slate),
        "took_ms": round(1000 * (time.time() - t0), 1),
        "disclaimer": DISCLAIMER,
    }


def catalogue_payload(advisor: VehicleAdvisor, query: dict) -> dict:
    table = advisor.catalogue_table()
    needle = (query.get("q", [""])[0] or "").lower()
    if needle:
        table = table[table["item_id"].str.lower().str.contains(needle, regex=False)]
    try:
        limit = int(query.get("limit", ["50"])[0])
    except ValueError:
        raise ApiError(400, "'limit' must be an integer")
    limit = max(1, min(limit, len(advisor.item_ids)))
    rows = table.head(limit).to_dict(orient="records")
    return {
        "total_items": len(advisor.item_ids),
        "matched": int(len(table)),
        "returned": len(rows),
        "items": rows,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "VehicleRecommender/1.0"
    protocol_version = "HTTP/1.1"
    # HTTP/1.1 keeps connections open, and the default is to wait for the next
    # request forever. Harmless on localhost; on the internet it lets idle
    # clients pin one thread each indefinitely.
    timeout = 30

    # ------------------------------------------------------------- plumbing

    def log_message(self, fmt, *args):
        print(f"  {self.address_string()} {fmt % args}", flush=True)

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(jsonable(payload), indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if self.server.cors:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _handle(self, method: str) -> None:
        url = urlparse(self.path)
        route = url.path.rstrip("/") or "/"
        try:
            payload, status = self._route(method, route, parse_qs(url.query))
        except ApiError as err:
            payload, status = err.payload, err.status
        except Exception as exc:                        # pragma: no cover
            traceback.print_exc()
            payload = {"error": "internal error", "detail": f"{type(exc).__name__}: {exc}"}
            status = 500
        self._send(status, payload)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_OPTIONS(self):
        self._send(204, {})

    # --------------------------------------------------------------- routes

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY:
            raise ApiError(413, f"request body over {MAX_BODY} bytes")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ApiError(400, f"body is not valid JSON: {exc}")
        if not isinstance(payload, dict):
            raise ApiError(400, "body must be a JSON object")
        return payload

    def _route(self, method: str, route: str, query: dict):
        if route == "/" and method == "GET":
            return self._index(), 200

        if route == "/health" and method == "GET":
            ready = STATE["status"] == "ready"
            return {
                "status": STATE["status"],
                "error": STATE["error"],
                "fitted_on": STATE["split"],
                "catalogue_items": len(STATE["advisor"].item_ids) if ready else None,
                "uptime_s": round(time.time() - STATE["started"], 1),
                "load_took_s": (round(STATE["ready_at"] - STATE["started"], 1)
                                if STATE["ready_at"] else None),
            }, (200 if ready else 503)

        if route == "/catalogue" and method == "GET":
            return catalogue_payload(require_advisor(), query), 200

        if route == "/recommend":
            advisor = require_advisor()
            if method == "POST":
                payload = self._body()
            elif method == "GET":
                payload = {k: v[0] for k, v in query.items()}
                payload["owned"] = query.get("own", query.get("owned", []))
            else:
                raise ApiError(405, "use GET or POST on /recommend")
            household, settings = parse_request(payload, advisor)
            return recommend_payload(advisor, household, settings), 200

        if route in ("/health", "/catalogue", "/"):
            raise ApiError(405, f"{method} not allowed on {route}")
        raise ApiError(404, f"no such endpoint: {route}",
                       endpoints=["/", "/health", "/catalogue", "/recommend"])

    def _index(self) -> dict:
        return {
            "service": "Vehicle recommender - weighted hybrid, NHTS 2017",
            "status": STATE["status"],
            "endpoints": {
                "GET /health": "readiness and what the model was fitted on",
                "GET /catalogue?q=toyota&limit=20": "valid item_id values",
                "POST /recommend": {
                    "owned": ["Toyota Camry [Gas]", "Honda CR-V [Gas]"],
                    "n": 10,
                    "clean_fuel_slots": 0,
                    "diversity_lambda": 0.0,
                    "income_code": "07 (only used when 'owned' is empty)",
                    "urbrur": "Urban or Rural (only used when 'owned' is empty)",
                },
                "GET /recommend?own=Toyota+Camry+%5BGas%5D&n=5": "same, for quick tests",
            },
            "notes": [
                "item_id values must match /catalogue exactly.",
                "An empty 'owned' list takes the cold-start path and is weaker; "
                "it is the only case where income and area are used.",
                "Nothing is stored: a basket is scored and discarded.",
            ],
            "disclaimer": DISCLAIMER,
        }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="HTTP API for the vehicle recommender.")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"),
                   help="default 127.0.0.1 (or $HOST); use 0.0.0.0 to expose on the network")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)),
                   help="default 8000 (or $PORT, which hosting platforms set)")
    p.add_argument("--split", default="all", choices=["all", "train"],
                   help="fit on every interaction (default) or on the training split")
    p.add_argument("--cors", action="store_true",
                   help="send Access-Control-Allow-Origin: * (off by default)")
    p.add_argument("--model", default=os.environ.get("MODEL_PATH"),
                   help="load a model written by --save-model instead of fitting "
                        "at startup (default $MODEL_PATH; falls back to fitting "
                        "if the file is absent)")
    p.add_argument("--save-model", metavar="PATH",
                   help="fit the model, write it to PATH, and exit without "
                        "serving - what the Dockerfile runs at build time")
    args = p.parse_args(argv)

    if args.save_model:
        t0 = time.time()
        advisor = VehicleAdvisor.build(split=args.split)
        size = advisor.save(args.save_model)
        print(f"saved {args.save_model} ({size / 2**20:.0f} MiB, "
              f"{len(advisor.item_ids)} items, fitted on {args.split}, "
              f"{time.time() - t0:.0f}s)")
        return 0

    STATE["split"] = args.split
    threading.Thread(target=load_model, args=(args.split, args.model),
                     daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.cors = args.cors
    print(f"vehicle recommender API on http://{args.host}:{args.port}")
    print("  preparing the model in the background; /health reports when ready")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
