"""Server-side Supabase storage for crypto forecasts.

Secrets are kept in Streamlit/GitHub Actions settings; never in source files.
Do not call write functions from public Streamlit widgets.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

TABLE = "forecast_predictions"
VALID_ASSETS = {"BTC", "ETH"}
VALID_HORIZONS = {1, 7, 30, 60}

class StorageError(RuntimeError):
    """A forecast database operation failed."""


def _credentials(secrets: Mapping[str, str] | None = None) -> tuple[str, str]:
    url = os.environ.get("SUPABASE_URL") or (secrets.get("SUPABASE_URL") if secrets is not None else None)
    key = os.environ.get("SUPABASE_KEY") or (secrets.get("SUPABASE_KEY") if secrets is not None else None)
    if not url or not key:
        raise StorageError("Supabase URL or secret key is not configured.")
    return str(url).rstrip("/"), str(key)


def _request(method: str, secrets: Mapping[str, str] | None = None, *,
             query: Mapping[str, str] | None = None,
             body: dict[str, Any] | list[dict[str, Any]] | None = None,
             prefer: str | None = None) -> Any:
    url, key = _credentials(secrets)
    endpoint = f"{url}/rest/v1/{TABLE}"
    if query:
        endpoint += "?" + urlencode(query)
    headers = {"apikey": key, "Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if prefer:
        headers["Prefer"] = prefer
    request = Request(endpoint, data=json.dumps(body).encode("utf-8") if body is not None else None,
                      headers=headers, method=method)
    try:
        with urlopen(request, timeout=20) as response:
            data = response.read()
            return json.loads(data) if data else []
    except HTTPError as exc:
        raise StorageError(f"Supabase returned HTTP {exc.code}.") from None
    except (URLError, TimeoutError):
        raise StorageError("Supabase could not be reached.") from None


def list_forecasts(secrets: Mapping[str, str] | None = None, *,
                   limit: int = 20, offset: int = 0,
                   model: str | None = None) -> list[dict[str, Any]]:
    """Read recent records in pages; order is stable across tied timestamps."""
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    if offset < 0:
        raise ValueError("offset cannot be negative")
    query = {
        "select": "id,asset,model,model_version,forecast_date,horizon_days,target_date,starting_price,predicted_price,actual_price,evaluated_at",
        "order": "forecast_date.desc,id.desc",
        "limit": str(limit),
        "offset": str(offset),
    }
    if model is not None:
        query["model"] = "eq." + model
    return _request("GET", secrets, query=query)


def save_forecast(secrets: Mapping[str, str] | None = None, *,
                  asset: str, model: str, model_version: str,
                  forecast_date: str, horizon_days: int, target_date: str,
                  starting_price: float, predicted_price: float) -> list[dict[str, Any]]:
    """Record an issued forecast; on_conflict ignores duplicate records."""
    if asset not in VALID_ASSETS or horizon_days not in VALID_HORIZONS:
        raise ValueError("Unsupported asset or forecast horizon")
    if not model.strip() or not model_version.strip():
        raise ValueError("Model and model_version are required")
    for value in (forecast_date, target_date):
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if date.tzinfo is None or date.utcoffset() is None:
            raise ValueError("Forecast dates must include a timezone offset")
    if float(starting_price) <= 0 or float(predicted_price) <= 0:
        raise ValueError("Prices must be positive")
    row = dict(asset=asset, model=model, model_version=model_version,
               forecast_date=forecast_date, horizon_days=horizon_days, target_date=target_date,
               starting_price=starting_price, predicted_price=predicted_price)
    return _request("POST", secrets,
        query={"on_conflict": "asset,model,model_version,forecast_date,horizon_days"},
        body=row, prefer="resolution=ignore-duplicates,return=representation")


def record_outcome(secrets: Mapping[str, str] | None = None, *,
                   forecast_id: int, actual_price: float, evaluated_at: str) -> list[dict[str, Any]]:
    """Set a matured result, without overwriting an existing actual price."""
    if forecast_id <= 0 or actual_price <= 0:
        raise ValueError("Invalid forecast ID or price")
    dt = datetime.fromisoformat(evaluated_at.replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("evaluated_at must include a timezone offset")
    return _request("PATCH", secrets,
        query={"id": f"eq.{forecast_id}", "actual_price": "is.null",
               "select": "id,actual_price,evaluated_at"},
        body={"actual_price": actual_price, "evaluated_at": evaluated_at},
        prefer="return=representation")


BATCH_MODELS = {"Ridge Regression", "Random Forest",
                "7-day momentum benchmark", "No-change baseline"}


def list_daily_forecasts(day, model_version, secrets=None):
    """Read all rows for a UTC issuance day and model version."""
    start = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    rows = _request("GET", secrets, query={
        "select": "id,asset,model,model_version,forecast_date,horizon_days,target_date,starting_price,predicted_price",
        "model_version": "eq." + model_version,
        "and": f"(forecast_date.gte.{start.isoformat()},forecast_date.lt.{end.isoformat()})",
        "limit": "500",
    })
    if not isinstance(rows, list) or len(rows) >= 500:
        raise StorageError("Daily forecast query incomplete or invalid")
    return rows


def validate_forecast_batch(rows, assets):
    """Require complete, internally consistent forecast batches."""
    expected = {(a, m, h) for a in assets for m in BATCH_MODELS for h in VALID_HORIZONS}
    keys = [(r["asset"], r["model"], int(r["horizon_days"])) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise StorageError("Incomplete or duplicate forecast batch; no write attempted")
    stamps = {r["forecast_date"] for r in rows}
    versions = {r["model_version"] for r in rows}
    if len(stamps) != 1 or len(versions) != 1 or not next(iter(versions)):
        raise StorageError("Batch must share one issuance timestamp and model version")
    issued = datetime.fromisoformat(next(iter(stamps)).replace("Z", "+00:00"))
    if issued.utcoffset() is None:
        raise StorageError("Issuance must be timezone-aware")
    origin = issued.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for asset in assets:
        starts = {float(r["starting_price"]) for r in rows if r["asset"] == asset}
        if len(starts) != 1:
            raise StorageError("Inconsistent starting price")
    for r in rows:
        target = datetime.fromisoformat(r["target_date"].replace("Z", "+00:00"))
        if target.utcoffset() is None or target != origin + timedelta(days=int(r["horizon_days"])):
            raise StorageError("Invalid target boundary")
        for field in ("starting_price", "predicted_price"):
            value = float(r[field])
            if not math.isfinite(value) or value <= 0:
                raise StorageError("Invalid forecast price")
        if r["model"] == "No-change baseline" and float(r["starting_price"]) != float(r["predicted_price"]):
            raise StorageError("Invalid no-change baseline")


def save_forecast_batch(rows, assets, secrets=None):
    """One bulk POST, without conflict-ignore; database errors abort the insert."""
    validate_forecast_batch(rows, assets)
    inserted = _request("POST", secrets, body=rows, prefer="return=representation")
    if not isinstance(inserted, list) or len(inserted) != len(rows):
        raise StorageError("Unexpected batch response; recheck database before retrying")
    return inserted
