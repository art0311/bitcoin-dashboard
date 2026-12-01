"""Read-only Alpaca PAPER Trading connectivity check.

Only GET /v2/account and GET /v2/positions are performed.
Never sends orders, prints credentials, or calls the live brokerage host.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

PAPER_ORIGIN = "https://paper-api.alpaca.markets"


def read_json(path: str, key: str, secret: str):
    if path not in ("/v2/account", "/v2/positions"):
        raise ValueError("Unexpected path blocked")
    request = urllib.request.Request(
        PAPER_ORIGIN + path,
        headers={
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Accept": "application/json",
        },
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def main() -> int:
    key = os.getenv("ALPACA_PAPER_API_KEY", "").strip()
    secret = os.getenv("ALPACA_PAPER_SECRET_KEY", "").strip()
    if not key or not secret:
        print("FAIL: Required Alpaca paper secrets are missing.", file=sys.stderr)
        return 1
    print("Connection target: Alpaca PAPER Trading only")
    print("Allowed requests: GET /v2/account; GET /v2/positions")
    try:
        account = read_json("/v2/account", key, secret)
        positions = read_json("/v2/positions", key, secret)
        if not isinstance(account, dict) or not isinstance(positions, list):
            raise RuntimeError("Unexpected Alpaca response structure")
        if not account.get("status"):
            raise RuntimeError("Missing account status")
        print("PASS: Alpaca paper API authenticated")
        print("Account status:", account.get("status"))
        print("Account currency:", account.get("currency", "unknown"))
        print("Paper portfolio value:", account.get("portfolio_value", "unknown"))
        print("Paper cash:", account.get("cash", "unknown"))
        print("Paper buying power:", account.get("buying_power", "unknown"))
        print("Open paper positions:", len(positions))
        if positions:
            print("Held symbols:", ", ".join(str(p.get("symbol", "?")) for p in positions[:20]))
        print("PASS: Read-only paper account check completed. No orders submitted.")
        return 0
    except urllib.error.HTTPError as err:
        # Do NOT print the response body or headers: they could contain sensitive details.
        print(f"FAIL: Paper API returned HTTP {err.code}.", file=sys.stderr)
        if err.code == 401:
            print("Check the paper API key and secret in GitHub repository secrets.", file=sys.stderr)
        elif err.code == 403:
            print("Authenticated request was denied; check account permissions.", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError):
        print("FAIL: Network connection or timeout while contacting Alpaca PAPER API.", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, KeyError, TypeError) as err:
        print(f"FAIL: Invalid or unexpected response: {type(err).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
