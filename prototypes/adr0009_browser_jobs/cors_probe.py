"""Reproduce unauthenticated CORS preflights for the ADR 0009 browser calls."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request


PROBES = (
    ("identity", "/api/whoami-v2", "GET"),
    ("list", "/api/jobs/prototype-namespace", "GET"),
    ("submit", "/api/jobs/prototype-namespace", "POST"),
    ("inspect", "/api/jobs/prototype-namespace/prototype-job", "GET"),
    ("logs", "/api/jobs/prototype-namespace/prototype-job/logs", "GET"),
    ("cancel", "/api/jobs/prototype-namespace/prototype-job/cancel", "POST"),
)


def probe(origin: str, name: str, path: str, method: str) -> dict[str, object]:
    request = urllib.request.Request(
        f"https://huggingface.co{path}",
        method="OPTIONS",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "authorization,content-type",
            "User-Agent": "adr0009-cors-probe/1",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            headers = {key.lower(): value for key, value in response.headers.items()}
            allowed_headers = {
                value.strip().lower()
                for value in headers.get("access-control-allow-headers", "").split(",")
            }
            allowed_methods = {
                value.strip().upper()
                for value in headers.get("access-control-allow-methods", "").split(",")
            }
            passed = (
                response.status == 200
                and headers.get("access-control-allow-origin") == origin
                and method in allowed_methods
                and {"authorization", "content-type"}.issubset(allowed_headers)
            )
            return {
                "name": name,
                "path": path,
                "requested_method": method,
                "status": response.status,
                "allow_origin": headers.get("access-control-allow-origin"),
                "allow_methods": sorted(allowed_methods),
                "allow_headers": sorted(allowed_headers),
                "result": "PASS" if passed else "FAIL",
            }
    except urllib.error.HTTPError as error:
        return {"name": name, "path": path, "status": error.code, "result": "FAIL"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--origin", default="https://example.hf.space")
    args = parser.parse_args()
    results = [probe(args.origin, *item) for item in PROBES]
    print(json.dumps({"origin": args.origin, "probes": results}, indent=2, sort_keys=True))
    raise SystemExit(0 if all(item["result"] == "PASS" for item in results) else 1)


if __name__ == "__main__":
    main()

