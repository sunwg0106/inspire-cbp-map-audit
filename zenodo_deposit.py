#!/usr/bin/env python3
"""Archive this code directory as a Zenodo deposit and print the published DOI.

Requires a Zenodo personal access token with deposit:write and deposit:actions scopes.
The token is read from the ZENODO_TOKEN environment variable.

Usage:
    ZENODO_TOKEN=<token> python3 zenodo_deposit.py --sandbox   # test deposit
    ZENODO_TOKEN=<token> python3 zenodo_deposit.py             # real deposit
    python3 zenodo_deposit.py --dry-run                        # inspect only
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TITLE = (
    "Analysis code for a construct-validity audit of threshold-defined "
    "physiological exposures in INSPIRE cardiopulmonary bypass MAP"
)
DESCRIPTION = (
    "Code to derive a cardiac-surgery CPB cohort from INSPIRE v1.4.2, compute "
    "MAP time-weighted average and cumulative time below 55 mmHg, audit the raw "
    "value spectrum and threshold behaviour, and reproduce the reported analyses "
    "and figures. The INSPIRE dataset is not included and must be obtained under "
    "its own licence."
)
CREATOR = "Sun, Weiguo"


def with_token(url, token):
    parts = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(parts.query)
    query.append(("access_token", token))
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urllib.parse.urlencode(query), parts.fragment)
    )


def call(method, url, token=None, payload=None, raw=None, content_type="application/json"):
    data = raw
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": content_type}
    if data is not None and content_type == "application/json":
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {urllib.parse.urlsplit(url).path} failed: {exc.code} {detail[:800]}") from exc
    return json.loads(body) if body else {}


def collect_files():
    files = []
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and p.name != "zenodo_deposit.py":
            files.append((p.relative_to(ROOT).as_posix(), p.read_bytes()))
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandbox", action="store_true", help="use sandbox.zenodo.org")
    ap.add_argument("--dry-run", action="store_true", help="print metadata and files, do not upload")
    args = ap.parse_args()

    metadata = {
        "title": TITLE,
        "upload_type": "software",
        "description": DESCRIPTION,
        "creators": [{"name": CREATOR, "affiliation": "Guangdong Women and Children Hospital"}],
        "license": "mit",
        "version": "1.0.0",
        "keywords": [
            "construct validity", "threshold-defined exposure", "data quality",
            "mean arterial pressure", "cardiopulmonary bypass", "INSPIRE", "reproducibility",
        ],
        "related_identifiers": [{
            "identifier": "10.1038/s41597-024-03517-4",
            "relation": "isDerivedFrom",
        }],
    }

    files = collect_files()
    print("Files to upload:")
    for name, data in files:
        print(f"  {name}  ({len(data)} bytes)")

    if args.dry_run:
        print("\nMetadata:")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        return

    if CREATOR.startswith("REPLACE"):
        sys.exit("Edit CREATOR in zenodo_deposit.py (and CITATION.cff) before depositing.")

    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        sys.exit("Set ZENODO_TOKEN to a Zenodo token with deposit:write and deposit:actions scopes.")

    base = "https://sandbox.zenodo.org/api" if args.sandbox else "https://zenodo.org/api"

    deposition = call("POST", with_token(f"{base}/deposit/depositions", token), payload={})
    dep_id = deposition["id"]
    print(f"Created deposition {dep_id}")

    call("PUT", with_token(deposition["links"]["self"], token), payload={"metadata": metadata})

    bucket = deposition["links"]["bucket"].rstrip("/")
    for name, data in files:
        call("PUT", f"{bucket}/{urllib.parse.quote(name)}", raw=data, content_type="application/octet-stream")
        print(f"  uploaded {name}")

    published = call("POST", with_token(deposition["links"]["publish"], token), payload={})
    doi = published.get("doi") or published.get("metadata", {}).get("prereserve_doi", {}).get("doi")
    print(f"\nPublished DOI: {doi}")
    print("Replace the DOI placeholders in CITATION.cff, the manuscript and the cover letter.")


if __name__ == "__main__":
    main()
