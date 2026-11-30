#!/usr/bin/env python3
"""
Cryptographic SHA-256 Commit-Reveal Verifier for Monthly Out-of-Sample Ledgers
(Fixed 3-Month Reveal Lag Protocol).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from typing import Dict, List, Optional

LEDGER_DIR = os.path.dirname(os.path.abspath(__file__))
REVEAL_LAG_MONTHS = 3
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
YM_RE = re.compile(r"^\d{4}-\d{2}$")


def add_months(ym: str, months: int) -> str:
    """Add `months` calendar months to a `YYYY-MM` string."""
    if not YM_RE.match(ym):
        raise ValueError(f"Invalid YYYY-MM string: {ym!r}")
    year, month = int(ym[:4]), int(ym[5:7])
    total = year * 12 + (month - 1) + int(months)
    out_year, out_month = divmod(total, 12)
    return f"{out_year:04d}-{out_month + 1:02d}"


def compute_commit_hash(
    rebalance_date: str, ranker: str, symbols: List[str], salt: str
) -> str:
    """Compute canonical salted SHA-256 commitment digest."""
    payload = f"{rebalance_date}|{ranker}|{','.join(symbols)}|{salt}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_hash(entry: Dict[str, object]) -> str:
    digest = entry.get("sha256_hash") or entry.get("commit_hash")
    if not digest or not isinstance(digest, str) or not HEX64_RE.match(digest):
        raise ValueError(f"Missing or malformed 64-hex sha256_hash: {digest!r}")
    return digest


def _validate_lag_fields(entry: Dict[str, object]) -> tuple[str, str]:
    rebalance_date = str(entry.get("rebalance_date", ""))
    rebalance_month = str(entry.get("rebalance_month") or rebalance_date[:7])
    if not YM_RE.match(rebalance_month):
        raise ValueError(f"Invalid rebalance_month: {rebalance_month!r}")
    if rebalance_date and not rebalance_date.startswith(rebalance_month):
        raise ValueError(
            f"rebalance_date ({rebalance_date}) does not match rebalance_month ({rebalance_month})."
        )

    lag = int(entry.get("reveal_lag_months", REVEAL_LAG_MONTHS))  # type: ignore[arg-type]
    if lag != REVEAL_LAG_MONTHS:
        raise ValueError(f"Expected reveal_lag_months={REVEAL_LAG_MONTHS}, got {lag}.")

    expected_eligible = add_months(rebalance_month, REVEAL_LAG_MONTHS)
    reveal_eligible = str(entry.get("reveal_eligible_month") or entry.get("reveal_after") or "")
    if reveal_eligible != expected_eligible:
        raise ValueError(
            f"reveal_eligible_month mismatch for {rebalance_month}: "
            f"expected {expected_eligible}, got {reveal_eligible!r}"
        )
    return rebalance_month, reveal_eligible


def verify_commit_entry(entry: Dict[str, object]) -> str:
    """Validate a public pre-trade COMMITTED record (zero symbols, zero salt)."""
    required = {
        "rebalance_month",
        "rebalance_date",
        "ranker",
        "top_n",
        "reveal_lag_months",
        "reveal_eligible_month",
        "commit_timestamp_utc",
    }
    missing = required - set(entry.keys())
    if missing:
        raise ValueError(f"Commit entry missing keys: {sorted(missing)}")
    if "symbols" in entry or "salt" in entry:
        raise ValueError("Commit entry must NOT contain 'symbols' or 'salt' prior to reveal.")

    _validate_lag_fields(entry)
    return _extract_hash(entry)


def verify_reveal_entry(
    entry: Dict[str, object],
    matching_commit: Optional[Dict[str, object]] = None,
) -> str:
    """Validate a 3-month delayed REVEALED record and SHA-256 preimage match."""
    required = {
        "rebalance_month",
        "rebalance_date",
        "ranker",
        "top_n",
        "reveal_lag_months",
        "reveal_eligible_month",
        "commit_timestamp_utc",
        "reveal_timestamp_utc",
        "symbols",
        "salt",
    }
    missing = required - set(entry.keys())
    if missing:
        raise ValueError(f"Reveal entry missing keys: {sorted(missing)}")

    rebalance_month, reveal_eligible = _validate_lag_fields(entry)
    digest = _extract_hash(entry)

    symbols = [str(s) for s in entry["symbols"]]  # type: ignore[index]
    top_n = int(entry["top_n"])  # type: ignore[arg-type]
    if len(symbols) != top_n:
        raise ValueError(f"Expected {top_n} symbols, found {len(symbols)}.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Duplicate symbols found in reveal entry.")

    commit_ts = str(entry["commit_timestamp_utc"])
    reveal_ts = str(entry["reveal_timestamp_utc"])
    if reveal_ts < commit_ts:
        raise ValueError(f"reveal_timestamp_utc ({reveal_ts}) precedes commit_timestamp_utc ({commit_ts}).")
    if reveal_ts[:7] < reveal_eligible:
        raise ValueError(
            f"Reveal timestamp ({reveal_ts}) precedes 3-month reveal_eligible_month ({reveal_eligible})."
        )

    expected = compute_commit_hash(
        rebalance_date=str(entry["rebalance_date"]),
        ranker=str(entry["ranker"]),
        symbols=symbols,
        salt=str(entry["salt"]),
    )
    if expected != digest:
        raise ValueError(
            f"SHA-256 mismatch for {rebalance_month}: expected {expected}, got {digest}"
        )

    if matching_commit is not None:
        commit_digest = verify_commit_entry(matching_commit)
        if commit_digest != digest:
            raise ValueError(
                f"Cross-file hash mismatch for {rebalance_month}: "
                f"commit={commit_digest} vs reveal={digest}"
            )
        if str(matching_commit["rebalance_date"]) != str(entry["rebalance_date"]):
            raise ValueError(f"Cross-file rebalance_date mismatch for {rebalance_month}.")
        if str(matching_commit["ranker"]) != str(entry["ranker"]):
            raise ValueError(f"Cross-file ranker mismatch for {rebalance_month}.")

    return digest


def verify_directory(target_dir: str) -> tuple[int, int]:
    """Verify all commit and reveal JSON entries under `target_dir`."""
    files = sorted(glob.glob(os.path.join(target_dir, "**", "*.json"), recursive=True))
    if not files:
        return 0, 0

    commits_by_month: Dict[str, Dict[str, object]] = {}
    reveals_list: List[tuple[str, Dict[str, object]]] = []

    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        entries = payload if isinstance(payload, list) else [payload]
        for entry in entries:
            status = str(entry.get("status", "")).upper()
            if status in ("COMMITTED", "COMMIT_PENDING"):
                digest = verify_commit_entry(entry)
                ym = str(entry["rebalance_month"])
                commits_by_month[ym] = entry
                print(
                    f"PASS [COMMITTED]: {os.path.relpath(path, target_dir)} | "
                    f"{ym} -> eligible {entry['reveal_eligible_month']} | sha256={digest[:16]}..."
                )
            else:
                reveals_list.append((path, entry))

    for path, entry in reveals_list:
        ym = str(entry.get("rebalance_month") or str(entry.get("rebalance_date", ""))[:7])
        matching_commit = commits_by_month.get(ym)
        digest = verify_reveal_entry(entry, matching_commit=matching_commit)
        cross_tag = "+COMMIT_MATCH" if matching_commit is not None else ""
        tag = str(entry.get("status", "REVEALED")).upper()
        print(
            f"PASS [{tag}{cross_tag}]: {os.path.relpath(path, target_dir)} | "
            f"{ym} ({entry['ranker']}) | sha256={digest[:16]}..."
        )

    return len(commits_by_month), len(reveals_list)


def run_self_test() -> None:
    """Built-in self-test verifying a complete 3-month commit-reveal cycle (2026-12 -> 2027-03)."""
    demo_syms = [f"TICKER{i:02d}" for i in range(1, 16)]
    salt = "0123456789abcdef" * 4
    digest = compute_commit_hash("2026-12-01", "int4d_qisg", demo_syms, salt)

    demo_commit = {
        "schema_version": "1.0",
        "status": "COMMITTED",
        "rebalance_month": "2026-12",
        "rebalance_date": "2026-12-01",
        "ranker": "int4d_qisg",
        "top_n": 15,
        "reveal_lag_months": 3,
        "reveal_eligible_month": "2027-03",
        "commit_timestamp_utc": "2026-12-01T00:15:00Z",
        "sha256_hash": digest,
    }
    demo_reveal = {
        "schema_version": "1.0",
        "status": "TEMPLATE_EXAMPLE",
        "rebalance_month": "2026-12",
        "rebalance_date": "2026-12-01",
        "ranker": "int4d_qisg",
        "top_n": 15,
        "reveal_lag_months": 3,
        "reveal_eligible_month": "2027-03",
        "commit_timestamp_utc": "2026-12-01T00:15:00Z",
        "reveal_timestamp_utc": "2027-03-01T00:15:00Z",
        "symbols": demo_syms,
        "salt": salt,
        "sha256_hash": digest,
    }
    verify_commit_entry(demo_commit)
    verify_reveal_entry(demo_reveal, matching_commit=demo_commit)
    print(
        f"PASS: Built-in 3-month commit-reveal self-test passed "
        f"(2026-12 -> 2027-03, sha256={digest[:16]}...)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify salted SHA-256 commit-reveal OOS ledger entries (3-month reveal lag)."
    )
    parser.add_argument(
        "--dir",
        default=LEDGER_DIR,
        help="Directory containing ledger JSON files (defaults to ledger/).",
    )
    args = parser.parse_args()

    n_commits, n_reveals = verify_directory(args.dir)
    if n_commits == 0 and n_reveals == 0:
        print("No ledger JSON files found; running built-in 3-month self-test...")
        run_self_test()
        return

    print(
        f"\nLedger verification complete: {n_commits} commit(s) and "
        f"{n_reveals} reveal(s) passed 3-month SHA-256 checks."
    )


if __name__ == "__main__":
    main()
