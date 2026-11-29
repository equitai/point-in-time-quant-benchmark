#!/usr/bin/env python3
"""
Cryptographic SHA-256 Commit-Reveal Verifier for Monthly Out-of-Sample Ledgers.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from typing import Dict, List

LEDGER_DIR = os.path.dirname(os.path.abspath(__file__))


def compute_commit_hash(
    rebalance_date: str, ranker: str, symbols: List[str], salt: str
) -> str:
    """Compute canonical salted SHA-256 commitment digest."""
    payload = f"{rebalance_date}|{ranker}|{','.join(symbols)}|{salt}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_entry(entry: Dict[str, object]) -> bool:
    """Validate structural invariants and SHA-256 preimage match for one ledger entry."""
    required = {"rebalance_date", "ranker", "top_n", "symbols", "salt", "commit_hash"}
    missing = required - set(entry.keys())
    if missing:
        raise ValueError(f"Ledger entry missing keys: {sorted(missing)}")

    symbols = [str(s) for s in entry["symbols"]]  # type: ignore[index]
    top_n = int(entry["top_n"])  # type: ignore[arg-type]
    if len(symbols) != top_n:
        raise ValueError(f"Expected {top_n} symbols, found {len(symbols)}.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Duplicate symbols found in ledger commitment.")

    commit_ts = str(entry.get("commit_timestamp_utc", ""))
    reveal_ts = str(entry.get("reveal_timestamp_utc", ""))
    if commit_ts and reveal_ts and reveal_ts < commit_ts:
        raise ValueError(f"Reveal timestamp ({reveal_ts}) precedes commit timestamp ({commit_ts}).")

    expected = compute_commit_hash(
        rebalance_date=str(entry["rebalance_date"]),
        ranker=str(entry["ranker"]),
        symbols=symbols,
        salt=str(entry["salt"]),
    )
    if expected != str(entry["commit_hash"]):
        raise ValueError(
            f"SHA-256 mismatch for {entry['rebalance_date']}: expected {expected}, got {entry['commit_hash']}"
        )
    return True


def main() -> None:
    pattern = os.path.join(LEDGER_DIR, "**", "*.json")
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        print("No ledger JSON files found; running built-in self-test...")
        demo_syms = [f"TICKER{i:02d}" for i in range(1, 16)]
        salt = "equitai_pit_2026_12_example_salt"
        demo = {
            "status": "TEMPLATE_EXAMPLE",
            "rebalance_date": "2026-12-01",
            "commit_timestamp_utc": "2026-12-01T00:15:00Z",
            "reveal_timestamp_utc": "2027-01-02T14:00:00Z",
            "ranker": "int4d_qisg",
            "top_n": 15,
            "symbols": demo_syms,
            "salt": salt,
            "commit_hash": compute_commit_hash("2026-12-01", "int4d_qisg", demo_syms, salt),
        }
        verify_entry(demo)
        print("PASS: Built-in commit-reveal SHA-256 verification passed.")
        return

    verified = 0
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        entries = payload if isinstance(payload, list) else [payload]
        for entry in entries:
            if entry.get("status") == "COMMIT_PENDING":
                print(f"SKIP [COMMIT_PENDING]: {os.path.relpath(path, LEDGER_DIR)} ({entry.get('rebalance_date')})")
                continue
            verify_entry(entry)
            verified += 1
            tag = entry.get("status", "VERIFIED")
            print(
                f"PASS [{tag}]: {os.path.relpath(path, LEDGER_DIR)} | "
                f"{entry['rebalance_date']} | {entry['ranker']} | sha256={str(entry['commit_hash'])[:16]}..."
            )
    print(f"\nLedger verification complete: {verified} revealed entry(s) passed SHA-256 checks.")


if __name__ == "__main__":
    main()
