# Out-of-Sample Monthly Commit–Reveal Ledger (Starting December 2026)

To establish a verifiable, tamper-evident forward out-of-sample track record beyond the working paper cutoff (`2014-01-02 .. 2026-07-17`), EquitAI Research publishes monthly Top-15 portfolio commitments using a salted **SHA-256 commit–reveal protocol** starting with the **December 2026** rebalance.

## Protocol Workflow

### Stage 1 — Pre-Trade Commitment (Before Execution Session Open)
After market close on the final trading session prior to the monthly rebalance execution window, the deterministic ranking engine produces the Top-15 ordered ticker list for `rebalance_date` (under both headline `int4d_qsg` and production `int4d_qisg`). We generate a random 256-bit hex `salt` and publish the immutable **commitment hash** prior to the execution open:

```text
canonical_payload = f"{rebalance_date}|{ranker}|{','.join(symbols)}|{salt}"
commit_hash = sha256(canonical_payload.encode("utf-8")).hexdigest()
```

Publishing only `commit_hash` prevents strategy front-running or signal leakage during the holding period while mathematically binding the exact ordered Top-15 roster.

### Stage 2 — Post-Period Reveal & Cryptographic Verification
At the end of the holding period (or upon freeze of the monthly rebalance), the full JSON entry revealing `symbols` and `salt` is committed to `ledger/entries/YYYY-MM.json` alongside its pre-published `commit_hash`.

Anyone can independently verify integrity by running:

```bash
python ledger/verify_ledger.py
```

## Schema (`*.json`)

```json
{
  "status": "TEMPLATE_EXAMPLE",
  "rebalance_date": "2026-12-01",
  "commit_timestamp_utc": "2026-12-01T00:15:00Z",
  "reveal_timestamp_utc": "2027-01-02T14:00:00Z",
  "ranker": "int4d_qisg",
  "top_n": 15,
  "symbols": ["SYM01", "SYM02", "...", "SYM15"],
  "salt": "example_256bit_hex_salt",
  "commit_hash": "<64-hex sha256 digest>"
}
```

> **Note:** Entries marked `"status": "TEMPLATE_EXAMPLE"` validate the hash verification code path and do not represent live portfolio holdings.
