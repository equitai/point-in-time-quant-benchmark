# Out-of-Sample Monthly Commit–Reveal Ledger (3-Month Reveal Lag, Starting December 2026)

To establish a verifiable, tamper-evident forward out-of-sample track record beyond the working paper cutoff (`2014-01-02 .. 2026-07-17`), EquitAI Research publishes monthly Top-15 portfolio commitments using a salted **SHA-256 commit–reveal protocol** with a fixed **3-month reveal lag**, starting with the **December 2026 (`2026-12`)** rebalance.

The 3-month reveal lag aligns identically with the 3-month delayed transparency window published on [equitai.io](https://equitai.io), preventing real-time front-running or signal leakage while permanently binding every monthly Top-15 roster before the execution session opens.

## Protocol Workflow

### Stage 1 — Pre-Trade Commitment (`ledger/commits/YYYY-MM.json`)
Prior to the NYSE market open on the first trading session of month `YYYY-MM`, the deterministic ranking engine produces the ordered Top-15 ticker list for `rebalance_date` (production `int4d_qisg` specification). We draw a cryptographically secure 256-bit hex `salt` (`32` random bytes = `64` hex characters) and compute:

```text
canonical_payload = f"{rebalance_date}|{ranker}|{','.join(symbols)}|{salt}"
sha256_hash = sha256(canonical_payload.encode("utf-8")).hexdigest()
```

Only the public commitment record—containing the date, model tag, `reveal_lag_months: 3`, `reveal_eligible_month` (`rebalance_month + 3 months`), UTC timestamp, and `sha256_hash` (**zero stock symbols, zero salt**)—is committed to `ledger/commits/YYYY-MM.json`. Both the raw ticker list and `salt` remain strictly private until the 3-month lock expires.

### Stage 2 — 3-Month Delayed Reveal (`ledger/reveals/YYYY-MM.json`)
Once the calendar reaches `reveal_eligible_month` (`rebalance_month + 3 months`), the full reveal record containing `symbols`, `salt`, and the matching `sha256_hash` is committed to `ledger/reveals/YYYY-MM.json`, leaving the original `ledger/commits/YYYY-MM.json` file untouched so its pre-trade Git commit timestamp remains permanently preserved.

**Illustrative Timeline:**
- **December 2026 (`2026-12`):** `ledger/commits/2026-12.json` is committed before the NYSE open on the first trading session of December 2026 (`2026-12-01`).
- **March 2027 (`2027-03`):** After the 3-month lock window elapses (`reveal_eligible_month = "2027-03"`), `ledger/reveals/2026-12.json` publishes the ordered Top-15 ticker list and 256-bit `salt`.

Anyone can independently audit every commit and reveal record by running:

```bash
python ledger/verify_ledger.py
```

## Canonical JSON Schemas

### Commit Schema (`ledger/commits/YYYY-MM.json`)
Must **never** include `symbols` or `salt`.

```json
{
  "schema_version": "1.0",
  "status": "COMMITTED",
  "rebalance_month": "2026-12",
  "rebalance_date": "2026-12-01",
  "ranker": "int4d_qisg",
  "top_n": 15,
  "reveal_lag_months": 3,
  "reveal_eligible_month": "2027-03",
  "commit_timestamp_utc": "2026-12-01T00:15:00Z",
  "sha256_hash": "<64-hex sha256 digest>"
}
```

### Reveal Schema (`ledger/reveals/YYYY-MM.json`)
Published when `current_month >= reveal_eligible_month` (`rebalance_month + 3 months`).

```json
{
  "schema_version": "1.0",
  "status": "REVEALED",
  "rebalance_month": "2026-12",
  "rebalance_date": "2026-12-01",
  "ranker": "int4d_qisg",
  "top_n": 15,
  "reveal_lag_months": 3,
  "reveal_eligible_month": "2027-03",
  "commit_timestamp_utc": "2026-12-01T00:15:00Z",
  "reveal_timestamp_utc": "2027-03-01T00:15:00Z",
  "symbols": ["SYM01", "SYM02", "...", "SYM15"],
  "salt": "<64-hex 256-bit salt>",
  "sha256_hash": "<64-hex sha256 digest>"
}
```

> **Verification Guarantees:** `ledger/verify_ledger.py` enforces (1) exact 3-month `reveal_eligible_month` arithmetic, (2) zero `symbols`/`salt` leakage in commit files, (3) 15 unique tickers and exact SHA-256 preimage match in reveal files, (4) reveal timestamp strictly on or after `reveal_eligible_month`, and (5) exact hash parity between `ledger/commits/YYYY-MM.json` and `ledger/reveals/YYYY-MM.json`.
