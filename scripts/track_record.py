"""
PRISM Track Record — cryptographically signed, hash-chained signal ledger.

This is the moat foundation. Every published signal is:
    1. Hashed (SHA-256) including the previous entry's hash → tamper-evident chain
    2. Signed (Ed25519) → only the holder of the private key can produce entries
    3. Append-only — past records cannot be changed without breaking the chain

Subcommands:
    python scripts/track_record.py init
        Generate the Ed25519 keypair. RUN ONCE.
        Output:
            data/keys/prism_private.pem  ← KEEP SECRET. Never commit.
            data/keys/prism_public.pem   ← Publish this.

    python scripts/track_record.py signal
        Fetch latest crypto data, compute current MCT, apply the
        locked config, sign and append the signal record.
        Output:
            data/signals/ledger.jsonl    ← Append-only signed log. PUBLISH this.

    python scripts/track_record.py verify
        Read the ledger and check:
            - hash chain integrity
            - every signature valid
            - no tampering
        Anyone with prism_public.pem can run this.

    python scripts/track_record.py latest
        Print the most recent signal in human-readable form.

LOCKED CONFIG (do not change without re-validation):
    rebalance_period_hours = 336  (2 weeks)
    n_long  = 2
    n_short = 1
    assets  = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]

This configuration was selected on IN-SAMPLE data (2021-07 → 2024-09)
and locked. Out-of-sample (2024-10 → 2026-06) result: Sharpe 1.06,
+44.8% annual vs BTC +2.2%, max DD -42.5%.
"""

from __future__ import annotations

import argparse
import json
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prism.data.exchanges import BinanceFetcher  # noqa: E402
from prism.mct.fisher_rao import FisherRaoConfig, FisherRaoCurvature  # noqa: E402
from prism.mct.tensor import MCTTensor  # noqa: E402
from prism.mct.wasserstein import (  # noqa: E402
    WassersteinConfig, WassersteinVelocity,
)


# === LOCKED CONFIGURATION ===
LOCKED_CONFIG = {
    "version": "1.0.0",
    "assets": ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"],
    "timeframe": "1h",
    "rebalance_period_hours": 336,
    "n_long": 2,
    "n_short": 1,
    "mct_components": ["fisher_rao", "wasserstein_2"],
    "winsorize_clip": 8.0,
    "validation": {
        "is_period": "2021-07-11 to 2024-09-30",
        "oos_period": "2024-10-01 to 2026-06-16",
        "is_sharpe": 0.453,
        "oos_sharpe": 1.061,
        "oos_ann_return_pct": 44.8,
        "oos_max_drawdown_pct": -42.5,
        "btc_hodl_oos_sharpe": 0.048,
        "pbo": 0.192,
        "dsr_p_value": 0.0843,
    },
}


def project_paths() -> dict:
    root = Path(__file__).resolve().parent.parent
    return {
        "root": root,
        "keys_dir": root / "data" / "keys",
        "signals_dir": root / "data" / "signals",
        "ledger": root / "data" / "signals" / "ledger.jsonl",
        "private_key": root / "data" / "keys" / "prism_private.pem",
        "public_key": root / "data" / "keys" / "prism_public.pem",
    }


def cmd_init() -> int:
    """Generate Ed25519 keypair. RUN ONCE."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )
        from cryptography.hazmat.primitives import serialization
    except ImportError:
        print("ERROR: cryptography library not installed.")
        print("Install: pip install cryptography")
        return 1

    paths = project_paths()
    paths["keys_dir"].mkdir(parents=True, exist_ok=True)

    if paths["private_key"].exists():
        print(f"!!! Private key ALREADY EXISTS at {paths['private_key']}")
        print("    Refusing to overwrite — your existing track record")
        print("    depends on the current key. If you really need a new key,")
        print("    delete the existing one MANUALLY and rerun.")
        return 1

    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    paths["private_key"].write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    paths["public_key"].write_bytes(
        public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )

    print(f"✓ Generated Ed25519 keypair.")
    print(f"  Private key: {paths['private_key']}")
    print(f"               ↑ KEEP SECRET. Never commit. Back up safely.")
    print(f"  Public key:  {paths['public_key']}")
    print(f"               ↑ Publish this everywhere — Substack, GitHub, X.")
    print()
    print("  Next steps:")
    print("    1. Back up the private key OFFLINE (encrypted USB, hardware wallet, etc.)")
    print("    2. Add data/keys/prism_private.pem to .gitignore")
    print("    3. Push public key to GitHub repo + Substack about page")
    print("    4. Run: python scripts/track_record.py signal")
    return 0


def fetch_latest_window(symbol: str, fetcher, n_bars: int = 700):
    """Fetch the latest n_bars from Binance for a single symbol."""
    from datetime import timedelta
    end = datetime.now(timezone.utc)
    # Slightly extra buffer for safety
    start = end - timedelta(hours=n_bars + 50)
    bars = fetcher.fetch_ohlcv_range(symbol, "1h", start, end)
    if len(bars) < n_bars:
        raise RuntimeError(
            f"{symbol}: need {n_bars} bars, got {len(bars)}")
    return bars[-n_bars:]  # take last n_bars exactly


def compute_mct_for_window(closes: np.ndarray) -> float:
    """Single MCT score from a closing-price window."""
    if len(closes) < 600:
        raise ValueError(f"Need ≥600 bars, got {len(closes)}")
    returns = np.diff(np.log(closes))

    fisher = FisherRaoCurvature(
        FisherRaoConfig(window=500, lookback_for_median=200))
    wasser = WassersteinVelocity(
        WassersteinConfig(window=500, step=50, lookback_for_median=200))
    tensor = MCTTensor(n_components=2, winsorize_clip_for_covariance=8.0)

    # Warm up tensor with a few prior windows for stable covariance
    warmup_returns = returns[:-100]  # leave last 100 for the current point
    # Roll forward in steps to populate tensor history
    last_score = 0.0
    for end in range(550, len(warmup_returns) + 1, 12):
        try:
            fr_out = fisher.compute(warmup_returns[end - 500:end])
            ws_out = wasser.compute(warmup_returns[end - 550:end])
        except Exception:
            continue
        tensor.add(np.array([fr_out.kappa_fr, ws_out.w2_normalized]))

    # Now compute final score on the FULL window
    try:
        fr_out = fisher.compute(returns[-500:])
        ws_out = wasser.compute(returns[-550:])
        components = np.array([fr_out.kappa_fr, ws_out.w2_normalized])
        out = tensor.score(components)
        last_score = float(out.score)
    except Exception as e:
        raise RuntimeError(f"MCT computation failed: {e}")

    return last_score


def compute_positions_from_mct(mct_scores: dict) -> dict:
    """Apply LOCKED config to MCT scores to derive positions."""
    n_long = LOCKED_CONFIG["n_long"]
    n_short = LOCKED_CONFIG["n_short"]
    assets = LOCKED_CONFIG["assets"]

    if set(mct_scores.keys()) != set(assets):
        raise ValueError("MCT score keys don't match LOCKED_CONFIG assets")

    # Sort assets by MCT ascending (lowest first → calmest)
    sorted_assets = sorted(assets, key=lambda a: mct_scores[a])
    positions = {a: 0.0 for a in assets}
    for i in range(n_long):
        positions[sorted_assets[i]] = +1.0 / n_long
    for i in range(n_short):
        positions[sorted_assets[-(i + 1)]] = -1.0 / n_short
    return positions


def get_last_ledger_entry(ledger_path: Path) -> dict | None:
    if not ledger_path.exists():
        return None
    last = None
    with open(ledger_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                last = json.loads(line)
    return last


def canonical_json(obj: dict) -> str:
    """Deterministic JSON serialization for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def cmd_signal() -> int:
    """Compute current signal and append signed record to ledger."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )
        from cryptography.hazmat.primitives import serialization
    except ImportError:
        print("ERROR: cryptography library not installed.")
        print("Install: pip install cryptography")
        return 1

    paths = project_paths()
    paths["signals_dir"].mkdir(parents=True, exist_ok=True)

    if not paths["private_key"].exists():
        print(f"ERROR: private key not found at {paths['private_key']}")
        print("Run: python scripts/track_record.py init")
        return 1

    with open(paths["private_key"], "rb") as f:
        priv_pem = f.read()
    private_key = serialization.load_pem_private_key(priv_pem, password=None)
    if not isinstance(private_key, Ed25519PrivateKey):
        print("ERROR: private key is not Ed25519")
        return 1

    # === Load MCT scores from cache files generated by demo_cross_sectional ===
    # The latest cache value corresponds to the most recent bar in DB.
    from prism.data.storage import OHLCVStorage  # noqa: E402

    db_path = paths["root"] / "data" / "prism.duckdb"
    cache_dir = paths["root"] / "data"

    print("Loading historical data and MCT cache...")
    storage = OHLCVStorage(db_path)

    # Build common timeline like demo_cross_sectional does
    symbol_data = {}
    for sym in LOCKED_CONFIG["assets"]:
        ts_ms, closes = storage.fetch_closes(sym, "binance", "1h")
        symbol_data[sym] = {"ts_ms": ts_ms, "closes": closes}
    storage.close()

    common_ts_sets = [
        set(map(int, symbol_data[s]["ts_ms"]))
        for s in LOCKED_CONFIG["assets"]
    ]
    common_ts = sorted(set.intersection(*common_ts_sets))
    common_ts = np.array(common_ts)

    aligned_closes = np.zeros((len(common_ts), len(LOCKED_CONFIG["assets"])))
    for i, sym in enumerate(LOCKED_CONFIG["assets"]):
        ts_to_close = dict(zip(symbol_data[sym]["ts_ms"],
                               symbol_data[sym]["closes"]))
        for t_idx, ts in enumerate(common_ts):
            aligned_closes[t_idx, i] = ts_to_close[int(ts)]

    panel_returns = np.diff(np.log(aligned_closes), axis=0)
    n_returns = len(panel_returns)
    latest_bar_ts = int(common_ts[-1])
    latest_bar_dt = datetime.fromtimestamp(latest_bar_ts / 1000,
                                           timezone.utc)
    print(f"  Latest bar timestamp: {latest_bar_dt.isoformat()}")

    # Load MCT cache for each asset
    mct_scores = {}
    needs_recompute = []
    for sym in LOCKED_CONFIG["assets"]:
        safe_name = sym.replace("/", "_")
        cache_path = cache_dir / f"mct_{safe_name}.npz"
        if not cache_path.exists():
            print(f"  [{sym}] NO CACHE — need to run demo_cross_sectional first")
            needs_recompute.append(sym)
            continue
        cache = np.load(cache_path)
        n_cached = cache.get("n_returns", np.array([0])).item()
        if n_cached != n_returns:
            print(f"  [{sym}] cache stale (cached for {n_cached} returns, "
                  f"DB has {n_returns}) — need to recompute MCT")
            needs_recompute.append(sym)
            continue
        if len(cache["scores"]) == 0:
            print(f"  [{sym}] cache empty")
            needs_recompute.append(sym)
            continue
        latest_mct = float(cache["scores"][-1])
        mct_scores[sym] = round(latest_mct, 4)
        print(f"  [{sym}] MCT = {latest_mct:.4f}  (from cache)")

    if needs_recompute:
        print(f"\nNeed to recompute MCT for {len(needs_recompute)} asset(s).")
        print("Run: python scripts\\demo_cross_sectional.py")
        print("Then retry: python scripts\\track_record.py signal")
        return 1

    # === Determine positions ===
    positions = compute_positions_from_mct(mct_scores)
    positions = {k: round(v, 4) for k, v in positions.items()}

    print("\nPositions:")
    for asset in LOCKED_CONFIG["assets"]:
        mct = mct_scores[asset]
        pos = positions[asset]
        verdict = ("LONG" if pos > 0.01 else
                   "SHORT" if pos < -0.01 else
                   "flat")
        print(f"  {asset:10s}  MCT={mct:>7.4f}  pos={pos:+.3f}  ({verdict})")

    # === Build the signal record ===
    last_entry = get_last_ledger_entry(paths["ledger"])
    next_id = (last_entry["id"] + 1) if last_entry else 1
    prev_hash = last_entry["hash"] if last_entry else "GENESIS"

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    body = {
        "id": next_id,
        "timestamp": timestamp,
        "data_as_of": latest_bar_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": LOCKED_CONFIG,
        "mct_scores": mct_scores,
        "positions": positions,
        "prev_hash": prev_hash,
    }
    body_json = canonical_json(body)
    body_hash = hashlib.sha256(body_json.encode("utf-8")).hexdigest()

    signature_bytes = private_key.sign(body_hash.encode("utf-8"))
    signature_hex = signature_bytes.hex()

    record = {
        **body,
        "hash": body_hash,
        "signature": signature_hex,
    }

    with open(paths["ledger"], "a", encoding="utf-8") as f:
        f.write(canonical_json(record) + "\n")

    print(f"\n✓ Signal #{next_id} appended to {paths['ledger']}")
    print(f"  hash:      {body_hash[:20]}...")
    print(f"  signature: {signature_hex[:20]}...")
    print(f"  timestamp: {timestamp}")
    print(f"  data as of: {latest_bar_dt.isoformat()}")
    print()
    print("  Next steps:")
    print("    1. git add data/signals/ledger.jsonl && git commit && git push")
    print(f"    2. Post to Substack: signal #{next_id}, hash {body_hash[:20]}")
    print("    3. Run again in ~14 days (next rebalance per locked config)")
    return 0


def cmd_verify() -> int:
    """Verify integrity of the ledger chain + all signatures."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey,
        )
        from cryptography.hazmat.primitives import serialization
        from cryptography.exceptions import InvalidSignature
    except ImportError:
        print("ERROR: cryptography library not installed.")
        return 1

    paths = project_paths()

    if not paths["public_key"].exists():
        print(f"ERROR: public key not found at {paths['public_key']}")
        return 1
    if not paths["ledger"].exists():
        print(f"No ledger yet at {paths['ledger']}. Nothing to verify.")
        return 0

    with open(paths["public_key"], "rb") as f:
        pub_pem = f.read()
    public_key = serialization.load_pem_public_key(pub_pem)
    if not isinstance(public_key, Ed25519PublicKey):
        print("ERROR: public key is not Ed25519")
        return 1

    print(f"Verifying {paths['ledger']}...")
    prev_hash = "GENESIS"
    expected_id = 1
    n_ok = 0
    n_errors = 0

    with open(paths["ledger"], "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  Line {line_num}: JSON parse error: {e}")
                n_errors += 1
                continue

            # 1. Chain integrity
            if record["prev_hash"] != prev_hash:
                print(f"  Entry #{record.get('id', '?')}: chain break "
                      f"(prev_hash mismatch)")
                n_errors += 1
                continue

            # 2. ID continuity
            if record["id"] != expected_id:
                print(f"  Entry #{record['id']}: ID out of sequence "
                      f"(expected {expected_id})")
                n_errors += 1
                continue

            # 3. Hash check
            body = {k: v for k, v in record.items() if k not in ("hash", "signature")}
            body_json = canonical_json(body)
            expected_hash = hashlib.sha256(body_json.encode("utf-8")).hexdigest()
            if expected_hash != record["hash"]:
                print(f"  Entry #{record['id']}: hash mismatch — TAMPERED")
                n_errors += 1
                continue

            # 4. Signature check
            try:
                signature = bytes.fromhex(record["signature"])
                public_key.verify(signature, record["hash"].encode("utf-8"))
            except InvalidSignature:
                print(f"  Entry #{record['id']}: INVALID SIGNATURE")
                n_errors += 1
                continue
            except Exception as e:
                print(f"  Entry #{record['id']}: signature parse error: {e}")
                n_errors += 1
                continue

            n_ok += 1
            prev_hash = record["hash"]
            expected_id += 1

    print()
    print(f"  Records verified: {n_ok}")
    print(f"  Errors:           {n_errors}")
    if n_errors == 0 and n_ok > 0:
        print(f"  ✓ LEDGER INTACT. {n_ok} signed records, full chain.")
        return 0
    elif n_errors == 0 and n_ok == 0:
        print(f"  Empty ledger.")
        return 0
    else:
        print(f"  ✗ LEDGER COMPROMISED.")
        return 1


def cmd_latest() -> int:
    paths = project_paths()
    last = get_last_ledger_entry(paths["ledger"])
    if not last:
        print("No signals yet. Run: python scripts/track_record.py signal")
        return 0

    print(f"Signal #{last['id']}  ({last['timestamp']})")
    print()
    print(f"  MCT scores:")
    for asset in last["config"]["assets"]:
        mct = last["mct_scores"][asset]
        pos = last["positions"][asset]
        verdict = ("LONG" if pos > 0.01 else
                   "SHORT" if pos < -0.01 else
                   "flat")
        print(f"    {asset:10s}  MCT={mct:>7.4f}  pos={pos:+.3f}  ({verdict})")
    print()
    print(f"  hash:      {last['hash']}")
    print(f"  prev_hash: {last['prev_hash']}")
    print(f"  signature: {last['signature'][:60]}...")
    return 0


def main():
    parser = argparse.ArgumentParser(description="PRISM Track Record")
    parser.add_argument(
        "command",
        choices=["init", "signal", "verify", "latest"],
        help="Subcommand: init (one-time), signal (generate), "
             "verify (check integrity), latest (show last)",
    )
    args = parser.parse_args()

    if args.command == "init":
        return cmd_init()
    elif args.command == "signal":
        return cmd_signal()
    elif args.command == "verify":
        return cmd_verify()
    elif args.command == "latest":
        return cmd_latest()


if __name__ == "__main__":
    sys.exit(main())
