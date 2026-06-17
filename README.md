# PRISM — Sprint 1 Day 1

This is the first working code of PRISM. It implements the Fisher-Rao curvature
indicator — MCT's first and most important component — and validates it on
synthetic data with a known regime change embedded.

## What's here

```
prism-start/
├── pyproject.toml
├── README.md
├── src/prism/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── schemas.py        ← Pydantic models (OHLCV, OrderBook, MCTResult)
│   │   └── synthetic.py      ← Regime-switching synthetic data generator
│   └── mct/
│       ├── __init__.py
│       └── fisher_rao.py     ← Fisher-Rao curvature (Student-t MLE + log-det Fisher)
├── tests/
│   └── test_fisher_rao.py
├── scripts/
│   └── demo_fisher_rao.py    ← Run this to see the math work
└── outputs/
    └── fisher_rao_demo.png   ← The validation chart
```

## Quickstart

```bash
# 1. Install (uses Python 3.11+, numpy, scipy, matplotlib, pydantic)
cd prism-start
pip install -e .

# 2. Run the demo
python scripts/demo_fisher_rao.py

# 3. Run the tests
pip install pytest
pytest tests/ -v
```

## What the demo proves

The synthetic data has four embedded regimes:

| Regime              | Duration   | Vol     | Tail (df) | Skew  |
|---------------------|------------|---------|-----------|-------|
| calm_bull           | 10 days    | 0.08%   | 20        | 0     |
| **tension_building**| **3 days** | **0.15%** | **8**   | **0** |
| crisis              | 2 days     | 0.40%   | 3         | -0.5  |
| recovery            | 5 days     | 0.20%   | 10        | 0     |

Look at the output chart:

- **Realized volatility** stays flat through `tension_building` and only spikes
  during `crisis`. This is what every standard indicator does — it tells you
  about the crisis *after* it starts.
- **κ_FR (Fisher-Rao curvature)** rises into the elevated zone during
  `tension_building` — *before* volatility reacts. This is the lead signal.
  The math captures the tail-fattening (df: 20 → 8) that precedes the
  volatility jump.

This is the entire thesis of PRISM in one chart.

## What's next (Sprint 1, days 2-7)

### Day 2: Real data pipeline
- `src/prism/data/exchanges.py` — ccxt wrapper, async OHLCV fetch from Binance
- `src/prism/data/storage.py` — DuckDB-backed time-series storage
- `scripts/backfill.py` — pull BTC/USDT, ETH/USDT, SOL/USDT 1m bars 2018→now

### Day 3-4: Wasserstein-2 component
- `src/prism/mct/wasserstein.py` — sliding-window optimal transport (POT library)
- Add to demo, regenerate chart with 2 components

### Day 5: Combine into MCTService
- `src/prism/mct/tensor.py` — Mahalanobis combine of (κ_FR, W₂)
- Walk-forward backtest framework
- `BACKTEST.md` with honest results

### Day 6-7: Validation hook
- Integrate `validation.py` (already written separately) — PBO + DSR on the
  combined MCT score
- Public track record JSONL — every signal logged with hash chain

## Stopping rules (anti-spec-bloat)

- **No new modules** added to this spec until Day 7 backtest report exists.
- **No new layers** added until MCT has at least 2 working components.
- **No QSR work** starts until MCT has been backtested on real BTC data.
- **No APEX work** starts until MCT survives a 30-day live paper-trade.

## Mathematical references

- Ruppeiner, G. (1995). *Riemannian geometry in thermodynamic fluctuation theory.*
- Brigant & Puechmorel (2023). *Information geometry for time series.*
- López de Prado (2014). *The Probability of Backtest Overfitting.*

## License

MIT — see LICENSE.
