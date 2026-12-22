# Algorithmic Trading First Principles (`v184.0`)

A deterministic, first-principles workspace for algorithmic trading, market microstructure, optimal execution, portfolio construction, and quantitative conservation testing — part of the Sovereign Investing Constellation (linked with `mehtama1234/investments`).

For contributor rules, conservation-gate invariants, and cross-repo governance, see [`AGENTS.md`](AGENTS.md).

## Architecture & Folder Map (`v184.0`)

```text
algorithmic-trading-first-principles/
├── AGENTS.md                         # Canonical AI-agent operating & conservation-gate contract
├── index.html                        # Interactive first-principles trading course
├── app.js, styles.css                # Course simulator and accounting UI
├── ml4t-*.html                       # ML4T 27-chapter code maps & source-derived tutorials
├── lessons/                          # Core first-principles lessons (01-market-object -> 04-risk-and-sizing)
├── labs/                             # 35 deterministic Zero-GPU Python quant labs (<topic>_lab.py)
├── tests/                            # Paired unittest conservation & invariant suites (test_<topic>_lab.py)
├── experiments/                      # Deterministic experiment artifacts & logs
├── scripts/                          # Workspace build & automation utilities
├── site/                             # Static site outputs
├── tools/                            # Dependency-free Node.js smoke & accounting tests (smoke-test.js)
├── WORKBOOK.md / REVIEW.md           # Worked answers and first-principles audit checklist
└── package.json                      # Node test entrypoint (`npm test`)
```

## Core System Model

The course and lab suite start from one concrete trading system before introducing indicators or complex math:

- **Market data:** bars, quotes, spread, depth, volume
- **Signal:** a rule converting observations into a forecast
- **Order:** the instruction sent to a venue or broker
- **Fill:** executed quantity, price, and market impact
- **Position:** inventory and cash balance after fills
- **Risk:** sizing, leverage, drawdown boundaries, and ruin checks
- **Backtest:** historical replay with explicit costs, slippage, and conservation checks

## Deterministic Zero-GPU Quant Lab Highlights (`35` Labs in `labs/`)

All labs in `labs/` run purely on CPU with deterministic conservation-gate verification in `tests/`:

- **DeFi & Crypto Perpetuals (Latest Waves):**
  - `labs/amm_impermanent_loss_lab.py` — Constant-Product AMM ($x \cdot y = k$) impermanent loss, fee-accrual breakeven, and reciprocal price-ratio symmetry (`v176`).
  - `labs/perp_funding_carry_lab.py` — Perpetual-futures funding-rate basis, cash-and-carry arbitrage, and funding-conservation mechanics (`v180`).
- **Market Microstructure & Optimal Execution:**
  - `labs/almgren_chriss_execution_lab.py`, `labs/optimal_execution_frontier_lab.py`, `labs/avellaneda_stoikov_mm_lab.py`
  - `labs/glosten_milgrom_spread_lab.py`, `labs/kyle_lambda_price_impact_lab.py`, `labs/hawkes_order_flow_lab.py`
  - `labs/lob_queue_maker_taker_lab.py`, `labs/orderbook_vpin_sor_lab.py`
- **Statistical Arbitrage, Mean Reversion & Regimes:**
  - `labs/ou_mean_reversion_half_life_lab.py`, `labs/ou_mean_reversion_pairs_lab.py`, `labs/pairs_zscore_optimal_stopping_lab.py`
  - `labs/stat_arb_cointegration_lab.py`, `labs/kalman_dynamic_hedge_lab.py`, `labs/hmm_regime_switching_lab.py`
- **Portfolio Construction, Risk & Tail Dynamics:**
  - `labs/black_litterman_equilibrium_lab.py`, `labs/hrp_recursive_bisection_lab.py`, `labs/hrp_covariance_clustering_lab.py`
  - `labs/ledoit_wolf_shrinkage_lab.py`, `labs/max_diversification_portfolio_lab.py`, `labs/kelly_fractional_drawdown_lab.py`
  - `labs/evt_tail_risk_pot_lab.py`, `labs/garch_volatility_clustering_lab.py`, `labs/momentum_crash_protection_lab.py`
- **Alpha Validation & Factor Premia:**
  - `labs/purged_walkforward_alpha_suite.py`, `labs/meta_labeling_bet_sizing_lab.py`, `labs/fama_macbeth_factor_premia_lab.py`, `labs/tsmom_carry_cta_lab.py`

## Course Files & Teaching Rule

- `index.html` — main interactive course document.
- `ml4t-code-first-principles.html`, `ml4t-deep-code-tutorial.html`, `ml4t-source-derived-tutorial.html` — chapter-by-chapter ML4T reading maps and study notes.
- `lessons/01-market-object.md` through `lessons/04-risk-and-sizing.md` — progressive state-first lessons.
- Every section introduces: what must be known first -> the new term -> why it matters -> a visible object or state table -> a small control or computed metric -> formulas only after the object is visible.

## Run Locally

Open `index.html` directly or serve the repository root:

```bash
python3 -m http.server 8124
```

## Verification Commands

Run the full Python conservation-gate test suite (`155` tests) and Node.js smoke/accounting suite:

```bash
python3 -m unittest discover -s tests -q && npm test
```
