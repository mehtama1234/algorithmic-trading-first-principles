# AGENTS.md — AI-Agent Operating Contract

> Canonical operating contract for AI agents and automated contributors working in `mehtama1234/algorithmic-trading-first-principles`.

## 1. Repository Purpose

This repository is the **Quantitative Microstructure, Execution & Algorithmic Trading First-Principles Lab Suite** in the Sovereign Investing Constellation. It combines:

1. **Interactive first-principles trading course & ML4T reading guides** (`index.html`, `lessons/`, `ml4t-*.html`, `WORKBOOK.md`, `REVIEW.md`).
2. **35 deterministic Zero-GPU quantitative Python labs** (`33+` canonical quant labs in `labs/` with paired unit tests in `tests/`) covering market microstructure, optimal execution, statistical arbitrage, portfolio construction, volatility/tail risk, DeFi AMM mechanics, and perpetual-futures basis/carry arbitrage.

## 2. Deterministic Zero-GPU Quant Labs & Naming Convention

- **Paired file naming convention:**
  - Lab module: `labs/<topic>_lab.py`
  - Unit test suite: `tests/test_<topic>_lab.py`
- **Zero-GPU & Determinism Contract:**
  - Every lab in `labs/` must run deterministically on CPU with **pure Python standard library** (no GPU, no external network calls, no non-deterministic unseeded RNG).
  - Labs must expose clean, composable functions/dataclasses and a deterministic CLI or summary output so both unit tests and downstream constellation audits can invoke them reproducibly.

## 3. Conservation-Gate Contract

Every quantitative lab and its paired test suite must enforce **first-principles conservation invariants** — never rely solely on happy-path smoke outputs:

- **Accounting & Cash/Inventory Conservation:** Fills, positions, cash balances, fees, funding transfers, and PnL must reconcile exactly (`total_equity == cash + mark_to_market_inventory - cumulative_costs`).
- **Mathematical & Microstructure Invariants:** Analytical identities must hold within machine/numerical tolerance (e.g., constant-product invariant $x \cdot y = k$ and reciprocal symmetry in `amm_impermanent_loss_lab.py`; zero-sum funding-rate basis/carry conservation in `perp_funding_carry_lab.py`; unit-sum portfolio weights, positive semi-definiteness, monotone impact/spread bounds, and drawdown/Kelly boundary monotonicity across risk labs).
- **Boundary & Degenerate-Case Tests:** Every `tests/test_<topic>_lab.py` must verify edge cases (zero volatility, zero spread, zero inventory, extreme leverage/drawdown, or symmetry limits).

## 4. Verification Gate (Mandatory Before Commit)

Run both the full Python unittest discovery suite and the Node.js smoke/accounting test suite before committing:

```bash
python3 -m unittest discover -s tests -q && npm test
```

Also verify repository hygiene (`git status --short` must contain zero untracked `__pycache__/`, `*.pyc`, or `.pytest_cache/` files).

## 5. Cross-Repo Conservation Link from `investments`

This repository provides the **execution, microstructure, and quantitative conservation verification layer** linked from the sibling Sovereign Investing OS (`mehtama1234/investments`):

- Quant execution models, sizing/drawdown boundaries (Kelly, HRP, Black-Litterman, EVT tail risk), market-impact frontiers (Almgren-Chriss, Kyle lambda, Glosten-Milgrom, Hawkes order flow), and DeFi/perpetuals carry mechanics in `labs/` serve as first-principles reference implementations and conservation gates referenced by `investments`.
- **Stability contract:** Preserve public function signatures, dataclass schemas, and conservation-test assertions in `labs/` and `tests/` so cross-repo verification stays green across `v184.0` and subsequent waves.
