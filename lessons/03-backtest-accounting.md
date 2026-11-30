# Lesson 3: Backtest Accounting

## What Must Be Known First
A backtest is not a list of percentage returns — it is a **cash and inventory ledger** updated on every fill and marked to market on every bar. The most common backtest bug is **double-counting** spread and slippage by baking them into the fill price *and* subtracting them from cash a second time.

## Visible Single-Trade Ledger (`signal = +0.35`, `Buy 350 @ $100.05`)

| Ledger Line | Computation | Value |
| :--- | :--- | :--- |
| Starting Cash | Initial account balance | `$100,000.00` |
| Fill Notional | `350 × $100.05` *(embeds `$7.00` half-spread + `$3.50` slippage)* | `$35,017.50` |
| Explicit Commission | Broker fee | `$3.50` |
| **Cash After Fill** | `$100,000.00 - $35,017.50 - $3.50` | **`$64,979.00`** |
| Inventory Value at Mark | `350 × $100.40` | `$35,140.00` |
| **Net Equity** | `$64,979.00 + $35,140.00` | **`$100,119.00`** |
| Total Cost Breakdown | `$7.00` spread + `$3.50` slippage + `$3.50` commission | `$14.00` |

## Formula Last
$$\text{cash\_after\_fill} = \text{cash}_0 - (\Delta q \times \text{fill\_price}) - \text{commission}$$
$$\text{equity} = \text{cash\_after\_fill} + (q \times \text{mark\_price})$$

## Review Gates
- **No double-counting:** Verified — implicit costs (`$10.50`) live inside `fill_price`; only explicit commission (`$3.50`) is deducted separately from cash.
- **Exact parity with `app.js`:** All figures match `computeTradingState(0.35)` tested by `npm test`.
- **Failure mode named:** Reporting gross Sharpe ratios without cash-ledger reconciliation masks financing costs, turnover drag, and accounting bugs.
