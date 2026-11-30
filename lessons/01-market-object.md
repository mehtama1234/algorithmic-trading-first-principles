# Lesson 1: The Market Object

## What Must Be Known First
Before writing a signal or indicator, you must represent what the market actually offers at a single timestamp: a **two-sided quote** (`bid` and `ask`), available size, and a **mark price** used to value open inventory.

## New Terms
- **Bid:** Highest price a buyer is currently willing to pay (`$100.00`).
- **Ask:** Lowest price a seller is currently willing to accept (`$100.04`).
- **Spread:** `ask - bid` (`$0.04`, or `4 bps` on a `$100` stock). Crossing the spread is an immediate cost.
- **Midpoint:** `(bid + ask) / 2` (`$100.02`). Useful as a reference price, *not* a guaranteed fill price.

## Visible Market State Table

| Field | Value | Role in System |
| :--- | :--- | :--- |
| Timestamp | `2026-01-15T14:30:00Z` | Exact decision clock (no future bars allowed) |
| Symbol | `ACME` | Tradable instrument identifier |
| Bid / Size | `$100.00` × `1,200` | Price received on an immediate market sell |
| Ask / Size | `$100.04` × `900` | Price paid on an immediate market buy |
| Spread | `$0.04` (`4 bps`) | Half-spread = `$0.02`/share per side |
| Subsequent Mark | `$100.40` | Valuation price after the bar closes |

## Worked Example
Buying `350` shares at the ask (`$100.04`) instead of the midpoint (`$100.02`) immediately costs `350 × $0.02 = $7.00` in implicit half-spread before any commission or slippage is added.

## Formula Last
$$\text{spread} = \text{ask} - \text{bid}, \qquad \text{half\_spread\_cost} = |\Delta q| \times \frac{\text{ask} - \text{bid}}{2}$$

## Review Gates
- **Object visible before formula:** Yes — quote state table precedes the spread formula.
- **No lookahead leakage:** Decision timestamp strictly precedes the `$100.40` mark price.
- **Failure mode named:** Treating last-traded or midpoint price as an executable fill hides spread drag on high-turnover strategies.
