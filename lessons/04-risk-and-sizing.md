# Lesson 4: Risk And Sizing

## What Must Be Known First
Risk management is not an afterthought applied after a loss — it is a **pre-trade constraint** that bounds position size, loss budget, and stand-down conditions before an order reaches the venue.

## Visible Pre-Trade Risk Table (`signal = +0.35`, `350 shares @ $100.40 mark`)

| Risk Control | Rule / Formula | Current Reading |
| :--- | :--- | :--- |
| Share Cap | `max_shares = 1,000` | `350 / 1,000` (`35%` utilization) |
| Gross Notional Exposure | `|q| × mark_price` | `$35,140.00` (`35.1%` of equity) |
| 1.5% Adverse-Move Budget | `|q| × mark_price × 0.015` | `$527.10` (`0.53%` of equity) |
| 10% Stress-Move Budget | `|q| × mark_price × 0.10` | `$3,514.00` (`3.51%` of equity) |
| Stand-Down Trigger | Spread > `3×` normal, stale feed, or drawdown > limit | Active guard (`status: armed`) |

## Worked Sizing Example
If your hard loss budget per position is `$500` on a `1.5%` adverse move, the maximum permitted notional is `$500 / 0.015 = $33,333` (`332` shares at `$100.40`). The risk rule trims the policy's `350`-share target down to `332` shares *before* order submission.

## Formula Last
$$q_{\max} = \min\!\left(Q_{\text{cap}},\; \left\lfloor \frac{\text{loss\_budget}}{\text{mark\_price} \times \text{adverse\_move\_pct}} \right\rfloor\right)$$

## Review Gates
- **Constraint precedes order:** Yes — sizing cap and loss budget clip `target_shares` prior to routing.
- **Ruin / stand-down defined:** Explicit liquidity, data-staleness, and drawdown circuit breakers documented.
- **Failure mode named:** Sizing by raw conviction alone without volatility or correlation caps leads to concentrated tail losses during regime shifts.
