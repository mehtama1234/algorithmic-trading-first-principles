# Lesson 2: Signal To Order

## What Must Be Known First
A **signal** is only an opinion (`[-1, +1]`). An **order** is an instruction to a broker/venue (`Buy 350 shares`). A **fill** is what actually executes after spread and slippage. Keeping these three objects separate prevents silent strategy bugs.

## Visible Decision Pipeline Table

| Stage | Object | Example Value (Default `signal = +0.35`) |
| :--- | :--- | :--- |
| 1. Forecast | `signal` | `+0.35` (moderately bullish) |
| 2. Policy / Cap | `target_shares = round(signal × 1,000)` | `+350 shares` (35% of 1,000-share cap) |
| 3. Order | `delta_shares = target - current` | `Buy 350 shares` (from flat `0`) |
| 4. Fill | `execution_price = ask + slippage` | `$100.04 + $0.01 = $100.05` |

## Worked Examples (Long, Flat, Short)

| Signal | Target Shares | Order | Assumed Fill Rule | Fill Price |
| :--- | :--- | :--- | :--- | :--- |
| `+0.35` | `+350` | `Buy 350` | `ask + slippage` | `$100.05` |
| `0.00` | `0` | `No order` | No fill | `—` |
| `-0.50` | `-500` | `Sell 500` | `bid - slippage` | `$99.99` |

## Formula Last
$$\text{fill\_price} = \begin{cases} \text{ask} + \text{slippage} & \text{if } \Delta q > 0 \\ \text{bid} - \text{slippage} & \text{if } \Delta q < 0 \end{cases}$$

## Review Gates
- **Signal separated from execution:** Yes — forecast produces a dimensionless score, policy maps it to target inventory, and execution applies venue costs.
- **Zero-trade branch handled:** `signal = 0` produces zero order and zero commission.
- **Failure mode named:** Coupling signal thresholds directly to broker API calls makes offline replay and cost sensitivity testing impossible.
