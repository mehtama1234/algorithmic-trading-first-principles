# Lesson 1: The Market Object

## Know First

A trading system does not observe "the market" directly. It observes a data
record: timestamp, bid, ask, last trade, volume, and derived bars.

## New Terms

- `bid`: highest displayed buy price
- `ask`: lowest displayed sell price
- `spread`: ask minus bid
- `bar`: open, high, low, close, and volume over a fixed interval
- `state`: the information the strategy is allowed to use at decision time

## Why It Matters

Most bad backtests accidentally let the strategy use information that would not
have existed when the order was sent. The first object to protect is the
tradable state.

## Review Gates

- Object visible:
- Delayed information marked:
- Quote versus fill separated:
- Formula last:

