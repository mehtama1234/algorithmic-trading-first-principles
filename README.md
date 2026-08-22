# Algorithmic Trading First Principles

A static course workspace for learning algorithmic trading from first principles.

The course starts from one small trading system:

- market data: bars, quotes, spread, volume
- signal: a rule that converts observations into a forecast
- order: the instruction sent to a venue or broker
- fill: the executed quantity and price
- position: inventory after fills
- risk: sizing, drawdown, exposure, and stop rules
- backtest: replay of historical decisions with costs and constraints

## Course Files

- `index.html` is the main interactive course document.
- `ml4t-code-first-principles.html` is a chapter-by-chapter code reading map for the cloned `machine-learning-for-trading` repository.
- `ml4t-deep-code-tutorial.html` is the detailed tutorial pass with code objects, notebook order, deep reading notes, and review checks for all 27 ML4T chapters.
- `ml4t-source-derived-tutorial.html` is generated from the cloned repo's chapter README files plus Python/notebook inventory, with section maps and notebook-by-notebook study notes.
- `lessons/01-market-object.md` introduces bars, quotes, venues, and tradable state.
- `lessons/02-signal-to-order.md` separates forecast, intent, order type, and fill.
- `lessons/03-backtest-accounting.md` builds PnL, costs, slippage, and drawdown.
- `lessons/04-risk-and-sizing.md` covers exposure, sizing, leverage, and ruin checks.
- `WORKBOOK.md` is for worked answers and audit notes.
- `REVIEW.md` is for checking whether each lesson follows the first-principles rule.

## Teaching Rule

Each section should introduce:

- what must be known first
- the new term
- why the term matters
- a visible object or state table
- a small control or computed metric
- formulas only after the object is visible

The course avoids starting with indicators, brokerage APIs, or complex math.
Those only appear after the learner can trace data, orders, fills, inventory,
cash, and risk through a concrete system.

## Run

Open `index.html` in a browser:

```bash
xdg-open /home/manishmehta/ui-projects/algorithmic-trading-first-principles/index.html
```

Or serve it locally:

```bash
cd /home/manishmehta/ui-projects/algorithmic-trading-first-principles
python3 -m http.server 8124
```

Then open `http://localhost:8124`.

## Validate

Run the dependency-free smoke test:

```bash
cd /home/manishmehta/ui-projects/algorithmic-trading-first-principles
node tools/smoke-test.js
```
