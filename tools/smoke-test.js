const assert = require("assert");
const fs = require("fs");
const path = require("path");
const { computeTradingState } = require("../app.js");

const root = path.resolve(__dirname, "..");
const htmlFiles = [
  "index.html",
  "ml4t-code-first-principles.html",
  "ml4t-deep-code-tutorial.html",
  "ml4t-source-derived-tutorial.html"
];
const requiredFiles = [
  "README.md",
  "WORKBOOK.md",
  "REVIEW.md",
  "LICENSE",
  "package.json",
  "ml4t-code-first-principles.html",
  "ml4t-deep-code-tutorial.html",
  "ml4t-source-derived-tutorial.html",
  "styles.css",
  "app.js",
  "lessons/01-market-object.md",
  "lessons/02-signal-to-order.md",
  "lessons/03-backtest-accounting.md",
  "lessons/04-risk-and-sizing.md"
];

const errors = [];

for (const file of requiredFiles) {
  if (!fs.existsSync(path.join(root, file))) {
    errors.push(`Missing file: ${file}`);
  }
}

// Validate all HTML files for duplicate IDs, broken relative links, raw Markdown backticks, and hardcoded /home/ paths
for (const htmlFile of htmlFiles) {
  const content = fs.readFileSync(path.join(root, htmlFile), "utf8");
  const ids = [...content.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]);
  const duplicates = ids.filter((id, index) => ids.indexOf(id) !== index);
  if (duplicates.length) {
    errors.push(`${htmlFile}: duplicate ids: ${[...new Set(duplicates)].join(", ")}`);
  }

  if (content.includes("`")) {
    errors.push(`${htmlFile}: raw Markdown backtick found in HTML`);
  }

  if (/\/home\/[a-zA-Z0-9_.-]+/.test(content)) {
    errors.push(`${htmlFile}: hardcoded /home/ filesystem path found`);
  }

  if (htmlFile !== "index.html" && !content.includes('href="index.html"')) {
    errors.push(`${htmlFile}: missing navigation link back to index.html`);
  }

  for (const match of content.matchAll(/\shref="([^"]+)"/g)) {
    const href = match[1];
    if (href.startsWith("http://") || href.startsWith("https://") || href.startsWith("#")) {
      continue;
    }
    const target = href.split("#")[0];
    if (target && !fs.existsSync(path.join(root, target))) {
      errors.push(`${htmlFile}: broken local link -> ${href}`);
    }
  }
}

const html = fs.readFileSync(path.join(root, "index.html"), "utf8");

for (const section of ["start", "market", "signal", "execution", "accounting", "risk", "audit", "path"]) {
  if (!html.includes(`id="${section}"`)) {
    errors.push(`Missing section id: ${section}`);
  }
  if (!html.includes(`href="#${section}"`)) {
    errors.push(`Missing navigation link: #${section}`);
  }
}

const appDomIds = [
  "signalStrength",
  "signalOut",
  "signalMeter",
  "signalText",
  "signalLabel",
  "targetLabel",
  "orderLabel",
  "execOrder",
  "fillPrice",
  "fillPriceDesc",
  "tradeCost",
  "ledgerPosition",
  "ledgerCash",
  "ledgerEquity",
  "capText",
  "lossText"
];
for (const scriptId of appDomIds) {
  if (!html.includes(`id="${scriptId}"`)) {
    errors.push(`Missing app DOM id: ${scriptId}`);
  }
}

for (const lesson of requiredFiles.filter((file) => file.startsWith("lessons/"))) {
  if (!html.includes(lesson)) {
    errors.push(`Lesson not linked from index: ${lesson}`);
  }
}

const ml4t = fs.readFileSync(path.join(root, "ml4t-code-first-principles.html"), "utf8");
const deepMl4t = fs.readFileSync(path.join(root, "ml4t-deep-code-tutorial.html"), "utf8");
const sourceMl4t = fs.readFileSync(path.join(root, "ml4t-source-derived-tutorial.html"), "utf8");
for (const chapter of Array.from({ length: 27 }, (_, index) => String(index + 1).padStart(2, "0"))) {
  if (!ml4t.includes(`<span>${chapter}</span>`)) {
    errors.push(`ML4T guide missing chapter ${chapter}`);
  }
  if (!deepMl4t.includes(`<span>${chapter}</span>`)) {
    errors.push(`Deep ML4T tutorial missing chapter ${chapter}`);
  }
  if (!sourceMl4t.includes(`>${chapter}_`) && !sourceMl4t.includes(`>${chapter}</a>`)) {
    errors.push(`Source-derived ML4T tutorial missing chapter ${chapter}`);
  }
}

// Unit-test computeTradingState accounting math (ensure spread/slippage are not double-counted)
try {
  const longState = computeTradingState(0.35);
  assert.strictEqual(longState.targetShares, 350);
  assert.strictEqual(longState.side, "Buy");
  assert.ok(Math.abs(longState.executionPrice - 100.05) < 1e-9);
  assert.ok(Math.abs(longState.cost - 14.0) < 1e-9);
  assert.ok(Math.abs(longState.cashAfterFill - 64979.0) < 1e-9, `Expected 64979.00, got ${longState.cashAfterFill}`);
  assert.ok(Math.abs(longState.equity - 100119.0) < 1e-9, `Expected 100119.00, got ${longState.equity}`);

  const flatState = computeTradingState(0);
  assert.strictEqual(flatState.targetShares, 0);
  assert.strictEqual(flatState.cost, 0);
  assert.strictEqual(flatState.cashAfterFill, 100000);
  assert.strictEqual(flatState.equity, 100000);

  const shortState = computeTradingState(-0.5);
  assert.strictEqual(shortState.targetShares, -500);
  assert.strictEqual(shortState.side, "Sell");
  assert.ok(Math.abs(shortState.executionPrice - 99.99) < 1e-9);
  assert.ok(Math.abs(shortState.cashAfterFill - (100000 + 500 * 99.99 - 3.5)) < 1e-9);
  assert.ok(Math.abs(shortState.equity - (shortState.cashAfterFill - 500 * 100.4)) < 1e-9);

  // Unit-test multi-bar backtest replay (costs strictly reduce net equity vs zero-cost run)
  const { simulateMultiBarBacktest, SAMPLE_BARS } = require("../app.js");
  const momWithCost = simulateMultiBarBacktest(SAMPLE_BARS, "momentum", true);
  const momNoCost = simulateMultiBarBacktest(SAMPLE_BARS, "momentum", false);
  assert.strictEqual(momWithCost.history.length, SAMPLE_BARS.length);
  assert.ok(momWithCost.tradeCount > 0, "Expected trades in momentum replay");
  assert.ok(momWithCost.totalFriction > 0, "Expected positive friction when costs enabled");
  assert.ok(momWithCost.finalEquity < momNoCost.finalEquity, "Costs must reduce ending equity");
} catch (err) {
  errors.push(`Accounting unit test failed: ${err.message}`);
}

if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}

console.log("Smoke and accounting unit tests passed");
