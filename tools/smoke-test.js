const fs = require("fs");
const path = require("path");

const root = path.resolve(__dirname, "..");
const indexPath = path.join(root, "index.html");
const html = fs.readFileSync(indexPath, "utf8");
const requiredFiles = [
  "README.md",
  "WORKBOOK.md",
  "REVIEW.md",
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

const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1]);
const duplicates = ids.filter((id, index) => ids.indexOf(id) !== index);
if (duplicates.length) {
  errors.push(`Duplicate ids: ${[...new Set(duplicates)].join(", ")}`);
}

for (const section of ["start", "market", "signal", "execution", "accounting", "risk", "audit", "path"]) {
  if (!html.includes(`id="${section}"`)) {
    errors.push(`Missing section id: ${section}`);
  }
  if (!html.includes(`href="#${section}"`)) {
    errors.push(`Missing navigation link: #${section}`);
  }
}

for (const scriptId of ["signalStrength", "signalOut", "targetLabel", "ledgerEquity", "lossText"]) {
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

if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}

console.log("Smoke test passed");
