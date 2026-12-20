const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");

const site = fs.readFileSync(path.resolve(__dirname, "../../src/carryover/scout.py"), "utf8");
const start = site.indexOf("// tacticalCounts:start");
const end = site.indexOf("// tacticalCounts:end", start);
assert.ok(start >= 0 && end > start, "tactical count helpers are present");
const block = site.slice(start + "// tacticalCounts:start".length, end);
const {filteredPair, filteredOutcome, filteredSiteHit} = new Function(
  `${block}\nreturn {filteredPair, filteredOutcome, filteredSiteHit};`,
)();

test("Buy and patch filters add only the selected round-context samples", () => {
  const context = {"11.0|full": [18, 30], "11.0|eco": [2, 8], "11.1|full": [4, 10]};

  assert.deepEqual(filteredPair(context, "11.0", "full"), [18, 30]);
  assert.deepEqual(filteredPair(context, "11.0", null), [20, 38]);
  assert.deepEqual(filteredPair(context, null, "full"), [22, 40]);
  assert.equal(filteredPair(context, "11.0", "pistol"), null);
});

test("Outcome filters sum wins and denominators only for matching rounds", () => {
  const outcomes = {
    "11.0|full": [18, 30, 14, 41],
    "11.0|eco": [2, 8, 3, 10],
    "11.1|full": [4, 10, 5, 12],
  };

  assert.deepEqual(filteredOutcome(outcomes, "11.0", "full"), [18, 30, 14, 41]);
  assert.deepEqual(filteredOutcome(outcomes, "11.0", null), [20, 38, 17, 51]);
  assert.equal(filteredOutcome(outcomes, "11.0", "pistol"), null);
});

test("Site-hit rows use the selected Buy bucket and preserve its counts", () => {
  const context = {
    full: [8, 20, 6, 48],
    eco: [2, 10, 1, 70],
  };

  assert.deepEqual(filteredSiteHit(context, "full"), [8, 20, 6, 48]);
  assert.deepEqual(filteredSiteHit(context, "eco"), [2, 10, 1, 70]);
  assert.equal(filteredSiteHit(context, "pistol"), null);
});

test("Operator angle citations use O-number tags", () => {
  const page = fs.readFileSync(path.resolve(__dirname, "../../src/carryover/site.py"), "utf8");
  assert.ok(page.includes("let el = d.querySelector('[data-tag=\"' + tag + '\"]')"));
});

test("The complete inline report filter script remains valid JavaScript", () => {
  const marker = site.indexOf("JS = \"\"\"");
  assert.ok(marker >= 0, "report JavaScript assignment is present");
  const start = site.indexOf("\n", marker) + 1;
  const end = site.indexOf("\n\"\"\"", start);
  assert.ok(end > start, "report JavaScript string is closed");

  assert.doesNotThrow(() => new Function(site.slice(start, end)));
});