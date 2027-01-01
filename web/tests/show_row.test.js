const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const source = fs.readFileSync(path.resolve(__dirname, "../../src/carryover/site.py"), "utf8");
const startMarker = "// showRow:start";
const endMarker = "// showRow:end";
const start = source.indexOf(startMarker);
const end = source.indexOf(endMarker, start);
assert.ok(start >= 0 && end > start, "showRow markers are present");
const block = source.slice(start + startMarker.length, end).replace(/\\\\/g, "\\");

function showRowFor(tag, matched = true, marker = null) {
  const selectors = new Map();
  const flashed = [];
  const target = {
    closest: () => null,
    getBoundingClientRect: () => ({top: 10}),
    classList: {add: value => flashed.push(value), remove: () => {}},
  };
  if (matched) selectors.set(`[data-tag="${tag}"]`, target);
  const doc = {
    querySelector: selector => selectors.get(selector) || null,
    querySelectorAll: selector => marker && selectors.has(selector) ? [marker, selectors.get(selector)] : [],
  };
  let scrolls = 0;
  const $ = selector => selector === "#report"
    ? {contentDocument: doc, getBoundingClientRect: () => ({top: 0})}
    : {getBoundingClientRect: () => ({height: 20})};
  const window = {scrollTo: () => { scrolls++; }};
  const showRow = new Function("$", "window", "scrollY", "setTimeout",
    `${block}\nreturn showRow;`)( $, window, 0, () => {});

  showRow(tag);
  return {scrolls, flashed};
}

test("showRow resolves every report fact label through data-tag", () => {
  for (const tag of ["1", "G1", "L1", "H1", "D1", "P1", "P2", "F1", "F5", "F6", "O1", "Op", "C1", "C2", "S1"]) {
    const result = showRowFor(tag);
    assert.equal(result.scrolls, 1, `${tag} scrolls to its tagged row`);
    assert.deepEqual(result.flashed, ["flash"]);
  }
});

test("an unmatched fact tag does not scroll or throw", () => {
  const result = showRowFor("L9", false);
  assert.equal(result.scrolls, 0);
  assert.deepEqual(result.flashed, []);
});

test("showRow opens the row, not the map marker that carries the same tag", () => {
  const marker = {ownerSVGElement: {}, closest: () => { throw new Error("the marker was used"); }};
  const {scrolls, flashed} = showRowFor("2", true, marker);
  assert.equal(scrolls, 1);
  assert.deepEqual(flashed, ["flash"]);
});
