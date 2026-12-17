const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");

const site = fs.readFileSync(path.resolve(__dirname, "../../src/carryover/site.py"), "utf8");
const start = site.indexOf('const HOWTO_KEY = "carryover-howto"');
const end = site.indexOf("\nlet state =", start);
assert.ok(start >= 0 && end > start, "how-to persistence code is present");
const howtoBlock = site.slice(start, end);

function makeHowto(saved) {
  const detail = {open: true, addEventListener(event, callback) { this.onToggle = callback; }};
  const values = new Map(saved ? [["carryover-howto", saved]] : []);
  const localStorage = {
    getItem(key) { return values.get(key) || null; },
    setItem(key, value) { values.set(key, value); },
  };
  const init = new Function("$", "localStorage", `${howtoBlock}\nreturn {howto, closeHowto, localStorage};`);
  return init(selector => {
    assert.equal(selector, ".howto");
    return detail;
  }, localStorage);
}

test("how-to details start open, and closing or choosing persists the closed state", () => {
  const firstVisit = makeHowto(null);
  assert.equal(firstVisit.howto.open, true);
  firstVisit.closeHowto();
  assert.equal(firstVisit.howto.open, false);
  assert.equal(firstVisit.localStorage.getItem("carryover-howto"), "closed");

  const manuallyClosed = makeHowto(null);
  manuallyClosed.howto.open = false;
  manuallyClosed.howto.onToggle();
  assert.equal(manuallyClosed.localStorage.getItem("carryover-howto"), "closed");
  assert.equal(makeHowto("closed").howto.open, false);
});

test("coach action bar, print routing and responsive rules are present", () => {
  assert.match(site, /<div class="reportbar">/);
  assert.match(site, /id="reportlabel"/);
  assert.match(site, /id="copy">Copy link<\/button>/);
  assert.match(site, /id="reportprint">Print or save PDF<\/button>/);
  assert.match(site, /id="askbar"[^>]*hidden>AI assistant<\/button>/);
  assert.match(site, /frame\.contentWindow\.print\(\)/);
  assert.match(site, /if \(d\.enabled\) \{[\s\S]*document\.body\.classList\.add\("has-assistant"\);/);
  assert.match(site, /@media \(min-width:701px\) \{ \.askbtn \{ display:none; \} \}/);
  assert.match(site, /@media \(max-width:700px\) \{\s+body\.has-assistant \{ padding-bottom:84px; \}/);
  assert.match(site, /getBoundingClientRect\(\)\.height/);
});