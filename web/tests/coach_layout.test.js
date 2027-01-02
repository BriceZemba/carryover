const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");

const site = fs.readFileSync(path.resolve(__dirname, "../../src/carryover/site.py"), "utf8");
const start = site.indexOf('const HOWTO_KEY = "carryover-howto"');
const end = site.indexOf("\nlet state =", start);
assert.ok(start >= 0 && end > start, "how-to persistence code is present");
const howtoBlock = site.slice(start, end);

function functionBlock(name, nextName) {
  const start = site.indexOf(`function ${name}(`);
  const end = site.indexOf(`\nfunction ${nextName}(`, start);
  assert.ok(start >= 0 && end > start, `${name} function is present`);
  return site.slice(start, end);
}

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

test("how-to details are closed on the page, and closing or choosing persists the closed state", () => {
  assert.match(site, /<details class="howto">/);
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
  assert.match(site, /if \(d\.enabled\) \$\("#askbar"\)\.hidden = false;/);
  assert.match(site, /else \$\("#askbar"\)\.focus\(\);/);
  assert.doesNotMatch(site, /id="askopen"|\.askbtn|has-assistant/);
  assert.match(site, /getBoundingClientRect\(\)\.height/);
});

test("document intro copy sits above each Write it control and follows document state", () => {
  for (const [task, copy] of [
    ["plan", "A one-page plan for the staff from this report: what to prepare, who to watch, the rounds to review."],
    ["brief", "This report's content for the players, in the language chosen above."],
  ]) {
    const intro = site.indexOf(`<p class="docintro noprint" data-intro="${task}">${copy}</p>`);
    const controls = site.indexOf('<div class="doccontrols noprint">', intro);
    assert.ok(intro >= 0 && controls > intro, `${task} intro precedes its controls`);
  }

  const nodes = new Map();
  const docNode = (task, kind) => {
    const key = `${task}:${kind}`;
    if (!nodes.has(key)) nodes.set(key, {hidden: true, textContent: "", innerHTML: "", disabled: false});
    return nodes.get(key);
  };
  const docViews = {plan: {written: false, token: 0, slug: null, busy: false}};
  const docPanel = () => ({removeAttribute() {}});
  const transitions = new Function("docViews", "docNode", "DOC", "docHtml", "secs", "docPanel", "docLanguage", "readCachedDoc", "escHtml",
    `${functionBlock("showDoc", "showDocError")}\n${functionBlock("showDocError", "readCachedDoc")}\n` +
    `${functionBlock("resetDocument", "resetDocuments")}\nreturn {showDoc, showDocError, resetDocument};`);
  const {showDoc, showDocError, resetDocument} = transitions(
    docViews, docNode, {plan: {en: "Game plan"}}, answer => answer, seconds => `${seconds} s`, docPanel, "en", () => false, String,
  );

  resetDocument("plan", null);
  assert.equal(docNode("plan", "intro").hidden, false);
  showDoc("plan", {answer: "Plan", model: "Gemini"}, "en", 300);
  assert.equal(docNode("plan", "intro").hidden, true);
  resetDocument("plan", null);
  showDocError("plan", "en", "Unavailable");
  assert.equal(docNode("plan", "intro").hidden, false);
});

test("document footer uses footnote styling and remains in the print panel", () => {
  assert.match(site, /\.ask \.docfoot \{ color:var\(--ink-3\); font-size:13px; border-top:1px solid var\(--line\); padding-top:10px; margin-top:14px; \}/);
  assert.match(site, /body\.docprint #ask \.docpanel\[data-print="true"\] \.docfoot \{ color:var\(--ink-3\); \}/);
  assert.match(site, /<p class="docfoot" data-foot="(?:plan|brief)"><\/p>/);
  assert.doesNotMatch(site, /class="docfoot noprint"/);
});