const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");

const site = fs.readFileSync(path.resolve(__dirname, "../../src/carryover/site.py"), "utf8");
const start = site.indexOf("// docHtml:start");
const end = site.indexOf("// docHtml:end", start);
assert.ok(start >= 0 && end > start, "document parser markers are present");
const parserBlock = site.slice(start + "// docHtml:start".length, end).replaceAll("\\\\", "\\");
const docHtml = new Function(`${parserBlock}\nreturn docHtml;`)();

test("document headings are translated from English capitals", () => {
  assert.match(docHtml("PREPARE", "fr"), /<h3>À préparer<\/h3>/);
  assert.equal(docHtml("SETUPS\nSET-UPS", "es"), "<h3>Sus set-ups</h3><h3>Sus set-ups</h3>");
});

test("bold and hash-prefixed section headings are recognized", () => {
  assert.match(docHtml("**HEADLINE**\n## WATCH:", "en"), /<h3>In short<\/h3><h3>Watch<\/h3>/);
});

test("dash, bullet and star lines are rendered as list items", () => {
  assert.equal(docHtml("- one\n• two\n* three", "en"), "<ul><li>one</li><li>two</li><li>three</li></ul>");
});

test("ordinary lines are paragraphs and citation tags become buttons", () => {
  const html = docHtml("A paragraph [3].\nAnother [A1], [G1], [C2] and [Op].", "en");
  assert.match(html, /<p>A paragraph <button[^>]+data-tag="3">3<\/button>\.<\/p>/);
  assert.match(html, /data-tag="A1">A1<\/button>/);
  assert.match(html, /data-tag="G1">G1<\/button>/);
  assert.match(html, /data-tag="C2">C2<\/button>/);
  assert.match(html, /data-tag="Op">Op<\/button>/);
  assert.equal((html.match(/<p>/g) || []).length, 2);
});

test("document text is HTML-escaped before it is rendered", () => {
  assert.equal(docHtml("<script>alert(1)</script>", "en"), "<p>&lt;script&gt;alert(1)&lt;/script&gt;</p>");
});

test("coach page exposes the accessible assistant tabs and removes the old dialog", () => {
  assert.match(site, /role="tablist"/);
  for (const id of ["tab-ask", "tab-plan", "tab-brief"]) assert.ok(site.includes(`id="${id}"`));
  for (const id of ["panel-ask", "panel-plan", "panel-brief"]) assert.ok(site.includes(`id="${id}"`));
  assert.match(site, /carryover-ai-tab/);
  assert.doesNotMatch(site, /<dialog[^>]+id="doc"|class="copy aidoc"/);
  assert.match(site, /hidden>AI assistant<\/button>/);
});

test("document controls keep the report API payload and only print the chosen panel", () => {
  assert.match(site, /JSON\.stringify\(\{slug: s, code, task, lang\}\)/);
  assert.match(site, /body\.docprint #ask > :not\(\.docpanel\[data-print="true"\]\)/);
  assert.match(site, /body\.docprint #ask \.docpanel\[data-print="true"\] \.noprint/);
  assert.match(site, /if \(innerWidth <= 700\) askToggle\(false\); showRow\(cite\.dataset\.tag\)/);
  assert.match(site, /if \(d\.enabled\) \$\("#askbar"\)\.hidden = false;/);
  assert.doesNotMatch(site, /askopen|askbtn|has-assistant/);
});