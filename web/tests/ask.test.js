const assert = require("node:assert/strict");
const {afterEach, beforeEach, test} = require("node:test");

const handler = require("../api/ask.js");
const {allow, answer, askGemini, badTags, looksEnglish, numbers, sameCode, unsupportedNumbers} = handler.helpers;

const envKeys = ["JUDGE_CODES", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "DAILY_CAP"];
let savedEnv;
let savedFetch;

beforeEach(() => {
  savedEnv = Object.fromEntries(envKeys.map(key => [key, process.env[key]]));
  savedFetch = global.fetch;
  global.fetch = async () => {
    throw new Error("Unexpected network request in offline test");
  };
});

afterEach(() => {
  for (const key of envKeys) {
    if (savedEnv[key] === undefined) delete process.env[key];
    else process.env[key] = savedEnv[key];
  }
  global.fetch = savedFetch;
});

function fakeResponse() {
  return {
    statusCode: null,
    body: null,
    headers: {},
    setHeader(name, value) { this.headers[name] = value; },
    status(code) { this.statusCode = code; return this; },
    json(body) { this.body = body; return this; },
  };
}

test("numbers extracts integers, percentages, clocks, decimals and grouped thousands", () => {
  assert.deepEqual(numbers("34; 89%; 0:08; 4.7; 2,080"), ["34", "89", "0:08", "4.7", "2080"]);
});

test("unsupportedNumbers accepts figures from facts or question and ignores valid citation digits", () => {
  const facts = "[3] 34 rounds; [A2] 89 percent.";

  assert.deepEqual(unsupportedNumbers("34 rounds [3], 89 percent [A2], after 8", facts, "after 8"), []);
  assert.deepEqual(unsupportedNumbers("35 rounds [3]", facts, ""), ["35"]);
});

test("badTags rejects unknown citations and accepts known Operator and row tags", () => {
  const facts = "[1] set-up [A2] angle [Op] holders";

  assert.deepEqual(badTags("See [7], [Op], [A2] and [1].", facts), ["7"]);
  assert.deepEqual(badTags("See [Op].", facts), []);
});

test("sameCode requires a non-empty exact-length match", () => {
  assert.equal(sameCode("abc123", ["abc123", "different"]), true);
  assert.equal(sameCode("", ["abc123"]), false);
  assert.equal(sameCode("abc", ["abc123"]), false);
  assert.equal(sameCode("abc1234", ["abc123"]), false);
});

test("allow refuses a third same-day request and resets on a new day", () => {
  const code = `ask-limit-${process.pid}-${Date.now()}`;

  assert.equal(allow(code, 2, "2026-12-16"), true);
  assert.equal(allow(code, 2, "2026-12-16"), true);
  assert.equal(allow(code, 2, "2026-12-16"), false);
  assert.equal(allow(code, 2, "2026-12-17"), true);
});

test("answer skips a throwing provider and returns a valid fallback", async () => {
  const result = await answer("[1] 34 rounds", "How many?", [
    ["Unavailable", async () => { throw new Error("offline"); }],
    ["Fallback", async () => "34 rounds [1]."],
  ]);

  assert.deepEqual(result, {answer: "34 rounds [1].", model: "Fallback", tried: ["Unavailable: offline"]});
});

test("answer rejects an invented number and accepts the next provider", async () => {
  const result = await answer("[1] 34 rounds", "How many?", [
    ["Inventor", async () => "35 rounds [1]."],
    ["Grounded", async () => "34 rounds [1]."],
  ]);

  assert.equal(result.answer, "34 rounds [1].");
  assert.equal(result.model, "Grounded");
  assert.equal(result.tried.length, 1);
  assert.match(result.tried[0], /Inventor: rejected/);
});

test("answer returns null and explains both provider failures", async () => {
  const result = await answer("[1] 34 rounds", "How many?", [
    ["Unavailable", async () => { throw new Error("offline"); }],
    ["Inventor", async () => "35 rounds [1]."],
  ]);

  assert.equal(result.answer, null);
  assert.equal(result.model, null);
  assert.equal(result.tried.length, 2);
  assert.match(result.tried[0], /Unavailable: offline/);
  assert.match(result.tried[1], /Inventor: rejected/);
});

test("GET reports disabled without a code and enabled with a code and provider key", async () => {
  delete process.env.JUDGE_CODES;
  delete process.env.GEMINI_API_KEY;
  delete process.env.OPENROUTER_API_KEY;
  let res = fakeResponse();
  await handler({method: "GET"}, res);
  assert.equal(res.statusCode, 200);
  assert.deepEqual(res.body, {enabled: false});

  process.env.JUDGE_CODES = "judge-code";
  process.env.GEMINI_API_KEY = "fake-key";
  res = fakeResponse();
  await handler({method: "GET"}, res);
  assert.equal(res.body.enabled, true);
});

test("POST rejects a wrong code, unsafe slug, and empty question before fetching", async () => {
  process.env.JUDGE_CODES = "judge-code";
  const makeRequest = body => ({method: "POST", body, headers: {host: "example.test"}});

  let res = fakeResponse();
  await handler(makeRequest({code: "wrong", slug: "team-cloud9", question: "Why?"}), res);
  assert.equal(res.statusCode, 401);

  res = fakeResponse();
  await handler(makeRequest({code: "judge-code", slug: "../secret", question: "Why?"}), res);
  assert.equal(res.statusCode, 400);

  res = fakeResponse();
  await handler(makeRequest({code: "judge-code", slug: "team-cloud9", question: "  "}), res);
  assert.equal(res.statusCode, 400);
});

test("a Gemini model that times out is followed by the next model", async () => {
  process.env.GEMINI_API_KEY = "test";
  const asked = [];
  global.fetch = async url => {
    asked.push(url);
    if (asked.length === 1) throw new Error("timeout");
    return {ok: true, json: async () => ({candidates: [{content: {parts: [{text: "34 of 38 rounds [1]"}]}}]})};
  };
  assert.equal(await askGemini("system", "user"), "34 of 38 rounds [1]");
  assert.equal(asked.length, 2);
  assert.notEqual(asked[0], asked[1]);
});

test("a document that comes back in English is asked for again in its language", async () => {
  const english = "- Alarmbot (Killjoy) at the B Site; 34 of 38 rounds with Killjoy; it is set before the round starts: shoot it from range or clear it with utility before the entry [1]";
  const french = "- Alarmbot (Killjoy) au B Site ; 34 rounds sur 38 avec Killjoy ; posé avant le début du round : tirez dessus à distance ou nettoyez la zone avant d'entrer [1]";
  assert.equal(looksEnglish(english), true);
  assert.equal(looksEnglish(french), false);
  const facts = "[1] Alarmbot; 34 of 38 rounds";
  const replies = [english, french], asked = [];
  const out = await answer(facts, "", [["Test", async (system, user) => { asked.push(user); return replies.shift(); }]], {task: "brief", language: "fr"});
  assert.equal(out.answer, french);
  assert.match(asked[1], /Write every sentence in French/);
  const twice = await answer(facts, "", [["Test", async () => english]], {task: "brief", language: "fr"});
  assert.equal(twice.answer, null);
  assert.equal((await answer(facts, "", [["Test", async () => english]], {task: "brief"})).answer, english);
});
