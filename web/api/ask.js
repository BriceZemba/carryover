// "Ask the report": answers a coach's question from the figures of one report, and from nothing else.
//
// POST /api/ask  {"slug": "team-3429-haven", "question": "...", "code": "<judges' access code>"}
// The report's figures are read from /r/<slug>.json on the same site (the aggregates the page already shows).
// Gemini answers first; OpenRouter takes over if Gemini fails or times out. Every number in an answer must
// appear in the report or in the question, otherwise the answer is rejected and the next attempt is made.
//
// Environment (set in the hosting dashboard, never in the repository):
//   JUDGE_CODES          comma-separated access codes; without one the assistant is off
//   GEMINI_API_KEY       Google AI Studio key        GEMINI_MODEL       default below
//   OPENROUTER_API_KEY   OpenRouter key              OPENROUTER_MODEL   default below
//   DAILY_CAP            questions per code per day on one server instance (default 60)

const crypto = require("crypto");

const GEMINI_MODEL = process.env.GEMINI_MODEL || "gemini-2.5-flash";
const OPENROUTER_MODEL = process.env.OPENROUTER_MODEL || "z-ai/glm-5.3:free";
const GEMINI_FALLBACK = "gemini-flash-latest";  // Google's alias for its current Flash model, if the one above is retired
const TIMEOUT_MS = {Gemini: 20000, OpenRouter: 25000};  // the function may run 60 s (vercel.json)
const MAX_OUTPUT = 1500;  // room for models that think before answering; the answer itself is capped at 120 words
const MAX_QUESTION = 400;
const SLUG = /^(team|roster|self)-[a-z0-9-]{1,80}$/;

const SYSTEM = [
  "You are the assistant of Carryover, a VALORANT scouting report used by coaches to prepare a match.",
  "Answer ONLY from the REPORT below. Rules:",
  "1. Never add a player, place, agent, habit or number that is not written in the REPORT.",
  "2. Quote figures exactly as the REPORT writes them, for example \"34 of 38 rounds\" or \"89%\".",
  "3. Cite the lines you use with their tags, for example [1], [3] or [A1]. Use only tags that exist in the REPORT.",
  "4. If the REPORT does not answer the question, say so in one sentence and say which report would (another map, side or team).",
  "5. Counter ideas are suggestions, not tested plays: say so when you give one.",
  "6. Reply in the language of the question (English, French, Spanish, Portuguese...).",
  "7. At most 120 words, plain sentences, no headings, no tables.",
].join("\n");

// ---- helpers (exported for the tests) -----------------------------------------------------------------

function numbers(text) {
  // Every number written with digits: 34, 89%, 0:08, 4.7, 2,080. Thousands separators are removed.
  const out = [];
  for (const m of String(text).matchAll(/\d+(?:[:.,]\d+)*/g)) {
    let t = m[0];
    if (/^\d{1,3}(,\d{3})+$/.test(t)) t = t.replace(/,/g, "");
    out.push(t.replace(",", "."));
  }
  return out;
}

function unsupportedNumbers(answer, facts, question) {
  const known = new Set([...numbers(facts), ...numbers(question)]);
  // Row tags such as [3] or [A2] cite the report; their numbers are checked as tags, not as figures.
  const tags = new Set([...String(facts).matchAll(/\[([A-Za-z]*\d+|Op)\]/g)].map(m => m[1]));
  const body = String(answer).replace(/\[([A-Za-z]*\d+|Op)\]/g, (all, t) => (tags.has(t) ? "" : all));
  return numbers(body).filter(n => !known.has(n));
}

function badTags(answer, facts) {
  const tags = new Set([...String(facts).matchAll(/\[([A-Za-z]*\d+|Op)\]/g)].map(m => m[1]));
  return [...String(answer).matchAll(/\[([A-Za-z]*\d+|Op)\]/g)].map(m => m[1]).filter(t => !tags.has(t));
}

function factsText(report) {
  return [report.title, ...(report.lines || [])].join("\n");
}

function sameCode(given, codes) {
  const g = Buffer.from(String(given || ""));
  return codes.some(c => {
    const b = Buffer.from(c);
    return b.length === g.length && b.length > 0 && crypto.timingSafeEqual(b, g);
  });
}

const used = new Map(); // code -> {day, n}; per server instance, reset each day
function allow(code, cap, today = new Date().toISOString().slice(0, 10)) {
  const u = used.get(code);
  if (!u || u.day !== today) { used.set(code, {day: today, n: 1}); return true; }
  if (u.n >= cap) return false;
  u.n += 1;
  return true;
}

// ---- model calls ----------------------------------------------------------------------------------------

async function withTimeout(promise, ms) {
  let timer;
  const t = new Promise((_, rej) => { timer = setTimeout(() => rej(new Error("timeout")), ms); });
  try { return await Promise.race([promise, t]); } finally { clearTimeout(timer); }
}

async function geminiOnce(model, key, system, user) {
  const config = {temperature: 0.1, maxOutputTokens: MAX_OUTPUT};
  if (/2\.5-flash/.test(model)) config.thinkingConfig = {thinkingBudget: 0};  // thinking would eat the output budget
  const r = await withTimeout(fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
      method: "POST",
      headers: {"content-type": "application/json", "x-goog-api-key": key},
      body: JSON.stringify({
        systemInstruction: {parts: [{text: system}]},
        contents: [{role: "user", parts: [{text: user}]}],
        generationConfig: config,
      }),
    }), TIMEOUT_MS.Gemini);
  if (!r.ok) {
    const e = new Error(`Gemini ${r.status}`); e.status = r.status; throw e;
  }
  const d = await r.json();
  const parts = d.candidates?.[0]?.content?.parts || [];
  const text = parts.filter(p => !p.thought).map(p => p.text || "").join("").trim();
  if (!text) throw new Error(`Gemini empty (${d.candidates?.[0]?.finishReason || "no candidate"})`);
  return text;
}

async function askGemini(system, user) {
  const key = process.env.GEMINI_API_KEY;
  if (!key) throw new Error("no Gemini key");
  try {
    return await geminiOnce(GEMINI_MODEL, key, system, user);
  } catch (e) {
    if (e.status !== 404 || GEMINI_MODEL === GEMINI_FALLBACK) throw e;
    return geminiOnce(GEMINI_FALLBACK, key, system, user);  // the configured model no longer exists
  }
}

async function askOpenRouter(system, user) {
  const key = process.env.OPENROUTER_API_KEY;
  if (!key) throw new Error("no OpenRouter key");
  const r = await withTimeout(fetch("https://openrouter.ai/api/v1/chat/completions", {
    method: "POST",
    headers: {"content-type": "application/json", authorization: `Bearer ${key}`},
    body: JSON.stringify({
      model: OPENROUTER_MODEL,
      temperature: 0.1,
      max_tokens: MAX_OUTPUT,
      reasoning: {effort: "low", exclude: true}, // keep a thinking model short, and its thoughts out of the answer
      provider: {data_collection: "deny"}, // only providers that do not train on or keep the requests
      messages: [{role: "system", content: system}, {role: "user", content: user}],
    }),
  }), TIMEOUT_MS.OpenRouter);
  if (!r.ok) throw new Error(`OpenRouter ${r.status}`);
  const d = await r.json();
  const text = (d.choices?.[0]?.message?.content || "").replace(/<think>[\s\S]*?<\/think>/g, "").trim();
  if (!text) throw new Error(`OpenRouter empty (${d.choices?.[0]?.finish_reason || "no choice"})`);
  return text;
}

const PROVIDERS = [["Gemini", askGemini], ["OpenRouter", askOpenRouter]];

async function answer(facts, question, providers = PROVIDERS) {
  const user = `REPORT\n${facts}\n\nQUESTION\n${question}`;
  const tried = [];
  for (const [name, call] of providers) {
    try {
      let text = await call(SYSTEM, user);
      let bad = [...unsupportedNumbers(text, facts, question), ...badTags(text, facts).map(t => `[${t}]`)];
      if (bad.length) {
        // One correction: tell the model which figures are not in the report, and check again.
        text = await call(SYSTEM, `${user}\n\nYour previous answer used ${bad.join(", ")}, which the REPORT does not contain. ` +
                                    "Answer again using only figures and tags written in the REPORT.");
        bad = [...unsupportedNumbers(text, facts, question), ...badTags(text, facts).map(t => `[${t}]`)];
      }
      if (!bad.length) return {answer: text, model: name, tried};
      tried.push(`${name}: rejected after one correction (not in the report: ${bad.join(", ")})`);
    } catch (e) {
      tried.push(`${name}: ${e.message}`);
    }
  }
  return {answer: null, model: null, tried};
}

// ---- handler --------------------------------------------------------------------------------------------

module.exports = async function handler(req, res) {
  res.setHeader("cache-control", "no-store");
  const codes = String(process.env.JUDGE_CODES || "").split(",").map(s => s.trim()).filter(Boolean);
  const keys = Boolean(process.env.GEMINI_API_KEY || process.env.OPENROUTER_API_KEY);
  if (req.method === "GET") return res.status(200).json({enabled: codes.length > 0 && keys});  // the page shows the button only then
  if (req.method !== "POST") return res.status(405).json({error: "GET or POST only"});
  if (!codes.length) return res.status(503).json({error: "The assistant is switched off."});
  const {slug, question, code} = req.body || {};
  if (!sameCode(code, codes)) return res.status(401).json({error: "This access code is not valid."});
  if (!SLUG.test(String(slug || ""))) return res.status(400).json({error: "Unknown report."});
  const q = String(question || "").trim();
  if (!q || q.length > MAX_QUESTION) return res.status(400).json({error: `Ask a question of 1 to ${MAX_QUESTION} characters.`});
  if (!allow(code, Number(process.env.DAILY_CAP || 60))) return res.status(429).json({error: "Daily limit reached for this code."});

  const host = req.headers["x-forwarded-host"] || req.headers.host;
  const r = await fetch(`https://${host}/r/${slug}.json`).catch(() => null);
  if (!r || !r.ok) return res.status(404).json({error: "Unknown report."});
  const facts = factsText(await r.json());
  const out = await answer(facts, q);
  // What was tried, for the host's logs: never the question, the code or the answer.
  console.log(JSON.stringify({ask: slug, ok: Boolean(out.answer), model: out.model, tried: out.tried}));
  if (!out.answer) {
    const rejected = out.tried.some(t => t.includes("rejected"));
    return res.status(502).json({error: rejected
      ? "No answer whose numbers all match the report. Read the rows directly, or ask again."
      : "The AI services did not answer this time. Ask again in a minute.", tried: out.tried});
  }
  return res.status(200).json(out);
};

module.exports.helpers = {numbers, unsupportedNumbers, badTags, factsText, sameCode, allow, answer, SYSTEM};
