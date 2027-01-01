// "Ask the report": answers a coach's question from the figures of one report, and from nothing else.
//
// POST /api/ask  {"slug": "team-3429-haven", "question": "...", "code": "<judges' access code>"}
// The report's figures are read from /r/<slug>.json on the same site (the aggregates the page already shows).
// Gemini answers first; OpenRouter starts too if Gemini fails or is slow, and the first checked answer wins.
// Every number in an answer must appear in the report or in the questions, otherwise it gets one correction
// round and is then rejected. A follow-up may send the last few questions and answers on the same report.
//
// Environment (set in the hosting dashboard, never in the repository):
//   JUDGE_CODES          comma-separated access codes; without one the assistant is off
//   GEMINI_API_KEY       Google AI Studio key        GEMINI_MODEL       first model to try (list below)
//   OPENROUTER_API_KEY   OpenRouter key              OPENROUTER_MODEL   up to 3 models, comma-separated
//   DAILY_CAP            questions per code per day on one server instance (default 60)

const crypto = require("crypto");

// Fastest first; each one is tried in turn when Google answers 404 (retired), 429 (quota) or 5xx (overloaded), or too late.
const GEMINI_MODELS = [...new Set([process.env.GEMINI_MODEL || "gemini-2.5-flash-lite", "gemini-2.5-flash",
                                   "gemini-flash-lite-latest", "gemini-flash-latest"])];
// OpenRouter tries these in order itself when one is rate-limited or down (free models are limited per minute).
const OPENROUTER_MODELS = (process.env.OPENROUTER_MODEL ||
  "z-ai/glm-5.3:free,google/gemma-4-31b-it:free,nvidia/nemotron-3-ultra-550b-a55b:free")
  .split(",").map(s => s.trim()).filter(Boolean).slice(0, 3);
const TIMEOUT_MS = {Gemini: 12000, OpenRouter: 20000};
const HEDGE_MS = 4000;        // if the first service has not answered by then, the second one starts too
const DEADLINE_MS = 50000;    // the function may run 60 s (vercel.json)
const MAX_OUTPUT = 1500;      // room for models that think before answering; the answer itself is capped at 120 words
const MAX_QUESTION = 400;
const MAX_TURNS = 4;          // earlier questions and answers sent back with a follow-up
const SLUG = /^(team|roster|self)-[a-z0-9-]{1,80}$/;

const SYSTEM = [
  "You are the assistant of Carryover, a VALORANT scouting report used by coaches to prepare a match.",
  "Answer ONLY from the REPORT below. Rules:",
  "1. Never add a player, place, agent, habit or number that is not written in the REPORT. Call a set-up \"their own\" only when its line says Their own: Standard means usual for the league.",
  "2. Quote figures exactly as the REPORT writes them, for example \"34 of 38 rounds\" or \"89%\".",
  "3. Cite the lines you use with their tags, for example [1], [3] or [A1]. Use only tags that exist in the REPORT. When asked what to prepare or expect, start from the game plan lines [G1], [G2]... if the REPORT has them.",
  "4. If the REPORT does not answer the question, say so in one sentence and say which report would (another map, side or team).",
  "5. Counter ideas are suggestions, not tested plays: say so when you give one.",
  "6. Reply in the language of the question (English, French, Spanish, Portuguese...).",
  "7. At most 120 words, plain sentences, no headings, no tables.",
].join("\n");

// Documents written in one click from the same REPORT, with the same rules. Section headings stay in English
// capitals so the page can lay them out; the lines are written in the chosen language.
const LANGS = {en: "English", fr: "French", es: "Spanish", pt: "Portuguese"};
const TASKS = {
  plan: lang => [
    "Write a game plan for the coaching staff from the REPORT only, for the match against this team on this map and side.",
    "Use exactly three sections, in this order, each heading alone on its line: PREPARE, WATCH, VOD.",
    "PREPARE: the three points to prepare a plan against, taken first from the game plan lines [G1], [G2]..., then from the",
    "set-ups (their own before standard). One line each, starting with \"- \": what, where, the figures as written in the",
    "REPORT, when it happens, the tag, and for a set-up its counter idea in a few words, called a suggestion.",
    "WATCH: two or three lines starting with \"- \" on the players or the Operator to watch: who, how often, when, with tags.",
    "VOD: up to three lines starting with \"- \" naming the games and round numbers to review first, with tags.",
    `Headings stay in English capitals. Write every line in ${LANGS[lang]}, but keep place, agent and ability names in English. At most about two hundred words. No other text.`,
  ].join("\n"),
  brief: lang => [
    `Write the brief for the players in ${LANGS[lang]}, from the REPORT only: the content of the report, translated, not new advice.`,
    "Use exactly three sections, in this order, each heading alone on its line: HEADLINE, SETUPS, OPERATOR.",
    "HEADLINE: the report's headline, in one or two sentences.",
    "SETUPS: one line per set-up tag of the REPORT that is not a league reference, starting with \"- \", in tag order: the",
    "ability and agent, the place, the figures, when it is set, and its counter idea, called a suggestion. End with the tag.",
    "OPERATOR: one or two lines starting with \"- \" from the [Op] and angle lines, with their tags.",
    "Keep every number, player name, agent, ability and place name exactly as written (place names such as C Site stay in",
    "English). Headings stay in English capitals. At most about three hundred and fifty words. No other text.",
    ...(lang === "en" ? [] : [`The REPORT is in English: translate it. Every sentence must be in ${LANGS[lang]}, counter ideas and timings included.`]),
  ].join("\n"),
};
const made = new Map();  // slug|task|lang -> checked document, for 6 hours on this server instance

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

// A small model sometimes copies the English lines of the report instead of translating them.
const ENGLISH = new Set(["the", "with", "before", "and", "of", "or", "from", "by", "where", "they", "it", "is", "this", "these"]);
function looksEnglish(text) {
  const words = String(text).toLowerCase().match(/[a-zà-ÿ']+/g) || [];
  return words.length >= 20 && words.filter(w => ENGLISH.has(w)).length / words.length > 0.08;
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
  const failed = [];
  for (const model of GEMINI_MODELS) {
    try {
      return await geminiOnce(model, key, system, user);
    } catch (e) {
      failed.push(`${model} ${e.status || e.message}`);
      if (!(e.status === 404 || e.status === 429 || e.status >= 500 || e.message === "timeout")) break;  // a bad answer: no point
    }
  }
  throw new Error(failed.join(", "));
}

async function askOpenRouter(system, user) {
  const key = process.env.OPENROUTER_API_KEY;
  if (!key) throw new Error("no OpenRouter key");
  const r = await withTimeout(fetch("https://openrouter.ai/api/v1/chat/completions", {
    method: "POST",
    headers: {"content-type": "application/json", authorization: `Bearer ${key}`},
    body: JSON.stringify({
      models: OPENROUTER_MODELS,
      temperature: 0.1,
      max_tokens: MAX_OUTPUT,
      reasoning: {effort: "low", exclude: true}, // keep a thinking model short, and its thoughts out of the answer
      provider: {data_collection: "deny"}, // only providers that do not train on or keep the requests
      messages: [{role: "system", content: system}, {role: "user", content: user}],
    }),
  }), TIMEOUT_MS.OpenRouter);
  if (!r.ok) throw new Error(`OpenRouter ${r.status}${r.status === 429 ? " (free models busy or daily limit reached)" : ""}`);
  const d = await r.json();
  const text = (d.choices?.[0]?.message?.content || "").replace(/<think>[\s\S]*?<\/think>/g, "").trim();
  if (!text) throw new Error(`OpenRouter empty (${d.choices?.[0]?.finish_reason || "no choice"})`);
  return text;
}

const PROVIDERS = [["Gemini", askGemini], ["OpenRouter", askOpenRouter]];

function prompt(facts, question, history = []) {
  const earlier = history.map(t => `Q: ${t.q}\nA: ${t.a}`).join("\n\n");
  return `REPORT\n${facts}\n\n` + (earlier ? `EARLIER IN THIS CONVERSATION (same report)\n${earlier}\n\n` : "") +
    `QUESTION\n${question}`;
}

// One service: its answer, checked; one correction round if it holds a figure or tag that is not in the report,
// or if a document asked for in another language came back in English.
async function attempt(name, call, facts, question, user, known, system = SYSTEM, language = "en") {
  const faults = text => {
    const bad = [...unsupportedNumbers(text, facts, known), ...badTags(text, facts).map(t => `[${t}]`)];
    return {bad, english: language !== "en" && looksEnglish(text)};
  };
  try {
    let text = await call(system, user), {bad, english} = faults(text);
    if (bad.length || english) {
      text = await call(system, `${user}\n\n` +
        (bad.length ? `Your previous answer used ${bad.join(", ")}, which the REPORT does not contain. ` +
                      "Answer again using only figures and tags written in the REPORT. " : "") +
        (english ? `Your previous answer was in English. Write every sentence in ${LANGS[language]}.` : ""));
      ({bad, english} = faults(text));
    }
    if (!bad.length && !english) return {text};
    return {note: bad.length ? `${name}: rejected after one correction (not in the report: ${bad.join(", ")})`
                             : `${name}: answered in English twice`};
  } catch (e) {
    return {note: `${name}: ${e.message}`};
  }
}

// The services are tried in order, but the next one starts as soon as the previous fails or after HEDGE_MS
// without an answer, so a slow service costs seconds, not the whole wait. The first checked answer wins.
function answer(facts, question, providers = PROVIDERS,
                {history = [], hedgeMs = HEDGE_MS, deadlineMs = DEADLINE_MS, system = SYSTEM, task = null, language = "en"} = {}) {
  const user = task ? `REPORT\n${facts}\n\nTASK\n${task}` : prompt(facts, question, history);
  const known = [question, ...history.map(t => t.q)].join("\n");
  const tried = [];
  return new Promise(resolve => {
    let next = 0, running = 0, done = false, hedge = null;
    const finish = out => { if (!done) { done = true; clearTimeout(hedge); clearTimeout(stop); resolve(out); } };
    const stop = setTimeout(() => finish({answer: null, model: null, tried: [...tried, "no answer in time"]}), deadlineMs);
    const launch = () => {
      if (done || next >= providers.length) return;
      const [name, call] = providers[next++];
      running += 1;
      clearTimeout(hedge);
      if (next < providers.length) hedge = setTimeout(launch, hedgeMs);
      attempt(name, call, facts, question, user, known, system, language).then(r => {
        running -= 1;
        if (done) return;
        if (r.text) return finish({answer: r.text, model: name, tried});
        tried.push(r.note);
        if (next < providers.length) launch();
        else if (!running) finish({answer: null, model: null, tried});
      });
    };
    launch();
  });
}

// ---- handler --------------------------------------------------------------------------------------------

module.exports = async function handler(req, res) {
  res.setHeader("cache-control", "no-store");
  const codes = String(process.env.JUDGE_CODES || "").split(",").map(s => s.trim()).filter(Boolean);
  const keys = Boolean(process.env.GEMINI_API_KEY || process.env.OPENROUTER_API_KEY);
  if (req.method === "GET") return res.status(200).json({enabled: codes.length > 0 && keys});  // the page shows the button only then
  if (req.method !== "POST") return res.status(405).json({error: "GET or POST only"});
  if (!codes.length) return res.status(503).json({error: "The assistant is switched off."});
  const {slug, question, code, history, task, lang} = req.body || {};
  if (!sameCode(code, codes)) return res.status(401).json({error: "This access code is not valid."});
  if (!SLUG.test(String(slug || ""))) return res.status(400).json({error: "Unknown report."});
  const doc = task === "plan" || task === "brief" ? task : null;
  const language = Object.hasOwn(LANGS, lang) ? lang : "en";
  const q = String(question || "").trim();
  if (!doc && (!q || q.length > MAX_QUESTION)) return res.status(400).json({error: `Ask a question of 1 to ${MAX_QUESTION} characters.`});
  const key = `${slug}|${doc}|${language}`;
  if (doc && made.has(key) && Date.now() - made.get(key).at < 6 * 3600e3) {
    return res.status(200).json({...made.get(key).out, ms: 0, cached: true});  // the same document, already checked
  }
  if (!allow(code, Number(process.env.DAILY_CAP || 60))) return res.status(429).json({error: "Daily limit reached for this code."});

  const host = req.headers["x-forwarded-host"] || req.headers.host;
  const r = await fetch(`https://${host}/r/${slug}.json`).catch(() => null);
  if (!r || !r.ok) return res.status(404).json({error: "Unknown report."});
  const facts = factsText(await r.json());
  const turns = (Array.isArray(history) ? history : []).slice(-MAX_TURNS)
    .filter(t => t && typeof t.q === "string" && typeof t.a === "string")
    .map(t => ({q: t.q.slice(0, MAX_QUESTION), a: t.a.slice(0, 1500)}));
  const t0 = Date.now();
  const out = doc
    ? await answer(facts, "", PROVIDERS, {task: TASKS[doc](language), language, system: SYSTEM.replace(/\n6\. .*\n7\. .*$/, "")})
    : await answer(facts, q, PROVIDERS, {history: turns});
  out.ms = Date.now() - t0;
  if (doc && out.answer) made.set(key, {at: Date.now(), out: {answer: out.answer, model: out.model, tried: []}});
  // What was tried, for the host's logs: never the question, the code or the answer.
  console.log(JSON.stringify({ask: slug, task: doc || "ask", lang: doc ? language : undefined, ok: Boolean(out.answer),
                              model: out.model, ms: out.ms, turns: turns.length,
                              tried: out.tried}));
  if (!out.answer) {
    const rejected = out.tried.some(t => t.includes("rejected"));
    return res.status(502).json({error: rejected
      ? "No answer whose numbers all match the report. Read the rows directly, or ask again."
      : "The AI services did not answer this time. Ask again in a minute.", tried: out.tried, ms: out.ms});
  }
  return res.status(200).json(out);
};

module.exports.helpers = {numbers, unsupportedNumbers, badTags, factsText, sameCode, allow, answer, askGemini, looksEnglish, prompt, SYSTEM, TASKS, LANGS};
