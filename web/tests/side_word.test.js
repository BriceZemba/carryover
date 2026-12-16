const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");

const site = fs.readFileSync(path.resolve(__dirname, "../../src/carryover/site.py"), "utf8");
const sideWordBlock = site.split("// sideWord:start")[1].split("// sideWord:end")[0];
const sideWordSource = sideWordBlock.replaceAll("\\\\", "\\");
const sideWord = new Function(`${sideWordSource}\nreturn sideWord;`)();
const helperSource = site.slice(site.indexOf("function neutralQuestion("), site.indexOf("function askLock()"));
const {handoffSide, neutralQuestion, previousNeutralQuestion} = new Function(
  `${sideWordSource}\n${helperSource}\nreturn {handoffSide, neutralQuestion, previousNeutralQuestion};`,
)();

test("sideWord recognizes requested attack and defense words across languages", () => {
  for (const text of ["and in attack?", "Et en attaque ?", "¿Y en ataque?"]) {
    assert.equal(sideWord(text), "attack", text);
  }
  for (const text of ["on defence", "Et en défense ?", "E na defesa?"]) {
    assert.equal(sideWord(text), "defense", text);
  }
});

test("sideWord recognizes every configured whole-word variant without Python escapes", () => {
  assert.equal(sideWordBlock.includes("\\"), false);
  for (const word of ["attack", "attacking", "attacker", "attackers", "offense", "offence", "attaque", "attaquant",
    "attaquants", "ataque", "atacando", "atacante", "atacantes"]) {
    assert.equal(sideWord(word), "attack", word);
  }
  for (const word of ["defense", "defence", "defending", "defender", "defenders", "defensa", "defendiendo", "defensor",
    "defensores", "defesa", "defendendo"]) {
    assert.equal(sideWord(word), "defense", word);
  }
});

test("sideWord ignores unrelated text and requires whole words", () => {
  assert.equal(sideWord("Who holds the Operator?"), null);
  assert.equal(sideWord("attack or defense?"), null);
  assert.equal(sideWord("counterattacks"), null);
});

test("neutral question selection stays on the same previous report", () => {
  const turns = [
    {slug: "team-haven-defense", side: "defense", map: "haven", q: "What should we prepare for first?"},
    {slug: "team-haven-defense", side: "defense", map: "haven", q: "And on defense?"},
    {slug: "team-lotus-defense", side: "defense", map: "lotus", q: "What should we prepare?"},
    {slug: "team-haven-defense", side: "defense", map: "haven", q: "and in attack?"},
  ];

  assert.equal(neutralQuestion(turns[0].q), true);
  assert.equal(neutralQuestion(turns[1].q), false);
  assert.equal(previousNeutralQuestion(turns, 3), turns[0].q);
  assert.equal(previousNeutralQuestion([turns[3]], 0), turns[3].q);
});

test("handoff is available only for the latest answered turn with an opposite-side report", () => {
  const turn = {slug: "team-haven-defense", side: "defense", map: "haven", q: "and in attack?", a: "Answer"};
  const hasAttack = side => side === "attack";

  assert.equal(handoffSide(turn, 2, 2, turn.slug, "haven", "defense", hasAttack), "attack");
  assert.equal(handoffSide(turn, 2, 2, turn.slug, "haven", "defense", () => false), null);
  assert.equal(handoffSide(turn, 1, 2, turn.slug, "haven", "defense", hasAttack), null);
  assert.equal(handoffSide({...turn, pending: true}, 2, 2, turn.slug, "haven", "defense", hasAttack), null);
  assert.equal(handoffSide({...turn, q: "attack or defense?"}, 2, 2, turn.slug, "haven", "defense", hasAttack), null);
  assert.equal(handoffSide(turn, 2, 2, "another-report", "haven", "defense", hasAttack), null);
});

test("chat stores report context and adds the action only to the latest turn", () => {
  const draw = site.slice(site.indexOf("function drawChat()"), site.indexOf('thread.addEventListener("click"'));
  const askStart = site.indexOf("async function ask()", site.indexOf("// ---- Ask the report"));
  const askEnd = site.indexOf("// ---- One-click documents", askStart);
  const ask = site.slice(askStart, askEnd);

  assert.match(draw, /handoffSide\(t, i, chat\.length - 1/);
  assert.match(draw, /data-handoff=/);
  assert.match(ask, /side: state\.side, map: state\.map/);
});

test("side handoff waits for the intended frame load before asking", () => {
  const start = site.indexOf("async function openOtherSide(");
  const end = site.indexOf("function showRow(", start);
  const handoff = site.slice(start, end);
  const listener = handoff.indexOf('frame.addEventListener("load", onLoad, {once:true})');
  const changeSide = handoff.indexOf("state.side = side; state.map = turn.map; load();");
  const send = handoff.indexOf("askQ.value = question; ask();");

  assert.ok(listener >= 0);
  assert.ok(listener < changeSide);
  assert.ok(handoff.indexOf("if (!await loaded || !stillOnTarget()) return;") < send);
  assert.ok(handoff.includes("state.who === context.who"));
  assert.ok(handoff.includes('path.endsWith("/" + targetSrc)'));
});