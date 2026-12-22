// "Solve for a revenue target" (site/assets/simulator/solve.js): the search on
// made-up revenue curves, then on the committed population and engine, where
// the setting it reports must give the revenue it reports once applied.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import "./engine.mjs";
import { CG_ORDINARY, creditChanges, decodePopulation, parseSpec, resolveSpec, score } from "../../site/assets/simulator/kernel.js";
import { clone, setTopRate, specFromState, stateFromSpec } from "../../site/assets/simulator/plan.js";
import {
  applyLever, leverRange, modelRange, modelScorer, parseGoal, planAverage, search, settings, solveFor,
} from "../../site/assets/simulator/solve.js";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const DATA = process.env.SIM_DATA_DIR || join(REPO, "site/data/tax-simulator");
const meta = JSON.parse(readFileSync(join(DATA, "population.json"), "utf8"));
const blob = gunzipSync(readFileSync(join(DATA, "population.bin.gz")));
const pop = decodePopulation(meta, blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength));
const current = () => stateFromSpec(meta.presets[0], meta);

const onTick = (x) => Math.abs(x * 20 - Math.round(x * 20)) < 1e-9;

test("the search finds the lowest 0.05 step that reaches the goal", async () => {
  let calls = 0;
  const f = (x) => { calls += 1; return (x - 7.25) * 40; };
  const r = await search({ goal: 83, lo: 7.25, hi: 13, evaluate: f });
  assert.equal(r.status, "solved");
  assert.equal(r.x, 9.35);
  assert.equal(r.value, f(9.35));
  assert.ok(f(9.3) < 83);
  assert.ok(calls < 20, `${calls} evaluations`);
});

test("rounding never lands below the goal", async () => {
  for (const goal of [0.01, 1, 33.3, 99.999, 100, 229.9]) {
    const f = (x) => (x - 7.25) * 40;
    const r = await search({ goal, lo: 7.25, hi: 13, evaluate: f });
    assert.ok(r.value >= goal && onTick(r.x), `${goal}: ${r.x}`);
    assert.ok(f(r.x - 0.05) < goal, `${goal}: a lower step also reaches it`);
  }
});

test("a setting off the 0.05 grid keeps both ends", () => {
  assert.deepEqual(settings(9.02, 9.17), [9.02, 9.05, 9.1, 9.15, 9.17]);
  assert.deepEqual(settings(9, 9.1), [9, 9.05, 9.1]);
});

test("revenue that peaks and falls: the first crossing, not the far side", async () => {
  const f = (x) => 100 - (x - 15) ** 2 * 4;     // 100 at 15, 0 at 20
  const r = await search({ goal: 90, lo: 13, hi: 20, evaluate: f });
  assert.equal(r.status, "solved");
  assert.ok(r.x < 15 && r.value >= 90 && f(r.x - 0.05) < 90, `${r.x}`);
});

test("a peak between samples still counts", async () => {
  // samples are about 0.875 apart; only settings near 15.3 reach 99.9
  const f = (x) => 100 - (x - 15.3) ** 2 * 4;
  const r = await search({ goal: 99.9, lo: 13, hi: 20, evaluate: f });
  assert.equal(r.status, "solved");
  assert.ok(r.value >= 99.9 && Math.abs(r.x - 15.15) < 1e-9, `${r.x}`);
});

test("out of reach: the most the lever raises, before the bound", async () => {
  const f = (x) => 100 - (x - 15.3) ** 2 * 4;
  const r = await search({ goal: 150, lo: 13, hi: 20, evaluate: f });
  assert.deepEqual([r.status, r.x, r.value], ["unreachable", 15.3, f(15.3)]);
});

test("a plan that already meets the goal, or a blocked lever, is said so", async () => {
  const evaluate = () => 50;
  const met = await solveFor({ state: current(), meta, lever: "cg", goal: 40, evaluate });
  assert.equal(met.status, "met");
  const s = current();
  s.cg = CG_ORDINARY;
  const blocked = await solveFor({ state: s, meta, lever: "cg", goal: 60, evaluate });
  assert.deepEqual([blocked.status, blocked.blocked], ["blocked", "ordinary"]);
  s.cg = 14;
  assert.equal(leverRange(s, meta, "cg").blocked, "inert");
  setTopRate(s, 20);
  assert.equal(leverRange(s, meta, "top").blocked, "at_max");
});

test("the levers start where the plan stands", () => {
  const s = current();
  assert.deepEqual(leverRange(s, meta, "cg"), { lo: 7.25, hi: 13 });
  assert.deepEqual(leverRange(s, meta, "top"), { lo: 13, hi: 20 });
  s.cg = 9;
  setTopRate(s, 14);
  assert.deepEqual(leverRange(s, meta, "cg"), { lo: 9, hi: 14 });
});

test("goal input", () => {
  assert.equal(parseGoal("84"), 84);
  for (const bad of ["", " ", "abc", "0", "-5", "10001", "Infinity"]) assert.equal(parseGoal(bad), null, bad);
});

/** The page's own measure of a plan: the full score (every scenario), as the
 * worker scores the editor's plan. */
function pageAverage(state, scenario) {
  const parsed = parseSpec(specFromState(state, meta), meta);
  const { revenue } = score(pop, resolveSpec(parsed, meta));
  return planAverage(revenue, creditChanges(parsed, meta), meta.years.filter((y) => y >= parsed.first_year), scenario);
}

for (const [name, lever, goal, edit] of [
  ["capital gains, $84 million", "cg", 84, () => {}],
  ["top rate, $40 million", "top", 40, () => {}],
  ["capital gains with a credit cost, from 2028", "cg", 30, (s) => { s.firstYear = 2028; s.eitc = 40; }],
]) {
  test(`on the population, applying the answer gives the revenue reported: ${name}`, async () => {
    const state = current();
    edit(state);
    const before = clone(state);
    const r = await solveFor({ state, meta, lever, goal, evaluate: modelScorer(pop), range: modelRange(pop) });
    assert.equal(r.status, "solved", JSON.stringify(r));
    const ends = ["low", "mid", "high"].map((s) => pageAverage(applyLever(clone(state), lever, r.x), s));
    assert.deepEqual(r.range, [Math.min(...ends), Math.max(...ends)]);
    assert.ok(r.range[0] < r.value && r.value < r.range[1]);
    assert.deepEqual(state, before, "solving leaves the plan alone");
    assert.ok(r.value >= goal && onTick(r.x), JSON.stringify(r));
    assert.equal(pageAverage(applyLever(clone(state), lever, r.x)), r.value);
    assert.ok(pageAverage(applyLever(clone(state), lever, Math.round(r.x * 20 - 1) / 20)) < goal);
    console.log(`${name}: ${r.x}% raises ${r.value.toFixed(3)}`);
  });
}

test("on the population, an out-of-reach goal reports the most the lever raises", async () => {
  const state = current();
  const r = await solveFor({ state, meta, lever: "cg", goal: 5000, evaluate: modelScorer(pop) });
  assert.equal(r.status, "unreachable");
  assert.ok(r.value > 0 && r.value < 5000 && r.x <= r.hi);
  assert.equal(pageAverage(applyLever(clone(state), "cg", r.x)), r.value);
  console.log(`most from capital gains: ${r.value.toFixed(3)} at ${r.x}%`);
});
