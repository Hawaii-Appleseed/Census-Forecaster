// "Solve for a revenue target": the setting of one rate that makes the
// editor's plan reach a yearly revenue goal. No tax arithmetic here: every
// candidate is a spec scored by the kernel, as the page scores a plan. No DOM
// either, so tests/simulator/solve.test.mjs runs it in Node.
import { CG_ORDINARY, creditChanges, parseSpec, resolveSpec, score } from "./kernel.js";
import { STATUS_KEYS, activeVintages, clone, setTopRate, specFromState } from "./plan.js";

/** The highest top bracket rate the tool tries (percent). */
export const TOP_RATE_MAX = 20;
/** The largest goal accepted, $ millions a year. */
export const GOAL_MAX = 10000;
const SAMPLES = 9;

/** The goal typed by a visitor, in $ millions a year, or null if it is not one. */
export function parseGoal(text) {
  const v = String(text).trim() === "" ? NaN : Number(text);
  return Number.isFinite(v) && v > 0 && v <= GOAL_MAX ? v : null;
}

/** The tax years a plan that starts in `firstYear` applies to. */
export const activeYears = (firstYear, meta) => meta.years.filter((y) => y >= firstYear);

/** The goal's measure, $ millions a year: a scenario's change (the middle
 * one's, for the goal) after the behavioral response plus the credits' change, averaged over `years`. */
export function planAverage(revenue, credits, years, scenario = "mid") {
  let total = 0;
  for (const y of years) {
    total += revenue.find((r) => r.scenario === scenario && r.tax_year === y)["behavioral_$M"]
      + credits.find((r) => r.tax_year === y)["total_$M"];
  }
  return total / years.length;
}

/** spec -> planAverage on the model's population (middle scenario only, no
 * distribution tables). */
export function modelScorer(pop) {
  return (spec) => {
    const parsed = parseSpec(spec, pop.meta);
    const years = activeYears(parsed.first_year, pop.meta);
    const { revenue } = score(pop, resolveSpec(parsed, pop.meta), { scenarios: ["mid"], years });
    return planAverage(revenue, creditChanges(parsed, pop.meta), years);
  };
}

/** spec -> [least, most] of the three scenarios' yearly averages. The low and
 * high scenarios need not be the ends for every plan, as in the page's results. */
export function modelRange(pop) {
  return (spec) => {
    const parsed = parseSpec(spec, pop.meta);
    const years = activeYears(parsed.first_year, pop.meta);
    const { revenue } = score(pop, resolveSpec(parsed, pop.meta), { years });
    const credits = creditChanges(parsed, pop.meta);
    const all = ["low", "mid", "high"].map((s) => planAverage(revenue, credits, years, s));
    return [Math.min(...all), Math.max(...all)];
  };
}

/** Every bracket rate in force in the plan, and every top rate. */
function planRates(state) {
  const all = [], tops = [];
  for (const v of activeVintages(state)) {
    for (const k of STATUS_KEYS) {
      const rows = state.linked && k !== "single" ? v.brackets.single : v.brackets[k];
      for (const r of rows) all.push(r[1]);
      tops.push(rows[rows.length - 1][1]);
    }
  }
  return { max: Math.max(...all), top: Math.max(...tops) };
}

/** Where a lever ("cg" or "top") stands in the plan and how far it can go:
 * { lo, hi }, or { lo, hi, blocked } when raising it can do nothing. */
export function leverRange(state, meta, lever) {
  const rates = planRates(state);
  if (lever === "top") {
    const range = { lo: rates.top, hi: TOP_RATE_MAX };
    return range.lo >= range.hi ? { ...range, blocked: "at_max" } : range;
  }
  if (lever !== "cg") throw new Error(`unknown lever ${lever}`);
  const law = meta.current_law[String(state.firstYear)].capital_gains_rate;
  // above the highest bracket rate the gains rate never lowers anyone's tax
  if (state.cg === CG_ORDINARY) return { lo: rates.max, hi: rates.max, blocked: "ordinary" };
  const range = { lo: state.cg ?? law, hi: rates.max };
  return range.lo >= range.hi ? { ...range, blocked: "inert" } : range;
}

/** Set a lever in the editor's plan, as the page's own controls do. */
export function applyLever(state, lever, x) {
  if (lever === "top") setTopRate(state, x);
  else state.cg = x;
  return state;
}

/** The settings tried between lo and hi: both ends and every multiple of 0.05
 * between them. */
export function settings(lo, hi) {
  const out = [lo];
  for (let k = Math.floor(lo * 20) + 1; k / 20 < hi; k++) if (k / 20 > lo) out.push(k / 20);
  if (hi > lo) out.push(hi);
  return out;
}

/** The lowest setting from lo to hi whose value reaches `goal`. Samples about
 * nine evenly spaced settings in order (revenue can peak and fall, so it is
 * not assumed to rise), then bisects the first interval that crosses the goal.
 * When no sample reaches it, searches around the best one for a peak between
 * samples. `evaluate(x)` may be async.
 * { status: "solved", x, value } or { status: "unreachable", x, value }, the
 * latter giving the most found and where. */
export async function search({ goal, lo, hi, evaluate }) {
  const xs = settings(lo, hi), seen = new Map();
  const at = async (i) => {
    if (!seen.has(i)) seen.set(i, await evaluate(xs[i]));
    return seen.get(i);
  };
  const bisect = async (below, reaching) => {
    while (reaching - below > 1) {
      const mid = (below + reaching) >> 1;
      if (await at(mid) >= goal) reaching = mid; else below = mid;
    }
    return { status: "solved", x: xs[reaching], value: await at(reaching) };
  };
  const marks = [...new Set(Array.from({ length: SAMPLES },
    (_, i) => Math.round(i * (xs.length - 1) / (SAMPLES - 1))))];
  let best = 0;
  for (let j = 0; j < marks.length; j++) {
    if (await at(marks[j]) >= goal) {
      return j ? bisect(marks[j - 1], marks[j]) : { status: "solved", x: xs[0], value: await at(0) };
    }
    if (await at(marks[j]) > await at(marks[best])) best = j;
  }
  const left = marks[Math.max(best - 1, 0)];
  let a = left, b = marks[Math.min(best + 1, marks.length - 1)];
  while (b - a > 3) {
    const m1 = a + Math.floor((b - a) / 3), m2 = b - Math.floor((b - a) / 3);
    if (await at(m1) < await at(m2)) a = m1; else b = m2;
  }
  for (let i = a; i <= b; i++) await at(i);
  let top = marks[best];
  for (const [i, v] of seen) if (v > seen.get(top)) top = i;
  return seen.get(top) >= goal ? bisect(left, top) : { status: "unreachable", x: xs[top], value: seen.get(top) };
}

/** Solve on top of the editor's plan. `evaluate(spec)` gives the plan's
 * average yearly revenue (modelScorer). Returns { status, baseline, lo, hi,
 * years, lever, goal } with status "met" (the plan already reaches the goal),
 * "blocked" (with `blocked`: why), "solved" or "unreachable" (with x, value,
 * and the setting's `range` across the scenarios when `range`, modelRange's
 * function, is given). */
export async function solveFor({ state, meta, lever, goal, evaluate, range }) {
  const { lo, hi, blocked } = leverRange(state, meta, lever);
  const scorePlan = (s) => evaluate(specFromState(s, meta));
  const out = { lever, goal, lo, hi, years: activeYears(state.firstYear, meta),
    baseline: await scorePlan(state) };
  if (out.baseline >= goal) return { ...out, status: "met" };
  if (blocked) return { ...out, status: "blocked", blocked };
  const at = (x) => applyLever(clone(state), lever, x);
  const found = await search({ goal, lo, hi, evaluate: (x) => scorePlan(at(x)) });
  if (range) found.range = await range(specFromState(at(found.x), meta));
  return { ...out, ...found };
}
