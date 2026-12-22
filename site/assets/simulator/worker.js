// Tax simulator worker: holds the population and scores specs off the main
// thread, so the page stays responsive while the kernel runs.
import { creditChanges, decodePopulation, initKernel, parseSpec, resolveSpec, score } from "./kernel.js";
import { systemsWithoutGainsRate } from "./plan.js";
import { modelRange, modelScorer, solveFor } from "./solve.js";

let pop = null;
let solving = 0;        // id of the solve wanted; 0 cancels

class Superseded extends Error {}

// A solve scores many plans, so it gives up the thread before each one: the
// page's own requests get scored meanwhile, and a newer solve or a changed
// plan stops this one.
async function solve(m) {
  const evaluate = modelScorer(pop);
  const t0 = performance.now();
  let scored = 0;
  try {
    const result = await solveFor({ state: m.state, meta: pop.meta, lever: m.lever, goal: m.goal,
      evaluate: async (spec) => {
        await new Promise((resolve) => setTimeout(resolve));
        if (m.id !== solving) throw new Superseded();
        scored += 1;
        return evaluate(spec);
      }, range: modelRange(pop) });
    self.postMessage({ type: "solved", id: m.id, result, scored, ms: performance.now() - t0 });
  } catch (err) {
    if (!(err instanceof Superseded)) self.postMessage({ type: "solveError", id: m.id, message: String(err.message || err) });
  }
}

async function fetchGzip(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
  if (typeof DecompressionStream === "undefined") {
    throw new Error("this browser cannot decompress the model data (no DecompressionStream)");
  }
  return new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

self.onmessage = async (event) => {
  const m = event.data;
  if (m.type === "init") {
    try {
      // the tax engine (taxcalc.wasm, beside this file) loads with the data: nothing is scored without it
      const [meta, buffer] = await Promise.all([
        fetch(m.metaUrl).then((r) => {
          if (!r.ok) throw new Error(`could not load ${m.metaUrl} (${r.status})`);
          return r.json();
        }),
        fetchGzip(m.binUrl),
        initKernel(),
      ]);
      pop = decodePopulation(meta, buffer);
      const { arrays, ...rest } = meta;   // the array index stays here
      self.postMessage({ type: "ready", meta: rest });
    } catch (err) {
      self.postMessage({ type: "fatal", message: String(err.message || err) });
    }
    return;
  }
  if (m.type === "solve" || m.type === "cancelSolve") {
    solving = m.type === "solve" ? m.id : 0;
    if (solving) solve(m);
    return;
  }
  if (m.type === "score") {
    try {
      const parsed = parseSpec(m.spec, pop.meta);
      const systems = resolveSpec(parsed, pop.meta);
      const t0 = performance.now();
      const result = score(pop, systems, { distributionYears: [m.distYear] });
      // A plan that changes both the capital gains rate and the rest of the
      // income tax: the same plan at current law's gains rate, middle
      // scenario, for the "of which, capital gains rate" row.
      const rest = systemsWithoutGainsRate(parsed, pop.meta);
      const withoutGains = rest ? score(pop, rest, { scenarios: ["mid"] }).revenue : null;
      // the EITC and food/excise credit: the same change in every scenario
      const credits = creditChanges(parsed, pop.meta);
      // the spec and year go back with the result, so the page's downloads
      // pair these numbers with the plan that produced them
      self.postMessage({ type: "result", id: m.id, result, systems, withoutGains, credits, spec: m.spec, distYear: m.distYear,
        ms: performance.now() - t0 });
    } catch (err) {
      self.postMessage({ type: "invalid", id: m.id, message: String(err.message || err) });
    }
  }
};
