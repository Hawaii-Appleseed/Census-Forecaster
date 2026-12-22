// Size and timing of taxcalc.wasm against kernel.js, in Node (the same file's measure() also runs in a browser page:
// see bench.html in this directory). Usage:  node packages/taxcalc_wasm/js/bench.mjs [--json]
//
// What is timed: one `unitNetTaxes` pass over the 40,126-unit population (the whole tax part of a score), a full
// `score` run as the site's worker does it (all scenarios and years, one distribution year), and a hybrid
// `scoreYear` loop whose tax passes run on wasm (behave and the weighted sums stay JS), so the share of a run that
// is tax arithmetic is measured, not guessed.
import { readFileSync, statSync } from "node:fs";
import { gunzipSync, gzipSync, brotliCompressSync } from "node:zlib";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { performance } from "node:perf_hooks";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const SIM = join(REPO, "site/assets/simulator");
const WASM = process.env.WASM_PATH || join(REPO, "packages/taxcalc_wasm/dist/taxcalc.wasm");

if (process.argv.includes("--cold")) {
  // one fresh process: first compile, instantiate, first and second pass, against kernel.js's first and second pass
  const { loadTaxcalc } = await import(join(REPO, "packages/taxcalc_wasm/js/taxcalc.mjs"));
  const K = await import(join(SIM, "kernel.js"));
  const DATA = join(REPO, "site/data/tax-simulator");
  const meta = JSON.parse(readFileSync(join(DATA, "population.json"), "utf8"));
  const blob = gunzipSync(readFileSync(join(DATA, "population.bin.gz")));
  const pop = K.decodePopulation(meta, blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength));
  const sysJson = K.resolveSpec(K.parseSpec(meta.presets.find((p) => p.name === "top_rate_14"), meta), meta)[2029].reform;
  const u = K.unitArrays(pop, 2029, "mid");
  const bytes = readFileSync(WASM);
  const r = {};
  let t0 = performance.now();
  const m = await WebAssembly.compile(bytes);
  r.compile = performance.now() - t0;
  t0 = performance.now();
  const tc = await loadTaxcalc(m);
  r.instantiate = performance.now() - t0;
  const w = tc.prepareSystem(sysJson, meta.food_excise), js = K.prepareSystem(sysJson, meta.food_excise);
  const pass = (f) => { const t = performance.now(); f(); return performance.now() - t; };
  r.wasm_pass1 = pass(() => tc.unitNetTaxes(pop, w, u.agi, u.item, u.cg, u.care));
  r.wasm_pass2 = pass(() => tc.unitNetTaxes(pop, w, u.agi, u.item, u.cg, u.care));
  r.wasm_pass3 = pass(() => tc.unitNetTaxes(pop, w, u.agi, u.item, u.cg, u.care));
  r.js_pass1 = pass(() => K.unitNetTaxes(pop, js, u.agi, u.item, u.cg, u.care));
  r.js_pass2 = pass(() => K.unitNetTaxes(pop, js, u.agi, u.item, u.cg, u.care));
  r.js_pass3 = pass(() => K.unitNetTaxes(pop, js, u.agi, u.item, u.cg, u.care));
  console.log(JSON.stringify(r));
  process.exit(0);
}

const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const time = (f, n) => { const t = []; for (let i = 0; i < n; i++) { const t0 = performance.now(); f(); t.push(performance.now() - t0); } return t; };
const sizes = (buf) => ({ raw: buf.length, gzip: gzipSync(buf, { level: 9 }).length, brotli: brotliCompressSync(buf).length });

const out = { node: process.version, platform: `${process.platform}-${process.arch}` };
const wasmBytes = readFileSync(WASM);
out.size = { "taxcalc.wasm": sizes(wasmBytes) };
for (const f of ["kernel.js", "plan.js", "worker.js", "app.js"]) out.size[f] = sizes(readFileSync(join(SIM, f)));

// load: compile + instantiate (wasm) against parse + evaluate (kernel.js imported fresh each time)
const { loadTaxcalc } = await import(join(REPO, "packages/taxcalc_wasm/js/taxcalc.mjs"));
await loadTaxcalc(wasmBytes);   // warm the engine
const compile = [], instantiate = [];
for (let i = 0; i < 15; i++) {
  let t0 = performance.now();
  const m = await WebAssembly.compile(wasmBytes);
  compile.push(performance.now() - t0);
  t0 = performance.now();
  await WebAssembly.instantiate(m, {});
  instantiate.push(performance.now() - t0);
}
const jsLoad = [];
for (let i = 0; i < 15; i++) {
  const t0 = performance.now();
  await import(`${join(SIM, "kernel.js")}?fresh=${i}`);
  jsLoad.push(performance.now() - t0);
}
out.load_ms = { wasm_compile_median: median(compile), wasm_instantiate_median: median(instantiate),
  kernel_js_import_median: median(jsLoad) };

const K = await import(join(SIM, "kernel.js"));
const { decodePopulation, score, scoreYear, unitArrays, unitNetTaxes, prepareSystem, parseSpec, resolveSpec, behave,
  topRateChanges } = K;
const DATA = join(REPO, "site/data/tax-simulator");
const meta = JSON.parse(readFileSync(join(DATA, "population.json"), "utf8"));
const blob = gunzipSync(readFileSync(join(DATA, "population.bin.gz")));
const pop = decodePopulation(meta, blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength));
const tc = await loadTaxcalc(wasmBytes);
const FE = meta.food_excise;

const spec = meta.presets.find((p) => p.name === "top_rate_14");
const systems = resolveSpec(parseSpec(spec, meta), meta);
const y = 2029, u = unitArrays(pop, y, "mid");
const js = prepareSystem(systems[y].reform, FE), w = tc.prepareSystem(systems[y].reform, FE);
tc.unitNetTaxes(pop, w, u.agi, u.item, u.cg, u.care);
for (let i = 0; i < 5; i++) unitNetTaxes(pop, js, u.agi, u.item, u.cg, u.care);
const jsPass = time(() => unitNetTaxes(pop, js, u.agi, u.item, u.cg, u.care), 60);
const wasmPass = time(() => tc.unitNetTaxes(pop, w, u.agi, u.item, u.cg, u.care), 60);
out.unit_net_taxes_ms = { units: pop.n, js_median: median(jsPass), js_min: Math.min(...jsPass), wasm_median: median(wasmPass),
  wasm_min: Math.min(...wasmPass), speedup_median: median(jsPass) / median(wasmPass) };

// a full run as worker.js does: score(...) with a distribution year
const full = (spec) => { const sys = resolveSpec(parseSpec(spec, meta), meta); return time(() => score(pop, sys, { distributionYears: [2027] }), 7); };
const cg9 = JSON.parse(JSON.stringify(spec));
const fullTimes = full(spec);
out.score_ms = { spec: spec.name, js_median: median(fullTimes), js_min: Math.min(...fullTimes) };

// tax passes in that run: 3 scenarios x 5 years x 3 (baseline, reform, responded reform) + 2 for the distribution year
const passes = 3 * meta.years.length * 3 + 2;
out.score_ms.tax_passes = passes;
out.score_ms.js_tax_share_estimate = passes * median(jsPass) / median(fullTimes);

// hybrid: scoreYear with its tax passes on wasm, over every scenario and year (no distribution)
const prepared = {}, wasm = {};
for (const yr of meta.years) {
  prepared[yr] = { base: prepareSystem(systems[yr].baseline, FE), reform: prepareSystem(systems[yr].reform, FE) };
  wasm[yr] = { base: tc.prepareSystem(systems[yr].baseline, FE), reform: tc.prepareSystem(systems[yr].reform, FE) };
}
const path = meta.years.map((yr) => ({ year: yr, changes: topRateChanges(prepared[yr].base, prepared[yr].reform) }));
const wm = (v, wt) => { let a = 0; for (let i = 0; i < v.length; i++) a += v[i] * wt[i]; return a / 1e6; };
function hybridYear(yr, scenario) {
  const params = meta.scenarios[scenario], uu = unitArrays(pop, yr, scenario);
  const base = wm(tc.unitNetTaxes(pop, wasm[yr].base, uu.agi, uu.item, uu.cg, uu.care), uu.weight);
  const reform = wm(tc.unitNetTaxes(pop, wasm[yr].reform, uu.agi, uu.item, uu.cg, uu.care), uu.weight);
  const adj = behave(pop, prepared[yr].base, prepared[yr].reform, uu, params, yr, path);
  const reform2 = wm(tc.unitNetTaxes(pop, wasm[yr].reform, adj.agi, adj.item, adj.cg, adj.care), adj.weight);
  return { base, reform, reform2 };
}
const jsRev = () => { for (const s of ["low", "mid", "high"]) for (const yr of meta.years) scoreYear(pop, yr, s, prepared[yr].base, prepared[yr].reform, path); };
const hyRev = () => { for (const s of ["low", "mid", "high"]) for (const yr of meta.years) hybridYear(yr, s); };
jsRev(); hyRev();
const jsRevT = time(jsRev, 9), hyRevT = time(hyRev, 9);
out.revenue_loop_ms = { note: "3 scenarios x 5 years of scoreYear; hybrid = wasm tax passes, JS behave and sums",
  js_median: median(jsRevT), hybrid_median: median(hyRevT), speedup: median(jsRevT) / median(hyRevT) };

// where the wasm pass spends its time: input copies in, kernel, output copies out
const x = tc.x;
const n = pop.n, bytes = n * 8;
const ptrs = [0, 1, 2, 3].map(() => x.alloc(bytes)), o = x.alloc(4 * bytes);
const hs = w._handle("precomputed"), ph = tc._pop(pop);
const inputs = [u.agi, u.item, u.cg, u.care];
const tIn = time(() => inputs.forEach((a, k) => new Float64Array(x.memory.buffer, ptrs[k], n).set(a)), 30);
const tKernel = time(() => x.unit_tax(hs, ph, ptrs[0], ptrs[1], ptrs[2], 0, ptrs[3], o), 30);
const tOut = time(() => new Float64Array(x.memory.buffer, o, 4 * n).slice(2 * n, 3 * n), 30);
out.wasm_pass_breakdown_ms = { copy_in: median(tIn), kernel: median(tKernel), copy_out: median(tOut) };
out.wasm_memory_bytes = x.memory.buffer.byteLength;

import { execFileSync } from "node:child_process";
const cold = [];
for (let i = 0; i < 7; i++) {
  cold.push(JSON.parse(execFileSync(process.execPath, [fileURLToPath(import.meta.url), "--cold"], { encoding: "utf8" })));
}
out.cold_start_ms = Object.fromEntries(Object.keys(cold[0]).map((k) => [k, median(cold.map((c) => c[k]))]));

console.log(JSON.stringify(out, null, 2));
