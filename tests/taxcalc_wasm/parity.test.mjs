// The tax kernel on WebAssembly against the site's JavaScript kernel and the Python model's golden file.
//
//   packages/taxcalc_wasm/build.sh && node --test tests/taxcalc_wasm/*.test.mjs
//
// Not under tests/simulator on purpose: that glob runs in CI jobs without Rust, and this needs the built .wasm
// (packages/taxcalc_wasm/dist/taxcalc.wasm, or WASM_PATH). The comparison is per unit over the whole site
// population: every golden case's baseline and reform system (current law, the presets and the random plans),
// every year, every scenario. kernel.js is the reference; the golden file is the Python model's own output.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  decodePopulation, householdTax, parseSpec, resolveSpec, unitArrays, prepareSystem, unitTax, unitNetTaxes,
  behave, topRateChanges, STATUSES,
} from "../../site/assets/simulator/kernel.js";
import { loadTaxcalc } from "../../packages/taxcalc_wasm/js/taxcalc.mjs";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const DATA = process.env.SIM_DATA_DIR || join(REPO, "site/data/tax-simulator");
const GOLDEN = process.env.SIM_GOLDEN || join(REPO, "tests/simulator/golden.json.gz");
const WASM = process.env.WASM_PATH || join(REPO, "packages/taxcalc_wasm/dist/taxcalc.wasm");
assert.ok(existsSync(WASM), `${WASM} is missing: run packages/taxcalc_wasm/build.sh`);

const meta = JSON.parse(readFileSync(join(DATA, "population.json"), "utf8"));
const blob = gunzipSync(readFileSync(join(DATA, "population.bin.gz")));
const pop = decodePopulation(meta, blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength));
const golden = JSON.parse(gunzipSync(readFileSync(GOLDEN)).toString("utf8"));
const tc = await loadTaxcalc(readFileSync(WASM));
const FE = meta.food_excise;

// The tolerance the comparison to kernel.js needs: none. Both kernels run the same IEEE double operations in the same
// order, so every unit's before-credit tax, credits and net tax agree to the last bit. If a change ever makes this
// fail, the largest difference is printed; do not loosen it without finding the operation that moved.
const KERNEL_TOL = 0;
// Against the Python model's golden values the JS tests use 1e-9 relative (the golden file stores 16 digits).
const GOLDEN_TOL = 1e-9;

const stats = { units: 0, passes: 0, maxAbs: 0, mismatched: 0 };

function compare(a, b, label, tol = KERNEL_TOL) {
  let worst = 0, at = -1;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > worst) { worst = d; at = i; }
    if (!(a[i] === b[i])) stats.mismatched++;      // NaN never equals; none is expected
  }
  stats.units += a.length;
  stats.maxAbs = Math.max(stats.maxAbs, worst);
  assert.ok(worst <= tol, `${label}: largest difference ${worst} at unit ${at} (wasm ${b[at]}, kernel.js ${a[at]})`);
}

const close = (actual, expected, where, tol) => {
  const scale = Math.max(1, Math.abs(expected));
  assert.ok(Math.abs(actual - expected) <= tol * scale, `${where}: ${actual} vs ${expected}`);
};

// kernel.js per-unit before / credits / net
function jsTriple(sys, u) {
  const { fs, deps, rent_ex: rent } = pop.arrays;
  const before = new Float64Array(pop.n), credits = new Float64Array(pop.n), net = new Float64Array(pop.n);
  for (let i = 0; i < pop.n; i++) {
    const t = unitTax(sys, fs[i], deps[i], u.agi[i], u.item[i], u.cg[i], u.care[i], false, rent[i]);
    before[i] = t.before; credits[i] = t.credits; net[i] = t.net;
  }
  return { before, credits, net };
}

// every distinct system the golden file scores, with the year it applies to
function allSystems() {
  const seen = new Map();
  const add = (name, y, side, sys) => seen.set(JSON.stringify([y, sys]), { name: `${name} ${y} ${side}`, year: y, sys });
  for (const c of golden.cases) {
    for (const [y, s] of Object.entries(c.systems)) { add(c.name, +y, "baseline", s.baseline); add(c.name, +y, "reform", s.reform); }
  }
  for (const p of meta.presets) {
    const sys = resolveSpec(parseSpec(p, meta), meta);
    for (const y of meta.years) { add(`preset ${p.name}`, y, "baseline", sys[y].baseline); add(`preset ${p.name}`, y, "reform", sys[y].reform); }
  }
  return [...seen.values()];
}

test("wasm reports its ABI and a handle error in words", () => {
  assert.equal(tc.x.abi_version(), 1);
  const bad = tc._put(Float64Array.of(1200, 0, 0, 0, 1e9));      // a status count past the end of the buffer
  assert.equal(tc.x.system_new(bad[0], 5), 0);
  assert.match(tc._error(), /bad length/);
});

test("per unit, the whole population: wasm equals kernel.js for every system, year and scenario", () => {
  const systems = allSystems();
  const t0 = performance.now();
  let passes = 0;
  for (const { name, year, sys: system } of systems) {
    const sys = prepareSystem(system, FE), w = tc.prepareSystem(system, FE);
    for (const scenario of ["low", "mid", "high"]) {
      const u = unitArrays(pop, year, scenario);
      const js = unitNetTaxes(pop, sys, u.agi, u.item, u.cg, u.care);
      const wa = tc.unitNetTaxes(pop, w, u.agi, u.item, u.cg, u.care);
      compare(js, wa, `${name} ${scenario} net`);
      passes++;
      if (scenario === "mid") {      // before-credit tax and credits separately, once per system
        const a = jsTriple(sys, u), b = tc.unitTaxes(pop, w, u.agi, u.item, u.cg, u.care);
        assert.equal(b.slow.length, 0, `${name}: no slow rows in the population`);
        compare(a.before, b.before, `${name} before credits`);
        compare(a.credits, b.credits, `${name} credits`);
        compare(a.net, b.net, `${name} net (triple)`);
      }
    }
    w.free();
  }
  stats.passes = passes;
  console.log(`# ${systems.length} systems x 3 scenarios = ${passes} passes over ${pop.n} units `
    + `(${stats.units.toExponential(2)} comparisons): largest difference ${stats.maxAbs}, `
    + `${stats.mismatched} units not bit-identical, ${(performance.now() - t0).toFixed(0)} ms`);
  assert.ok(systems.length > 150 && passes > 450, `${systems.length} systems`);
  assert.equal(stats.mismatched, 0);
});

test("per unit, against the Python model's sample (golden unit_sample)", () => {
  const byName = new Map(golden.cases.map((c) => [c.name, c]));
  let worst = 0, n = 0;
  for (const s of golden.unit_sample.units) {
    const w = tc.prepareSystem(byName.get(s.case).systems[s.year][s.side], FE);
    const u = unitArrays(pop, s.year, "mid");
    const t = tc.unitTaxes(pop, w, u.agi, u.item, u.cg, u.care);
    s.units.forEach((i, k) => {
      for (const [key, want] of [["before", s.before_credits[k]], ["credits", s.credits[k]], ["net", s.net[k]]]) {
        close(t[key][i], want, `${s.case} ${s.year} ${s.side} unit ${i} ${key}`, GOLDEN_TOL);
        worst = Math.max(worst, Math.abs(t[key][i] - want) / Math.max(1, Math.abs(want)));
        n++;
      }
    });
    w.free();
  }
  console.log(`# golden unit_sample: ${n} values, largest relative difference ${worst}`);
});

test("the responded population: wasm tax on behave()'s output matches the model", () => {
  const r = golden.unit_sample.response;
  const c = golden.cases.find((x) => x.name === r.case);
  const prepared = Object.fromEntries(meta.years.map((y) => [y, {
    base: prepareSystem(c.systems[y].baseline, FE), reform: prepareSystem(c.systems[y].reform, FE) }]));
  const path = meta.years.map((y) => ({ year: y, changes: topRateChanges(prepared[y].base, prepared[y].reform) }));
  const u = unitArrays(pop, r.year, r.scenario);
  const adj = behave(pop, prepared[r.year].base, prepared[r.year].reform, u, meta.scenarios[r.scenario], r.year, path);
  const w = tc.prepareSystem(c.systems[r.year].reform, FE);
  const net = tc.unitNetTaxes(pop, w, adj.agi, adj.item, adj.cg, adj.care);
  r.units.forEach((i, k) => close(net[i], r.net[k], `${r.case} unit ${i} net`, GOLDEN_TOL));
});

// kernel.js scoreYear with its tax passes on wasm (behave stays JS): the revenue the golden file expects.
test("revenue: kernel.js's scoring with the tax passes on wasm matches the model's revenue", () => {
  const wm = (v, wt) => { let a = 0; for (let i = 0; i < v.length; i++) a += v[i] * wt[i]; return a / 1e6; };
  let worst = 0, n = 0;
  for (const c of golden.cases) {
    const prepared = {}, wasm = {};
    for (const y of meta.years) {
      prepared[y] = { base: prepareSystem(c.systems[y].baseline, FE), reform: prepareSystem(c.systems[y].reform, FE) };
      wasm[y] = { base: tc.prepareSystem(c.systems[y].baseline, FE), reform: tc.prepareSystem(c.systems[y].reform, FE) };
    }
    const path = meta.years.map((y) => ({ year: y, changes: topRateChanges(prepared[y].base, prepared[y].reform) }));
    for (const e of c.expected.revenue) {
      const y = e.tax_year, params = meta.scenarios[e.scenario];
      const u = unitArrays(pop, y, e.scenario);
      const base = wm(tc.unitNetTaxes(pop, wasm[y].base, u.agi, u.item, u.cg, u.care), u.weight);
      const reform = wm(tc.unitNetTaxes(pop, wasm[y].reform, u.agi, u.item, u.cg, u.care), u.weight);
      const adj = behave(pop, prepared[y].base, prepared[y].reform, u, params, y, path);
      const reform2 = wm(tc.unitNetTaxes(pop, wasm[y].reform, adj.agi, adj.item, adj.cg, adj.care), adj.weight);
      for (const [k, v] of [["baseline_$M", base], ["reform_$M", reform], ["static_$M", reform - base],
        ["behavioral_$M", reform2 - base]]) {
        close(v, e[k], `${c.name} ${e.scenario} ${y} ${k}`, 1e-6);
        worst = Math.max(worst, Math.abs(v - e[k]) / Math.max(1, Math.abs(e[k])));
        n++;
      }
    }
    for (const y of meta.years) { wasm[y].base.free(); wasm[y].reform.free(); }
  }
  console.log(`# golden revenue, wasm tax passes: ${n} figures, largest relative difference ${worst}`);
});

test("household calculator: wasm equals kernel.js and the model", () => {
  let worstJs = 0, worstModel = 0;
  for (const h of golden.households) {
    const args = { fs: h.filing_status, agi: h.agi, dependents: h.dependents, itemized: h.itemized, cgShare: h.cg_share };
    const a = householdTax(golden.household_systems[h.system], FE, args);
    const b = tc.householdTax(golden.household_systems[h.system], FE, args);
    const where = `${h.system} ${h.filing_status} agi=${h.agi} deps=${h.dependents}`;
    for (const k of ["before", "credits", "net"]) {
      worstJs = Math.max(worstJs, Math.abs(a[k] - b[k]));
      assert.equal(b[k], a[k], `${where} ${k}: wasm ${b[k]} vs kernel.js ${a[k]}`);
    }
    for (const [k, key] of [["before", "before_credits"], ["credits", "credits"], ["net", "net"]]) {
      close(b[k], h[key], `${where} ${k}`, GOLDEN_TOL);
      worstModel = Math.max(worstModel, Math.abs(b[k] - h[key]) / Math.max(1, Math.abs(h[key])));
    }
  }
  console.log(`# ${golden.households.length} golden households: wasm vs kernel.js ${worstJs}, vs model (relative) ${worstModel}`);
});

test("household care credit on the household's own spending", () => {
  const system = golden.household_systems[Object.keys(golden.household_systems)[0]];
  for (const o of [{ careSpending: 0 }, { careSpending: 1000 }, { careSpending: 1e6 }, { careSpending: 1e6, careChildren: 2 },
    { careSpending: 1e6, careEarned: 500 }, { careSpending: 5000, careChildren: 0 }, { careChildren: 0 }, { careChildren: 1 },
    { careChildren: 3 }, {}]) {
    for (const agi of [0, 12000, 40000, 79999, 150000]) {
      const args = { fs: "married_filing_jointly", agi, dependents: 2, careChildren: 1, ...o };
      const a = householdTax(system, FE, args), b = tc.householdTax(system, FE, args);
      assert.deepEqual(b, a, `${JSON.stringify(o)} agi=${agi}`);
    }
  }
});

// ---------------------------------------------------------------------------------------------------------------
// edge values
// ---------------------------------------------------------------------------------------------------------------

function edgeValues(system) {
  const fe = FE[String(system.credit_year)];
  const pts = new Set([0, 1, -1, -5000, 1e-9, 1e12, 1e15, 29999.99, 30000, 30000.01, 49999.99, 50000, 99999.99, 100000, 199999.99,
    200000, 300000, 300000.01, 1_000_000, 5_000_137.25]);
  for (const rows of Object.values(system.brackets)) for (const [floor] of rows) {
    const d = system.standard_deduction.Single_Married_Separate + system.personal_exemption;
    for (const x of [floor, floor + 1, floor - 1, floor + d, floor + d + 1200, floor + 2 * d]) pts.add(x);
  }
  for (const t of [fe.single, fe.joint]) for (const [c] of t) { pts.add(c * fe.income_threshold_factor); pts.add(c * fe.income_threshold_factor - 0.01); }
  for (const [c] of fe.cdcc.percent) { pts.add(c); pts.add(c + 0.01); pts.add(c - 0.01); }
  for (const e of fe.cdcc.pay.edges) { pts.add(e); pts.add(e - 0.01); }
  return [...pts];
}

test("edge values: every status, dependents 0 to 6, gains from none to all, itemized above the standard deduction", () => {
  let n = 0;
  for (const name of ["current_2027", "current_2031", "act46_2029", "cg9_2027", "ordinary_2027"]) {
    const system = golden.household_systems[name];
    const sys = prepareSystem(system, FE), w = tc.prepareSystem(system, FE);
    const fe = FE[String(system.credit_year)];
    for (const agi of edgeValues(system)) {
      for (const fs of [0, 1, 2, 3]) {
        for (const deps of [0, 1, 2, 3, 6]) {
          for (const [item, cg] of [[0, 0], [0, 1], [0, 0.5], [60000, 0.9], [1e9, 0], [30000, 1], [0, 1e-12]]) {
            // a unit with the care expectation of its dependents, earning limit off; and a bare unit with no care
            for (const care of [0, 1234.5, householdCare(fe, deps)]) {
              for (const rentEx of [null, 0, deps + 1]) {
                const a = unitTax(sys, fs, deps, agi, item, cg, care, false, rentEx);
                const b = tc.unitTax(w, fs, deps, agi, item, cg, care, false, rentEx);
                assert.deepEqual(b, a, `${name} fs=${fs} deps=${deps} agi=${agi} item=${item} cg=${cg} care=${care} rent=${rentEx}`);
                n++;
              }
            }
          }
        }
      }
    }
    w.free();
  }
  console.log(`# ${n} edge-value units: wasm bit-identical to kernel.js`);
});

function householdCare(fe, children) {      // kernel.js householdCare, to build a realistic expectation
  if (children === 0) return 0;
  const d = fe.cdcc.donors[children >= 2 ? "2" : "1"], cap = children >= 2 ? fe.cdcc.caps[1] : fe.cdcc.caps[0];
  let acc = 0;
  for (let j = 0; j < d.x.length; j++) acc += d.p[j] * Math.min(Math.min(d.x[j], cap), Infinity);
  return acc;
}

test("edge values through the household calculator (the Rust kernel's own care expectation)", () => {
  for (const name of Object.keys(golden.household_systems)) {
    const system = golden.household_systems[name];
    for (const agi of edgeValues(system)) {
      for (const fs of STATUSES) {
        for (const dependents of [0, 1, 2, 4]) {
          for (const careChildren of [dependents, 0, 1, 2]) {
            const args = { fs, agi, dependents, careChildren, cgShare: 0.3, itemized: 3000 };
            assert.deepEqual(tc.householdTax(system, FE, args), householdTax(system, FE, args), `${name} ${JSON.stringify(args)}`);
          }
        }
      }
    }
  }
});

test("non-finite incomes: the one place wasm and kernel.js differ, reported as NaN rather than a wrong number", () => {
  const system = golden.household_systems.current_2027;
  const sys = prepareSystem(system, FE), w = tc.prepareSystem(system, FE);
  const out = [];
  for (const agi of [NaN, Infinity, -Infinity]) {
    for (const fs of [0, 1]) {
      const a = unitTax(sys, fs, 1, agi, 0, 0, 100, false, 1), b = tc.unitTax(w, fs, 1, agi, 0, 0, 100, false, 1);
      // whatever kernel.js gives for credits and net, the wasm kernel gives NaN: the credit arithmetic on such a row
      // is left to the caller (the Python glue runs its scalar method there), and the population never holds one
      assert.ok(Number.isNaN(b.credits) && Number.isNaN(b.net), `agi=${agi}`);
      // finite incomes agree to the bit. An infinite one does not: the statute path computes
      // income * share = Infinity * 0 = NaN where kernel.js skips the alternative tax when there are no gains
      if (Number.isFinite(agi) || Number.isNaN(agi)) assert.ok(Object.is(a.before, b.before), `before agi=${agi}: ${a.before} vs ${b.before}`);
      else out.push(`${agi}/${fs} before: kernel.js ${a.before}, wasm ${b.before}`);
      out.push(`${agi}/${fs}: kernel.js net ${a.net}`);
    }
  }
  console.log(`# non-finite income, kernel.js: ${out.join("; ")}`);
});

test("bad systems and units are refused in words", () => {
  const system = golden.household_systems.current_2027;
  assert.throws(() => tc.prepareSystem({ ...system, capital_gains_rate: "7.25" }, FE), /capital_gains_rate/);
  assert.throws(() => tc.prepareSystem({ ...system, credit_year: 1999 }, FE), /food\/excise/);
  const w = tc.prepareSystem(system, FE);
  assert.throws(() => tc.unitTax(w, 7, 0, 1, 0, 0), /filing status/);
  assert.throws(() => tc.unitTax(w, 0, 300, 1, 0, 0), /dependents/);
});
