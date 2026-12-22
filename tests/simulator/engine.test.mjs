// The tax engine (taxcalc.wasm) as the site loads it: which file it is, how it fails, and the arithmetic the golden
// file does not reach (edge values, the household calculator's care paths, non-finite incomes). The totals, the
// per-unit and the household values against the Python model are in kernel.test.mjs; every test here runs on the
// committed binary, so no Rust is needed (this is part of the smoke job).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { build, engine as tc, wasmBytes } from "./engine.mjs";
import { decodePopulation, householdTax, unitArrays, CSV_STATUS, STATUSES } from "../../site/assets/simulator/kernel.js";
import { loadTaxcalc, TaxEngineError, wasmUrl } from "../../site/assets/simulator/taxcalc.js";
import { WASM_FILE } from "../../site/assets/simulator/taxcalc_file.js";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const SIM = join(REPO, "site/assets/simulator");
const DATA = process.env.SIM_DATA_DIR || join(REPO, "site/data/tax-simulator");
const GOLDEN = process.env.SIM_GOLDEN || join(REPO, "tests/simulator/golden.json.gz");
const meta = JSON.parse(readFileSync(join(DATA, "population.json"), "utf8"));
const blob = gunzipSync(readFileSync(join(DATA, "population.bin.gz")));
const pop = decodePopulation(meta, blob.buffer.slice(blob.byteOffset, blob.byteOffset + blob.byteLength));
const golden = JSON.parse(gunzipSync(readFileSync(GOLDEN)).toString("utf8"));
const FE = meta.food_excise;

// ---------------------------------------------------------------------------------------------------------------
// the artifact: the wrapper can only be paired with the binary it was built with
// ---------------------------------------------------------------------------------------------------------------

test("the wrapper names the binary by a hash of its bytes, and that is the one file there", () => {
  const sha = createHash("sha256").update(wasmBytes).digest("hex");
  assert.equal(WASM_FILE, `taxcalc.${sha.slice(0, 8)}.wasm`, "taxcalc_file.js names another file than the bytes it ships");
  assert.equal(build.wasm, WASM_FILE);
  assert.equal(build.wasm_sha256, sha);
  assert.ok(wasmUrl().href.endsWith(`/site/assets/simulator/${WASM_FILE}`), "the URL is relative to the wrapper");
  assert.deepEqual(readdirSync(SIM).filter((f) => /^taxcalc\..*\.wasm$/.test(f)), [WASM_FILE], "a stale binary sits beside it");
  assert.equal(tc.x.abi_version(), 3);
});

test("a binary that cannot load fails in words that name the file", async () => {
  await assert.rejects(loadTaxcalc(Uint8Array.of(0, 1, 2, 3)), (err) => err instanceof TaxEngineError
    && /could not load the tax engine \(taxcalc\.wasm\)/.test(err.message));
  await assert.rejects(loadTaxcalc(new URL("http://127.0.0.1:9/assets/simulator/taxcalc.deadbeef.wasm")),
    (err) => err instanceof TaxEngineError && /could not load the tax engine \(taxcalc\.deadbeef\.wasm\)/.test(err.message));
});

test("a handle error comes back in words", () => {
  const bad = tc._put(Float64Array.of(1200, 0, 0, 1e9));      // a status count past the end of the buffer
  assert.equal(tc.x.system_new(bad[0], 4), 0);
  assert.match(tc._error(), /bad length/);
  tc._free([bad]);
});

// ---------------------------------------------------------------------------------------------------------------
// against the Python model, tighter than kernel.test.mjs asks
// ---------------------------------------------------------------------------------------------------------------

test("per unit, the tax is the model's to 1e-12 (no pow or exp in it, so the bits match)", () => {
  const byName = new Map(golden.cases.map((c) => [c.name, c]));
  let worst = 0, n = 0;
  for (const s of golden.unit_sample.units) {
    const sys = tc.prepareSystem(byName.get(s.case).systems[s.year][s.side], FE);
    const u = unitArrays(pop, s.year, "mid");
    const t = tc.unitTaxes(pop, sys, u.agi, u.item, u.cg, u.care);
    s.units.forEach((i, k) => {
      for (const [key, want] of [["before", s.before_credits[k]], ["credits", s.credits[k]], ["net", s.net[k]]]) {
        worst = Math.max(worst, Math.abs(t[key][i] - want) / Math.max(1, Math.abs(want)));
        n++;
      }
    });
    sys.free();
  }
  assert.ok(n > 30000, `${n} values`);
  assert.ok(worst <= 1e-12, `largest relative difference ${worst}`);
  console.log(`# golden unit_sample: ${n} values, largest relative difference ${worst}`);
});

// ---------------------------------------------------------------------------------------------------------------
// edge values, against a plain reference for the tax before credits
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

/** HRS 235-51 with the statute's alternative tax, written the plain way (a sum over the brackets, no tables). */
function referenceBefore(system, fs, deps, agi, item, cg) {
  const rows = system.brackets[CSV_STATUS[fs]];
  const tax = (t) => rows.reduce((s, [floor, rate], i) => {
    const top = i + 1 < rows.length ? rows[i + 1][0] : Infinity;
    return s + Math.min(Math.max(t - floor, 0), top - floor) * rate / 100;
  }, 0);
  const ti = Math.max(0, agi - Math.max(system.standard_deduction[CSV_STATUS[fs]], item)
    - (1 + (fs === 1 ? 1 : 0) + deps) * system.personal_exemption);
  let before = tax(ti);
  const gains = Math.max(0, agi * cg), rate = system.capital_gains_rate;
  if (rate !== "ordinary" && gains > 0) {
    const cap = rate / 100, hit = rows.find(([, r]) => r / 100 >= cap - 1e-12);
    const base = Math.max(ti - Math.min(gains, ti), Math.min(ti, hit ? hit[0] : Infinity));
    before = Math.min(before, tax(base) + cap * (ti - base));
  }
  return before;
}

function householdCare(fe, children) {      // the expected expenses of paying families, as hi_cdcc defines them
  if (children === 0) return 0;
  const d = fe.cdcc.donors[children >= 2 ? "2" : "1"], cap = children >= 2 ? fe.cdcc.caps[1] : fe.cdcc.caps[0];
  let acc = 0;
  for (let j = 0; j < d.x.length; j++) acc += d.p[j] * Math.min(Math.min(d.x[j], cap), Infinity);
  return acc;
}

test("edge values: the tax before credits is the statute's, every status, dependents, gains and deduction", () => {
  let n = 0;
  for (const name of ["current_2027", "current_2031", "act46_2029", "cg9_2027", "ordinary_2027"]) {
    const system = golden.household_systems[name];
    const sys = tc.prepareSystem(system, FE);
    for (const agi of edgeValues(system)) {
      for (const fs of [0, 1, 2, 3]) {
        for (const deps of [0, 1, 2, 3, 6]) {
          for (const [item, cg] of [[0, 0], [0, 1], [0, 0.5], [60000, 0.9], [1e9, 0], [30000, 1], [0, 1e-12]]) {
            // care and renters inputs change the credits, never the tax before them
            for (const [care, rentEx] of [[0, null], [1234.5, 0], [householdCare(FE[String(system.credit_year)], deps), deps + 1]]) {
              const t = tc.unitTax(sys, fs, deps, agi, item, cg, care, false, rentEx);
              const want = referenceBefore(system, fs, deps, agi, item, cg);
              assert.ok(Math.abs(t.before - want) <= 1e-9 * Math.max(1, Math.abs(want)),
                `${name} fs=${fs} deps=${deps} agi=${agi} item=${item} cg=${cg}: ${t.before} vs ${want}`);
              assert.ok(Number.isFinite(t.credits) && Number.isFinite(t.net), `${name} fs=${fs} agi=${agi}`);
              n++;
            }
          }
        }
      }
    }
    sys.free();
  }
  console.log(`# ${n} edge-value units checked against the plain reference`);
});

test("a filer 65 or over gets one more exemption, and no more food/excise credit", () => {
  const system = golden.household_systems.current_2027, sys = tc.prepareSystem(system, FE), pe = system.personal_exemption;
  for (const [fs, aged] of [[0, 1], [1, 1], [1, 2], [2, 1], [3, 1]]) {
    for (const agi of [12_000, 45_000, 90_000, 2_000_000]) {
      // the exemption is worth what the same amount off income is worth; rentEx is fixed, so the credits stay put
      const t = tc.unitTax(sys, fs, 0, agi, 0, 0, 0, false, 0, aged), none = tc.unitTax(sys, fs, 0, agi, 0, 0, 0, false, 0);
      const less = tc.unitTax(sys, fs, 0, agi - aged * pe, 0, 0, 0, false, 0);
      assert.ok(Math.abs(t.before - less.before) < 1e-9, `fs=${fs} aged=${aged} agi=${agi}`);
      assert.ok(t.before <= none.before);
      if (t.before > 1000) assert.equal(t.credits, none.credits);   // no nonrefundable limit in play
    }
  }
  assert.throws(() => tc.unitTax(sys, 0, 0, 50_000, 0, 0, 0, false, 0, 3), /65 or over/);
  sys.free();
});

test("the household calculator is the population path with the care expectation filled in", () => {
  // two different routes into the same arithmetic: householdTax (the engine's own expectation from the donor tables)
  // and unitTax in the population's mode with the expectation passed in as precomputed expenses
  for (const name of Object.keys(golden.household_systems)) {
    const system = golden.household_systems[name], fe = FE[String(system.credit_year)];
    const sys = tc.prepareSystem(system, FE);
    for (const agi of edgeValues(system)) {
      for (const fs of STATUSES) {
        for (const dependents of [0, 1, 2, 4]) {
          for (const careChildren of [dependents, 0, 1, 2]) {
            const args = { fs, agi, dependents, careChildren, cgShare: 0.3, itemized: 3000 };
            const h = householdTax(system, FE, args);
            const u = tc.unitTax(sys, STATUSES.indexOf(fs), dependents, agi, 3000, 0.3, householdCare(fe, careChildren), false, null);
            // the expectation is summed in the same order, so the two agree to the bit
            assert.deepEqual(h, u, `${name} ${JSON.stringify(args)}`);
          }
        }
      }
    }
    sys.free();
  }
});

test("household care credit on the household's own spending", () => {
  const system = golden.household_systems[Object.keys(golden.household_systems)[0]];
  const caps = FE[String(system.credit_year)].cdcc.caps;
  const tax = (o) => householdTax(system, FE, { fs: "married_filing_jointly", agi: 40000, dependents: 2, careChildren: 1, ...o });
  const none = tax({ careSpending: 0 }).credits;
  const rate = (tax({ careSpending: 1000 }).credits - none) / 1000;
  assert.ok(rate > 0);
  // limits: the dollar limit by number of children, the earned income limit, nothing without children under 13
  for (const [o, expenses] of [[{ careSpending: 1e6 }, caps[0]], [{ careSpending: 1e6, careChildren: 2 }, caps[1]],
    [{ careSpending: 1e6, careEarned: 500 }, 500], [{ careSpending: 1e6, careEarned: -5 }, 0], [{ careSpending: 5000, careChildren: 0 }, 0],
    [{ careSpending: 700 }, 700]]) {
    assert.ok(Math.abs(tax(o).credits - none - rate * expenses) < 1e-9, JSON.stringify(o));
  }
  // the household's own spending is not scaled by the chance a family pays: twice the spending, twice the credit
  assert.ok(Math.abs(tax({ careSpending: 2000 }).credits - none - 2 * (tax({ careSpending: 1000 }).credits - none)) < 1e-9);
});

test("non-finite incomes give NaN credits and net, never a number that looks right", () => {
  const system = golden.household_systems.current_2027;
  const sys = tc.prepareSystem(system, FE);
  for (const agi of [NaN, Infinity, -Infinity]) {
    for (const fs of [0, 1]) {
      const a = tc.unitTax(sys, fs, 1, agi, 0, 0, 100, false, 1);
      assert.ok(Number.isNaN(a.credits) && Number.isNaN(a.net), `agi=${agi}`);
      if (Number.isNaN(agi)) { assert.throws(() => householdTax(system, FE, { fs, agi, dependents: 1 }), /agi/); continue; }
      const h = householdTax(system, FE, { fs, agi, dependents: 1 });
      assert.ok(Number.isNaN(h.credits) && Number.isNaN(h.net), `household agi=${agi}`);
    }
  }
  sys.free();
});

test("bad systems and households are refused in words", () => {
  const system = golden.household_systems.current_2027;
  assert.throws(() => tc.prepareSystem({ ...system, capital_gains_rate: "7.25" }, FE), /capital_gains_rate/);
  assert.throws(() => tc.prepareSystem({ ...system, credit_year: 1999 }, FE), /food\/excise/);
  const w = tc.prepareSystem(system, FE);
  assert.throws(() => tc.unitTax(w, 7, 0, 1, 0, 0), /filing status/);
  assert.throws(() => tc.unitTax(w, 0, 300, 1, 0, 0), /dependents/);
  assert.throws(() => householdTax(system, FE, { fs: "married", agi: 1 }), /filing status/);
  assert.throws(() => householdTax(system, FE, { fs: "single", agi: "5" }), /agi/);
  assert.throws(() => householdTax(system, FE, { fs: "single", agi: 1, dependents: 300 }), /dependents/);
  w.free();
});

test("a system left in the household cache is not mistaken for a changed one", () => {
  const system = golden.household_systems.current_2027;
  const a = householdTax(system, FE, { fs: "single", agi: 90000 });
  const changed = { ...system, personal_exemption: system.personal_exemption + 1000 };
  assert.ok(householdTax(changed, FE, { fs: "single", agi: 90000 }).before < a.before);
  assert.deepEqual(householdTax(system, FE, { fs: "single", agi: 90000 }), a);
  for (let k = 0; k < 20; k++) householdTax({ ...system, personal_exemption: k }, FE, { fs: "single", agi: 1 });   // past the cache's size
  assert.deepEqual(householdTax(system, FE, { fs: "single", agi: 90000 }), a);
});
