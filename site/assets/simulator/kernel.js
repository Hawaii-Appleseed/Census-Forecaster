// Hawaiʻi income tax simulator: the scoring kernel.
//
// Scores user-defined income tax systems on the Act 24 population, in the
// browser. The tax and behavioral-response arithmetic is not here: it is the
// Rust of packages/units_rs/rust/taxcalc_core.rs and response_core.rs (the
// code the Python model's own Rust engine runs, with the site's scoring in
// packages/taxcalc_wasm/src) compiled to WebAssembly and loaded by taxcalc.js.
// This file keeps what is not arithmetic: the population's decoder and its
// per-scenario arrays, spec parsing and validation in the model's own words,
// the credits' cost, the federal EITC, and the names of the result's fields.
// tests/simulator/kernel.test.mjs checks the result against the Python model
// (tax_modeler: TaxCalculator.unit_liabilities, apply_behavioral_response,
// generate_quintile_report) through golden fixtures written by
// scripts/build_simulator_population.py. Change the model, and those tests
// fail until the Rust follows. See TAX_SIMULATOR_SCOPE.md.
//
// Call `await initKernel()` once before scoring or asking for a household's
// tax: the engine is a separate file that has to be fetched and compiled.
//
// A "system" is plain data (tax_modeler.simulator.systems.system_to_json):
//   { credit_year, personal_exemption,
//     capital_gains_rate: 7.25,       // HRS §235-51(f) alternative rate, %, or "ordinary"
//     brackets: { Single_Married_Separate: [[floor, rate %], ...], ... },
//     standard_deduction: { Single_Married_Separate: 8000, ... } }

import { loadTaxcalc, wasmUrl, TaxEngineError, CSV_STATUS } from "./taxcalc.js";

export { TaxEngineError, wasmUrl };
export { CSV_STATUS };
export const STATUSES = ["single", "married_filing_jointly", "head_of_household",
  "married_filing_separately"];
export const SPEC_STATUS = { single: "Single_Married_Separate",
  head_of_household: "Head_of_Household", married_filing_jointly: "Joint_Surviving_Spouse" };
const MFJ = 1;

// income_tax.capital_gains_rate / a system's capital_gains_rate: no
// alternative tax, gains taxed at the bracket rates
export const CG_ORDINARY = "ordinary";
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

// ---------------------------------------------------------------------------
// population
// ---------------------------------------------------------------------------

const VIEWS = { f8: Float64Array, u4: Uint32Array, u1: Uint8Array };
// population.json's web_format_version this kernel reads
// (tax_modeler.simulator.web.WEB_FORMAT_VERSION; 4 added care_exp_<year>; 5 made it the expenses of a family
// that pays, with the payment probability applied in the engine; 6 added rent_ex, the renters credit's exemptions;
// 7 added filers_65, each one more personal exemption; 8 added care_<low|high>_<year>, the units whose care-credit
// expenses differ from MID's;
// 2 added the gains anchor, 3 dropped hhfw for per-unit filer weights)
export const WEB_FORMAT_VERSION = 8;

/** Typed-array views over the decompressed population.bin. */
export function decodePopulation(meta, buffer) {
  if (meta.web_format_version !== WEB_FORMAT_VERSION) {
    throw new Error(`population format ${meta.web_format_version}; this page reads format ${WEB_FORMAT_VERSION}`);
  }
  const arrays = {};
  for (const a of meta.arrays) {
    arrays[a.name] = new VIEWS[a.dtype](buffer, a.offset, a.length);
  }
  return { meta, arrays, n: arrays.fs.length, nHouseholds: arrays.hh_weight.length };
}

/** Each unit's DOTAX capital-gains class code for one (year, scenario):
 * MID's codes with LOW/HIGH's differing units swapped in
 * (tax_modeler.simulator.gains.gains_classes). */
export function gainsClasses(pop, year, scenario = "mid") {
  const A = pop.arrays;
  let cls = A[`cgcls_${year}`];
  if (!cls) throw new Error(`population has no capital-gains classes for ${year}`);
  if (scenario !== "mid") {
    const idx = A[`cgcls_${scenario}_${year}_idx`], val = A[`cgcls_${scenario}_${year}_val`];
    if (!idx || !val) throw new Error(`population has no ${scenario} capital-gains classes for ${year}`);
    cls = Uint8Array.from(cls);
    for (let k = 0; k < idx.length; k++) cls[idx[k]] = val[k];
  }
  return cls;
}

/** Income, itemized deduction, weight and capital-gains share for one
 * (year, scenario): MID's arrays with LOW/HIGH's differing units swapped in
 * (tax_modeler.simulator.population.unit_arrays). The share is the
 * DOTAX-anchored one, min(1, model share x k[class]), with the model share
 * after the scenario's tail overrides; there is no fallback to the model's
 * own base. At $1M+ the scaled gains add to income instead of displacing the
 * rest of it (tax_modeler.calibration.cg_anchor.scale_gains, same arithmetic). */
export function unitArrays(pop, year, scenario = "mid") {
  const A = pop.arrays;
  let agi = A[`agi_${year}`], item = A[`item_${year}`], weight = A.weight, cgModel = A.cg;
  const k = pop.meta.cg_anchor?.k?.[scenario]?.[String(year)];
  if (!k) throw new Error(`population has no capital-gains scale factors for ${scenario} ${year}`);
  const cls = gainsClasses(pop, year, scenario);
  if (scenario !== "mid") {
    agi = Float64Array.from(agi); item = Float64Array.from(item);
    weight = Float64Array.from(weight); cgModel = Float64Array.from(cgModel);
    const idx = A[`ovr_${scenario}_${year}_idx`];
    const oa = A[`ovr_${scenario}_${year}_agi`], oi = A[`ovr_${scenario}_${year}_item`];
    for (let j = 0; j < idx.length; j++) { agi[idx[j]] = oa[j]; item[idx[j]] = oi[j]; }
    const t = A[`tail_${scenario}_idx`];
    const tw = A[`tail_${scenario}_weight`], tc = A[`tail_${scenario}_cg`];
    for (let j = 0; j < t.length; j++) { weight[t[j]] = tw[j]; cgModel[t[j]] = tc[j]; }
  }
  const cg = new Float64Array(pop.n);
  const top = pop.meta.cg_anchor.classes.indexOf("1mp");
  if (scenario === "mid") agi = Float64Array.from(agi);
  for (let i = 0; i < pop.n; i++) {
    const scaled = cgModel[i] * k[cls[i]];
    const grow = cls[i] === top ? 1 - cgModel[i] + scaled : 1;
    agi[i] *= grow;
    cg[i] = grow > 0 ? Math.min(1, scaled / grow) : 0;
  }
  let care = A[`care_exp_${year}`];
  if (!care) throw new Error(`population has no care-credit expenses for ${year}`);
  if (scenario !== "mid") {
    const ci = A[`care_${scenario}_${year}_idx`], ce = A[`care_${scenario}_${year}_exp`];
    if (!ci || !ce) throw new Error(`population has no ${scenario} care-credit expenses for ${year}`);
    care = Float64Array.from(care);
    for (let j = 0; j < ci.length; j++) care[ci[j]] = ce[j];
  }
  return { agi, item, weight, cg, care };
}

// ---------------------------------------------------------------------------
// the engine (taxcalc.wasm) and what the kernel asks of it
// ---------------------------------------------------------------------------

let engine = null;

/** Load the engine; resolves when it can compute. `source`: a URL, bytes or a WebAssembly.Module (default: the
 * binary beside taxcalc.js). Rejects with a TaxEngineError whose message names the file. A second call replaces the
 * engine. */
export async function initKernel(source) {
  engine = await loadTaxcalc(source);
  return engine;
}

const tc = () => {
  if (!engine) throw new Error("the tax engine is not loaded: await initKernel() first");
  return engine;
};

/** A system in the engine (call .free() when done). */
export function prepareSystem(system, foodExcise) {
  return tc().prepareSystem(system, foodExcise);
}

/** Net tax for every unit (a Float64Array). */
export function unitNetTaxes(pop, sys, agi, item, cg, care) {
  return tc().unitNetTaxes(pop, sys, agi, item, cg, care);
}

/** Per unit { before, credits, net, childCare, slow } for the whole population (TaxCalculator.unit_liabilities). */
export function unitTaxes(pop, sys, agi, item, cg, care) {
  return tc().unitTaxes(pop, sys, agi, item, cg, care);
}

/** Tax on one unit (TaxCalculator.unit_liabilities, one row): { before, credits, net }. `care` is the unit's
 * expected care-credit expenses if it pays (care_exp_<year>); `paid`: the expenses are a household's own, so the
 * probability of paying is not applied; `rentEx`: the renters credit's exemptions (null: counted); `filers65`: filers 65
 * or over, each one more exemption. */
export function unitTax(sys, fs, deps, agi, itemized, cgShare, care = 0, paid = false, rentEx = null, filers65 = 0) {
  return tc().unitTax(sys, fs, deps, agi, itemized, cgShare, care, paid, rentEx, filers65);
}

/** The baseline's and plan's systems for each scored year, in the engine: { [year]: { baseline, reform } } for
 * every population year (migration phases in along the whole path). Free it when done. */
export function preparePath(pop, systemsByYear) {
  return tc().preparePath(pop.meta.years, systemsByYear, pop.meta.food_excise);
}

/** ETI, migration, then capital-gains realization on one (scenario, year)'s unit arrays: { agi, weight, cg }. */
export function behave(pop, path, year, u, params) {
  return tc().behave(pop, path, pop.meta.years.indexOf(year), params, u);
}

/** Score per-year systems: { [year]: { baseline, reform } } (plain systems,
 * for every population year). Returns { revenue: [...], distribution: { [year]: {...} } }:
 * revenue for each (scenario, year): baseline, reform, static change, and the change
 * after the behavioral response ($M). After the response only the reform is scored
 * again: the baseline is current law with nobody responding, so a filer who moves away
 * costs their whole tax (behavioral_response.score_with_response). */
export function score(pop, systemsByYear, { scenarios = ["low", "mid", "high"],
  years = pop.meta.years, distributionYears = [] } = {}) {
  const t = tc(), all = pop.meta.years;
  const path = preparePath(pop, systemsByYear);
  try {
    const revenue = [];
    for (const s of scenarios) {
      for (const y of years) {
        const u = unitArrays(pop, y, s);
        const r = t.scoreYear(pop, path, all.indexOf(y), pop.meta.scenarios[s], u);
        revenue.push({ scenario: s, tax_year: y, "baseline_$M": r.base, "reform_$M": r.reform,
          "static_$M": r.static, "behavioral_$M": r.behavioral, filers_1m_post_response: r.filers });
      }
    }
    const dist = {};
    for (const y of distributionYears) {
      const i = all.indexOf(y);
      dist[y] = t.distribution(pop, y, path.base(i), path.reform(i), unitArrays(pop, y, "mid"));
    }
    return { revenue, distribution: dist };
  } finally {
    path.free();
  }
}

// ---------------------------------------------------------------------------
// specs (tax_modeler.reform.income_tax_spec)
// ---------------------------------------------------------------------------

const NAME_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/;
const TOP_KEYS = new Set(["name", "label", "first_year", "income_tax", "credits", "behavior", "baseline",
  "model_version", "metadata"]);
const CREDIT_KEYS = ["eitc_percent", "food_excise"];
export const FOOD_EXCISE_TABLES = ["act163", "pre_act163"];
const IT_KEYS = new Set(["brackets", "bracket_vintages", "standard_deduction", "personal_exemption",
  "capital_gains_rate"]);
const BEHAVIORS = ["static", "low", "mid", "high"];
const isMap = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

class SpecError extends Error {}

// Python's repr() of a JSON value, for error texts that match the model's
// word for word (JSON cannot tell 9 from 9.0; both print as 9).
function pyRepr(v) {
  if (v === null || v === undefined) return "None";
  if (v === true) return "True";
  if (v === false) return "False";
  if (typeof v === "number") return Number.isNaN(v) ? "nan" : v === Infinity ? "inf" : v === -Infinity ? "-inf" : String(v);
  if (typeof v === "string") {
    const q = v.includes("'") && !v.includes('"') ? '"' : "'";
    const esc = v.replace(/\\/g, "\\\\").replace(/\n/g, "\\n").replace(/\r/g, "\\r").replace(/\t/g, "\\t");
    return q + (q === "'" ? esc.replace(/'/g, "\\'") : esc) + q;
  }
  if (Array.isArray(v)) return `[${v.map(pyRepr).join(", ")}]`;
  return `{${Object.entries(v).map(([k, x]) => `${pyRepr(k)}: ${pyRepr(x)}`).join(", ")}}`;
}

/** income_tax.capital_gains_rate (income_tax_spec._resolve_cg_rate): null
 * for current law, a percent in [0, 100), or CG_ORDINARY. A present null is
 * rejected. The error texts are the model's. */
function cgRate(raw) {
  const where = "income_tax.capital_gains_rate";
  if (typeof raw === "string") {
    if (raw === "current_law") return null;
    if (raw === CG_ORDINARY) return CG_ORDINARY;
    throw new SpecError(`${where}: 'current_law', 'ordinary' or a rate in percent, got ${pyRepr(raw)}`);
  }
  if (typeof raw !== "number") throw new SpecError(`${where}: expected a number, got ${pyRepr(raw)}`);
  if (!Number.isFinite(raw) || raw < 0 || raw >= 100) throw new SpecError(`${where}: ${pyRepr(raw)} is outside [0, 100)`);
  return raw;
}

/** The spec's credits block (income_tax_spec._resolve_credits): { eitc,
 * food }, null meaning current law. The error texts are the model's. */
function creditsBlock(raw) {
  if (!isMap(raw)) throw new SpecError("spec.credits: expected a mapping");
  const unknown = Object.keys(raw).filter((k) => !CREDIT_KEYS.includes(k)).sort();
  if (unknown.length) throw new SpecError(`spec.credits: unknown keys ${pyRepr(unknown)}; expected ${pyRepr([...CREDIT_KEYS].sort())}`);
  const has = (k) => Object.prototype.hasOwnProperty.call(raw, k);
  const e = has("eitc_percent") ? raw.eitc_percent : "current_law";
  let eitc = null;
  if (typeof e === "string") {
    if (e !== "current_law") throw new SpecError(`credits.eitc_percent: 'current_law' or a percent of the federal credit, got ${pyRepr(e)}`);
  } else {
    if (typeof e !== "number") throw new SpecError(`credits.eitc_percent: expected a number, got ${pyRepr(e)}`);
    if (!Number.isFinite(e) || e < 0 || e > 100) throw new SpecError(`credits.eitc_percent: ${pyRepr(e)} is outside [0, 100]`);
    eitc = e;
  }
  const f = has("food_excise") ? raw.food_excise : "current_law";
  let food = null;
  if (f !== "current_law") {
    if (!FOOD_EXCISE_TABLES.includes(f)) throw new SpecError(`credits.food_excise: 'current_law', 'act163' or 'pre_act163', got ${pyRepr(f)}`);
    food = f;
  }
  return { eitc, food };
}

/** Change in revenue ($M; negative: the state pays out more) by tax year from
 * a parsed spec's credits, against current law (simulator/credits.py
 * credit_changes, the same arithmetic in the same order). The same in every
 * scenario; not part of score()'s revenue. */
export function creditChanges(parsed, meta) {
  const t = meta.credits, cl = t.current_law;
  const perPoint = t["eitc_per_point_$M"], food = t["food_excise_$M"];
  return t.years.map((y) => {
    const k = String(y);
    let eitc = 0, fe = 0;
    if (y >= parsed.first_year) {
      if (parsed.eitc !== null) eitc = -(parsed.eitc - cl.eitc_percent[k]) * perPoint[k];
      if (parsed.food !== null) fe = -(food[parsed.food][k] - food[cl.food_excise[k]][k]);
    }
    return { tax_year: y, "eitc_$M": eitc, "food_excise_$M": fe, "total_$M": eitc + fe };
  });
}

function schedule(rows, where, maxBrackets, maxFloor) {
  if (!Array.isArray(rows) || !rows.length) throw new SpecError(`${where}: expected a non-empty list of [floor, rate] pairs`);
  if (rows.length > maxBrackets) throw new SpecError(`${where}: ${rows.length} brackets; at most ${maxBrackets}`);
  const out = [];
  rows.forEach((row, i) => {
    if (!Array.isArray(row) || row.length !== 2) throw new SpecError(`${where}[${i}]: expected [floor, rate]`);
    const [floor, rate] = row;
    if (!isNum(floor) || floor < 0 || floor > maxFloor) throw new SpecError(`${where}[${i}]: floor must be a number from 0 to ${maxFloor.toLocaleString("en-US")}`);
    if (!isNum(rate) || rate < 0 || rate >= 100) throw new SpecError(`${where}[${i}]: rate must be at least 0 and below 100`);
    if (i === 0 && floor !== 0) throw new SpecError(`${where}: the first bracket must start at 0`);
    if (i > 0 && floor <= out[i - 1][0]) throw new SpecError(`${where}[${i}]: floor must be above ${out[i - 1][0]}`);
    out.push([floor, rate]);
  });
  return out;
}

function bracketSet(raw, where, maxBrackets, maxFloor) {
  if (!isMap(raw)) throw new SpecError(`${where}: expected a mapping of filing status to schedule`);
  const own = Object.hasOwn;       // not `in`: that also finds "constructor", "toString", ...
  const keys = Object.keys(raw);
  for (const k of keys) if (!own(SPEC_STATUS, k)) throw new SpecError(`${where}: unknown filing status ${k}`);
  for (const k of Object.keys(SPEC_STATUS)) if (!own(raw, k)) throw new SpecError(`${where}: missing ${k}`);
  const explicit = {};
  for (const k of keys) if (!isMap(raw[k])) explicit[k] = schedule(raw[k], `${where}.${k}`, maxBrackets, maxFloor);
  const out = { ...explicit };
  for (const k of keys) {
    if (!isMap(raw[k])) continue;
    const v = raw[k];
    const vk = Object.keys(v).sort().join(",");
    if (vk !== "factor,scale") throw new SpecError(`${where}.${k}: a derived schedule is {scale, factor}`);
    if (typeof v.scale !== "string" || !own(explicit, v.scale)) throw new SpecError(`${where}.${k}: scale must name a status with its own schedule`);
    if (!isNum(v.factor) || v.factor <= 0) throw new SpecError(`${where}.${k}.factor must be positive`);
    // re-checked: a large factor can push a floor past the maximum
    out[k] = schedule(explicit[v.scale].map(([f, r]) => [f * v.factor, r]), `${where}.${k}`, maxBrackets, maxFloor);
  }
  return out;
}

/** Validate a spec; returns the resolved form or throws SpecError.
 * The same rules as IncomeTaxSpec.from_dict. */
export function parseSpec(data, meta) {
  const [fyLo, fyHi] = meta.first_year_range, maxB = meta.max_brackets, maxF = meta.max_floor;
  if (!isMap(data)) throw new SpecError("spec: expected a mapping");
  for (const k of Object.keys(data)) if (!TOP_KEYS.has(k)) throw new SpecError(`spec: unknown key ${k}`);
  if (typeof data.name !== "string" || !NAME_RE.test(data.name)) throw new SpecError("spec.name: lowercase letters, digits, _ or -, 1-64 characters");
  // A key that is present with the value null is not the same as a missing
  // key: the Python parser (dict.get with a default) only defaults missing ones.
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
  const get = (o, k, dflt) => (has(o, k) ? o[k] : dflt);
  // characters counted as code points, as Python's len() does
  if (has(data, "label") && (typeof data.label !== "string" || [...data.label].length > 200)) throw new SpecError("spec.label: at most 200 characters");
  if (get(data, "baseline", "act24") !== "act24") throw new SpecError("spec.baseline: specs are scored against current law, act24");
  if (has(data, "model_version") && data.model_version !== null && typeof data.model_version !== "string") throw new SpecError("spec.model_version: a string");
  if (has(data, "metadata") && data.metadata !== null && !isMap(data.metadata)) throw new SpecError("spec.metadata: a mapping");
  const fy = data.first_year;
  if (!Number.isInteger(fy) || fy < fyLo || fy > fyHi) throw new SpecError(`spec.first_year: a tax year from ${fyLo} to ${fyHi}`);
  const it = get(data, "income_tax", {});
  if (!isMap(it)) throw new SpecError("spec.income_tax: expected a mapping");
  for (const k of Object.keys(it)) if (!IT_KEYS.has(k)) throw new SpecError(`spec.income_tax: unknown key ${k}`);
  const rawB = get(it, "brackets", "current_law"), rawV = it.bracket_vintages;   // null vintages = absent, as in Python
  if (rawV != null && rawB !== "current_law") throw new SpecError("spec.income_tax: give brackets or bracket_vintages, not both");
  let vintages = null;
  if (rawV != null) {
    if (!Array.isArray(rawV) || !rawV.length) throw new SpecError("income_tax.bracket_vintages: a non-empty list");
    vintages = [];
    rawV.forEach((v, i) => {
      if (!isMap(v) || Object.keys(v).sort().join(",") !== "brackets,from") throw new SpecError(`income_tax.bracket_vintages[${i}]: expected {from, brackets}`);
      if (!Number.isInteger(v.from)) throw new SpecError(`income_tax.bracket_vintages[${i}].from: a tax year`);
      if (i === 0 && v.from !== fy) throw new SpecError("income_tax.bracket_vintages: the first vintage must start at first_year");
      if (i > 0 && v.from <= vintages[i - 1].from) throw new SpecError(`income_tax.bracket_vintages[${i}].from must be after the previous vintage`);
      vintages.push({ from: v.from, brackets: bracketSet(v.brackets, `income_tax.bracket_vintages[${i}].brackets`, maxB, maxF) });
    });
  } else if (rawB !== "current_law") {
    vintages = [{ from: fy, brackets: bracketSet(rawB, "income_tax.brackets", maxB, maxF) }];
  }
  let sd = null;
  const rawSd = get(it, "standard_deduction", "current_law");
  if (rawSd !== "current_law") {
    if (!isMap(rawSd) || Object.keys(rawSd).sort().join(",") !== Object.keys(SPEC_STATUS).sort().join(",")) {
      throw new SpecError("income_tax.standard_deduction: current_law or an amount for each filing status");
    }
    sd = {};
    for (const [k, v] of Object.entries(rawSd)) {
      if (!isNum(v) || v < 0 || v > 1e7) throw new SpecError(`income_tax.standard_deduction.${k}: a number from 0 to 10,000,000`);
      sd[k] = v;
    }
  }
  let pe = null;
  const rawPe = get(it, "personal_exemption", "current_law");
  if (rawPe !== "current_law") {
    if (!isNum(rawPe) || rawPe < 0 || rawPe > 1e6) throw new SpecError("income_tax.personal_exemption: a number from 0 to 1,000,000");
    pe = rawPe;
  }
  const cg = cgRate(get(it, "capital_gains_rate", "current_law"));
  const { eitc, food } = creditsBlock(get(data, "credits", {}));
  const behavior = get(data, "behavior", BEHAVIORS);
  if (!Array.isArray(behavior) || !behavior.length || behavior.some((b) => !BEHAVIORS.includes(b))) {
    throw new SpecError(`spec.behavior: a non-empty subset of ${BEHAVIORS.join(", ")}`);
  }
  return { name: data.name, label: get(data, "label", ""), first_year: fy, vintages, sd, pe, cg, eitc, food,
    behavior: BEHAVIORS.filter((b) => behavior.includes(b)) };
}

/** Per-year { baseline, reform } systems for a parsed spec
 * (IncomeTaxSpec.system_for / baseline_for). */
export function resolveSpec(parsed, meta) {
  const out = {};
  for (const y of meta.years) {
    const base = meta.current_law[String(y)];
    const changes = parsed.vintages || parsed.sd || parsed.pe !== null || parsed.cg !== null;
    if (y < parsed.first_year || !changes) { out[y] = { baseline: base, reform: base }; continue; }
    const reform = { ...base, name: `${parsed.name}_${y}`,
      brackets: { ...base.brackets }, standard_deduction: { ...base.standard_deduction } };
    let vintage = null;
    for (const v of parsed.vintages || []) if (v.from <= y) vintage = v.brackets;
    if (vintage) {
      for (const [k, csv] of Object.entries(SPEC_STATUS)) reform.brackets[csv] = vintage[k].map((r) => [r[0], r[1]]);
    }
    if (parsed.sd) for (const [k, csv] of Object.entries(SPEC_STATUS)) reform.standard_deduction[csv] = parsed.sd[k];
    if (parsed.pe !== null) reform.personal_exemption = parsed.pe;
    if (parsed.cg !== null) reform.capital_gains_rate = parsed.cg;
    out[y] = { baseline: base, reform };
  }
  return out;
}

/** One household's federal EITC (tax_modeler.credits.eitc.calculate_eitc,
 * before its rounding to cents), from the year's parameters
 * (meta.credits.federal_eitc[year]). `fs`: a status name or code; `children`:
 * qualifying children (3 or more count as 3); `investment`: investment
 * income, which above the limit disqualifies the household. A childless
 * filer is assumed to be 25 to 64, as the model assumes when it has no age.
 * The state credit is a share of this. */
export function federalEitc(fed, { fs, earned, agi, investment = 0, children = 0 }) {
  const code = typeof fs === "number" ? fs : STATUSES.indexOf(fs);
  if (STATUSES[code] === "married_filing_separately") return 0;      // categorically ineligible
  if (!(earned > 0)) return 0;
  if (investment > fed.investment_income_limit) return 0;
  const c = fed.by_children[Math.min(Math.max(Math.trunc(children), 0), 3)];
  const start = code === MFJ ? c.phaseout_start_joint : c.phaseout_start_single;
  const phaseIn = Math.min(earned * c.phase_in_rate, c.max_credit);
  // the phase-out runs on the greater of earnings and AGI
  const po = Math.max(earned, agi);
  const reduction = po <= start ? 0 : (po - start) * c.phaseout_rate;
  return Math.max(0, phaseIn - reduction);
}

/** Tax on one household under a plain system (the page's household
 * calculator): { before, credits, net }. `cgShare`: net long-term capital gains as a share of `agi`
 * (0 to 1), as the population stores them. `careChildren`: children under 13
 * for the care credit (default every dependent). `careSpending`: the
 * household's own care expenses, capped by `careEarned` (the earned income
 * limit); null gives the expected expenses of similar families. */
export function householdTax(system, foodExcise, args) {
  return tc().householdTax(system, foodExcise, args);
}

export { SpecError };
