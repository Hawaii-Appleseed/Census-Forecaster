// The tax kernel of site/assets/simulator/kernel.js on WebAssembly: the same inputs and outputs for the tax parts
// (`prepareSystem`, `unitTax`, `unitNetTaxes`, `householdTax`), the arithmetic being units_rs/rust/taxcalc_core.rs
// (the same code the Python model's Rust engine runs). Nothing imports this yet: it is not wired into the site.
//
//   const tc = await loadTaxcalc(bytesOrModuleOrUrl);
//   const sys = tc.prepareSystem(system, meta.food_excise);          // as kernel.js prepareSystem; call sys.free() when done
//   tc.unitNetTaxes(pop, sys, agi, item, cg, care)                   // Float64Array, as kernel.js unitNetTaxes
//   tc.unitTax(sys, fs, deps, agi, itemized, cgShare, care, paid, rentEx)   // { before, credits, net }
//   tc.householdTax(system, meta.food_excise, { fs, agi, dependents, ... }) // { before, credits, net }
//
// How the care credit maps (the one place the two kernels differ by design): kernel.js takes each unit's expected
// care-credit expenses precomputed (population `care_exp_<year>`, which already applies the unit's earned-income
// limit), then multiplies by the probability of paying and the applicable percentage. The Rust kernel computes the
// expenses itself from the unit's children and earned income. The population has neither column, so for population
// calls the system is built in "precomputed" mode: unlimited caps and a one-point donor table with probability 1, which
// makes the Rust expression `pay * (1 * min(min(inf, inf), earned))` equal to `pay * care_exp` exactly, with `care_exp`
// passed as `earned`. Household calls without own spending use the Rust kernel's own expectation ("model" mode).
// A household's own spending ("paid") is precomputed mode with the probability of paying fixed at 1.

const ABI_VERSION = 1;
const MFJ = 1;
export const CSV_STATUS = ["Single_Married_Separate", "Joint_Surviving_Spouse", "Head_of_Household",
  "Single_Married_Separate"];
const STATUSES = ["single", "married_filing_jointly", "head_of_household", "married_filing_separately"];
const CG_ORDINARY = "ordinary";
const isNum = (v) => typeof v === "number" && Number.isFinite(v);

/** Load and instantiate taxcalc.wasm. `source`: bytes (ArrayBuffer or view), a compiled WebAssembly.Module, a
 * Response (or a promise of one), or a URL string (fetched; streaming where the browser can). */
export async function loadTaxcalc(source) {
  let instance;
  if (source instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(source, {});
  } else if (typeof source === "string" || (typeof Response !== "undefined" && (source instanceof Response || source instanceof Promise))) {
    const resp = typeof source === "string" ? fetch(source) : source;
    ({ instance } = await WebAssembly.instantiateStreaming(resp, {}));
  } else {
    ({ instance } = await WebAssembly.instantiate(source, {}));
  }
  return new Taxcalc(instance.exports);
}

class Taxcalc {
  constructor(x) {
    if (x.abi_version() !== ABI_VERSION) {
      throw new Error(`taxcalc.wasm has ABI ${x.abi_version()}; this wrapper reads ${ABI_VERSION}`);
    }
    this.x = x;
    this.pops = new WeakMap();
  }

  // --- memory -----------------------------------------------------------------------------------------------------
  // A view must be made after any call that can grow the memory, so none is kept.
  _f64(ptr, n) { return new Float64Array(this.x.memory.buffer, ptr, n); }
  _put(arr) {      // copy a typed array into linear memory; returns [ptr, bytes]
    const bytes = arr.byteLength, ptr = this.x.alloc(bytes);
    new Uint8Array(this.x.memory.buffer, ptr, bytes).set(new Uint8Array(arr.buffer, arr.byteOffset, bytes));
    return [ptr, bytes];
  }
  _error() {
    return new TextDecoder().decode(new Uint8Array(this.x.memory.buffer, this.x.last_error_ptr(), this.x.last_error_len()));
  }

  // --- systems ----------------------------------------------------------------------------------------------------

  /** As kernel.js prepareSystem; the wasm side is built the first time a mode is used. */
  prepareSystem(system, foodExcise) {
    const r = system.capital_gains_rate;
    if (r !== CG_ORDINARY && !isNum(r)) {
      throw new Error(`system ${system.name}: capital_gains_rate must be a percent or "${CG_ORDINARY}", got ${JSON.stringify(r)}`);
    }
    const cgRate = r === CG_ORDINARY ? null : r / 100;
    const fe = foodExcise[String(system.credit_year)];
    if (!fe) throw new Error(`no food/excise table for credit year ${system.credit_year}`);
    const statuses = CSV_STATUS.map((csv, code) => {
      const rows = system.brackets[csv];
      const floors = rows.map((row) => row[0]);
      const rates = rows.map((row) => row[1] / 100);
      const cum = [0];
      let acc = 0;       // np.cumsum(widths * rates[:-1]): sequential, same order
      for (let i = 1; i < floors.length; i++) {
        acc += (floors[i] - floors[i - 1]) * rates[i - 1];
        cum.push(acc);
      }
      return { floors, rates, cum, sd: system.standard_deduction[csv], joint: code !== 0, mfj: code === MFJ };
    });
    return new PreparedSystem(this, { cgRate, statuses, pe: system.personal_exemption, fe, creditYear: system.credit_year });
  }

  _buildSystem(spec, mode) {
    const { cgRate, statuses, pe, fe } = spec, c = fe.cdcc;
    const b = [pe, cgRate === null ? 0 : 1, cgRate === null ? 0 : cgRate, 0, statuses.length];
    for (const s of statuses) b.push(s.floors.length, ...s.floors, ...s.rates, ...s.cum, s.sd, +s.joint, +s.mfj);
    const food = (t) => [t.length, ...t.map((row) => row[0] * fe.income_threshold_factor), ...t.map((row) => row[1]), 0];
    b.push(...food(fe.single), ...food(fe.joint), fe.amount_pct);
    const model = mode === "model";
    const donors = (k) => model ? [c.donors[k].x.length, ...c.donors[k].x, ...c.donors[k].p] : [1, Infinity, 1];
    const pay = mode === "paid" ? [0, 1] : [c.pay.edges.length, ...c.pay.edges, ...c.pay.rates];
    b.push(0, model ? c.caps[0] : Infinity, model ? c.caps[1] : Infinity,
      c.percent.length, ...c.percent.map((p) => p[0]), ...c.percent.map((p) => p[1]), c.percent_above,
      ...pay, ...donors("1"), ...donors("2"),
      50, 30000, 0.20);   // credits.hi_renters: $50 per exemption under $30,000 AGI, times the 0.20 take-up
    const arr = Float64Array.from(b), [ptr, bytes] = this._put(arr);
    const h = this.x.system_new(ptr, arr.length);
    this.x.dealloc(ptr, bytes);
    if (h === 0) throw new Error(`taxcalc.wasm: ${this._error()}`);
    return h;
  }

  // --- populations ------------------------------------------------------------------------------------------------

  /** The population's fixed columns, kept in wasm memory (cached per pop object). */
  _pop(pop) {
    let h = this.pops.get(pop);
    if (h) return h;
    const { fs, deps, rent_ex: rent } = pop.arrays;
    const cols = [fs, deps, rent].map((a) => a && this._put(Uint8Array.from(a)));
    h = this.x.pop_new(pop.n, cols[0][0], cols[1][0], rent ? cols[2][0] : 0);
    for (const c of cols) if (c) this.x.dealloc(c[0], c[1]);
    if (h <= 0) throw new Error(`taxcalc.wasm: ${this._error()}`);
    this.pops.set(pop, h);
    return h;
  }

  /** The wasm call: per-unit before/credits/net/child-care for the n units of population handle `ph`. Optional
   * `children` / `earned` columns (null: children = dependents, no earned-income limit). */
  _run(sysHandle, ph, n, agi, item, cg, children, earned, full = true) {
    const f64 = (a) => (a instanceof Float64Array ? a : Float64Array.from(a));
    const x = this.x, inputs = [agi, item, cg, children, earned].map((a) => a && this._put(f64(a)));
    const outBytes = 4 * n * 8, out = x.alloc(outBytes);
    const slowN = x.unit_tax(sysHandle, ph, inputs[0][0], inputs[1][0], inputs[2][0], inputs[3] ? inputs[3][0] : 0,
      inputs[4] ? inputs[4][0] : 0, out);
    let res = null, slow = [];
    if (slowN >= 0) {
      const o = this._f64(out, 4 * n);
      res = full ? { before: o.slice(0, n), credits: o.slice(n, 2 * n), net: o.slice(2 * n, 3 * n), childCare: o.slice(3 * n) }
        : { net: o.slice(2 * n, 3 * n) };
      slow = Array.from(new BigInt64Array(x.memory.buffer, x.slow_ptr(), slowN), Number);
    }
    const err = slowN < 0 ? this._error() : null;
    for (const a of inputs) if (a) x.dealloc(a[0], a[1]);
    x.dealloc(out, outBytes);
    if (err !== null) throw new Error(`taxcalc.wasm: ${err}`);
    // Rows with a non-finite income or tax: the Rust kernel leaves their credits to the caller (the Python glue runs
    // its scalar method there). kernel.js computes credits on such rows from the same formulas, and the result can be
    // finite (income -Infinity). Here they are NaN, so a wrong number cannot pass for a right one; the population
    // decoder's own test asserts every unit's income is finite, so this is for the household calculator's input only.
    for (const i of slow) { if (full) res.credits[i] = NaN; res.net[i] = NaN; }
    res.slow = slow;
    return res;
  }

  /** Net tax for every unit (a Float64Array), as kernel.js unitNetTaxes. `care`: the population's care_exp_<year>. */
  unitNetTaxes(pop, sys, agi, item, cg, care) {
    return this._run(sys._handle("precomputed"), this._pop(pop), pop.n, agi, item, cg, null, care, false).net;
  }

  /** Per unit { before, credits, net, childCare, slow } for a population, as unitNetTaxes. */
  unitTaxes(pop, sys, agi, item, cg, care) {
    return this._run(sys._handle("precomputed"), this._pop(pop), pop.n, agi, item, cg, null, care);
  }

  /** Tax on one unit, as kernel.js unitTax: { before, credits, net }. */
  unitTax(sys, fs, deps, agi, itemized, cgShare, care = 0, paid = false, rentEx = null) {
    return this._one(sys._handle(paid ? "paid" : "precomputed"), fs, deps, agi, itemized, cgShare, null, care, rentEx);
  }

  _one(handle, fs, deps, agi, itemized, cgShare, children, earned, rentEx) {
    if (!(Number.isInteger(fs) && fs >= 0 && fs < 4)) throw new Error(`filing status code ${fs}`);
    if (!(Number.isInteger(deps) && deps >= 0 && deps <= 255)) throw new Error(`dependents ${deps}: taxcalc.wasm takes 0 to 255`);
    if (rentEx !== null && !(Number.isInteger(rentEx) && rentEx >= 0 && rentEx <= 255)) throw new Error(`renter exemptions ${rentEx}`);
    const one = { n: 1, arrays: { fs: [fs], deps: [deps], ...(rentEx === null ? {} : { rent_ex: [rentEx] }) } };
    const cols = [one.arrays.fs, one.arrays.deps, one.arrays.rent_ex].map((a) => a && this._put(Uint8Array.from(a)));
    const ph = this.x.pop_new(1, cols[0][0], cols[1][0], rentEx === null ? 0 : cols[2][0]);
    for (const c of cols) if (c) this.x.dealloc(c[0], c[1]);
    try {
      const r = this._run(handle, ph, 1, [agi], [itemized], [cgShare], children === null ? null : [children],
        earned === null ? null : [earned]);
      return { before: r.before[0], credits: r.credits[0], net: r.net[0] };
    } finally {
      this.x.pop_free(ph);
    }
  }

  /** The household calculator, as kernel.js householdTax. */
  householdTax(system, foodExcise, { fs, agi, dependents = 0, itemized = 0, cgShare = 0,
    careChildren = dependents, careSpending = null, careEarned = Infinity }) {
    const sys = this.prepareSystem(system, foodExcise);
    try {
      const code = typeof fs === "number" ? fs : STATUSES.indexOf(fs);
      if (careSpending !== null) {
        // the household's own expenses: min(spending, dollar limit, earned income limit) (hi_cdcc.cdcc_credit)
        const caps = sys.spec.fe.cdcc.caps;
        const cap = careChildren >= 2 ? caps[1] : caps[0];
        const care = careChildren === 0 ? 0 : Math.max(0, Math.min(careSpending, cap, careEarned));
        return this._one(sys._handle("paid"), code, dependents, agi, itemized, cgShare, null, care, null);
      }
      return this._one(sys._handle("model"), code, dependents, agi, itemized, cgShare, careChildren, null, null);
    } finally {
      sys.free();
    }
  }
}

class PreparedSystem {
  constructor(tc, spec) {
    this.tc = tc;
    this.spec = spec;
    this.cgRate = spec.cgRate;
    this.pe = spec.pe;
    this.creditYear = spec.creditYear;
    this.handles = {};
  }
  _handle(mode) {
    return this.handles[mode] ??= this.tc._buildSystem(this.spec, mode);
  }
  free() {
    for (const h of Object.values(this.handles)) this.tc.x.system_free(h);
    this.handles = {};
  }
}
