//! The Hawaii tax kernel and the simulator's scoring as a WebAssembly module with a plain C ABI (no wasm-bindgen).
//!
//! The tax arithmetic is `units_rs/rust/taxcalc_core.rs` and the behavioural response is
//! `units_rs/rust/response_core.rs`, both included by path, unchanged (the same code the Python model's Rust engine
//! runs). `score.rs` adds what only the site does (the revenue and distribution totals, the phase-in of the migration
//! response over the scored years) on top of them. JS (`site/assets/simulator/taxcalc.js`) allocates in linear memory
//! with `alloc`, writes typed arrays into it, and calls:
//!
//!   system_new(ptr, len) -> handle   a tax system as one flat f64 buffer (layout below); 0 on error. One handle holds
//!                                    the system in three care "modes" (below)
//!   pop_new(n, fs, deps, rent) -> h  the fixed columns of a population (u8 each; `rent` may be 0): filing-status
//!                                    code, dependents, renters-credit exemptions
//!   unit_tax(sys, mode, pop, agi, item, cg, children, earned, out) -> i32
//!                                    per unit; `out` holds 4n f64: before credits, credits, net, child care.
//!                                    `children` and `earned` are f64 columns or 0. Returns the number of "slow" rows
//!                                    (non-finite income or tax; their credits are 0 here, see `slow_ptr`), or -1 on
//!                                    error.
//!   household_tax(...)               one household, with the care credit on its own spending or the expected one
//!   score_year(...), behave_units(...), distribution(...)   see `score.rs`
//!   last_error_ptr / last_error_len  the message after any failure
//!
//! Care modes. The Rust kernel computes a unit's care-credit expenses from its children and earned income. The site's
//! population has neither column but each unit's expected expenses, precomputed (`care_exp_<year>`, which already
//! applies the earned-income limit). Mode 1 ("precomputed") has unlimited caps and a one-point donor table of
//! probability 1, so Rust's `pay * (1 * min(min(inf, inf), earned))` is `pay * care_exp` to the bit, with `care_exp`
//! passed as `earned`. Mode 2 ("paid", a household's own spending) is the same with the probability of paying fixed
//! at 1. Mode 0 ("model") is Rust's own expectation from the donor tables.
//!
//! Layout of the system buffer (every count is an f64 holding an integer; rates are percents as the site's systems
//! have them and ceilings are as the table gives them: the arithmetic of `prepareSystem` is done here):
//!   personal_exemption, cap_present (0/1), cap_percent, n_statuses,
//!   per status: nb, floors[nb], rate_percents[nb], sd, joint_table (0/1), mfj (0/1)
//!   food single: nc, ceilings[nc], amounts[nc];  food joint: the same;  threshold_factor, amount_pct
//!   care: cap0, cap1, npc, pct_ceilings[npc], pct_values[npc], pct_above, npe, pay_edges[npe], pay_rates[npe + 1],
//!         nd1, x1[nd1], p1[nd1], nd2, x2[nd2], p2[nd2]
//! The statute capital-gains alternative tax (`cg_alt_tax = "statute"`) is the only mode here: it is the site's.
//! The renters credit's $50, $30,000 and 0.20 are constants below (`credits.hi_renters`).

#![allow(dead_code)]

use std::cell::RefCell;

#[path = "../../units_rs/rust/taxcalc_core.rs"]
pub mod taxcalc_core;
#[path = "../../units_rs/rust/response_core.rs"]
pub mod response_core;
mod score;
use taxcalc_core as tax;
use tax::{Care, FoodTable, Renters, Scenario, Status, System, Units};

/// credits.hi_renters: $50 per exemption under $30,000 AGI, times the 0.20 take-up.
const RENTERS: Renters = Renters { per_exemption: 50.0, income_limit: 30_000.0, takeup: 0.20 };

/// Bump when an export's signature or the system layout changes (the JS wrapper checks it).
pub const ABI_VERSION: u32 = 3;

pub(crate) struct Pop {
    pub status: Vec<i64>,
    pub deps: Vec<i64>,
    pub no_nan: Vec<bool>,
    pub num_exemptions: Vec<f64>,
    pub renter_ex: Vec<f64>,
}

/// One system in the three care modes (see the module doc).
pub(crate) struct SysSet {
    pub model: System,
    pub precomputed: System,
    pub paid: System,
}

impl SysSet {
    fn mode(&self, m: i32) -> Result<&System, String> {
        match m {
            0 => Ok(&self.model),
            1 => Ok(&self.precomputed),
            2 => Ok(&self.paid),
            _ => Err(format!("care mode {m}")),
        }
    }
}

#[derive(Default)]
pub(crate) struct State {
    pub systems: Vec<Option<SysSet>>,
    pub pops: Vec<Option<Pop>>,
    pub error: String,
    pub slow: Vec<i64>,
}

impl State {
    pub fn sys(&self, h: i32) -> Result<&SysSet, String> {
        match self.systems.get((h - 1).max(0) as usize) {
            Some(Some(s)) if h > 0 => Ok(s),
            _ => Err("no such system handle".into()),
        }
    }
    pub fn pop(&self, h: i32) -> Result<&Pop, String> {
        match self.pops.get((h - 1).max(0) as usize) {
            Some(Some(p)) if h > 0 => Ok(p),
            _ => Err("no such population handle".into()),
        }
    }
}

thread_local! { static STATE: RefCell<State> = RefCell::new(State::default()); }

pub(crate) fn fail<T>(msg: impl Into<String>, ret: T) -> T {
    STATE.with(|s| s.borrow_mut().error = msg.into());
    ret
}

/// Run `f` on the state; an `Err` becomes the last error and -1.
pub(crate) fn run(f: impl FnOnce(&State) -> Result<i32, String>) -> i32 {
    match STATE.with(|s| f(&s.borrow())) {
        Ok(v) => v,
        Err(e) => fail(e, -1),
    }
}

struct Reader<'a> {
    f: &'a [f64],
    at: usize,
}

impl<'a> Reader<'a> {
    fn one(&mut self) -> Result<f64, String> {
        let v = *self.f.get(self.at).ok_or("system buffer ends early")?;
        self.at += 1;
        Ok(v)
    }
    fn len(&mut self) -> Result<usize, String> {
        let v = self.one()?;
        if !(v >= 0.0 && v.fract() == 0.0 && v <= (self.f.len() - self.at) as f64) {
            return Err(format!("bad length {v} in the system buffer"));
        }
        Ok(v as usize)
    }
    fn flag(&mut self) -> Result<bool, String> {
        match self.one()? {
            0.0 => Ok(false),
            1.0 => Ok(true),
            v => Err(format!("bad flag {v} in the system buffer")),
        }
    }
    fn vec(&mut self, n: usize) -> Result<Vec<f64>, String> {
        let s = self.f.get(self.at..self.at + n).ok_or("system buffer ends early")?;
        self.at += n;
        Ok(s.to_vec())
    }
    fn table(&mut self) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = self.len()?;
        Ok((self.vec(n)?, self.vec(n)?))
    }
    /// A food/excise table as the buffer has it: ceilings and amounts, one each per row.
    fn food(&mut self) -> Result<(Vec<f64>, Vec<f64>), String> {
        self.table()
    }
}

/// `prepareSystem`: the bracket schedules (decimal rates, the tax owed at each floor as `np.cumsum(widths *
/// rates[:-1])`, sequential), the alternative rate and its floor per schedule, the food/excise ceilings scaled by the
/// year's threshold factor with the zero amount past the last, the care credit tables in the requested mode.
fn parse_system(f: &[f64], mode: i32) -> Result<System, String> {
    let mut r = Reader { f, at: 0 };
    let personal_exemption = r.one()?;
    let cap_present = r.flag()?;
    let cap_pct = r.one()?;
    let cap = if cap_present { Some(cap_pct / 100.0) } else { None };
    let ns = r.len()?;
    let mut statuses = Vec::with_capacity(ns);
    for _ in 0..ns {
        let nb = r.len()?;
        if nb == 0 {
            return Err("a bracket schedule needs a bracket".into());
        }
        let (floors, pcts) = (r.vec(nb)?, r.vec(nb)?);
        let rates: Vec<f64> = pcts.iter().map(|p| p / 100.0).collect();
        let mut cum = vec![0.0];
        let mut acc = 0.0f64;
        for i in 1..nb {
            acc += (floors[i] - floors[i - 1]) * rates[i - 1];
            cum.push(acc);
        }
        let sd = r.one()?;
        let joint_table = r.flag()?;
        let mfj = r.flag()?;
        let cap_floor = Status::cap_floor(&floors, &rates, cap);
        statuses.push(Status { floors, rates, cum, sd, joint_table, mfj, cap_floor });
    }
    let single = r.food()?;
    let joint = r.food()?;
    let factor = r.one()?;
    let food_amount_pct = r.one()?;
    let scale = |(c, a): (Vec<f64>, Vec<f64>)| {
        let mut amounts = a;
        amounts.push(0.0);
        FoodTable { ceilings: c.iter().map(|x| x * factor).collect(), amounts }
    };
    let (food_single, food_joint) = (scale(single), scale(joint));
    let (cap0, cap1) = (r.one()?, r.one()?);
    let npc = r.len()?;
    let pct_ceilings = r.vec(npc)?;
    let mut pct_values = r.vec(npc)?;
    pct_values.push(r.one()?);
    let npe = r.len()?;
    let pay_edges = r.vec(npe)?;
    let pay_rates = r.vec(npe + 1)?;
    let donors1 = r.table()?;
    let donors2 = r.table()?;
    if r.at != f.len() {
        return Err(format!("system buffer has {} trailing values", f.len() - r.at));
    }
    let model = mode == 0;
    let care = Care {
        scenario: Scenario::Current,
        cap0: if model { cap0 } else { f64::INFINITY },
        cap1: if model { cap1 } else { f64::INFINITY },
        pct_ceilings,
        pct_values,
        pay_edges: if mode == 2 { vec![] } else { pay_edges },
        pay_rates: if mode == 2 { vec![1.0] } else { pay_rates },
        donors1: if model { donors1 } else { (vec![f64::INFINITY], vec![1.0]) },
        donors2: if model { donors2 } else { (vec![f64::INFINITY], vec![1.0]) },
    };
    Ok(System {
        personal_exemption,
        statute: true,
        cap,
        stacked_rate: 0.0,
        statuses,
        food_single,
        food_joint,
        food_amount_pct,
        care,
        renters: RENTERS,
    })
}

fn put<T>(v: &mut Vec<Option<T>>, x: T) -> i32 {
    match v.iter().position(Option::is_none) {
        Some(i) => {
            v[i] = Some(x);
            i as i32 + 1
        }
        None => {
            v.push(Some(x));
            v.len() as i32
        }
    }
}

pub(crate) unsafe fn f64s<'a>(p: *const f64, n: usize) -> &'a [f64] {
    std::slice::from_raw_parts(p, n)
}

// --- memory -----------------------------------------------------------------------------------------------------

/// `n` bytes of 8-aligned linear memory for JS to fill.
#[no_mangle]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    let mut v = vec![0u64; n.div_ceil(8).max(1)];
    let p = v.as_mut_ptr() as *mut u8;
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` and `n` must be a pointer from `alloc(n)` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn dealloc(p: *mut u8, n: usize) {
    let words = n.div_ceil(8).max(1);
    drop(Vec::from_raw_parts(p as *mut u64, words, words));
}

#[no_mangle]
pub extern "C" fn abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn last_error_ptr() -> *const u8 {
    STATE.with(|s| s.borrow().error.as_ptr())
}

#[no_mangle]
pub extern "C" fn last_error_len() -> usize {
    STATE.with(|s| s.borrow().error.len())
}

// --- systems and populations --------------------------------------------------------------------------------------

/// # Safety
/// `p` points at `len` f64 values in linear memory.
#[no_mangle]
pub unsafe extern "C" fn system_new(p: *const f64, len: usize) -> i32 {
    let f = f64s(p, len);
    match (parse_system(f, 0), parse_system(f, 1), parse_system(f, 2)) {
        (Ok(model), Ok(precomputed), Ok(paid)) => {
            STATE.with(|st| put(&mut st.borrow_mut().systems, SysSet { model, precomputed, paid }))
        }
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => fail(e, 0),
    }
}

#[no_mangle]
pub extern "C" fn system_free(h: i32) {
    STATE.with(|s| {
        if let Some(x) = s.borrow_mut().systems.get_mut((h - 1).max(0) as usize) {
            *x = None;
        }
    });
}

/// # Safety
/// `fs`, `deps` (and `aged`, `rent`, unless 0) point at `n` bytes. `aged`: the unit's filers 65 or over (0 to 2), each
/// one more exemption (HRS 235-54(a)); 0 counts none. A population without `rent` counts the exemptions.
#[no_mangle]
pub unsafe extern "C" fn pop_new(n: usize, fs: *const u8, deps: *const u8, aged: *const u8, rent: *const u8) -> i32 {
    let fs = std::slice::from_raw_parts(fs, n);
    let deps = std::slice::from_raw_parts(deps, n);
    let aged = if aged.is_null() { None } else { Some(std::slice::from_raw_parts(aged, n)) };
    // exemptions: the filer, the spouse on a joint return (frame code 1), the dependents, one more per filer 65 or over
    let num_exemptions: Vec<f64> = (0..n)
        .map(|i| (1 + (fs[i] == 1) as i64 + deps[i] as i64 + aged.map_or(0, |a| a[i] as i64)) as f64)
        .collect();
    let renter_ex = if rent.is_null() {
        num_exemptions.clone()
    } else {
        std::slice::from_raw_parts(rent, n).iter().map(|&b| b as f64).collect()
    };
    let pop = Pop {
        status: fs.iter().map(|&b| b as i64).collect(),
        deps: deps.iter().map(|&b| b as i64).collect(),
        no_nan: vec![false; n],
        num_exemptions,
        renter_ex,
    };
    STATE.with(|st| put(&mut st.borrow_mut().pops, pop))
}

#[no_mangle]
pub extern "C" fn pop_free(h: i32) {
    STATE.with(|s| {
        if let Some(x) = s.borrow_mut().pops.get_mut((h - 1).max(0) as usize) {
            *x = None;
        }
    });
}

// --- the kernel ---------------------------------------------------------------------------------------------------

/// # Safety
/// `agi`, `item`, `cg` point at n f64 values (n = the population's size); `children`, `earned` at n f64 or 0;
/// `out` at 4n f64.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn unit_tax(
    sys: i32,
    mode: i32,
    pop: i32,
    agi: *const f64,
    item: *const f64,
    cg: *const f64,
    children: *const f64,
    earned: *const f64,
    out: *mut f64,
) -> i32 {
    let mut slow = Vec::new();
    let r = run(|st| {
        let s = st.sys(sys)?.mode(mode)?;
        let p = st.pop(pop)?;
        let n = p.status.len();
        let opt = |q: *const f64| if q.is_null() { None } else { Some(f64s(q, n)) };
        let u = Units {
            incomes: f64s(agi, n),
            status: &p.status,
            deps: &p.deps,
            nan_dep: &p.no_nan,
            nan_exemp: &p.no_nan,
            num_exemptions: &p.num_exemptions,
            itemized: Some(f64s(item, n)),
            cg_share: f64s(cg, n),
            care_children: opt(children),
            care_earned: opt(earned),
            renter_ex: &p.renter_ex,
        };
        let l = tax::unit_liabilities(&u, s)?;
        let o = std::slice::from_raw_parts_mut(out, 4 * n);
        for i in 0..n {
            o[i] = l.before_credits[i];
            o[n + i] = l.credits[i];
            o[2 * n + i] = l.before_credits[i] - l.credits[i];
            o[3 * n + i] = l.child_care[i];
        }
        slow = l.slow;
        Ok(slow.len() as i32)
    });
    if r >= 0 {
        STATE.with(|s| s.borrow_mut().slow = slow);
    }
    r
}

/// The row indices (i64) of the last call's slow rows: as many as `unit_tax` returned.
#[no_mangle]
pub extern "C" fn slow_ptr() -> *const i64 {
    STATE.with(|s| s.borrow().slow.as_ptr())
}

/// One household (the calculators' `householdTax`). `fs` is the frame code (0 single, 1 joint, 2 head of household,
/// 3 separate), `deps` 0 to 255. `spending` is NaN for "no figure": the credit then counts the expected expenses of
/// similar families with `care_children` children under 13 (mode 0). Otherwise the household's own spending, counted
/// as `min(spending, dollar limit for the children, earned_limit)` and 0 with no such children, at probability 1
/// (`hi_cdcc.cdcc_credit`, mode 2). `out`: before credits, credits, net; credits and net are NaN when the income or
/// tax is not finite, as the Rust kernel leaves those rows to its caller, so a wrong number cannot pass for a right
/// one. Returns 0, or -1 on error.
///
/// # Safety
/// `out` points at 3 f64.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn household_tax(
    sys: i32,
    fs: i32,
    deps: i32,
    agi: f64,
    item: f64,
    cg: f64,
    care_children: f64,
    spending: f64,
    earned_limit: f64,
    out: *mut f64,
) -> i32 {
    run(|st| {
        let set = st.sys(sys)?;
        if !(0..4).contains(&fs) {
            return Err(format!("filing status code {fs}"));
        }
        if !(0..=255).contains(&deps) {
            return Err(format!("dependents {deps}: taxcalc.wasm takes 0 to 255"));
        }
        let paid = !spending.is_nan();
        let (s, children, earned) = if paid {
            let cap = if care_children >= 2.0 { set.model.care.cap1 } else { set.model.care.cap0 };
            let m = spending.min(cap).min(earned_limit);
            let care = if care_children == 0.0 { 0.0 } else if m > 0.0 { m } else { 0.0 };
            (&set.paid, None, Some(care))
        } else {
            (&set.model, Some(care_children), None)
        };
        let exemptions = (1 + (fs == 1) as i64 + deps as i64) as f64;
        let (status, dp, nan) = ([fs as i64], [deps as i64], [false]);
        let (nex, cg_share) = ([exemptions], [cg]);
        let (inc, itemized) = ([agi], [item]);
        let (ch, er) = (children.map(|c| [c]), earned.map(|e| [e]));
        let u = Units {
            incomes: &inc,
            status: &status,
            deps: &dp,
            nan_dep: &nan,
            nan_exemp: &nan,
            num_exemptions: &nex,
            itemized: Some(&itemized),
            cg_share: &cg_share,
            care_children: ch.as_ref().map(|a| &a[..]),
            care_earned: er.as_ref().map(|a| &a[..]),
            renter_ex: &nex,
        };
        let l = tax::unit_liabilities(&u, s)?;
        let o = std::slice::from_raw_parts_mut(out, 3);
        o[0] = l.before_credits[0];
        if l.slow.is_empty() {
            o[1] = l.credits[0];
            o[2] = l.before_credits[0] - l.credits[0];
        } else {
            o[1] = f64::NAN;
            o[2] = f64::NAN;
        }
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-status system: 10% to 10,000, 20% above; the alternative rate 7.25%.
    pub(crate) fn tiny_buffer(cap: Option<f64>) -> Vec<f64> {
        let mut b = vec![1000.0, cap.is_some() as u8 as f64, cap.unwrap_or(0.0), 1.0];
        b.extend([2.0, 0.0, 10_000.0, 10.0, 20.0, 2000.0, 0.0, 0.0]); // status 0
        b.extend([1.0, 20_000.0, 100.0]); // food single: under 20,000: 100
        b.extend([1.0, 30_000.0, 150.0]); // food joint
        b.extend([0.5, 0.25]); // threshold factor, amount pct
        b.extend([5000.0, 10_000.0, 1.0, 50_000.0, 0.2, 0.1]); // caps, percent ceilings, values, above
        b.extend([0.0, 1.0]); // pay: no edges, rate 1
        b.extend([1.0, 3000.0, 1.0, 1.0, 6000.0, 1.0]); // donors for one and two children
        b
    }

    #[test]
    fn prepare_system_arithmetic() {
        let s = parse_system(&tiny_buffer(Some(7.25)), 0).unwrap();
        let st = &s.statuses[0];
        assert_eq!(st.rates, vec![0.1, 0.2]);
        assert_eq!(st.cum, vec![0.0, 10_000.0 * 0.1]);
        assert_eq!(s.cap, Some(7.25 / 100.0));
        assert_eq!(st.cap_floor, 0.0); // the first bracket's 10% already reaches 7.25%
        assert_eq!(s.food_amount_pct, 0.25);
        assert_eq!(s.food_single.ceilings, vec![10_000.0]); // 20,000 x 0.5
        assert_eq!(s.food_single.amounts, vec![100.0, 0.0]);
        assert!(parse_system(&tiny_buffer(None), 0).unwrap().statuses[0].cap_floor.is_infinite());
    }

    #[test]
    fn paid_and_precomputed_modes() {
        let p = parse_system(&tiny_buffer(None), 1).unwrap();
        assert!(p.care.cap0.is_infinite() && p.care.donors1 == (vec![f64::INFINITY], vec![1.0]));
        let d = parse_system(&tiny_buffer(None), 2).unwrap();
        assert_eq!((d.care.pay_edges.len(), d.care.pay_rates.clone()), (0, vec![1.0]));
        assert!(parse_system(&tiny_buffer(None)[1..], 0).is_err());
    }
}
