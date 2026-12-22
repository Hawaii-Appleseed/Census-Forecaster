//! The tax kernel of `units_rs/rust/taxcalc_core.rs` as a WebAssembly module with a plain C ABI (no wasm-bindgen).
//!
//! The arithmetic is `taxcalc_core.rs`, included by path, unchanged; this file only moves data across the boundary.
//! JS (`js/taxcalc.mjs`) allocates in linear memory with `alloc`, writes typed arrays into it, and calls:
//!
//!   system_new(ptr, len) -> handle   a tax system as one flat f64 buffer (layout below); 0 on error
//!   pop_new(n, fs, deps, rent) -> h  the fixed columns of a population (u8 each; `rent` may be 0): filing-status
//!                                    code, dependents, renters-credit exemptions
//!   unit_tax(sys, pop, agi, item, cg, children, earned, out) -> i32
//!                                    per unit; `out` holds 4n f64: before credits, credits, net, child care. `children` and
//!                                    `earned` are f64 columns or 0. Returns the number of "slow" rows (non-finite
//!                                    income or tax; their credits are 0 here, see `slow_ptr`), or -1 on error.
//!   last_error_ptr / last_error_len  the message after any failure
//!
//! Layout of the system buffer (every count is an f64 holding an integer):
//!   personal_exemption, cap_present (0/1), cap, stacked_rate, n_statuses,
//!   per status: nb, floors[nb], rates[nb], cum[nb], sd, joint_table (0/1), mfj (0/1)
//!   food single: nc, ceilings[nc], amounts[nc + 1];  food joint: the same;  food amount_pct
//!   care: scenario (0 current, 1 hb2306, 2 sb3125), cap0, cap1, npc, pct_ceilings[npc], pct_values[npc + 1],
//!         npe, pay_edges[npe], pay_rates[npe + 1], nd1, x1[nd1], p1[nd1], nd2, x2[nd2], p2[nd2]
//!   renters: per_exemption, income_limit, takeup
//! The statute capital-gains alternative tax (`cg_alt_tax = "statute"`) is the only mode here: it is the site's.

use std::cell::RefCell;

#[path = "../../units_rs/rust/taxcalc_core.rs"]
mod tax;
use tax::{Care, FoodTable, Renters, Scenario, Status, System, Units};

/// Bump when an export's signature or the system layout changes (the JS wrapper checks it).
pub const ABI_VERSION: u32 = 1;

struct Pop {
    status: Vec<i64>,
    deps: Vec<i64>,
    no_nan: Vec<bool>,
    num_exemptions: Vec<f64>,
    renter_ex: Vec<f64>,
}

#[derive(Default)]
struct State {
    systems: Vec<Option<System>>,
    pops: Vec<Option<Pop>>,
    error: String,
    slow: Vec<i64>,
}

thread_local! { static STATE: RefCell<State> = RefCell::new(State::default()); }

fn fail<T>(msg: impl Into<String>, ret: T) -> T {
    STATE.with(|s| s.borrow_mut().error = msg.into());
    ret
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
    fn food(&mut self) -> Result<FoodTable, String> {
        let n = self.len()?;
        Ok(FoodTable { ceilings: self.vec(n)?, amounts: self.vec(n + 1)? })
    }
}

fn parse_system(f: &[f64]) -> Result<System, String> {
    let mut r = Reader { f, at: 0 };
    let personal_exemption = r.one()?;
    let cap_present = r.flag()?;
    let cap_v = r.one()?;
    let cap = if cap_present { Some(cap_v) } else { None };
    let stacked_rate = r.one()?;
    let ns = r.len()?;
    let mut statuses = Vec::with_capacity(ns);
    for _ in 0..ns {
        let nb = r.len()?;
        if nb == 0 {
            return Err("a bracket schedule needs a bracket".into());
        }
        let (floors, rates, cum) = (r.vec(nb)?, r.vec(nb)?, r.vec(nb)?);
        let sd = r.one()?;
        let joint_table = r.flag()?;
        let mfj = r.flag()?;
        let cap_floor = Status::cap_floor(&floors, &rates, cap);
        statuses.push(Status { floors, rates, cum, sd, joint_table, mfj, cap_floor });
    }
    let food_single = r.food()?;
    let food_joint = r.food()?;
    let food_amount_pct = r.one()?;
    let scenario = match r.one()? {
        0.0 => Scenario::Current,
        1.0 => Scenario::Hb2306,
        2.0 => Scenario::Sb3125,
        v => return Err(format!("care scenario {v}")),
    };
    let (cap0, cap1) = (r.one()?, r.one()?);
    let npc = r.len()?;
    let pct_ceilings = r.vec(npc)?;
    let pct_values = r.vec(npc + 1)?;
    let npe = r.len()?;
    let pay_edges = r.vec(npe)?;
    let pay_rates = r.vec(npe + 1)?;
    let donors1 = r.table()?;
    let donors2 = r.table()?;
    let renters = Renters { per_exemption: r.one()?, income_limit: r.one()?, takeup: r.one()? };
    if r.at != f.len() {
        return Err(format!("system buffer has {} trailing values", f.len() - r.at));
    }
    let care = Care { scenario, cap0, cap1, pct_ceilings, pct_values, pay_edges, pay_rates, donors1, donors2 };
    Ok(System {
        personal_exemption,
        statute: true,
        cap,
        stacked_rate,
        statuses,
        food_single,
        food_joint,
        food_amount_pct,
        care,
        renters,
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

unsafe fn f64s<'a>(p: *const f64, n: usize) -> &'a [f64] {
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
    match parse_system(f64s(p, len)) {
        Ok(s) => STATE.with(|st| put(&mut st.borrow_mut().systems, s)),
        Err(e) => fail(e, 0),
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
/// `fs`, `deps` (and `rent`, unless 0) point at `n` bytes. A population without `rent` counts the exemptions.
#[no_mangle]
pub unsafe extern "C" fn pop_new(n: usize, fs: *const u8, deps: *const u8, rent: *const u8) -> i32 {
    let fs = std::slice::from_raw_parts(fs, n);
    let deps = std::slice::from_raw_parts(deps, n);
    // exemptions: the filer, the spouse on a joint return (frame code 1), the dependents (kernel.js exemptionCount)
    let num_exemptions: Vec<f64> = (0..n).map(|i| (1 + (fs[i] == 1) as i64 + deps[i] as i64) as f64).collect();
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
    pop: i32,
    agi: *const f64,
    item: *const f64,
    cg: *const f64,
    children: *const f64,
    earned: *const f64,
    out: *mut f64,
) -> i32 {
    STATE.with(|st| {
        let mut st = st.borrow_mut();
        let (Some(Some(s)), Some(Some(p))) =
            (st.systems.get((sys - 1).max(0) as usize), st.pops.get((pop - 1).max(0) as usize))
        else {
            st.error = "no such system or population handle".into();
            return -1;
        };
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
        match tax::unit_liabilities(&u, s) {
            Ok(l) => {
                let o = std::slice::from_raw_parts_mut(out, 4 * n);
                for i in 0..n {
                    o[i] = l.before_credits[i];
                    o[n + i] = l.credits[i];
                    o[2 * n + i] = l.before_credits[i] - l.credits[i];
                    o[3 * n + i] = l.child_care[i];
                }
                let k = l.slow.len() as i32;
                st.slow = l.slow;
                k
            }
            Err(e) => {
                st.error = e;
                -1
            }
        }
    })
}

/// The row indices (i64) of the last call's slow rows: as many as `unit_tax` returned.
#[no_mangle]
pub extern "C" fn slow_ptr() -> *const i64 {
    STATE.with(|s| s.borrow().slow.as_ptr())
}
