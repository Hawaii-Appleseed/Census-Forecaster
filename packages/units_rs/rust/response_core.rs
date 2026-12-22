//! The behavioural response behind `score_with_response` (`tax_modeler.scenarios.behavioral_response`): the
//! taxable-income response (ETI), migration, capital-gains realization and the PTE shift, on plain slices.
//!
//! Like `taxcalc_core.rs` this has no pyo3, numpy or rayon and compiles to WebAssembly. It is a sibling module of
//! `taxcalc_core` (`use super::taxcalc_core`), so a crate including one with `#[path]` includes both.
//!
//! The statute and the parameters stay in Python: the caller resolves the elasticities, the per-status migration
//! thresholds and losses, the PTE thresholds and the gains-rate caps into plain numbers (`ResponseParams`); this module
//! does the per-unit arithmetic in Python's operation order, with numpy's NaN rules (`np_max`/`np_min`), numpy's
//! scalar-power fast paths for the ETI exponent, and numpy's pairwise summation for the totals pandas takes with
//! `Series.sum()`, so every array and total is bit-identical to the Python functions.
//!
//! `powf` and `exp` are the platform libm's, as numpy's are except where numpy dispatches to its own SIMD kernels
//! (AVX512 on x86); parity is exact on arm64 and is checked on whatever CPU the tests run on.

use super::taxcalc_core::{np_max, np_min, ss_right, System};

/// `np.sum` of a contiguous float64 array: numpy's pairwise summation (blocks of 128, eight accumulators), started
/// from +0.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    0.0 + pairwise(a)
}

fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0f64;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// pandas `Series.sum()` (skipna): NaN counts as 0, then numpy's sum.
pub fn nansum(a: &[f64]) -> f64 {
    if a.iter().any(|x| x.is_nan()) {
        let v: Vec<f64> = a.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
        pairwise_sum(&v)
    } else {
        pairwise_sum(a)
    }
}

/// `array ** exponent` for a Python float exponent: numpy's fast paths (1, 2, 0.5, -1, 0), else libm `pow`.
#[inline]
pub fn np_pow_scalar(x: f64, e: f64) -> f64 {
    if e == 1.0 {
        x
    } else if e == 2.0 {
        x * x
    } else if e == 0.5 {
        x.sqrt()
    } else if e == -1.0 {
        1.0 / x
    } else if e == 0.0 {
        1.0
    } else {
        x.powf(e)
    }
}

/// `np.nan_to_num(x, nan=1.0)`.
#[inline]
fn nan_to_num_one(x: f64) -> f64 {
    if x.is_nan() {
        1.0
    } else if x == f64::INFINITY {
        f64::MAX
    } else if x == f64::NEG_INFINITY {
        f64::MIN
    } else {
        x
    }
}

/// The unit columns the response reads. `status` indexes `System::statuses`.
pub struct ResponseUnits<'a> {
    pub incomes: &'a [f64],
    pub status: &'a [i64],
    pub weights: &'a [f64],
    pub num_exemptions: &'a [f64],
    pub itemized: Option<&'a [f64]>,
    /// The raw `synthetic_cg_share` column (NaN kept), `None` when the frame has none.
    pub cg_share: Option<&'a [f64]>,
}

/// One filing status's migration response (`apply_migration_response`, once its phased rate change is positive).
#[derive(Clone, Copy, Debug)]
pub struct MigrationRule {
    /// `migration_elast x phased_pp`.
    pub realised_loss: f64,
    /// Full response at income at or above this: `max(1_000_000, scenario top-bracket floor)`.
    pub top_floor: f64,
    /// Half the response from here to `$1M` when this is below `$1M`: `max(scenario floor, baseline floor)`.
    pub lower_floor: Option<f64>,
    /// The `$1M` the upper tier ends at (`MIGRATION_FULL_TIER`).
    pub full_tier: f64,
}

/// `apply_realization_response`, once its no-op conditions have been ruled out.
#[derive(Clone, Copy, Debug)]
pub struct Realization {
    pub cap_baseline: Option<f64>,
    pub cap_scenario: Option<f64>,
    pub cg_beta: f64,
}

/// `estimate_pte_election_shift_M` for `pte_capture > 0`: per status code a `(threshold, differential)`, in the order
/// the Python dict iterates (the totals are added in that order).
#[derive(Clone, Debug)]
pub struct Pte {
    pub capture: f64,
    pub pass_through_share: f64,
    pub rules: Vec<(usize, f64, f64)>,
}

#[derive(Clone, Debug, Default)]
pub struct ResponseParams {
    /// `Some(eti)` when `eti > 0`.
    pub eti: Option<f64>,
    /// One rule (or `None`) per status code; `Some` of a vector when `migration_elast > 0`.
    pub migration: Option<Vec<Option<MigrationRule>>>,
    pub realization: Option<Realization>,
    pub pte: Option<Pte>,
    /// The `income >= x` cut for the diagnostics' top-bracket totals (`$1M`).
    pub top_cut: f64,
}

/// What `apply_behavioral_response` returns, as arrays and totals.
#[derive(Clone, Debug, Default)]
pub struct Responded {
    pub income: Vec<f64>,
    pub weight: Vec<f64>,
    /// Present when realization moved any unit; the whole column then replaces `synthetic_cg_share`.
    pub cg_share: Option<Vec<f64>>,
    pub eti_factor: Option<Vec<f64>>,
    pub eti_base_mtr: Option<Vec<f64>>,
    pub eti_scen_mtr: Option<Vec<f64>>,
    pub migration_factor: Option<Vec<f64>>,
    pub filers_top: f64,
    pub income_top_m: f64,
    pub pte_eligible_m: f64,
    pub pte_elected_m: f64,
    pub pte_loss_m: f64,
}

/// `_per_filer_marginal_rate`: the bracket rate at each unit's taxable income under `sys`, 0 where taxable income is
/// not positive.
pub fn marginal_rates(u: &ResponseUnits, sys: &System) -> Vec<f64> {
    let n = u.incomes.len();
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let s = &sys.statuses[u.status[i] as usize];
        let ded = match u.itemized {
            Some(v) => np_max(s.sd, v[i]),
            None => s.sd,
        };
        let exemption_amount = nan_to_num_one(u.num_exemptions[i]) * sys.personal_exemption;
        let taxable = np_max(0.0, u.incomes[i] - ded - exemption_amount);
        let last = s.floors.len() as isize - 1;
        let idx = (ss_right(&s.floors, taxable) as isize - 1).clamp(0, last) as usize;
        out[i] = if taxable <= 0.0 { 0.0 } else { s.rates[idx] };
    }
    out
}

pub fn apply_response(u: &ResponseUnits, baseline: &System, scenario: &System, p: &ResponseParams) -> Result<Responded, String> {
    let n = u.incomes.len();
    for len in [u.status.len(), u.weights.len(), u.num_exemptions.len()] {
        if len != n {
            return Err("column lengths differ".into());
        }
    }
    for o in [u.itemized, u.cg_share].into_iter().flatten() {
        if o.len() != n {
            return Err("column lengths differ".into());
        }
    }
    for sys in [baseline, scenario] {
        if let Some(&bad) = u.status.iter().find(|&&c| c < 0 || c as usize >= sys.statuses.len()) {
            return Err(format!("status code {bad} has no schedule"));
        }
    }

    let mut r = Responded::default();
    let mut income = u.incomes.to_vec();

    // ETI
    let mut scen_mtr: Option<Vec<f64>> = None;
    if let Some(eti) = p.eti {
        let base = marginal_rates(u, baseline);
        let scen = marginal_rates(u, scenario);
        let mut factor = vec![1.0f64; n];
        for i in 0..n {
            let rate_up = (scen[i] > base[i]) && (base[i] < 1.0) && (scen[i] < 1.0);
            if rate_up {
                factor[i] = np_pow_scalar((1.0 - scen[i]) / (1.0 - base[i]), eti);
            }
            income[i] *= factor[i];
        }
        r.eti_factor = Some(factor);
        scen_mtr = Some(scen.clone());
        r.eti_base_mtr = Some(base);
        r.eti_scen_mtr = Some(scen);
    }

    // migration
    let mut weight = u.weights.to_vec();
    if let Some(rules) = &p.migration {
        let mut factor = vec![1.0f64; n];
        for i in 0..n {
            let Some(rule) = rules.get(u.status[i] as usize).copied().flatten() else { continue };
            // the migration tiers read the income as it stands after ETI
            let y = income[i];
            if y >= rule.top_floor {
                factor[i] = np_max_py(0.0, 1.0 - rule.realised_loss);
            } else if let Some(lower) = rule.lower_floor {
                if y >= lower && y < rule.full_tier {
                    factor[i] = np_max_py(0.0, 1.0 - rule.realised_loss * 0.5);
                }
            }
            // top tier (income >= top_floor) is checked first: its range starts at or above the upper tier's end
        }
        for i in 0..n {
            if factor[i] != 1.0 {
                weight[i] *= factor[i];
            }
        }
        r.migration_factor = Some(factor);
    }

    // realization: the marginal rate is read on the frame before any response
    if let (Some(re), Some(share_in)) = (p.realization, u.cg_share) {
        let m1 = match &scen_mtr {
            Some(m) => m.clone(),
            None => marginal_rates(u, scenario),
        };
        let mut share = share_in.to_vec();
        let mut hit_any = false;
        for i in 0..n {
            let gr = |cap: Option<f64>| match cap {
                None => m1[i],
                Some(c) => np_min(m1[i], c),
            };
            let d = np_max(0.0, gr(re.cap_scenario) - gr(re.cap_baseline));
            if d > 0.0 && share[i] > 0.0 {
                let y = income[i];
                let g = y * share[i];
                let kept = g * (-re.cg_beta * d).exp();
                income[i] = y - (g - kept);
                share[i] = kept / income[i];
                hit_any = true;
            }
        }
        if hit_any {
            r.cg_share = Some(share);
        }
    }

    // PTE shift on the post-response income and weights
    if let Some(pte) = &p.pte {
        let mut excess_total = 0.0f64;
        let mut loss_total = 0.0f64;
        for &(code, threshold, differential) in &pte.rules {
            let mut terms: Vec<f64> = Vec::new();
            for i in 0..n {
                if u.status[i] as usize != code || !(income[i] > threshold) {
                    continue;
                }
                // the gains share as the response left it (realization rewrites it on the units it moved)
                let share_i = match (&r.cg_share, u.cg_share) {
                    (Some(sh), _) => Some(sh[i]),
                    (None, Some(sh)) => Some(sh[i]),
                    (None, None) => None,
                };
                let ordinary = match share_i {
                    Some(s) => {
                        let s = if s.is_nan() { 0.0 } else { s };
                        income[i] * (1.0 - s)
                    }
                    None => income[i],
                };
                terms.push(np_max(ordinary - threshold, 0.0) * weight[i]);
            }
            if terms.is_empty() {
                continue;
            }
            let excess = nansum(&terms);
            excess_total += excess;
            loss_total += excess * differential;
        }
        let eligible = excess_total * pte.pass_through_share;
        r.pte_eligible_m = eligible / 1e6;
        r.pte_elected_m = eligible * pte.capture / 1e6;
        r.pte_loss_m = loss_total * pte.pass_through_share * pte.capture / 1e6;
    }

    // diagnostics: the top bracket after the response
    let mut w_top: Vec<f64> = Vec::new();
    let mut iw_top: Vec<f64> = Vec::new();
    for i in 0..n {
        if income[i] >= p.top_cut {
            w_top.push(weight[i]);
            iw_top.push(income[i] * weight[i]);
        }
    }
    r.filers_top = nansum(&w_top);
    r.income_top_m = nansum(&iw_top) / 1e6;

    r.income = income;
    r.weight = weight;
    Ok(r)
}

/// Python's `max(a, b)` for the migration loss: `b` only when strictly greater.
#[inline]
fn np_max_py(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_matches_a_plain_sum_on_small_input() {
        let v: Vec<f64> = (0..300).map(|i| i as f64 * 0.5).collect();
        let plain: f64 = v.iter().sum();
        assert!((pairwise_sum(&v) - plain).abs() < 1e-9);
        assert_eq!(pairwise_sum(&[]), 0.0);
        assert!(pairwise_sum(&[-0.0]).is_sign_positive());
    }

    #[test]
    fn scalar_power_fast_paths() {
        assert_eq!(np_pow_scalar(3.0, 2.0), 9.0);
        assert_eq!(np_pow_scalar(4.0, 0.5), 2.0);
        assert_eq!(np_pow_scalar(4.0, -1.0), 0.25);
        assert_eq!(np_pow_scalar(4.0, 1.0), 4.0);
        assert_eq!(np_pow_scalar(4.0, 0.0), 1.0);
    }
}
