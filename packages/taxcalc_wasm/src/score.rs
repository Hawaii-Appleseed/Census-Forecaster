//! The simulator's scoring on top of `taxcalc_core` (the tax) and `response_core` (the behavioural response): revenue for
//! one (scenario, year), the responded population, and the distribution tables. This is `kernel.js`'s `scoreYear`,
//! `behave` and `distribution`; what it adds to the shared core is only what the site alone does: the phase-in of the
//! migration response over the scored years, the revenue totals ($M) and the group tables.
//!
//! Systems are passed as the handles of `system_new`, two per scored year (the baseline's and the plan's, in the
//! "precomputed" care mode the population needs), with the years themselves: the migration response in a year depends
//! on the top-rate change of every earlier year (`behavioral_response._phased_rate_change`).

use crate::response_core::{apply_response, pairwise_sum, MigrationRule, Realization, ResponseParams, ResponseUnits};
use crate::taxcalc_core::{unit_liabilities, System, Units};
use crate::{f64s, run, Pop, State};

/// The migration response's full-response income tier (`MIGRATION_FULL_TIER`).
const MIGRATION_FULL_TIER: f64 = 1_000_000.0;
/// The income the post-response filer count starts at.
const TOP_CUT: f64 = 1_000_000.0;
/// A change within half a cent of zero is no change (`score.NO_CHANGE_TOLERANCE`).
const NO_CHANGE_TOLERANCE: f64 = 0.005;
/// The minimum filer weight a unit needs to appear in the distribution tables.
const MIN_WEIGHT: f64 = 0.01;

/// One scenario's behavioural parameters, as `population.json` has them.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub eti: f64,
    pub migration_elast: f64,
    pub phase_in_years: f64,
    pub cg_beta: f64,
    pub pte_capture: f64,
}

impl Params {
    unsafe fn read(p: *const f64) -> Params {
        let a = f64s(p, 5);
        Params { eti: a[0], migration_elast: a[1], phase_in_years: a[2], cg_beta: a[3], pte_capture: a[4] }
    }
}

/// The unit columns one pass reads: income, itemized deduction, filer weight, gains share, care expenses.
pub struct Cols<'a> {
    pub agi: &'a [f64],
    pub item: &'a [f64],
    pub weight: &'a [f64],
    pub cg: &'a [f64],
    pub care: &'a [f64],
}

/// The scored years' systems, in order.
pub struct Path<'a> {
    pub years: &'a [f64],
    pub base: Vec<&'a System>,
    pub reform: Vec<&'a System>,
}

impl<'a> Path<'a> {
    unsafe fn read(st: &'a State, handles: *const i32, years: *const f64, n: usize) -> Result<Path<'a>, String> {
        let h = std::slice::from_raw_parts(handles, 2 * n);
        let mut base = Vec::with_capacity(n);
        let mut reform = Vec::with_capacity(n);
        for y in 0..n {
            base.push(&st.sys(h[2 * y])?.precomputed);
            reform.push(&st.sys(h[2 * y + 1])?.precomputed);
        }
        Ok(Path { years: f64s(years, n), base, reform })
    }

    /// Change in the top statutory rate (points) of one filing status in the year at `idx`.
    fn top_rate_change(&self, idx: usize, code: usize) -> f64 {
        let (b, r) = (&self.base[idx].statuses[code], &self.reform[idx].statuses[code]);
        100.0 * (r.rates[r.rates.len() - 1] - b.rates[b.rates.len() - 1])
    }

    /// The top-rate change in effect for migration in the year at `idx`: each year's increment phases in from the year
    /// it takes effect (`behavioral_response._phased_rate_change`).
    fn phased(&self, code: usize, idx: usize, phase_in_years: f64) -> f64 {
        let year = self.years[idx];
        let (mut total, mut prev) = (0.0f64, 0.0f64);
        for (j, &y) in self.years.iter().enumerate() {
            if y > year {
                break;
            }
            let pp = self.top_rate_change(j, code);
            total += (pp - prev) * ((year - y + 1.0) / phase_in_years).min(1.0);
            prev = pp;
        }
        total
    }
}

/// Net tax (before credits less credits) of every unit under `sys`. A non-finite income or tax is an error here: the
/// Rust kernel leaves such rows' credits to its caller, and the population holds none.
pub fn net_taxes(pop: &Pop, sys: &System, agi: &[f64], item: &[f64], cg: &[f64], care: &[f64]) -> Result<Vec<f64>, String> {
    let u = Units {
        incomes: agi,
        status: &pop.status,
        deps: &pop.deps,
        nan_dep: &pop.no_nan,
        nan_exemp: &pop.no_nan,
        num_exemptions: &pop.num_exemptions,
        itemized: Some(item),
        cg_share: cg,
        care_children: None,
        care_earned: Some(care),
        renter_ex: &pop.renter_ex,
    };
    let l = unit_liabilities(&u, sys)?;
    if !l.slow.is_empty() {
        return Err(format!("{} units have a non-finite income or tax", l.slow.len()));
    }
    Ok(l.before_credits.iter().zip(&l.credits).map(|(b, c)| b - c).collect())
}

/// $M: numpy's pairwise sum of value x weight.
fn weighted_millions(values: &[f64], weight: &[f64]) -> f64 {
    let p: Vec<f64> = values.iter().zip(weight).map(|(v, w)| v * w).collect();
    pairwise_sum(&p) / 1e6
}

fn check_len(pop: &Pop, c: &Cols) -> Result<(), String> {
    let n = pop.status.len();
    for l in [c.agi.len(), c.item.len(), c.weight.len(), c.cg.len(), c.care.len()] {
        if l != n {
            return Err("column lengths differ".into());
        }
    }
    Ok(())
}

/// ETI, migration, then capital-gains realization (`kernel.js behave`) on the year at `idx`.
fn respond(pop: &Pop, path: &Path, idx: usize, c: &Cols, p: &Params) -> Result<crate::response_core::Responded, String> {
    if p.pte_capture > 0.0 {
        return Err("PTE election response is not modeled by the simulator (capture is 0)".into());
    }
    let (base, reform) = (path.base[idx], path.reform[idx]);
    let migration = if p.migration_elast > 0.0 {
        let mut rules = Vec::with_capacity(reform.statuses.len());
        for code in 0..reform.statuses.len() {
            let pp = path.phased(code, idx, p.phase_in_years);
            if pp <= 0.0 {
                rules.push(None);
                continue;
            }
            let (b, r) = (&base.statuses[code], &reform.statuses[code]);
            let (floor, base_floor) = (r.floors[r.floors.len() - 1], b.floors[b.floors.len() - 1]);
            let lower = floor.max(base_floor);
            rules.push(Some(MigrationRule {
                // never more than all of a group's weight (the rule clamps the factor at 0)
                realised_loss: p.migration_elast * pp,
                top_floor: MIGRATION_FULL_TIER.max(floor),
                lower_floor: if lower < MIGRATION_FULL_TIER { Some(lower) } else { None },
                full_tier: MIGRATION_FULL_TIER,
            }));
        }
        Some(rules)
    } else {
        None
    };
    // at a higher alternative rate fewer gains are realized
    let realization = if p.cg_beta > 0.0 && base.cap != reform.cap {
        Some(Realization { cap_baseline: base.cap, cap_scenario: reform.cap, cg_beta: p.cg_beta })
    } else {
        None
    };
    let rp = ResponseParams {
        eti: if p.eti > 0.0 { Some(p.eti) } else { None },
        migration,
        realization,
        pte: None,
        top_cut: TOP_CUT,
    };
    let u = ResponseUnits {
        incomes: c.agi,
        status: &pop.status,
        weights: c.weight,
        num_exemptions: &pop.num_exemptions,
        itemized: Some(c.item),
        cg_share: Some(c.cg),
    };
    apply_response(&u, base, reform, &rp)
}

/// Revenue for one (scenario, year): baseline, reform, static change, the change after the behavioural response ($M)
/// and the filers at or above $1M after it. After the response only the reform is scored again: the baseline is
/// current law with nobody responding, so a filer who moves away costs their whole tax
/// (`behavioral_response.score_with_response`).
fn score_year_impl(pop: &Pop, path: &Path, idx: usize, c: &Cols, p: &Params) -> Result<[f64; 5], String> {
    check_len(pop, c)?;
    let (base, reform) = (path.base[idx], path.reform[idx]);
    let b = weighted_millions(&net_taxes(pop, base, c.agi, c.item, c.cg, c.care)?, c.weight);
    let r = weighted_millions(&net_taxes(pop, reform, c.agi, c.item, c.cg, c.care)?, c.weight);
    let adj = respond(pop, path, idx, c, p)?;
    let cg = adj.cg_share.as_deref().unwrap_or(c.cg);
    let r2 = weighted_millions(&net_taxes(pop, reform, &adj.income, c.item, cg, c.care)?, &adj.weight);
    Ok([b, r, r - b, r2 - b, adj.filers_top])
}

/// Score one (scenario, year). `handles`: 2 system handles per scored year (baseline, plan); `years`: the scored years
/// as f64; `year_idx`: the year to score; `params`: 5 f64 (eti, migration_elast, migration_phase_in_years, cg_beta,
/// pte_capture); the five unit columns of `unitArrays`. `out`: baseline, reform, static, behavioral, filers at or above
/// $1M after the response. Returns 0 or -1.
///
/// # Safety
/// Every pointer addresses the length its argument names (`handles` 2 x `n_years` i32, `years` `n_years` f64, `params`
/// 5 f64, the columns the population's n f64, `out` 5 f64).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn score_year(
    handles: *const i32,
    years: *const f64,
    n_years: usize,
    year_idx: usize,
    pop: i32,
    params: *const f64,
    agi: *const f64,
    item: *const f64,
    weight: *const f64,
    cg: *const f64,
    care: *const f64,
    out: *mut f64,
) -> i32 {
    run(|st| {
        if year_idx >= n_years {
            return Err("year index out of range".into());
        }
        let p = st.pop(pop)?;
        let n = p.status.len();
        let path = Path::read(st, handles, years, n_years)?;
        let cols = Cols { agi: f64s(agi, n), item: f64s(item, n), weight: f64s(weight, n), cg: f64s(cg, n), care: f64s(care, n) };
        let o = score_year_impl(p, &path, year_idx, &cols, &Params::read(params))?;
        std::slice::from_raw_parts_mut(out, 5).copy_from_slice(&o);
        Ok(0)
    })
}

/// The population after the behavioural response (income, weight, gains share), for tests and diagnostics: the same
/// `respond` step `score_year` runs. `out`: 3n f64.
///
/// # Safety
/// As `score_year`; `out` addresses 3n f64.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn behave_units(
    handles: *const i32,
    years: *const f64,
    n_years: usize,
    year_idx: usize,
    pop: i32,
    params: *const f64,
    agi: *const f64,
    item: *const f64,
    weight: *const f64,
    cg: *const f64,
    out: *mut f64,
) -> i32 {
    run(|st| {
        if year_idx >= n_years {
            return Err("year index out of range".into());
        }
        let p = st.pop(pop)?;
        let n = p.status.len();
        let path = Path::read(st, handles, years, n_years)?;
        let zero = vec![0.0; n];
        let cols = Cols { agi: f64s(agi, n), item: f64s(item, n), weight: f64s(weight, n), cg: f64s(cg, n), care: &zero };
        check_len(p, &cols)?;
        let adj = respond(p, &path, year_idx, &cols, &Params::read(params))?;
        let o = std::slice::from_raw_parts_mut(out, 3 * n);
        o[..n].copy_from_slice(&adj.income);
        o[n..2 * n].copy_from_slice(&adj.weight);
        o[2 * n..].copy_from_slice(adj.cg_share.as_deref().unwrap_or(cols.cg));
        Ok(0)
    })
}

/// Shares (percent) of the weight in `members` whose change is above, below or within the tolerance of zero.
fn shares_of(change: &[f64], w: impl Fn(usize) -> f64, members: &[usize]) -> [f64; 3] {
    let (mut more, mut less, mut tot) = (0.0f64, 0.0f64, 0.0f64);
    for &i in members {
        tot += w(i);
        if change[i] > NO_CHANGE_TOLERANCE {
            more += w(i);
        } else if change[i] < -NO_CHANGE_TOLERANCE {
            less += w(i);
        }
    }
    if tot <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let (m, l) = (more / tot * 100.0, less / tot * 100.0);
    [m, l, 100.0 - m - l]
}

/// Values per group row in `distribution`'s output.
pub const ROW: usize = 11;

/// One group's row: present (0/1), count, average baseline, reform and change, totals in $M for the three, and the
/// shares paying more, less and the same.
fn row(out: &mut [f64], count: f64, b: f64, r: f64, c: f64, sh: [f64; 3]) {
    out[0] = 1.0;
    out[1] = count;
    out[2] = b / count;
    out[3] = r / count;
    out[4] = c / count;
    out[5] = b / 1e6;
    out[6] = r / 1e6;
    out[7] = c / 1e6;
    out[8..11].copy_from_slice(&sh);
}

/// Distribution tables for one year, static (`generate_quintile_report` with no credit changes): by household
/// quintile (the summed change of a household's units decides whether it pays more; each unit's tax is weighted at its
/// own filer weight) and by filer AGI class (right-open bins at `breaks`). `out`: `n_quint` rows then `n_breaks + 1`
/// rows of `ROW` f64; a row of zeros (present = 0) is an empty group.
///
/// # Safety
/// The unit columns address n f64, `hh` n u32 (each unit's household), `hh_weight` `n_hh` f64, `quint` `n_hh` u8,
/// `breaks` `n_breaks` f64, `out` (`n_quint` + `n_breaks` + 1) x `ROW` f64.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn distribution(
    base_sys: i32,
    reform_sys: i32,
    pop: i32,
    agi: *const f64,
    item: *const f64,
    weight: *const f64,
    cg: *const f64,
    care: *const f64,
    hh: *const u32,
    n_hh: usize,
    hh_weight: *const f64,
    quint: *const u8,
    n_quint: usize,
    breaks: *const f64,
    n_breaks: usize,
    out: *mut f64,
) -> i32 {
    run(|st| {
        let p = st.pop(pop)?;
        let n = p.status.len();
        let (agi, item, weight, cg, care) = (f64s(agi, n), f64s(item, n), f64s(weight, n), f64s(cg, n), f64s(care, n));
        let (hh, hh_weight) = (std::slice::from_raw_parts(hh, n), f64s(hh_weight, n_hh));
        let (quint, breaks) = (std::slice::from_raw_parts(quint, n_hh), f64s(breaks, n_breaks));
        if hh.iter().any(|&h| h as usize >= n_hh) {
            return Err("a unit's household is out of range".into());
        }
        let cols = Cols { agi, item, weight, cg, care };
        check_len(p, &cols)?;
        let base_tax = net_taxes(p, &st.sys(base_sys)?.precomputed, agi, item, cg, care)?;
        let reform_tax = net_taxes(p, &st.sys(reform_sys)?.precomputed, agi, item, cg, care)?;
        let o = std::slice::from_raw_parts_mut(out, (n_quint + n_breaks + 1) * ROW);
        o.fill(0.0);

        // households: the summed change of their units (weight > 0.01), which decides whether they pay more (summed
        // unit by unit, not a difference of the sums: a near-zero household must not flip sign), and the weighted tax
        // of their units, each at its own filer weight, which the fifths' dollar totals sum
        let (mut h_base, mut h_reform) = (vec![0.0f64; n_hh], vec![0.0f64; n_hh]);
        let (mut h_change, mut h_wchange) = (vec![0.0f64; n_hh], vec![0.0f64; n_hh]);
        let mut h_in = vec![false; n_hh];
        for i in 0..n {
            let w = weight[i];
            if !(w > MIN_WEIGHT) {
                continue;
            }
            let h = hh[i] as usize;
            let change = reform_tax[i] - base_tax[i];
            h_base[h] += base_tax[i] * w;
            h_reform[h] += reform_tax[i] * w;
            h_wchange[h] += change * w;
            h_change[h] += change;
            h_in[h] = true;
        }
        for q in 0..n_quint {
            let members: Vec<usize> = (0..n_hh).filter(|&h| h_in[h] && quint[h] as usize == q).collect();
            if members.is_empty() {
                continue;
            }
            let (mut hw, mut b, mut r, mut c) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &h in &members {
                hw += hh_weight[h];
                b += h_base[h];
                r += h_reform[h];
                c += h_wchange[h];
            }
            let sh = shares_of(&h_change, |h| hh_weight[h], &members);
            row(&mut o[q * ROW..(q + 1) * ROW], hw, b, r, c, sh);
        }

        // AGI classes: filer level, right-open bins
        let change: Vec<f64> = (0..n).map(|i| reform_tax[i] - base_tax[i]).collect();
        let mut by_class: Vec<Vec<usize>> = vec![Vec::new(); n_breaks + 1];
        for i in 0..n {
            if !(weight[i] > MIN_WEIGHT) {
                continue;
            }
            let mut cls = 0;
            while cls < n_breaks && agi[i] >= breaks[cls] {
                cls += 1;
            }
            by_class[cls].push(i);
        }
        for (k, members) in by_class.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let (mut w, mut b, mut r, mut c) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &i in members {
                w += weight[i];
                b += base_tax[i] * weight[i];
                r += reform_tax[i] * weight[i];
                c += change[i] * weight[i];
            }
            let sh = shares_of(&change, |i| weight[i], members);
            let at = (n_quint + k) * ROW;
            row(&mut o[at..at + ROW], w, b, r, c, sh);
        }
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_split_by_tolerance() {
        let change = [1.0, -1.0, 0.001, 0.0];
        let s = shares_of(&change, |_| 1.0, &[0, 1, 2, 3]);
        assert_eq!(s, [25.0, 25.0, 50.0]);
        assert_eq!(shares_of(&change, |_| 0.0, &[0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn migration_phases_in_over_the_path() {
        // two years, the second adds a point at the top; phase-in over 4 years
        let mut a = crate::parse_system(&crate::tests::tiny_buffer(None), 1).unwrap();
        let b = crate::parse_system(&crate::tests::tiny_buffer(None), 1).unwrap();
        a.statuses[0].rates[1] = 0.21;
        let years = [2027.0, 2028.0];
        let path = Path { years: &years, base: vec![&b, &b], reform: vec![&a, &a] };
        // 1 point from 2027: a quarter in 2027, a half in 2028
        assert!((path.phased(0, 0, 4.0) - 0.25).abs() < 1e-12);
        assert!((path.phased(0, 1, 4.0) - 0.5).abs() < 1e-12);
    }
}
