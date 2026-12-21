//! `TaxUnitConstructor._process_household` and everything it calls: joint / separate-filer detection, the
//! single and joint tax-unit records, hybrid and replicate weights.

use crate::deps::{self, Dependents};
use crate::hoh::is_head_of_household;
use crate::model::*;
use crate::mt::Mt;
use md5::{Digest, Md5};

pub struct HhRec {
    /// hh_df WGTP (0.0 when the column is absent: the household is then skipped, as `get('WGTP', 0)` skips it)
    pub wgtp: f64,
    /// WGTP{r} for the replicate columns present, in column order
    pub rep: Vec<f64>,
}

#[derive(Clone, Copy, Default)]
pub struct Comp {
    pub wagp: f64,
    pub semp: f64,
    pub intp: f64,
    pub div: f64,
    pub retp: f64,
    pub ssp: f64,
    pub ssp_full: f64,
    pub ssip: f64,
    pub pap: f64,
    pub oip: f64,
    pub agep: i64,
}

pub struct Detail {
    pub age: i64,
    pub relationship: i64,
    pub citizenship: i64,
    pub school_level: i64,
    pub disabled: bool,
    pub pwgtp: f64,
}

pub struct Unit {
    pub status: u8,
    pub primary: usize,
    pub secondary: Option<usize>,
    pub income: f64,
    pub deps: Vec<usize>,
    pub details: Vec<Detail>,
    pub weight: f64,
    pub hh_weight: f64,
    pub pws: f64,
    pub p1: Comp,
    pub p2: Comp,
    pub rep: Vec<f64>,
}

/// Row positions (in the person frame) of each person's PWGTP1..PWGTP80 live in the person matrix.
pub trait PwMatrix: Sync {
    fn at(&self, row: usize, col: usize) -> f64;
}

pub struct Ctx<'a> {
    pub params: &'a Params,
    pub pw: Option<&'a dyn PwMatrix>,
}

// ---------------------------------------------------------------- income

/// `income.calculate_person_income(person, apply_2026_growth=False)`
fn person_income(p: &Person) -> f64 {
    let mut total = 0.0;
    total += orz(p.get(C::Wagp, 0.0));
    total += orz(p.get(C::Semp, 0.0));
    total += orz(p.get(C::Intp, 0.0));
    total += orz(p.get(C::Div, 0.0));
    total += orz(p.get(C::Retp, 0.0));
    total += orz(p.get(C::Ssp, 0.0)) * 0.85;
    total += orz(p.get(C::Oip, 0.0));
    let raw = p.get(C::Adjinc, 1_000_000.0);
    let raw = if raw == 0.0 { 1_000_000.0 } else { raw };
    total * (raw / 1_000_000.0)
}

/// `income.calculate_persons_income`: NaN counted as 0, summed like numpy's reduce (one or two terms here).
fn persons_income(ps: &[&Person]) -> f64 {
    let mut vals = ps.iter().map(|p| {
        let x = person_income(p);
        if x != x {
            0.0
        } else {
            x
        }
    });
    let first = vals.next().unwrap_or(0.0);
    vals.fold(first, |a, b| a + b)
}

/// `income.extract_person_income_components`
fn components(p: &Person) -> R<Comp> {
    let raw = p.get(C::Adjinc, 1_000_000.0);
    let raw = if raw == 0.0 { 1_000_000.0 } else { raw };
    let adjinc = raw / 1_000_000.0;
    let ssp_gross = orz(p.get(C::Ssp, 0.0)) * adjinc;
    Ok(Comp {
        wagp: orz(p.get(C::Wagp, 0.0)) * adjinc,
        semp: orz(p.get(C::Semp, 0.0)) * adjinc,
        intp: orz(p.get(C::Intp, 0.0)) * adjinc,
        div: orz(p.get(C::Div, 0.0)) * adjinc,
        retp: orz(p.get(C::Retp, 0.0)) * adjinc,
        ssp: ssp_gross * 0.85,
        ssp_full: ssp_gross,
        oip: orz(p.get(C::Oip, 0.0)) * adjinc,
        ssip: orz(p.get(C::Ssip, 0.0)) * adjinc,
        pap: orz(p.get(C::Pap, 0.0)) * adjinc,
        agep: py_int(orz(p.get(C::Agep, 0.0)))?,
    })
}

// ---------------------------------------------------------------- weights

fn factor(par: &Params, status: u8) -> f64 {
    match status {
        STATUS_SINGLE => par.factors[0],
        STATUS_MFJ => par.factors[1],
        STATUS_HOH => par.factors[2],
        _ => par.factors[3],
    }
}

/// `_calculate_hybrid_weight`
fn hybrid_weight(par: &Params, hh_weight: f64, pw: &[f64], status: u8) -> f64 {
    let base = if pw.is_empty() {
        hh_weight
    } else if pw.len() == 1 {
        pw[0]
    } else {
        hh_weight
    };
    pymax(base * factor(par, status), 0.1)
}

/// `_compute_replicate_weights`
fn replicate_weights(ctx: &Ctx, rec: &HhRec, primary: &Person, status: u8, n_members: usize) -> Vec<f64> {
    let par = ctx.params;
    let adjustment = factor(par, status);
    let use_person_weight = n_members == 1;
    let mut out = Vec::with_capacity(par.n_w);
    for r_idx in 1..=par.n_w {
        let hh_w_r = rec.rep[r_idx - 1];
        let base = if use_person_weight {
            match (ctx.pw, par.pw_col_pos.get(r_idx).copied().flatten()) {
                (Some(m), Some(col)) => m.at(primary.row, col),
                _ => hh_w_r,
            }
        } else {
            hh_w_r
        };
        out.push(pymax(base * adjustment, 0.1));
    }
    out
}

// ---------------------------------------------------------------- unit records

fn dependent_details(deps: &[usize], hh: &[Person]) -> R<Vec<Detail>> {
    let mut out = Vec::with_capacity(deps.len());
    for &d in deps {
        let p = &hh[d];
        let pw = p.get(C::Pwgtp, 0.0);
        let pwgtp = if pw.is_nan() { 0.0 } else { pw };
        out.push(Detail {
            age: safe_int(p.get(C::Agep, 0.0), 0)?,
            relationship: safe_int(p.claim_rel.unwrap_or_else(|| p.get(C::Relshipp, 0.0)), 0)?,
            citizenship: safe_int(p.get(C::Cit, 1.0), 1)?,
            school_level: safe_int(p.get(C::Schl, 0.0), 0)?,
            disabled: safe_int(p.get(C::Dis, 2.0), 2)? == 1,
            pwgtp,
        });
    }
    Ok(out)
}

fn create_joint(ctx: &Ctx, a1: usize, a2: usize, avail: &[usize], hh: &[Person], rec: &HhRec) -> R<Unit> {
    let par = ctx.params;
    let (adult1, adult2) = (&hh[a1], &hh[a2]);
    let mut pw = vec![adult1.get(C::Pwgtp, 1.0), adult2.get(C::Pwgtp, 1.0)];
    for &d in avail {
        pw.push(hh[d].get(C::Pwgtp, 1.0));
    }
    let income = persons_income(&[adult1, adult2]);
    let hh_weight = rec.wgtp;
    let weight = hybrid_weight(par, hh_weight, &pw, STATUS_MFJ);
    let p1 = components(adult1)?;
    let p2 = components(adult2)?;
    let details = dependent_details(avail, hh)?;
    let rep = replicate_weights(ctx, rec, adult1, STATUS_MFJ, pw.len());
    Ok(Unit {
        status: STATUS_MFJ,
        primary: a1,
        secondary: Some(a2),
        income,
        deps: avail.to_vec(),
        details,
        weight,
        hh_weight,
        pws: pw.iter().fold(0.0, |a, b| a + b),
        p1,
        p2,
        rep,
    })
}

/// `_create_single_filer`; `status` None decides between single and head of household.
fn create_single(
    ctx: &Ctx,
    adult: usize,
    avail: &[usize],
    status: Option<u8>,
    hh: &[Person],
    rec: &HhRec,
    serial: &str,
) -> R<Unit> {
    let par = ctx.params;
    let a = &hh[adult];
    let mut pw = vec![a.get(C::Pwgtp, 1.0)];
    for &d in avail {
        pw.push(hh[d].get(C::Pwgtp, 1.0));
    }
    let income = persons_income(&[a]);
    let status = match status {
        Some(s) => s,
        None => {
            if is_head_of_household(adult, hh, serial, !avail.is_empty()) {
                STATUS_HOH
            } else {
                STATUS_SINGLE
            }
        }
    };
    let hh_weight = rec.wgtp;
    let weight = hybrid_weight(par, hh_weight, &pw, status);
    let p1 = components(a)?;
    let details = dependent_details(avail, hh)?;
    let rep = replicate_weights(ctx, rec, a, status, pw.len());
    Ok(Unit {
        status,
        primary: adult,
        secondary: None,
        income,
        deps: avail.to_vec(),
        details,
        weight,
        hh_weight,
        pws: pw.iter().fold(0.0, |a, b| a + b),
        p1,
        p2: Comp::default(),
        rep,
    })
}

// ---------------------------------------------------------------- joint / separate filers

fn md5_seed(s: &str) -> u32 {
    let d = Md5::digest(s.as_bytes());
    u32::from_be_bytes([d[0], d[1], d[2], d[3]])
}

fn draw(serial: &str, sp1: &str, sp2: &str, score_tag: &str) -> f64 {
    let seed = md5_seed(&format!("{serial}_{sp1}_{sp2}_mfs_score{score_tag}"));
    Mt::from_seed(seed).random()
}

/// `_should_file_separately`
fn should_file_separately(a1: &Person, a2: &Person, n_adults: usize, serial: &str) -> R<bool> {
    let income1 = orz(a1.get(C::Pincp, 0.0));
    let income2 = orz(a2.get(C::Pincp, 0.0));
    let age1 = py_int(a1.get(C::Agep, 30.0))?;
    let age2 = py_int(a2.get(C::Agep, 30.0))?;
    let rel1 = a1.get(C::Relshipp, 0.0);
    let rel2 = a2.get(C::Relshipp, 0.0);

    let total = income1 + income2;
    if total < 150_000.0 {
        return Ok(false);
    }
    let mut score: i64 = 0;
    if income1 > 0.0 && income2 > 0.0 {
        let hi = if income2 > income1 { income2 } else { income1 };
        let lo = if income2 < income1 { income2 } else { income1 };
        let ratio = hi / lo;
        if ratio > 20.0 {
            score += 4;
        } else if ratio > 10.0 {
            score += 3;
        } else if ratio > 5.0 {
            score += 2;
        } else if ratio > 3.0 {
            score += 1;
        }
    }
    if (income1 > 100_000.0 && income2 < 10_000.0) || (income2 > 100_000.0 && income1 < 10_000.0) {
        score += 3;
    }
    let avg_age = (age1 + age2) as f64 / 2.0;
    let age_diff = (age1 - age2).abs();
    if avg_age < 25.0 {
        score += 2;
    } else if avg_age < 30.0 {
        score += 1;
    }
    if age_diff > 15 {
        score += 1;
    }
    if income1 > 50_000.0 && income2 > 50_000.0 {
        score += 1;
    }
    let householder_spouse = (rel1 == 20.0 && rel2 == 21.0) || (rel1 == 21.0 && rel2 == 20.0);
    if !householder_spouse {
        score += 1;
    }
    if n_adults > 2 {
        score += 1;
    }
    if total > 500_000.0 {
        score += 3;
    } else if total > 300_000.0 {
        score += 2;
    } else if total > 200_000.0 {
        score += 1;
    }
    let income_prob = if total > 500_000.0 {
        0.20
    } else if total > 400_000.0 {
        0.15
    } else if total > 300_000.0 {
        0.10
    } else if total > 200_000.0 {
        0.05
    } else {
        0.02
    };
    if score >= 8 {
        Ok(true)
    } else if score >= 6 {
        let x = income_prob * (1.0 + score as f64 / 10.0);
        let boosted = if x < 0.90 { x } else { 0.90 };
        Ok(draw(serial, a1.sporder, a2.sporder, &score.to_string()) < boosted)
    } else if score >= 4 {
        Ok(draw(serial, a1.sporder, a2.sporder, &score.to_string()) < income_prob)
    } else if score == 3 {
        Ok(draw(serial, a1.sporder, a2.sporder, "3") < 0.05)
    } else {
        Ok(false)
    }
}

fn are_married(a: &Person, b: &Person) -> bool {
    let (m1, m2) = (a.get(C::Mar, -1.0), b.get(C::Mar, -1.0));
    if m1 != 1.0 || m2 != 1.0 {
        return false;
    }
    let (r1, r2) = (a.get(C::Relshipp, 0.0), b.get(C::Relshipp, 0.0));
    (r1 == 20.0 && in_set(r2, &[21, 23])) || (r2 == 20.0 && in_set(r1, &[21, 23]))
}

fn could_be_married_couple(a: &Person, b: &Person) -> bool {
    if a.get(C::Mar, f64::NAN) != 1.0 || b.get(C::Mar, f64::NAN) != 1.0 {
        return false;
    }
    if a.get(C::Sex, f64::NAN) == b.get(C::Sex, f64::NAN) {
        return false;
    }
    let age_diff = (a.get(C::Agep, 0.0) - b.get(C::Agep, 0.0)).abs();
    if age_diff > 20.0 {
        return false;
    }
    if a.get(C::Cit, 1.0) > 4.0 || b.get(C::Cit, 1.0) > 4.0 {
        return false;
    }
    true
}

type Pairs = Vec<(usize, usize)>;

/// `_identify_joint_filers`: (joint pairs, separate pairs), in order found.
fn identify_joint_filers(adults: &[usize], hh: &[Person], serial: &str) -> R<(Pairs, Pairs)> {
    let mut joint = vec![];
    let mut mfs = vec![];
    let mut processed = vec![false; hh.len()];
    let n_adults = adults.len();

    for i in 0..adults.len() {
        let id1 = adults[i];
        if processed[id1] {
            continue;
        }
        if hh[id1].get(C::Mar, f64::NAN) != 1.0 {
            continue;
        }
        for &id2 in &adults[i + 1..] {
            if processed[id2] {
                continue;
            }
            if are_married(&hh[id1], &hh[id2]) {
                if should_file_separately(&hh[id1], &hh[id2], n_adults, serial)? {
                    mfs.push((id1, id2));
                } else {
                    joint.push((id1, id2));
                }
                processed[id1] = true;
                processed[id2] = true;
                break;
            }
        }
    }

    let remaining: Vec<usize> = adults
        .iter()
        .copied()
        .filter(|&a| !processed[a] && hh[a].get(C::Mar, f64::NAN) == 1.0)
        .collect();
    for i in 0..remaining.len() {
        let id1 = remaining[i];
        if processed[id1] {
            continue;
        }
        for &id2 in &remaining[i + 1..] {
            if processed[id2] {
                continue;
            }
            if could_be_married_couple(&hh[id1], &hh[id2]) {
                if should_file_separately(&hh[id1], &hh[id2], n_adults, serial)? {
                    mfs.push((id1, id2));
                } else {
                    joint.push((id1, id2));
                }
                processed[id1] = true;
                processed[id2] = true;
                break;
            }
        }
    }
    Ok((joint, mfs))
}

// ---------------------------------------------------------------- the household

fn sorted_by_name(mut v: Vec<usize>, hh: &[Person]) -> Vec<usize> {
    v.sort_by(|&a, &b| hh[a].name.cmp(hh[b].name));
    v
}

/// `_process_household`: the household's tax units, or an error (the whole household is then dropped).
pub fn process_household(ctx: &Ctx, mut hh: Vec<Person>, rec: &HhRec, serial: &str) -> R<Vec<Unit>> {
    let par = ctx.params;
    if rec.wgtp <= 0.0 {
        return Ok(vec![]);
    }
    let n = hh.len();
    let adult_list: Vec<usize> = (0..n).filter(|&i| hh[i].req(C::Agep) >= 18.0).collect();
    if adult_list.is_empty() {
        return Ok(vec![]);
    }

    let Dependents { of, own } = deps::identify(&hh, par)?;
    for &c in &own {
        hh[c].claim_rel = Some(25.0);
    }
    let hh = hh; // frozen from here on
    // each person's potential dependents as a set
    let dependents: Vec<Vec<usize>> = of
        .into_iter()
        .map(|mut v| {
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();
    let mut all_dependents = vec![false; n];
    for ds in &dependents {
        for &d in ds {
            all_dependents[d] = true;
        }
    }

    let mut claimed = vec![false; n];
    let mut processed = vec![false; n];
    let mut units: Vec<Unit> = vec![];

    let (joint, mfs) = identify_joint_filers(&adult_list, &hh, serial)?;

    let unclaimed_of = |a: usize, claimed: &[bool]| -> Vec<usize> {
        dependents[a].iter().copied().filter(|&d| !claimed[d]).collect()
    };

    // separate filers first
    for &(a1, a2) in &mfs {
        if processed[a1] || processed[a2] {
            continue;
        }
        let deps1 = unclaimed_of(a1, &claimed);
        let deps2 = unclaimed_of(a2, &claimed);
        for (adult, deps) in [(a1, deps1), (a2, deps2)] {
            let u = create_single(ctx, adult, &sorted_by_name(deps, &hh), Some(STATUS_MFS), &hh, rec, serial)?;
            for &d in &u.deps {
                claimed[d] = true;
            }
            units.push(u);
        }
        processed[a1] = true;
        processed[a2] = true;
    }

    // joint filers
    for &(a1, a2) in &joint {
        if processed[a1] || processed[a2] {
            continue;
        }
        let mut avail: Vec<usize> = dependents[a1].iter().chain(dependents[a2].iter()).copied().collect();
        avail.sort_unstable();
        avail.dedup();
        avail.retain(|&d| !claimed[d]);
        let avail = sorted_by_name(avail, &hh);
        let u = create_joint(ctx, a1, a2, &avail, &hh, rec)?;
        for &d in &u.deps {
            claimed[d] = true;
        }
        units.push(u);
        processed[a1] = true;
        processed[a2] = true;
    }

    // remaining adults: head of household first
    let mut remaining: Vec<usize> = adult_list.iter().copied().filter(|&a| !processed[a]).collect();
    remaining = sorted_by_name(remaining, &hh);
    let mut potential_hoh: Vec<(usize, Vec<usize>)> = vec![];
    for &a in &remaining {
        if claimed[a] {
            continue;
        }
        let deps = unclaimed_of(a, &claimed);
        if !deps.is_empty() {
            potential_hoh.push((a, deps));
        }
    }
    potential_hoh.sort_by(|x, y| y.1.len().cmp(&x.1.len()).then_with(|| hh[x.0].name.cmp(hh[y.0].name)));
    for (a, deps) in &potential_hoh {
        if processed[*a] || claimed[*a] {
            continue;
        }
        let u = create_single(ctx, *a, &sorted_by_name(deps.clone(), &hh), None, &hh, rec, serial)?;
        if u.status == STATUS_HOH {
            for &d in &u.deps {
                claimed[d] = true;
            }
            units.push(u);
            processed[*a] = true;
        }
    }

    // everyone left, likely guardians before designated dependents
    let remaining: Vec<usize> = adult_list.iter().copied().filter(|&a| !processed[a]).collect();
    let designated: Vec<bool> = (0..n).map(|i| !processed[i] && adult_list.contains(&i) && all_dependents[i]).collect();
    let mut order = remaining;
    order.sort_by(|&x, &y| {
        designated[x]
            .cmp(&designated[y])
            .then_with(|| dependents[y].len().cmp(&dependents[x].len()))
            .then_with(|| hh[x].name.cmp(hh[y].name))
    });
    for a in order {
        if processed[a] || claimed[a] {
            continue;
        }
        let deps = sorted_by_name(unclaimed_of(a, &claimed), &hh);
        let u = create_single(ctx, a, &deps, None, &hh, rec, serial)?;
        for &d in &u.deps {
            claimed[d] = true;
        }
        units.push(u);
        processed[a] = true;
    }

    // dependents nobody claimed: the unit that holds their claimant (parent_first)
    let unclaimed: Vec<usize> = sorted_by_name((0..n).filter(|&i| all_dependents[i] && !claimed[i]).collect(), &hh);
    if !unclaimed.is_empty() {
        let mut assignments: Vec<(usize, usize)> = vec![];
        for &dep in &unclaimed {
            let holder = (0..n).find(|&g| dependents[g].contains(&dep));
            if let Some(holder) = holder {
                for (idx, u) in units.iter().enumerate() {
                    if u.deps.contains(&holder) || u.primary == holder || u.secondary == Some(holder) {
                        assignments.push((idx, dep));
                        break;
                    }
                }
            }
        }
        for (idx, dep) in assignments {
            units[idx].deps.push(dep);
            claimed[dep] = true;
        }
    }
    Ok(units)
}
