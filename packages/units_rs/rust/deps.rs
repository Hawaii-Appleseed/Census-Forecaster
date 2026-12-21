//! `units/dependencies.py` and `units/claimants.py` (the ``parent_first`` assignment).

use crate::model::*;

/// `dependencies._adjinc_factor`
fn adjinc_factor(p: &Person) -> f64 {
    let raw = p.get(C::Adjinc, 1.0);
    if raw <= 0.0 {
        return 1.0;
    }
    if raw > 2.0 {
        raw / 1_000_000.0
    } else {
        raw
    }
}

/// `dependencies._calculate_income`
pub fn income_dep(p: &Person) -> f64 {
    let pincp = p.get(C::Pincp, 0.0);
    if pincp > 0.0 {
        return pincp * adjinc_factor(p);
    }
    let mut income = 0.0;
    for c in [C::Wagp, C::Semp, C::Intp, C::Retp, C::Ssp, C::Ssip, C::Pap, C::Oip] {
        income += orz(p.get(c, 0.0));
    }
    income * adjinc_factor(p)
}

fn self_support_floor(age: f64) -> f64 {
    if age < 19.0 {
        15_000.0
    } else if age < 24.0 {
        20_000.0
    } else {
        25_000.0
    }
}

fn provides_over_half_own_support(p: &Person) -> bool {
    let income = income_dep(p);
    let age = orz(p.get(C::Agep, 0.0));
    income > self_support_floor(age)
}

fn provides_over_half_support(person: &Person, guardian: &Person) -> bool {
    let person_income = income_dep(person);
    let guardian_income = income_dep(guardian);
    let age = orz(person.get(C::Agep, 0.0));
    person_income <= self_support_floor(age) && guardian_income > person_income
}

/// `dependencies._is_student`
pub fn is_student(p: &Person) -> R<bool> {
    if p.has(C::Sch) {
        let sch = p.req(C::Sch);
        if !sch.is_nan() {
            let v = py_int(sch)?;
            return Ok(v == 2 || v == 3);
        }
    }
    let age = p.get(C::Agep, 0.0);
    let education = p.get(C::Schl, 0.0);
    Ok(education >= 16.0 && age <= 24.0)
}

fn is_parent(adult: &Person, child: &Person) -> bool {
    let age_diff = adult.get(C::Agep, 0.0) - child.get(C::Agep, 0.0);
    if age_diff < 15.0 {
        return false;
    }
    let adult_rel = adult.get(C::Relshipp, 0.0);
    let child_rel = child.get(C::Relshipp, 0.0);
    let parent_child = [25i64, 26, 27, 30];
    if adult_rel == 20.0 && in_set(child_rel, &parent_child) {
        return true;
    }
    if in_set(adult_rel, &[21, 23]) && in_set(child_rel, &parent_child) {
        return true;
    }
    if child_rel == FOSTER_CHILD as f64 {
        return true;
    }
    false
}

fn are_spouses(a: &Person, b: &Person) -> bool {
    if a.get(C::Mar, f64::NAN) != 1.0 || b.get(C::Mar, f64::NAN) != 1.0 {
        return false;
    }
    let r1 = a.get(C::Relshipp, 0.0);
    let r2 = b.get(C::Relshipp, 0.0);
    (r1 == 20.0 && in_set(r2, &SPOUSE)) || (r2 == 20.0 && in_set(r1, &SPOUSE))
}

fn find_spouse(me: usize, hh: &[Person]) -> Option<usize> {
    if hh[me].get(C::Mar, f64::NAN) != 1.0 {
        return None;
    }
    (0..hh.len()).find(|&j| j != me && are_spouses(&hh[me], &hh[j]))
}

fn is_stepparent(guardian: usize, child: &Person, hh: &[Person]) -> bool {
    if hh[guardian].get(C::Mar, f64::NAN) == 1.0 {
        if let Some(sp) = find_spouse(guardian, hh) {
            if is_parent(&hh[sp], child) {
                return true;
            }
        }
    }
    false
}

fn is_foster_parent(guardian: &Person, child: &Person) -> bool {
    child.get(C::Relshipp, f64::NAN) == FOSTER_CHILD as f64 && guardian.get(C::Relshipp, f64::NAN) == 20.0
}

fn is_child_relationship(guardian: usize, child: &Person, hh: &[Person]) -> bool {
    is_parent(&hh[guardian], child) || is_stepparent(guardian, child, hh) || is_foster_parent(&hh[guardian], child)
}

fn is_qualifying_child(child: usize, guardian: usize, hh: &[Person]) -> R<bool> {
    let c = &hh[child];
    let age = c.get(C::Agep, 0.0);
    if age >= 19.0 {
        if age < 24.0 && is_student(c)? {
            // keep testing
        } else {
            return Ok(false);
        }
    }
    if !is_child_relationship(guardian, c, hh) {
        return Ok(false);
    }
    if provides_over_half_own_support(c) {
        return Ok(false);
    }
    // lived_with_all_year: same SERIALNO, always true within a household
    if c.get(C::Mar, f64::NAN) == 1.0 {
        return Ok(false);
    }
    let guardian_age = hh[guardian].get(C::Agep, 0.0);
    if age >= guardian_age {
        return Ok(false);
    }
    Ok(true)
}

/// `_is_relative`: RELSHIPP read as `int(x or 0)`, NaN counted as 0
fn rel_int(p: &Person) -> R<i64> {
    let v = orz(p.get(C::Relshipp, 0.0));
    if v.is_nan() {
        return Ok(0);
    }
    py_int(v)
}

fn is_relative(a: &Person, b: &Person) -> R<bool> {
    let r1 = rel_int(a)?;
    let r2 = rel_int(b)?;
    let rels = &QUALIFYING_RELATIVE_RELS;
    if r1 == 20 && rels.contains(&r2) {
        return Ok(true);
    }
    if r2 == 20 && rels.contains(&r1) {
        return Ok(true);
    }
    Ok(rels.contains(&r1) && rels.contains(&r2))
}

fn is_qualifying_relative(person: usize, guardian: usize, hh: &[Person], p: &Params) -> R<bool> {
    if is_qualifying_child(person, guardian, hh)? {
        return Ok(false);
    }
    // lived_with_all_year is always true
    if !is_relative(&hh[person], &hh[guardian])? {
        return Ok(false);
    }
    if income_dep(&hh[person]) >= p.qr_limit {
        return Ok(false);
    }
    if !provides_over_half_support(&hh[person], &hh[guardian]) {
        return Ok(false);
    }
    if hh[person].get(C::Mar, f64::NAN) == 1.0 {
        return Ok(false);
    }
    Ok(true)
}

// ---------------------------------------------------------------- claimants

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    OwnChild,
    Subfamily,
    Rule,
    Householder,
    StudentHouseholder,
}

const HOUSEHOLD_CORE: [i64; 6] = [20, 1, 21, 23, 22, 24];
const UNRELATED: [i64; 2] = [34, 36];

struct Cand {
    pid: usize,
    gap: i64,
    income: f64,
    rel: i64,
    mar: i64,
}

fn rule_candidates(child: &Person, adults: &[usize], hh: &[Person]) -> R<Vec<Cand>> {
    let rel = int0(child.get(C::Relshipp, 0.0))?;
    let age = int0(child.get(C::Agep, 0.0))?;
    let groups: Vec<Vec<i64>> = if rel == GRANDCHILD {
        vec![vec![25, 26, 27, 32]]
    } else if rel == 28 {
        vec![vec![29]]
    } else if UNRELATED.contains(&rel) {
        vec![vec![22, 24], vec![34, 36]]
    } else {
        return Ok(vec![]);
    };
    for rels in groups {
        let mut found: Vec<Cand> = vec![];
        for &a in adults {
            let ap = &hh[a];
            if !in_set(ap.req(C::Relshipp), &rels) {
                continue;
            }
            let gap = int0(ap.get(C::Agep, 0.0))? - age;
            if (15..=50).contains(&gap) {
                found.push(Cand {
                    pid: a,
                    gap,
                    income: income_dep(ap),
                    rel: int0(ap.get(C::Relshipp, 0.0))?,
                    mar: int0(ap.get(C::Mar, 0.0))?,
                });
            }
        }
        if found.is_empty() {
            continue;
        }
        if rel == GRANDCHILD {
            found = merge_couples(found);
        }
        return Ok(found);
    }
    Ok(vec![])
}

fn merge_couples(found: Vec<Cand>) -> Vec<Cand> {
    let kids: Vec<usize> =
        (0..found.len()).filter(|&i| OWN_CHILD.contains(&found[i].rel) && found[i].mar == 1).collect();
    let ins: Vec<usize> = (0..found.len()).filter(|&i| found[i].rel == 32 && found[i].mar == 1).collect();
    if kids.len() == 1 && ins.len() == 1 {
        let (k, i) = (kids[0], ins[0]);
        let merged = Cand {
            pid: found[k].pid,
            gap: found[k].gap,
            income: found[k].income + found[i].income,
            rel: found[k].rel,
            mar: found[k].mar,
        };
        let mut out = vec![merged];
        for (idx, f) in found.into_iter().enumerate() {
            if idx != k && idx != i {
                out.push(f);
            }
        }
        out
    } else {
        found
    }
}

const TYPICAL_PARENT_GAP: i64 = 28;

/// Python `min(candidates, key=...)`: keeps the first unless a later key is strictly smaller (tuple `<`).
fn choose_min(cands: &[Cand], hh: &[Person], high: bool) -> usize {
    let lt = |a: &Cand, b: &Cand| -> bool {
        let gap_a = (a.gap - TYPICAL_PARENT_GAP).abs();
        let gap_b = (b.gap - TYPICAL_PARENT_GAP).abs();
        let name_lt = || hh[a.pid].name < hh[b.pid].name;
        if high {
            if let Some(r) = step_f(a.income, b.income) {
                return r;
            }
            if gap_a != gap_b {
                return gap_a < gap_b;
            }
            name_lt()
        } else {
            if gap_a != gap_b {
                return gap_a < gap_b;
            }
            if let Some(r) = step_f(a.income, b.income) {
                return r;
            }
            name_lt()
        }
    };
    let mut best = 0;
    for i in 1..cands.len() {
        if lt(&cands[i], &cands[best]) {
            best = i;
        }
    }
    best
}

fn choose_parent(cands: &[Cand], policy: Policy, already: &[bool], hh: &[Person]) -> Option<usize> {
    if cands.is_empty() {
        return None;
    }
    if policy == Policy::Low {
        return if cands.len() == 1 { Some(cands[0].pid) } else { None };
    }
    if cands.len() == 1 {
        return Some(cands[0].pid);
    }
    for c in cands {
        if already[c.pid] {
            return Some(c.pid);
        }
    }
    Some(cands[choose_min(cands, hh, policy == Policy::High)].pid)
}

pub struct Dependents {
    /// `dependents[claimant]`: the children (and qualifying relatives) each person may claim
    pub of: Vec<Vec<usize>>,
    /// children claimed as their claimant's own (subfamily / rule): the credit code reads them as own children
    pub own: Vec<usize>,
}

/// `dependencies.identify_dependents_with_basis` under ``parent_first``.
pub fn identify(hh: &[Person], p: &Params) -> R<Dependents> {
    let n = hh.len();
    let mut of: Vec<Vec<usize>> = vec![vec![]; n];
    if n == 0 {
        return Ok(Dependents { of, own: vec![] });
    }
    let mut adults: Vec<usize> = vec![];
    let mut children: Vec<usize> = vec![];
    for (i, person) in hh.iter().enumerate() {
        let age = person.req(C::Agep);
        let is_adult_age = age >= 18.0;
        let is_young_student = if age >= 18.0 && age < 24.0 { is_student(person)? } else { false };
        if is_adult_age && (!is_young_student || in_set(person.req(C::Relshipp), &[20, 21, 1, 2])) {
            adults.push(i);
        }
        if age < 18.0 || is_young_student {
            children.push(i);
        }
    }
    let mut is_adult = vec![false; n];
    for &a in &adults {
        is_adult[a] = true;
    }

    // ---- claimants.assign_claimants
    let use_sfn = p.link.uses_sfn() && p.has_sfn;
    let policy = p.link.policy();
    let head = (0..n).find(|&i| in_set(hh[i].req(C::Relshipp), &[20, 1]) && is_adult[i]);

    // AGEP descending, ties in household order, a missing age last
    let mut sorted_children = children.clone();
    sorted_children.sort_by(|&a, &b| {
        let key = |i: usize| {
            let age = hh[i].req(C::Agep);
            if age != age {
                (true, 0.0)
            } else {
                (false, -age)
            }
        };
        let (ka, kb) = (key(a), key(b));
        ka.0.cmp(&kb.0).then(ka.1.partial_cmp(&kb.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut chosen = vec![false; n];
    let mut own: Vec<usize> = vec![];
    let mut parents_with_children = vec![false; n];
    let mut is_dep = vec![false; n];

    for &child in &sorted_children {
        let c = &hh[child];
        if is_adult[child] {
            continue;
        }
        if c.get(C::Agep, 0.0) >= 18.0 && provides_over_half_own_support(c) {
            continue;
        }
        let rel = int0(c.get(C::Relshipp, 0.0))?;
        let age = int0(c.get(C::Agep, 0.0))?;

        let mut claim: Option<(usize, Basis)> = None;
        if HOUSEHOLD_CORE.contains(&rel) {
            continue; // unclaimed
        }
        if OWN_CHILD.contains(&rel) || rel == FOSTER_CHILD {
            if let Some(h) = head {
                claim = Some((h, Basis::OwnChild));
            }
        } else {
            // (a2) subfamily link
            if use_sfn && age < 18 {
                let sfn = c.req(C::Sfn);
                let sfr = c.req(C::Sfr);
                if !(sfn.is_nan() || sfr.is_nan() || !(4..=6).contains(&int0(sfr)?)) {
                    let parent = (0..n)
                        .filter(|&j| {
                            hh[j].get(C::Sfn, f64::NAN) == sfn
                                && in_set(hh[j].get(C::Sfr, f64::NAN), &[2, 3])
                                && is_adult[j]
                        })
                        .min_by(|&x, &y| hh[x].name.cmp(hh[y].name));
                    if let Some(par) = parent {
                        claim = Some((par, Basis::Subfamily));
                    }
                }
            }
            // (a3) rule
            if claim.is_none() {
                let sfn_says_none = use_sfn && age < 18 && !UNRELATED.contains(&rel);
                if !sfn_says_none || p.link == Link::SfnRuleNearest {
                    let cands = rule_candidates(c, &adults, hh)?;
                    if let Some(pid) = choose_parent(&cands, policy, &chosen, hh) {
                        chosen[pid] = true;
                        claim = Some((pid, Basis::Rule));
                    }
                }
            }
            // (b)/(c)
            if claim.is_none() {
                if UNRELATED.contains(&rel) {
                    if is_student(c)? {
                        if let Some(h) = head {
                            claim = Some((h, Basis::StudentHouseholder));
                        }
                    }
                } else if let Some(h) = head {
                    claim = Some((h, Basis::Householder));
                }
            }
        }
        if let Some((claimant, basis)) = claim {
            of[claimant].push(child);
            is_dep[child] = true;
            if basis == Basis::Subfamily || basis == Basis::Rule {
                parents_with_children[claimant] = true;
                own.push(child);
            }
        }
    }

    // ---- qualifying relatives
    for &adult in &adults {
        if is_dep[adult] {
            continue;
        }
        if parents_with_children[adult] {
            continue;
        }
        for &guardian in &adults {
            if guardian == adult {
                continue;
            }
            if is_qualifying_relative(adult, guardian, hh, p)? {
                of[guardian].push(adult);
                is_dep[adult] = true;
                break;
            }
        }
    }
    Ok(Dependents { of, own })
}
