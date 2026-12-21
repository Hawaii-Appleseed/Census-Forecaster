//! `units/status/hoh.py` and the household-level income helpers it uses.

use crate::model::*;

/// `status.hoh._calculate_income`
pub fn income_hoh(p: &Person) -> f64 {
    let pincp = p.get(C::Pincp, 0.0);
    let adjinc_raw = p.get(C::Adjinc, 1_000_000.0);
    // `float(raw) / 1e6 if raw and raw > 0 else 1.0`
    let adjinc = if adjinc_raw != 0.0 && adjinc_raw > 0.0 { adjinc_raw / 1_000_000.0 } else { 1.0 };
    if pincp > 0.0 {
        return pincp * adjinc;
    }
    let mut income = 0.0;
    for c in [C::Wagp, C::Semp, C::Intp, C::Retp, C::Ssp, C::Ssip, C::Pap, C::Oip] {
        let v = p.get(c, 0.0);
        if v != 0.0 {
            income += v;
        }
    }
    income * adjinc
}

fn qualifying_child(child: &Person, _filer: &Person) -> bool {
    let rel = child.get(C::Relshipp, 0.0);
    if !in_set(rel, &EITC_QUALIFYING_CHILD_RELS) {
        return false;
    }
    let age = child.get(C::Agep, 0.0);
    if age >= 19.0 {
        if age < 24.0 {
            let school_level = child.get(C::Schl, 0.0);
            if school_level < 16.0 {
                return false;
            }
        } else {
            let dis = child.get(C::Dis, 2.0);
            if dis != 1.0 {
                return false;
            }
        }
    }
    if income_hoh(child) > 4300.0 {
        return false;
    }
    if child.get(C::Mar, f64::NAN) == 1.0 {
        return false;
    }
    true
}

fn qualifying_relative(relative: &Person, filer: &Person) -> bool {
    if qualifying_child(relative, filer) {
        return false;
    }
    let rel = relative.get(C::Relshipp, 0.0);
    if !in_set(rel, &QUALIFYING_RELATIVE_RELS) {
        return false;
    }
    let income = income_hoh(relative);
    if income >= 4300.0 {
        return false;
    }
    let hoh_income = income_hoh(filer);
    if hoh_income <= income {
        return false;
    }
    if relative.get(C::Mar, f64::NAN) == 1.0 {
        return false;
    }
    true
}

fn is_unmarried(p: &Person, members: &[Person], serial: &str) -> bool {
    let marital = p.get(C::Mar, 0.0);
    if in_set(marital, &[2, 3, 4, 5]) {
        return true;
    }
    if marital == 1.0 {
        if serial.is_empty() {
            return false;
        }
        let rel = p.get(C::Relshipp, 0.0);
        if rel == 20.0 {
            let spouse_present = members.iter().any(|m| m.req(C::Relshipp) == 21.0);
            if !spouse_present {
                return true;
            }
        }
        if rel == 21.0 {
            let householder_present = members.iter().any(|m| m.req(C::Relshipp) == 20.0);
            if !householder_present {
                return true;
            }
        }
    }
    false
}

fn has_qualifying_person(me: usize, members: &[Person], serial: &str) -> bool {
    if serial.is_empty() {
        return false;
    }
    let p = &members[me];
    for (i, other) in members.iter().enumerate() {
        if i == me {
            continue;
        }
        if qualifying_child(other, p) {
            return true;
        }
        if qualifying_relative(other, p) {
            return true;
        }
    }
    false
}

fn paid_half_home_cost(me: usize, members: &[Person], serial: &str) -> bool {
    let p = &members[me];
    let rel = p.get(C::Relshipp, 0.0);
    if rel == 20.0 {
        return true;
    }
    if serial.is_empty() {
        return false;
    }
    let adults: Vec<&Person> = members.iter().filter(|m| m.req(C::Agep) >= 18.0).collect();
    let num_adults = adults.len();
    if num_adults == 1 {
        return true;
    }
    let mut has_qualifying_dependents = false;
    for (i, other) in members.iter().enumerate() {
        if i == me {
            continue;
        }
        let other_rel = other.get(C::Relshipp, 0.0);
        let other_age = other.get(C::Agep, 0.0);
        if in_set(other_rel, &[25, 26, 27, 30, 35])
            && (other_age < 19.0
                || (other_age < 24.0 && other.get(C::Schl, 0.0) >= 16.0)
                || other.get(C::Dis, 2.0) == 1.0)
        {
            has_qualifying_dependents = true;
        }
    }
    let person_income = income_hoh(p);
    // `sum(...)` starts from the int 0 and adds left to right
    let mut total_adult_income = 0.0;
    for a in &adults {
        total_adult_income += income_hoh(a);
    }
    if has_qualifying_dependents {
        if num_adults == 2 {
            if total_adult_income > 0.0 {
                return person_income / total_adult_income >= 0.05;
            }
            return true;
        } else if num_adults >= 3 {
            if total_adult_income > 0.0 {
                return person_income / total_adult_income >= 0.03;
            }
            return true;
        }
    }
    if total_adult_income > 0.0 {
        let ratio = person_income / total_adult_income;
        if num_adults == 2 && ratio >= 0.35 {
            return true;
        } else if num_adults >= 3 {
            let fair_share = 1.0 / num_adults as f64;
            if ratio > fair_share * 1.2 {
                return true;
            }
        }
    }
    false
}

/// `status.hoh.is_head_of_household(person, person_data, has_dependents)`; `members` is the whole household.
pub fn is_head_of_household(me: usize, members: &[Person], serial: &str, has_dependents: bool) -> bool {
    let p = &members[me];
    if !is_unmarried(p, members, serial) {
        return false;
    }
    if !has_dependents {
        return false;
    }
    if !has_qualifying_person(me, members, serial) {
        return false;
    }
    paid_half_home_cost(me, members, serial)
}
