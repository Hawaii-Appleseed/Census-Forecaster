//! PyO3 wrapper for `taxcalc_core` and `response_core`: parses the system dict and the numpy columns, calls the pure
//! arithmetic and wraps the result. The arithmetic and its rules (NaN, signed zeros, Python's operation order) are documented in
//! `taxcalc_core.rs`.

use numpy::ndarray::Array1;
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[path = "taxcalc_core.rs"]
pub mod taxcalc_core;
#[path = "response_core.rs"]
pub mod response_core;
use taxcalc_core::{Care, FoodTable, Renters, Scenario, Status, System};

fn get<'py, T: FromPyObject<'py>>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<T> {
    match d.get_item(k)? {
        Some(v) => v.extract::<T>(),
        None => Err(PyValueError::new_err(format!("system is missing {k:?}"))),
    }
}

fn vec_f64(o: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    Ok(o.extract::<PyReadonlyArray1<f64>>()?.as_slice()?.to_vec())
}

fn table(o: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let t = o.cast::<PyDict>()?;
    Ok((vec_f64(&get::<Bound<PyAny>>(t, "x")?)?, vec_f64(&get::<Bound<PyAny>>(t, "p")?)?))
}

fn food_table(o: &Bound<'_, PyAny>) -> PyResult<FoodTable> {
    let t = o.cast::<PyDict>()?;
    Ok(FoodTable {
        ceilings: vec_f64(&get::<Bound<PyAny>>(t, "ceilings")?)?,
        amounts: vec_f64(&get::<Bound<PyAny>>(t, "amounts")?)?,
    })
}

fn parse_system(d: &Bound<'_, PyDict>) -> PyResult<System> {
    let statute: bool = match get::<String>(d, "cg_alt_tax")?.as_str() {
        "statute" => true,
        "stacked" => false,
        o => return Err(PyValueError::new_err(format!("cg_alt_tax {o:?}"))),
    };
    let cap: Option<f64> = get(d, "cap")?;
    let mut statuses = Vec::new();
    for s in get::<Bound<PyList>>(d, "statuses")?.iter() {
        let s = s.cast::<PyDict>()?;
        let floors = vec_f64(&get::<Bound<PyAny>>(s, "floors")?)?;
        let rates = vec_f64(&get::<Bound<PyAny>>(s, "rates")?)?;
        let cum = vec_f64(&get::<Bound<PyAny>>(s, "cum")?)?;
        if floors.is_empty() || floors.len() != rates.len() || floors.len() != cum.len() {
            return Err(PyValueError::new_err("bracket schedule arrays must be equal length and non-empty"));
        }
        let cap_floor = Status::cap_floor(&floors, &rates, cap);
        statuses.push(Status {
            floors,
            rates,
            cum,
            sd: get(s, "sd")?,
            joint_table: get(s, "joint_table")?,
            mfj: get(s, "mfj")?,
            cap_floor,
        });
    }
    let c = get::<Bound<PyDict>>(d, "care")?;
    let scenario = match get::<Option<String>>(&c, "scenario")?.as_deref() {
        None => Scenario::Current,
        Some("hb2306_hd1") => Scenario::Hb2306,
        Some("sb3125_sd1") => Scenario::Sb3125,
        Some(o) => return Err(PyValueError::new_err(format!("credit_scenario {o:?}"))),
    };
    let care = Care {
        scenario,
        cap0: get(&c, "cap0")?,
        cap1: get(&c, "cap1")?,
        pct_ceilings: vec_f64(&get::<Bound<PyAny>>(&c, "pct_ceilings")?)?,
        pct_values: vec_f64(&get::<Bound<PyAny>>(&c, "pct_values")?)?,
        pay_edges: vec_f64(&get::<Bound<PyAny>>(&c, "pay_edges")?)?,
        pay_rates: vec_f64(&get::<Bound<PyAny>>(&c, "pay_rates")?)?,
        donors1: table(&get::<Bound<PyAny>>(&c, "donors1")?)?,
        donors2: table(&get::<Bound<PyAny>>(&c, "donors2")?)?,
    };
    let r = get::<Bound<PyDict>>(d, "renters")?;
    let f = get::<Bound<PyDict>>(d, "food")?;
    Ok(System {
        personal_exemption: get(d, "personal_exemption")?,
        statute,
        cap,
        stacked_rate: get(d, "stacked_rate")?,
        statuses,
        food_single: food_table(&get::<Bound<PyAny>>(&f, "single")?)?,
        food_joint: food_table(&get::<Bound<PyAny>>(&f, "joint")?)?,
        food_amount_pct: get(&f, "amount_pct")?,
        care,
        renters: Renters {
            per_exemption: get(&r, "per_exemption")?,
            income_limit: get(&r, "income_limit")?,
            takeup: get(&r, "takeup")?,
        },
    })
}

fn opt_f64<'py>(o: &Bound<'py, PyAny>) -> PyResult<Option<PyReadonlyArray1<'py, f64>>> {
    if o.is_none() {
        Ok(None)
    } else {
        Ok(Some(o.extract::<PyReadonlyArray1<f64>>()?))
    }
}

/// Per-unit liabilities and credits: `(before_credits, credits, child_care, slow)`.
///
/// `credits` and `child_care` are 0 on rows the credit calculation skips (NaN exemptions or dependents) and on the
/// `slow` rows (indices of units with a non-finite income or tax, for the caller's scalar fallback).
#[pyfunction]
#[pyo3(signature = (incomes, status, deps, nan_dep, nan_exemp, num_exemptions, itemized, cg_share, care_children,
                    care_earned, renter_ex, system))]
#[allow(clippy::too_many_arguments)]
fn unit_liabilities<'py>(
    py: Python<'py>,
    incomes: PyReadonlyArray1<'py, f64>,
    status: PyReadonlyArray1<'py, i64>,
    deps: PyReadonlyArray1<'py, i64>,
    nan_dep: PyReadonlyArray1<'py, bool>,
    nan_exemp: PyReadonlyArray1<'py, bool>,
    num_exemptions: PyReadonlyArray1<'py, f64>,
    itemized: &Bound<'py, PyAny>,
    cg_share: PyReadonlyArray1<'py, f64>,
    care_children: &Bound<'py, PyAny>,
    care_earned: &Bound<'py, PyAny>,
    renter_ex: PyReadonlyArray1<'py, f64>,
    system: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let sys = parse_system(system)?;
    let inc = incomes.as_slice()?;
    let (st, dp) = (status.as_slice()?, deps.as_slice()?);
    let (nd, ne) = (nan_dep.as_slice()?, nan_exemp.as_slice()?);
    let (nex, share, rex) = (num_exemptions.as_slice()?, cg_share.as_slice()?, renter_ex.as_slice()?);
    let item = opt_f64(itemized)?;
    let item = item.as_ref().map(|a| a.as_slice()).transpose()?;
    let cch = opt_f64(care_children)?;
    let cch = cch.as_ref().map(|a| a.as_slice()).transpose()?;
    let cer = opt_f64(care_earned)?;
    let cer = cer.as_ref().map(|a| a.as_slice()).transpose()?;
    let units = taxcalc_core::Units {
        incomes: inc,
        status: st,
        deps: dp,
        nan_dep: nd,
        nan_exemp: ne,
        num_exemptions: nex,
        itemized: item,
        cg_share: share,
        care_children: cch,
        care_earned: cer,
        renter_ex: rex,
    };
    let r = taxcalc_core::unit_liabilities(&units, &sys).map_err(PyValueError::new_err)?;
    let (liab, credits, child_care, slow) = (r.before_credits, r.credits, r.child_care, r.slow);

    let out = PyDict::new(py);
    out.set_item("before_credits", Array1::from_vec(liab).into_pyarray(py))?;
    out.set_item("credits", Array1::from_vec(credits).into_pyarray(py))?;
    out.set_item("child_care", Array1::from_vec(child_care).into_pyarray(py))?;
    out.set_item("slow", Array1::from_vec(slow).into_pyarray(py))?;
    Ok(out)
}

fn f64_vec(a: Vec<f64>, py: Python<'_>) -> Bound<'_, numpy::PyArray1<f64>> {
    Array1::from_vec(a).into_pyarray(py)
}

fn opt_vec<'py>(a: Option<Vec<f64>>, py: Python<'py>) -> Option<Bound<'py, numpy::PyArray1<f64>>> {
    a.map(|v| f64_vec(v, py))
}

fn parse_response_params(d: &Bound<'_, PyDict>) -> PyResult<response_core::ResponseParams> {
    use response_core::{MigrationRule, Pte, Realization, ResponseParams};
    let migration = match get::<Option<Bound<PyList>>>(d, "migration")? {
        None => None,
        Some(l) => {
            let mut v = Vec::new();
            for item in l.iter() {
                if item.is_none() {
                    v.push(None);
                } else {
                    let (realised_loss, top_floor, lower_floor, full_tier): (f64, f64, Option<f64>, f64) = item.extract()?;
                    v.push(Some(MigrationRule { realised_loss, top_floor, lower_floor, full_tier }));
                }
            }
            Some(v)
        }
    };
    let realization = match get::<Option<Bound<PyDict>>>(d, "realization")? {
        None => None,
        Some(r) => Some(Realization {
            cap_baseline: get(&r, "cap_baseline")?,
            cap_scenario: get(&r, "cap_scenario")?,
            cg_beta: get(&r, "cg_beta")?,
        }),
    };
    let pte = match get::<Option<Bound<PyDict>>>(d, "pte")? {
        None => None,
        Some(r) => Some(Pte {
            capture: get(&r, "capture")?,
            pass_through_share: get(&r, "pass_through_share")?,
            rules: get(&r, "rules")?,
        }),
    };
    Ok(ResponseParams { eti: get(d, "eti")?, migration, realization, pte, top_cut: get(d, "top_cut")? })
}

/// `apply_behavioral_response` on arrays: the responded income, weights (and gains shares), the ETI and migration
/// factors, the top-bracket diagnostics and the PTE shift. See `response_core.rs`.
#[pyfunction]
#[pyo3(signature = (incomes, status, weights, num_exemptions, itemized, cg_share, baseline, scenario, params))]
#[allow(clippy::too_many_arguments)]
fn apply_response<'py>(
    py: Python<'py>,
    incomes: PyReadonlyArray1<'py, f64>,
    status: PyReadonlyArray1<'py, i64>,
    weights: PyReadonlyArray1<'py, f64>,
    num_exemptions: PyReadonlyArray1<'py, f64>,
    itemized: &Bound<'py, PyAny>,
    cg_share: &Bound<'py, PyAny>,
    baseline: &Bound<'py, PyDict>,
    scenario: &Bound<'py, PyDict>,
    params: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let (base, scen) = (parse_system(baseline)?, parse_system(scenario)?);
    let p = parse_response_params(params)?;
    let item = opt_f64(itemized)?;
    let item = item.as_ref().map(|a| a.as_slice()).transpose()?;
    let cg = opt_f64(cg_share)?;
    let cg = cg.as_ref().map(|a| a.as_slice()).transpose()?;
    let units = response_core::ResponseUnits {
        incomes: incomes.as_slice()?,
        status: status.as_slice()?,
        weights: weights.as_slice()?,
        num_exemptions: num_exemptions.as_slice()?,
        itemized: item,
        cg_share: cg,
    };
    let r = response_core::apply_response(&units, &base, &scen, &p).map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("income", f64_vec(r.income, py))?;
    out.set_item("weight", f64_vec(r.weight, py))?;
    out.set_item("cg_share", opt_vec(r.cg_share, py))?;
    out.set_item("eti_factor", opt_vec(r.eti_factor, py))?;
    out.set_item("eti_base_mtr", opt_vec(r.eti_base_mtr, py))?;
    out.set_item("eti_scen_mtr", opt_vec(r.eti_scen_mtr, py))?;
    out.set_item("migration_factor", opt_vec(r.migration_factor, py))?;
    out.set_item("filers_top", r.filers_top)?;
    out.set_item("income_top_m", r.income_top_m)?;
    out.set_item("pte_eligible_m", r.pte_eligible_m)?;
    out.set_item("pte_elected_m", r.pte_elected_m)?;
    out.set_item("pte_loss_m", r.pte_loss_m)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unit_liabilities, m)?)?;
    m.add_function(wrap_pyfunction!(apply_response, m)?)
}

