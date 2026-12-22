//! Rust core of `tax_modeler.units`: the per-household tax-unit rules, output-identical to the Python engine.
//!
//! The Python side keeps input validation, preprocessing, dtype optimisation, fixes and the merges; this crate takes
//! the households (grouped and sorted by the caller), runs the rules on a rayon pool, and hands back the units as
//! column arrays in household order.

mod deps;
mod hoh;
mod lm;
mod model;
mod mt;
mod rake;
mod taxcalc;
mod units;

use model::*;
use numpy::ndarray::{Array1, Array2, ArrayView2};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use units::{Ctx, HhRec, PwMatrix, Unit};

enum MatView<'a> {
    F(ArrayView2<'a, f64>),
    I(ArrayView2<'a, i64>),
}

impl MatView<'_> {
    #[inline]
    fn at(&self, r: usize, c: usize) -> f64 {
        match self {
            MatView::F(a) => a[[r, c]],
            MatView::I(a) => a[[r, c]] as f64,
        }
    }
}

impl PwMatrix for MatView<'_> {
    fn at(&self, row: usize, col: usize) -> f64 {
        MatView::at(self, row, col)
    }
}

enum MatGuard<'py> {
    F(PyReadonlyArray2<'py, f64>),
    I(PyReadonlyArray2<'py, i64>),
}

impl MatGuard<'_> {
    fn view(&self) -> MatView<'_> {
        match self {
            MatGuard::F(a) => MatView::F(a.as_array()),
            MatGuard::I(a) => MatView::I(a.as_array()),
        }
    }
}

fn mat_guard<'py>(o: &Bound<'py, PyAny>) -> PyResult<MatGuard<'py>> {
    if let Ok(a) = o.extract::<PyReadonlyArray2<'py, f64>>() {
        return Ok(MatGuard::F(a));
    }
    if let Ok(a) = o.extract::<PyReadonlyArray2<'py, i64>>() {
        return Ok(MatGuard::I(a));
    }
    Err(PyValueError::new_err("matrix must be a 2-D int64 or float64 array"))
}

fn col_f64(o: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = o.extract::<PyReadonlyArray1<f64>>() {
        return Ok(a.as_slice()?.to_vec());
    }
    if let Ok(a) = o.extract::<PyReadonlyArray1<i64>>() {
        return Ok(a.as_slice()?.iter().map(|&x| x as f64).collect());
    }
    Err(PyValueError::new_err("column must be a 1-D int64 or float64 array"))
}

fn parse_link(s: &str) -> PyResult<Link> {
    Ok(match s {
        "sfn" => Link::Sfn,
        "sfn+rule_nearest" => Link::SfnRuleNearest,
        "rule_low" => Link::RuleLow,
        "rule_nearest" => Link::RuleNearest,
        "rule_high" => Link::RuleHigh,
        _ => return Err(PyValueError::new_err(format!("unknown parent_link {s:?}"))),
    })
}

const COMP_FIELDS: usize = 10;

fn comp_row(c: &units::Comp) -> [f64; COMP_FIELDS] {
    [c.wagp, c.semp, c.intp, c.div, c.retp, c.ssp, c.ssp_full, c.ssip, c.pap, c.oip]
}

/// Build the tax units of every household.
///
/// Households are given in processing order: ``hh_keys[k]`` is the k-th household's SERIALNO, its members are
/// ``rows[hh_offsets[k]:hh_offsets[k+1]]`` (positions in the person frame, in frame order), and ``hh_pos[k]`` is the
/// row of its record in the household frame (-1 if there is none: the household is dropped, as the Python engine
/// drops it).
///
/// Returns a dict of column arrays (one entry per unit, households in order) and ``errors``, the
/// ``(household index, message)`` of every household dropped by an error.
#[pyfunction]
#[pyo3(signature = (hh_keys, hh_offsets, rows, hh_pos, ids, sporder, cols, pw_matrix, pw_col_pos, hh_wgtp,
                    hh_matrix, n_w, link, qr_limit, factors, threads))]
#[allow(clippy::too_many_arguments)]
fn build_units<'py>(
    py: Python<'py>,
    hh_keys: Vec<String>,
    hh_offsets: PyReadonlyArray1<'py, i64>,
    rows: PyReadonlyArray1<'py, i64>,
    hh_pos: PyReadonlyArray1<'py, i64>,
    ids: Vec<String>,
    sporder: Vec<String>,
    cols: &Bound<'py, PyDict>,
    pw_matrix: Option<&Bound<'py, PyAny>>,
    pw_col_pos: Vec<Option<usize>>,
    hh_wgtp: Option<&Bound<'py, PyAny>>,
    hh_matrix: Option<&Bound<'py, PyAny>>,
    n_w: usize,
    link: &str,
    qr_limit: f64,
    factors: [f64; 4],
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let link = parse_link(link)?;
    let hh_offsets = hh_offsets.as_slice()?.to_vec();
    let rows = rows.as_slice()?.to_vec();
    let hh_pos = hh_pos.as_slice()?.to_vec();
    let n_hh = hh_keys.len();
    if hh_offsets.len() != n_hh + 1 || hh_pos.len() != n_hh || ids.len() != sporder.len() {
        return Err(PyValueError::new_err("inconsistent household arrays"));
    }
    if rows.iter().any(|&r| r < 0 || r as usize >= ids.len()) {
        return Err(PyValueError::new_err("row out of range"));
    }

    let mut columns: Vec<Option<Vec<f64>>> = Vec::with_capacity(NC);
    let mut present: u32 = 0;
    for (i, name) in COL_NAMES.iter().enumerate() {
        match cols.get_item(name)? {
            Some(o) => {
                let v = col_f64(&o)?;
                if v.len() != ids.len() {
                    return Err(PyValueError::new_err(format!("column {name} has the wrong length")));
                }
                columns.push(Some(v));
                present |= 1 << i;
            }
            None => columns.push(None),
        }
    }
    let hh_wgtp = match hh_wgtp {
        Some(o) => Some(col_f64(o)?),
        None => None,
    };
    let pw_guard = match pw_matrix {
        Some(o) => Some(mat_guard(o)?),
        None => None,
    };
    let hh_guard = match hh_matrix {
        Some(o) => Some(mat_guard(o)?),
        None => None,
    };
    let pw_view = pw_guard.as_ref().map(|g| g.view());
    let hh_view = hh_guard.as_ref().map(|g| g.view());
    if n_w > 0 && hh_view.is_none() {
        return Err(PyValueError::new_err("n_w > 0 needs hh_matrix"));
    }
    if pw_col_pos.iter().any(|c| c.is_some()) && pw_guard.is_none() {
        return Err(PyValueError::new_err("pw_col_pos needs pw_matrix"));
    }
    let has_sfn = present & (1 << C::Sfn as usize) != 0 && present & (1 << C::Sfr as usize) != 0;
    let params = Params { link, qr_limit, factors, n_w, has_sfn, pw_col_pos };
    let ctx = Ctx { params: &params, pw: pw_view.as_ref().map(|v| v as &dyn PwMatrix) };

    let one = |k: usize| -> Result<Vec<Unit>, String> {
        let pos = hh_pos[k];
        if pos < 0 {
            return Err(format!("household {} not in hh_df", hh_keys[k]));
        }
        let pos = pos as usize;
        let rec = HhRec {
            wgtp: hh_wgtp.as_ref().map(|v| v[pos]).unwrap_or(0.0),
            rep: match &hh_view {
                Some(m) => (0..n_w).map(|c| m.at(pos, c)).collect(),
                None => vec![],
            },
        };
        let members = &rows[hh_offsets[k] as usize..hh_offsets[k + 1] as usize];
        let persons: Vec<Person> = members
            .iter()
            .map(|&r| {
                let r = r as usize;
                let mut v = [0.0; NC];
                for (i, col) in columns.iter().enumerate() {
                    if let Some(col) = col {
                        v[i] = col[r];
                    }
                }
                Person { name: &ids[r], sporder: &sporder[r], row: r, v, present, claim_rel: None }
            })
            .collect();
        units::process_household(&ctx, persons, &rec, &hh_keys[k])
    };

    let results: Vec<Result<Vec<Unit>, String>> = py
        .detach(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if threads <= 1 {
                    (0..n_hh).map(one).collect::<Vec<_>>()
                } else {
                    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                        Ok(pool) => pool.install(|| (0..n_hh).into_par_iter().map(one).collect::<Vec<_>>()),
                        Err(_) => (0..n_hh).map(one).collect::<Vec<_>>(),
                    }
                }
            }))
        })
        .map_err(|_| PyRuntimeError::new_err("units_rs: the Rust engine panicked"))?;

    // ---- flatten in household order
    let mut hh_idx: Vec<i64> = vec![];
    let mut flat: Vec<&Unit> = vec![];
    let errors = PyList::empty(py);
    for (k, r) in results.iter().enumerate() {
        match r {
            Ok(us) => {
                for u in us {
                    hh_idx.push(k as i64);
                    flat.push(u);
                }
            }
            Err(msg) => errors.append((k, msg.as_str()))?,
        }
    }
    let n = flat.len();

    // person names: the unit's persons are local indices into the household's member list
    let member_name = |k: usize, local: usize| -> &str { &ids[rows[hh_offsets[k] as usize + local] as usize] };

    let mut filer_id: Vec<String> = Vec::with_capacity(n);
    let mut primary: Vec<&str> = Vec::with_capacity(n);
    let mut secondary: Vec<Option<&str>> = Vec::with_capacity(n);
    let mut status: Vec<u8> = Vec::with_capacity(n);
    let mut deps_out: Vec<Vec<&str>> = Vec::with_capacity(n);
    for (u, &k) in flat.iter().zip(hh_idx.iter()) {
        let k = k as usize;
        let serial = &hh_keys[k];
        let p = member_name(k, u.primary);
        primary.push(p);
        status.push(u.status);
        match u.secondary {
            Some(s) => {
                let s = member_name(k, s);
                filer_id.push(format!("{serial}_joint_{p}_{s}"));
                secondary.push(Some(s));
            }
            None => {
                filer_id.push(format!("{serial}_{}_{p}", status_name(u.status)));
                secondary.push(None);
            }
        }
        deps_out.push(u.deps.iter().map(|&d| member_name(k, d)).collect());
    }

    let out = PyDict::new(py);
    out.set_item("hh_idx", Array1::from_vec(hh_idx.clone()).into_pyarray(py))?;
    out.set_item("status", Array1::from_vec(status).into_pyarray(py))?;
    out.set_item("filer_id", PyList::new(py, &filer_id)?)?;
    out.set_item("primary_filer_id", PyList::new(py, &primary)?)?;
    out.set_item("secondary_filer_id", PyList::new(py, &secondary)?)?;
    out.set_item("income", Array1::from_vec(flat.iter().map(|u| u.income).collect::<Vec<_>>()).into_pyarray(py))?;
    out.set_item("weight", Array1::from_vec(flat.iter().map(|u| u.weight).collect::<Vec<_>>()).into_pyarray(py))?;
    out.set_item("hh_weight", Array1::from_vec(flat.iter().map(|u| u.hh_weight).collect::<Vec<_>>()).into_pyarray(py))?;
    out.set_item("person_weight_sum", Array1::from_vec(flat.iter().map(|u| u.pws).collect::<Vec<_>>()).into_pyarray(py))?;
    out.set_item("dependents", PyList::new(py, deps_out.iter().map(|d| PyList::new(py, d)).collect::<PyResult<Vec<_>>>()?)?)?;

    let details = PyList::empty(py);
    for u in &flat {
        let l = PyList::empty(py);
        for d in &u.details {
            let m = PyDict::new(py);
            m.set_item("age", d.age)?;
            m.set_item("relationship", d.relationship)?;
            m.set_item("citizenship", d.citizenship)?;
            m.set_item("months_in_home", 12)?;
            m.set_item("school_level", d.school_level)?;
            m.set_item("disabled", d.disabled)?;
            m.set_item("pwgtp", d.pwgtp)?;
            l.append(m)?;
        }
        details.append(l)?;
    }
    out.set_item("dependents_details", details)?;

    for (name, pick) in [("p", 0usize), ("s", 1usize)] {
        let mut flat_vals: Vec<f64> = Vec::with_capacity(n * COMP_FIELDS);
        let mut agep: Vec<i64> = Vec::with_capacity(n);
        for u in &flat {
            let c = if pick == 0 { &u.p1 } else { &u.p2 };
            flat_vals.extend_from_slice(&comp_row(c));
            agep.push(c.agep);
        }
        let arr = Array2::from_shape_vec((n, COMP_FIELDS), flat_vals).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        out.set_item(format!("{name}_comp"), arr.into_pyarray(py))?;
        out.set_item(format!("{name}_agep"), Array1::from_vec(agep).into_pyarray(py))?;
    }
    let mut rep: Vec<f64> = Vec::with_capacity(n * n_w);
    for u in &flat {
        rep.extend_from_slice(&u.rep);
    }
    let rep = Array2::from_shape_vec((n, n_w), rep).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    out.set_item("rep", rep.into_pyarray(py))?;
    out.set_item("errors", errors)?;
    Ok(out)
}

#[pyfunction]
fn mt_random(seed: u32) -> f64 {
    mt::Mt::from_seed(seed).random()
}

#[pymodule]
fn units_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_units, m)?)?;
    m.add_function(wrap_pyfunction!(mt_random, m)?)?;
    rake::register(m)?;
    taxcalc::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("SOURCE_HASH", env!("UNITS_RS_SOURCE_HASH"))?;   // build.rs; checked by tax_modeler.rust_ext
    Ok(())
}
