//! Person records and the small Python-semantics helpers the rules lean on.
//!
//! Every numeric column is an `f64` here (the glue accepts only int64 and float64 columns, whose values are exact
//! in f64). A column the frame lacks is "absent", and each rule reads it with the default its Python counterpart
//! passes to `person.get(col, default)`. NaN compares and truth-tests the way numpy's does.

pub type R<T> = Result<T, String>;

pub const NC: usize = 22;

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum C {
    Agep,
    Sex,
    Mar,
    Relshipp,
    Cit,
    Pincp,
    Adjinc,
    Wagp,
    Semp,
    Intp,
    Div,
    Retp,
    Ssp,
    Ssip,
    Pap,
    Oip,
    Sch,
    Schl,
    Dis,
    Sfn,
    Sfr,
    Pwgtp,
}

pub const COL_NAMES: [&str; NC] = [
    "AGEP", "SEX", "MAR", "RELSHIPP", "CIT", "PINCP", "ADJINC", "WAGP", "SEMP", "INTP", "DIV", "RETP", "SSP",
    "SSIP", "PAP", "OIP", "SCH", "SCHL", "DIS", "SFN", "SFR", "PWGTP",
];

#[derive(Clone)]
pub struct Person<'a> {
    pub name: &'a str,
    pub sporder: &'a str,
    pub row: usize,
    pub v: [f64; NC],
    pub present: u32,
    /// `RELSHIPP_CLAIM`: set (to 25) on a child claimed as its claimant's own.
    pub claim_rel: Option<f64>,
}

impl Person<'_> {
    #[inline]
    pub fn has(&self, c: C) -> bool {
        self.present & (1 << c as usize) != 0
    }
    /// `person.get(col, default)`
    #[inline]
    pub fn get(&self, c: C, default: f64) -> f64 {
        if self.has(c) {
            self.v[c as usize]
        } else {
            default
        }
    }
    /// `person[col]` for a column the input check guarantees.
    #[inline]
    pub fn req(&self, c: C) -> f64 {
        self.v[c as usize]
    }
}

pub struct Params {
    pub link: Link,
    pub qr_limit: f64,
    /// single, married_filing_jointly, head_of_household, married_filing_separately
    pub factors: [f64; 4],
    pub n_w: usize,
    pub has_sfn: bool,
    /// column position of PWGTP{r} for r = 1..=80 in the person matrix (None: the column is absent)
    pub pw_col_pos: Vec<Option<usize>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Link {
    Sfn,
    SfnRuleNearest,
    RuleLow,
    RuleNearest,
    RuleHigh,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Low,
    Nearest,
    High,
}

impl Link {
    pub fn policy(self) -> Policy {
        match self {
            Link::Sfn | Link::SfnRuleNearest | Link::RuleNearest => Policy::Nearest,
            Link::RuleLow => Policy::Low,
            Link::RuleHigh => Policy::High,
        }
    }
    pub fn uses_sfn(self) -> bool {
        matches!(self, Link::Sfn | Link::SfnRuleNearest)
    }
}

pub const STATUS_SINGLE: u8 = 0;
pub const STATUS_MFJ: u8 = 1;
pub const STATUS_HOH: u8 = 2;
pub const STATUS_MFS: u8 = 3;

pub fn status_name(s: u8) -> &'static str {
    match s {
        STATUS_SINGLE => "single",
        STATUS_MFJ => "married_filing_jointly",
        STATUS_HOH => "head_of_household",
        _ => "married_filing_separately",
    }
}

/// `float(x or 0)`: zero (either sign) becomes +0.0, NaN is truthy and passes through.
#[inline]
pub fn orz(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// `max(a, b)`: b only if it is strictly greater (so a NaN a or b leaves a).
#[inline]
pub fn pymax(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// `int(x)`: ValueError on NaN, OverflowError on infinity (neither caught by the rules that call it).
pub fn py_int(x: f64) -> R<i64> {
    if x.is_nan() {
        Err("cannot convert float NaN to integer".into())
    } else if x.is_infinite() {
        Err("cannot convert float infinity to integer".into())
    } else {
        Ok(x as i64)
    }
}

/// `claimants._int`: a missing or NaN value is 0.
pub fn int0(x: f64) -> R<i64> {
    if x.is_nan() {
        Ok(0)
    } else {
        py_int(x)
    }
}

/// `dependents_details._safe_int(value, default)`: NaN gives the default.
pub fn safe_int(x: f64, default: i64) -> R<i64> {
    if x.is_nan() {
        Ok(default)
    } else {
        py_int(x)
    }
}

#[inline]
pub fn in_set(x: f64, set: &[i64]) -> bool {
    set.iter().any(|&s| x == s as f64)
}

pub const OWN_CHILD: [i64; 3] = [25, 26, 27];
pub const SPOUSE: [i64; 2] = [21, 23];
pub const GRANDCHILD: i64 = 30;
pub const FOSTER_CHILD: i64 = 35;
/// relshipp_codes.QUALIFYING_RELATIVE_RELS
pub const QUALIFYING_RELATIVE_RELS: [i64; 10] = [25, 26, 27, 28, 29, 30, 31, 32, 33, 35];
/// relshipp_codes.EITC_QUALIFYING_CHILD_RELS
pub const EITC_QUALIFYING_CHILD_RELS: [i64; 6] = [25, 26, 27, 28, 30, 35];

/// One step of Python's tuple `<`: `Some(a < b)` if the elements differ (NaN is never equal), None if equal.
#[inline]
pub fn step_f(a: f64, b: f64) -> Option<bool> {
    if a == b {
        None
    } else {
        Some(a < b)
    }
}
