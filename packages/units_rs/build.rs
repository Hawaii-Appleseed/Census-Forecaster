//! Stamps the build with a hash of its sources (`units_rs.SOURCE_HASH`). `tax_modeler.rust_ext` computes the same hash
//! from the checkout, so a build older than the sources is noticed instead of used.
use md5::{Digest, Md5};
use std::fs;

fn main() {
    let mut files: Vec<String> = fs::read_dir("rust").expect("rust/")
        .map(|e| format!("rust/{}", e.expect("entry").file_name().into_string().expect("utf-8 name")))
        .filter(|f| f.ends_with(".rs"))
        .collect();
    files.extend(["Cargo.lock", "Cargo.toml", "build.rs"].map(String::from));
    files.sort();
    let mut h = Md5::new();
    for f in &files {
        println!("cargo:rerun-if-changed={f}");
        h.update(f.as_bytes());
        h.update([0]);
        h.update(fs::read(f).expect(f));
        h.update([0]);
    }
    println!("cargo:rerun-if-changed=rust");
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    println!("cargo:rustc-env=UNITS_RS_SOURCE_HASH={hex}");
}
