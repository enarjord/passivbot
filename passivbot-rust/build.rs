use sha2::{Digest, Sha256};
use std::{env, fs, io, path::Path};

fn collect_sources(
    dir: &Path,
    recursive: bool,
    files: &mut Vec<std::path::PathBuf>,
) -> io::Result<()> {
    println!("cargo:rerun-if-changed={}", dir.display());
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if recursive && entry.file_type()?.is_dir() {
            collect_sources(&path, true, files)?;
        } else if path.is_file()
            && (path.extension().is_some_and(|ext| ext == "rs")
                || (recursive && path.extension().is_some_and(|ext| ext == "metal")))
        {
            files.push(path.strip_prefix(".").unwrap_or(&path).to_owned());
        }
    }
    Ok(())
}

fn source_fingerprint() -> io::Result<String> {
    // Work with relative paths so the digest is independent of the checkout path.
    let mut files = Vec::new();
    for name in ["Cargo.toml", "Cargo.lock"] {
        if Path::new(name).is_file() {
            files.push(name.into());
        }
    }
    collect_sources(Path::new("."), false, &mut files)?;
    collect_sources(Path::new("src"), true, &mut files)?;
    files.sort();
    let mut digest = Sha256::new();
    for path in files {
        println!("cargo:rerun-if-changed={}", path.display());
        let relative = path
            .iter()
            .filter(|part| *part != ".")
            .map(|part| part.to_str().expect("UTF-8 source path"))
            .collect::<Vec<_>>()
            .join("/");
        digest.update(relative.as_bytes());
        digest.update(b"\0");
        digest.update(fs::read(&path)?);
        digest.update(b"\0");
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn main() {
    const KEY: &str = "PASSIVBOT_RUST_SOURCE_FINGERPRINT";
    println!("cargo:rerun-if-env-changed={KEY}");
    let fingerprint = env::var(KEY)
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| source_fingerprint().expect("fingerprint Rust sources"));
    println!("cargo:rustc-env={KEY}={fingerprint}");
}
