// Build script: compiles every .cu in ../../kernels with nvcc for sm_121 and
// links the resulting archive plus the CUDA runtime / cuBLASLt into the crate.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn nvcc() -> String {
    if let Ok(p) = env::var("NVCC") {
        return p;
    }
    for candidate in [
        "/usr/local/cuda-13.0/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
    ] {
        if Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    "nvcc".to_string()
}

fn cuda_root() -> PathBuf {
    let nv = PathBuf::from(nvcc());
    nv.parent()
        .and_then(|p| p.parent())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"))
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // TENYAK_KERNEL_DIR overrides where the .cu sources are read from, so the
    // engine can be built against a frozen snapshot while kernels/ is being
    // edited elsewhere.
    let kernel_dir = match env::var("TENYAK_KERNEL_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => manifest.join("../../kernels"),
    };
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda = cuda_root();

    println!("cargo:rerun-if-changed={}", kernel_dir.display());
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=TENYAK_KERNEL_DIR");

    // By default every .cu in kernels/ is compiled into the archive. While a
    // kernel is being written elsewhere we can pin the set with
    // TENYAK_KERNEL_FILES=tenyak_shim.cu,tenyak_ops.cu so a half-written file
    // does not break this build.
    let pinned: Option<Vec<String>> = env::var("TENYAK_KERNEL_FILES").ok().map(|v| {
        v.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });
    println!("cargo:rerun-if-env-changed=TENYAK_KERNEL_FILES");

    let mut objects = Vec::new();
    let mut sources: Vec<PathBuf> = std::fs::read_dir(&kernel_dir)
        .expect("kernels dir missing")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "cu").unwrap_or(false))
        .filter(|p| match &pinned {
            Some(list) => p
                .file_name()
                .map(|n| list.iter().any(|w| n == w.as_str()))
                .unwrap_or(false),
            None => true,
        })
        .collect();
    sources.sort();

    // TENYAK_NVCC_FLAGS: extra nvcc arguments (space separated), e.g.
    // "-DHS_RPB_DEF=3" for a tuning sweep without editing a kernel.
    println!("cargo:rerun-if-env-changed=TENYAK_NVCC_FLAGS");
    let extra: Vec<String> = env::var("TENYAK_NVCC_FLAGS")
        .map(|v| v.split_whitespace().map(|s| s.to_string()).collect())
        .unwrap_or_default();

    for src in &sources {
        println!("cargo:rerun-if-changed={}", src.display());
        let stem = src.file_stem().unwrap().to_string_lossy().to_string();
        let obj = out_dir.join(format!("{stem}.o"));
        let status = Command::new(nvcc())
            .args([
                "-std=c++17",
                "-O3",
                "--generate-line-info",
                "-gencode",
                "arch=compute_121,code=sm_121",
                "-Xcompiler",
                "-fPIC",
                "-I",
                cuda.join("include").to_str().unwrap(),
                "-c",
                src.to_str().unwrap(),
                "-o",
                obj.to_str().unwrap(),
            ])
            .args(&extra)
            .status()
            .expect("failed to launch nvcc");
        assert!(status.success(), "nvcc failed on {}", src.display());
        objects.push(obj);
    }

    let archive = out_dir.join("libtenyak_kernels.a");
    let _ = std::fs::remove_file(&archive);
    let status = Command::new("ar")
        .arg("rcs")
        .arg(&archive)
        .args(&objects)
        .status()
        .expect("failed to run ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=tenyak_kernels");
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    for lib in ["cudart", "cublasLt", "cublas"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
