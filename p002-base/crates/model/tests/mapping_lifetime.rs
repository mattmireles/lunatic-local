//! The GPU keeps reading an imported weight image after the `Sidecar` that owns the mapping is gone.
//! Nemotron-H relies on it: `serve` drops the external MTP head's `Sidecar` once the engine is built.
#![cfg(all(target_os = "macos", feature = "vulkan"))]
#[path = "../../sidecar/tests/common/mod.rs"]
mod common;
use sidecar::Sidecar;
use vk::{Gpu, Item};

fn probe(in_memory: bool, reuse: bool, idle_s: u64) -> &'static str {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("m.gguf");
    let rows = 200_000u64; // 27 MiB of Q4_K codes: above the 4 MiB copy threshold
    common::make_gguf(&path, &[("blk.0.ffn_up.weight", &[256, rows], 12, common::bytes(7, (rows * 144) as usize))]);
    let g = gguf::Gguf::open(&path).unwrap();
    let sc = if in_memory {
        sidecar::build_in_memory(&g, 16_384).unwrap()
    } else {
        sidecar::build(&g, &path.with_extension("qsc"), 16_384).unwrap();
        Sidecar::open(&path.with_extension("qsc")).unwrap()
    };
    let gpu = Gpu::new().unwrap();
    let e = sc.tensors()[0].clone();
    let want = sc.codes(&e).to_vec();
    let w = kernels::upload_sidecar_stream(&gpu, &sc, e.codes_off, sc.codes(&e)).unwrap();
    let n = want.len() as u64;
    let out = gpu.alloc(n).unwrap();
    let read = || -> anyhow::Result<Vec<u8>> {
        gpu.run_items(&[Item::Fill(&out, 0, n, 0, false)], 1)?;
        gpu.run_items(&[Item::Copy(&w, 0, &out, 0, n)], 1)?;
        let mut v = vec![0u8; n as usize];
        gpu.read_buf(&out, &mut v)?;
        Ok(v)
    };
    assert!(read().unwrap() == want);
    let (base, len) = (sc.raw_bytes().as_ptr() as usize, sc.raw_bytes().len());
    drop(sc);
    if reuse {
        let p = unsafe {
            libc::mmap(base as *mut _, len, libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0)
        };
        assert_eq!(p as usize, base);
        unsafe { std::ptr::write_bytes(p as *mut u8, 0xAB, len) };
    }
    std::thread::sleep(std::time::Duration::from_secs(idle_s));
    match read() {
        Err(e) => { eprintln!("  {e:#}"); "error" }
        Ok(v) if v == want => "original weights",
        Ok(v) if v.iter().all(|&b| b == 0xAB) => "whatever now sits at that address",
        Ok(v) if v.iter().all(|&b| b == 0) => "zeros",
        Ok(_) => "something else",
    }
}

#[test]
#[ignore = "needs the GPU; LUNATIC_IDLE_S sets the pause before the second read"]
fn gpu_reads_after_the_sidecar_is_dropped() {
    let idle = std::env::var("LUNATIC_IDLE_S").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    for in_memory in [false, true] {
        for reuse in [false, true] {
            assert_eq!(probe(in_memory, reuse, idle), "original weights", "in_memory={in_memory} address_reused={reuse}");
        }
    }
}
