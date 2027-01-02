//! Opt-in block-128 Walsh-Hadamard (`WHT-128`) rotation and `Q4_0` load-time quantization
//! for Qwen4 Group A dense spine weights (`LUNATIC_Q4_WHT_DENSE=1`, strictly OFF by default).
//!
//! Rotates each 128-element chunk along `K` by the orthogonal normalized Hadamard matrix
//! `H_128 / sqrt(128)` before quantizing to standard ggml `Q4_0` (signed-max scale `max_v / -8.0`,
//! using all 16 levels `[-8, 7]`). At inference time, Metal kernels apply the matching self-inverse
//! `H_128 / sqrt(128)` transform to activations before quantization/matmul so
//! `WHT(x) @ WHT(W)^T == x @ W^T` up to `Q4_0` rounding (~0.082–0.086 rel RMSE).

use half::f16;

/// Parse `LUNATIC_Q4_WHT_DENSE` environment variable (`"1" | "true" | "on" | "yes" | "a"`).
/// Defaults to `false` (strictly opt-in).
pub(crate) fn parse_wht_dense_env(raw: Option<&str>) -> bool {
    let Some(v) = raw else { return false };
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes" | "a")
}

/// Returns `true` when `LUNATIC_Q4_WHT_DENSE` is explicitly enabled AND the backend supports
/// WHT-128 activation transforms (currently macOS Metal only).
pub(crate) fn wht_dense_enabled() -> bool {
    let raw = std::env::var("LUNATIC_Q4_WHT_DENSE").ok();
    let requested = parse_wht_dense_env(raw.as_deref());
    if !requested {
        return false;
    }
    #[cfg(target_os = "macos")]
    {
        true
    }
    #[cfg(not(target_os = "macos"))]
    {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            eprintln!("[qwen4] LUNATIC_Q4_WHT_DENSE is currently supported on macOS Metal only; ignoring.");
        });
        false
    }
}

/// Exact normalized block-128 Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)`), in place.
/// Self-inverse and orthogonal on every 128-element block.
#[inline]
pub(crate) fn fwht128_inplace(x: &mut [f32]) {
    debug_assert_eq!(x.len() % 128, 0);
    const INV_SQRT_128: f32 = 0.088_388_35; // 1.0 / sqrt(128.0)
    for chunk in x.chunks_exact_mut(128) {
        let mut h = 1usize;
        while h < 128 {
            let mut i = 0usize;
            while i < 128 {
                for j in i..i + h {
                    let a = chunk[j];
                    let b = chunk[j + h];
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
                i += h * 2;
            }
            h *= 2;
        }
        for v in chunk.iter_mut() {
            *v *= INV_SQRT_128;
        }
    }
}

/// Convert a sidecar `Q8_0` matrix (`codes_q8: [rows * k]` i8 bytes, `params_q8: [rows * (k/32)]` f16 LE bytes)
/// into a WHT-128 rotated `Canonical::Q4_0` matrix (`codes_q4: [rows * (k/2)]`, `params_q4: [rows * (k/32) * 2]`).
///
/// Preconditions: `k >= 128 && k % 128 == 0`, `codes_q8.len() == rows * k`, `params_q8.len() == rows * (k / 32) * 2`.
pub(crate) fn rotate_q8_to_wht128_q4_0(
    codes_q8: &[u8],
    params_q8: &[u8],
    rows: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert!(k >= 128 && k % 128 == 0, "WHT-128 requires k % 128 == 0 (got k={k})");
    let nb = k / 32;
    assert_eq!(codes_q8.len(), rows * k);
    assert_eq!(params_q8.len(), rows * nb * 2);

    let mut codes_q4 = vec![0u8; rows * (k / 2)];
    let mut params_q4 = vec![0u8; rows * nb * 2];
    if rows == 0 {
        return (codes_q4, params_q4);
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(12)
        .min(rows);
    let chunk_rows = rows.div_ceil(n_threads);

    std::thread::scope(|s| {
        let mut c4_rest = codes_q4.as_mut_slice();
        let mut p4_rest = params_q4.as_mut_slice();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows {
                break;
            }
            let cnt = chunk_rows.min(rows - r0);
            let (c4_slice, c4_tail) = c4_rest.split_at_mut(cnt * (k / 2));
            let (p4_slice, p4_tail) = p4_rest.split_at_mut(cnt * nb * 2);
            c4_rest = c4_tail;
            p4_rest = p4_tail;
            let c8_slice = &codes_q8[r0 * k..(r0 + cnt) * k];
            let p8_slice = &params_q8[r0 * nb * 2..(r0 + cnt) * nb * 2];
            s.spawn(move || {
                let mut buf = [0.0f32; 128];
                let n_chunks = k / 128;
                for r in 0..cnt {
                    let c8_row = &c8_slice[r * k..(r + 1) * k];
                    let p8_row = &p8_slice[r * nb * 2..(r + 1) * nb * 2];
                    let c4_row = &mut c4_slice[r * (k / 2)..(r + 1) * (k / 2)];
                    let p4_row = &mut p4_slice[r * nb * 2..(r + 1) * nb * 2];
                    for ch in 0..n_chunks {
                        let blk0 = ch * 4;
                        // Dequantize 4 Q8_0 blocks (128 weights) into `buf`.
                        for sb in 0..4 {
                            let b = blk0 + sb;
                            let d_bits = u16::from_le_bytes([p8_row[b * 2], p8_row[b * 2 + 1]]);
                            let d = f16::from_bits(d_bits).to_f32();
                            let src = &c8_row[b * 32..(b + 1) * 32];
                            let dst = &mut buf[sb * 32..(sb + 1) * 32];
                            for j in 0..32 {
                                dst[j] = (src[j] as i8) as f32 * d;
                            }
                        }
                        // Orthogonal block-128 Hadamard rotation.
                        fwht128_inplace(&mut buf);
                        // Quantize 4 blocks of 32 into signed-max ggml Q4_0.
                        for sb in 0..4 {
                            let b = blk0 + sb;
                            let sl = &buf[sb * 32..(sb + 1) * 32];
                            let mut max_v = 0.0f32;
                            let mut amax = 0.0f32;
                            for &v in sl {
                                let av = v.abs();
                                if av > amax {
                                    amax = av;
                                    max_v = v;
                                }
                            }
                            let d_h = f16::from_f32((max_v / -8.0).clamp(-65504.0, 65504.0));
                            let d_bytes = d_h.to_le_bytes();
                            p4_row[b * 2] = d_bytes[0];
                            p4_row[b * 2 + 1] = d_bytes[1];
                            let d = d_h.to_f32();
                            let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
                            let cb = &mut c4_row[b * 16..(b + 1) * 16];
                            for j in 0..16 {
                                let q0 = ((sl[j] * inv + 8.5) as i32).clamp(0, 15) as u8;
                                let q1 = ((sl[j + 16] * inv + 8.5) as i32).clamp(0, 15) as u8;
                                cb[j] = q0 | (q1 << 4);
                            }
                        }
                    }
                }
            });
        }
    });

    (codes_q4, params_q4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_wht_dense_env_defaults_off() {
        assert!(!parse_wht_dense_env(None));
        assert!(!parse_wht_dense_env(Some("")));
        assert!(!parse_wht_dense_env(Some("0")));
        assert!(!parse_wht_dense_env(Some("false")));
        assert!(!parse_wht_dense_env(Some("off")));
        assert!(!parse_wht_dense_env(Some("invalid")));
        assert!(parse_wht_dense_env(Some("1")));
        assert!(parse_wht_dense_env(Some("true")));
        assert!(parse_wht_dense_env(Some("ON")));
        assert!(parse_wht_dense_env(Some("a")));
    }

    #[test]
    fn fwht128_is_self_inverse_and_orthogonal() {
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 20) % 2001) as f32 / 1000.0 - 1.0
        };
        let a: Vec<f32> = (0..512).map(|_| next()).collect();
        let b: Vec<f32> = (0..512).map(|_| next()).collect();
        let dot_orig: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();

        let mut ha = a.clone();
        let mut hb = b.clone();
        fwht128_inplace(&mut ha);
        fwht128_inplace(&mut hb);
        let dot_rot: f64 = ha.iter().zip(&hb).map(|(&x, &y)| x as f64 * y as f64).sum();
        assert!((dot_orig - dot_rot).abs() < 1e-4, "orthogonality failed: {dot_orig} vs {dot_rot}");

        fwht128_inplace(&mut ha);
        for (i, (&x, &y)) in a.iter().zip(&ha).enumerate() {
            assert!((x - y).abs() < 1e-5, "self-inverse failed at {i}: {x} vs {y}");
        }
    }

    #[test]
    fn rotate_q8_to_wht128_q4_0_preserves_inner_products_and_handles_zeros() {
        let (rows, k) = (64usize, 512usize);
        let mut s = 0xCAFE_BABE_1122_3344u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 20) % 2001) as f32 / 1000.0 - 1.0
        };
        let mut w_f32: Vec<f32> = (0..rows * k).map(|_| next() * 0.25).collect();
        // Force row 0 to all zeros to verify zero-scale safety.
        w_f32[..k].fill(0.0);

        let (c8, p8_u16) = crate::cohere_asr::quantize_q8_0_rows(&w_f32, rows, k);
        let p8: Vec<u8> = p8_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (c4, p4) = rotate_q8_to_wht128_q4_0(&c8, &p8, rows, k);
        assert_eq!(c4.len(), rows * (k / 2));
        assert_eq!(p4.len(), rows * (k / 32) * 2);

        let x: Vec<f32> = (0..k).map(|_| next()).collect();
        let mut hx = x.clone();
        fwht128_inplace(&mut hx);

        let nb = k / 32;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for r in 0..rows {
            let ref_dot: f64 = w_f32[r * k..(r + 1) * k]
                .iter()
                .zip(&x)
                .map(|(&w, &xv)| w as f64 * xv as f64)
                .sum();
            let mut got_dot = 0.0f64;
            for b in 0..nb {
                let d_bits = u16::from_le_bytes([p4[(r * nb + b) * 2], p4[(r * nb + b) * 2 + 1]]);
                let d = f16::from_bits(d_bits).to_f32() as f64;
                let cb = &c4[r * (k / 2) + b * 16..r * (k / 2) + (b + 1) * 16];
                for j in 0..16 {
                    let w0 = ((cb[j] & 0x0F) as i32 - 8) as f64 * d;
                    let w1 = ((cb[j] >> 4) as i32 - 8) as f64 * d;
                    got_dot += w0 * hx[b * 32 + j] as f64 + w1 * hx[b * 32 + j + 16] as f64;
                }
            }
            if r == 0 {
                assert_eq!(got_dot, 0.0, "all-zero row must remain exact zero");
            }
            let diff = got_dot - ref_dot;
            sq_err += diff * diff;
            sq_ref += ref_dot * ref_dot;
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        assert!(rel_rmse < 0.095, "WHT-128 Q4_0 rel_rmse too high: {rel_rmse:.4}");
    }

    #[test]
    fn rotate_q8_to_wht128_q4_0_clamps_extreme_f16_scale() {
        // Constant block of +600_000 (valid Q8_0: d ~= 4724 in f16, q = 127) has WHT-128 DC
        // bin = 600_000 * sqrt(128) ~= 6.79e6, so max_v / -8.0 overflows f16 without clamping.
        let (rows, k) = (1usize, 128usize);
        let d_h = f16::from_f32(4724.0);
        let c8 = vec![127i8 as u8; k];
        let p8: Vec<u8> = (0..k / 32).flat_map(|_| d_h.to_le_bytes()).collect();
        let (c4, p4) = rotate_q8_to_wht128_q4_0(&c8, &p8, rows, k);
        for b in 0..(k / 32) {
            let d = f16::from_bits(u16::from_le_bytes([p4[b * 2], p4[b * 2 + 1]])).to_f32();
            assert!(d.is_finite(), "block {b} produced non-finite f16 scale: {d}");
            let cb = &c4[b * 16..(b + 1) * 16];
            for j in 0..16 {
                let w0 = ((cb[j] & 0x0F) as i32 - 8) as f32 * d;
                let w1 = ((cb[j] >> 4) as i32 - 8) as f32 * d;
                assert!(w0.is_finite() && w1.is_finite(), "block {b} j={j} dequantized to NaN/Inf");
            }
        }
    }
}
