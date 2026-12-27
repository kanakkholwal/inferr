use crate::gguf::DType;
use half::{bf16, f16};

#[inline]
fn h(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i], b[i + 1]]).to_f32()
}

#[inline]
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize `n` elements of a row of type `dt` into `out` (reference path, matches ggml).
pub fn dequant_row(dt: DType, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    match dt {
        DType::F32 => {
            for i in 0..n {
                out[i] = f32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        DType::F16 => {
            for i in 0..n {
                out[i] = h(src, i * 2);
            }
        }
        DType::BF16 => {
            for i in 0..n {
                out[i] = bf16::from_le_bytes([src[i * 2], src[i * 2 + 1]]).to_f32();
            }
        }
        DType::Q8_0 => {
            for (bi, blk) in src.chunks_exact(34).take(n / 32).enumerate() {
                let d = h(blk, 0);
                for l in 0..32 {
                    out[bi * 32 + l] = d * (blk[2 + l] as i8) as f32;
                }
            }
        }
        DType::Q4K => {
            for (bi, blk) in src.chunks_exact(144).take(n / 256).enumerate() {
                let d = h(blk, 0);
                let dmin = h(blk, 2);
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                let y = &mut out[bi * 256..];
                for g in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * g, sc);
                    let (s2, m2) = scale_min_k4(2 * g + 1, sc);
                    let (d1, mm1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, mm2) = (d * s2 as f32, dmin * m2 as f32);
                    let q = &qs[g * 32..g * 32 + 32];
                    for l in 0..32 {
                        y[g * 64 + l] = d1 * (q[l] & 0xF) as f32 - mm1;
                        y[g * 64 + 32 + l] = d2 * (q[l] >> 4) as f32 - mm2;
                    }
                }
            }
        }
        DType::Q5K => {
            for (bi, blk) in src.chunks_exact(176).take(n / 256).enumerate() {
                let d = h(blk, 0);
                let dmin = h(blk, 2);
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let y = &mut out[bi * 256..];
                let (mut u1, mut u2) = (1u8, 2u8);
                for g in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * g, sc);
                    let (s2, m2) = scale_min_k4(2 * g + 1, sc);
                    let (d1, mm1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, mm2) = (d * s2 as f32, dmin * m2 as f32);
                    let q = &qs[g * 32..g * 32 + 32];
                    for l in 0..32 {
                        let hi1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                        let hi2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                        y[g * 64 + l] = d1 * ((q[l] & 0xF) + hi1) as f32 - mm1;
                        y[g * 64 + 32 + l] = d2 * ((q[l] >> 4) + hi2) as f32 - mm2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        DType::Q6K => {
            for (bi, blk) in src.chunks_exact(210).take(n / 256).enumerate() {
                let d = h(blk, 208);
                let y = &mut out[bi * 256..];
                for half_ in 0..2 {
                    let ql = &blk[half_ * 64..];
                    let qh = &blk[128 + half_ * 32..];
                    let sc = &blk[192 + half_ * 8..];
                    let yy = &mut y[half_ * 128..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        yy[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        yy[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        yy[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        yy[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
    }
}
