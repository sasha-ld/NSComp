// Самодетектирующийся многопоточный блочный кодек NS-GGUF (mode = 9 в NS12)
// для 100% биективного сжатия квантованных тензоров LLM:
// Q4_K (144 Б), Q6_K (210 Б), Q8_0 (34 Б), Q5_K (176 Б) и IQ4_XS (136 Б).
// Работает на ВСЕХ чанках многогигабайтных GGUF-моделей (не требует заголовка "GGUF" в чанке)
// и распараллеливается на все ядра CPU.

use crate::codec::is_cancelled;
use crate::entropy::{dec_dp12, enc_dp12, DualProb12 as DualProb, RangeDecoder, RangeEncoder};

pub const GGUF_KIND_Q4K: u8 = 1;
pub const GGUF_KIND_Q6K: u8 = 2;
pub const GGUF_KIND_Q8_0: u8 = 3;
pub const GGUF_KIND_Q5K: u8 = 4;
pub const GGUF_KIND_IQ4XS: u8 = 5;

type RcEnc = RangeEncoder;
type RcDec<'a> = RangeDecoder<'a>;

#[inline(always)]
fn enc_tree(rc: &mut RcEnc, probs: &mut [DualProb], nbits: usize, val: usize) {
    let mut sym = 1usize;
    for i in (0..nbits).rev() {
        let bit = ((val >> i) & 1) != 0;
        enc_dp12::<false>(rc, &mut probs[sym], bit);
        sym = (sym << 1) | (bit as usize);
    }
}

#[inline(always)]
fn dec_tree(rc: &mut RcDec, probs: &mut [DualProb], nbits: usize) -> usize {
    let mut sym = 1usize;
    for _ in 0..nbits {
        let bit = dec_dp12::<false>(rc, &mut probs[sym]);
        sym = (sym << 1) | (bit as usize);
    }
    sym - (1usize << nbits)
}

#[inline(always)]
fn fp16_pos_mant_exp(bits: u16) -> (u32, i32) {
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        (mant, 1)
    } else {
        (mant | 0x400, exp)
    }
}

/// Детерминированный целочисленный контекст нулевой точки q_zero ≈ (dmin*mn)/(d*sc) ∈ 0..15 для Q4_K.
#[inline(always)]
fn q4k_zero_ctx(d_bits: u16, dmin_bits: u16, sc: usize, mn: usize) -> usize {
    if sc == 0 || mn == 0 {
        return 0;
    }
    let (dm, de) = fp16_pos_mant_exp(d_bits);
    let (mm, me) = fp16_pos_mant_exp(dmin_bits);
    if dm == 0 || mm == 0 {
        return 0;
    }
    let shift = me - de;
    if shift > 6 {
        return 15;
    }
    if shift < -10 {
        return 0;
    }
    let num = (mm as u64) * (mn as u64);
    let den = (dm as u64) * (sc as u64);
    let q = if shift >= 0 {
        ((num << shift) + (den >> 1)) / den
    } else {
        let s = (-shift) as u32;
        (num + ((den << s) >> 1)) / (den << s)
    };
    (q as usize).min(15)
}

/// Детерминированный целочисленный контекст нулевой точки для Q5_K:
/// `q_zero ≈ (dmin*mn)/(d*sc) ∈ 0..31`, квантованный в 16 корзин `0..15`.
#[inline(always)]
fn q5k_zero_ctx(d_bits: u16, dmin_bits: u16, sc: usize, mn: usize) -> usize {
    if sc == 0 || mn == 0 {
        return 0;
    }
    let (dm, de) = fp16_pos_mant_exp(d_bits);
    let (mm, me) = fp16_pos_mant_exp(dmin_bits);
    if dm == 0 || mm == 0 {
        return 0;
    }
    let shift = me - de;
    if shift > 7 {
        return 15;
    }
    if shift < -10 {
        return 0;
    }
    let num = (mm as u64) * (mn as u64);
    let den = (dm as u64) * (sc as u64);
    let q = if shift >= 0 {
        ((num << shift) + (den >> 1)) / den
    } else {
        let s = (-shift) as u32;
        (num + ((den << s) >> 1)) / (den << s)
    };
    ((q as usize).min(31)) >> 1
}

fn entropy_at(sample: &[u8], stride: usize, col: usize, n_rows: usize) -> f64 {
    let mut cnt = [0u32; 256];
    for r in 0..n_rows {
        cnt[sample[r * stride + col] as usize] += 1;
    }
    let nf = n_rows as f64;
    let mut h = 0.0;
    for &c in &cnt {
        if c > 0 {
            let p = c as f64 / nf;
            h -= p * p.log2();
        }
    }
    h
}

fn check_q4k_window(data: &[u8], start: usize, phase: usize) -> bool {
    let rem = start % 144;
    let delta = (phase + 144 - rem) % 144;
    let base = start + delta;
    if base + 144 * 63 > data.len() {
        return false;
    }
    let slice = &data[base..base + 144 * 63];
    let mut ok = 0usize;
    for r in 0..63 {
        let b1 = slice[r * 144 + 1];
        let b3 = slice[r * 144 + 3];
        if (b1 & 0x7F) <= 0x48 && (b3 & 0x7F) <= 0x48 {
            ok += 1;
        }
    }
    if ok < 55 {
        return false;
    }
    let h1 = entropy_at(slice, 144, 1, 63);
    let h3 = entropy_at(slice, 144, 3, 63);
    if h1 >= 4.2 || h3 >= 4.2 {
        return false;
    }
    let h20 = entropy_at(slice, 144, 20, 63);
    let h21 = entropy_at(slice, 144, 21, 63);
    let h22 = entropy_at(slice, 144, 22, 63);
    let h23 = entropy_at(slice, 144, 23, 63);
    h20 > 4.4 && h21 > 4.4 && h22 > 4.4 && h23 > 4.4 && (h20 + h21 + h22 + h23) > 19.2
}

fn detect_q4k_phase(data: &[u8]) -> Option<usize> {
    if data.len() < 144 * 64 {
        return None;
    }
    let start = (data.len() / 2).saturating_sub(144 * 32);
    let sample = &data[start..start + 144 * 64];
    for p in 0..144 {
        let mut ok = 0usize;
        for r in 0..63 {
            let b1 = sample[r * 144 + p + 1];
            let b3 = sample[r * 144 + p + 3];
            // Маскируем знаковый бит (0x7F), т.к. в llama.cpp FP16-масштабы могут иметь знак
            if (b1 & 0x7F) <= 0x48 && (b3 & 0x7F) <= 0x48 {
                ok += 1;
            }
        }
        if ok >= 55 {
            let h1 = entropy_at(&sample[p..], 144, 1, 63);
            let h3 = entropy_at(&sample[p..], 144, 3, 63);
            if h1 < 4.2 && h3 < 4.2 {
                // Проверяем все 4 фазы mod 4 внутри qs[128], чтобы полностью исключить 2/4/8/16-байтные таблицы
                let h20 = entropy_at(&sample[p..], 144, 20, 63);
                let h21 = entropy_at(&sample[p..], 144, 21, 63);
                let h22 = entropy_at(&sample[p..], 144, 22, 63);
                let h23 = entropy_at(&sample[p..], 144, 23, 63);
                if h20 > 5.0 && h21 > 5.0 && h22 > 5.0 && h23 > 5.0 {
                    let phase = (start + p) % 144;
                    // Подтверждаем ту же фазу в первой и третьей четверти блока,
                    // чтобы исключить ложные срабатывания на локальных таблицах в DLL/EXE.
                    if data.len() >= 144 * 200 {
                        let q1 = (data.len() / 4).saturating_sub(144 * 32);
                        let q3 = (data.len() * 3 / 4).saturating_sub(144 * 32);
                        if !check_q4k_window(data, q1, phase) || !check_q4k_window(data, q3, phase) {
                            continue;
                        }
                    }
                    return Some(phase);
                }
            }
        }
    }
    None
}

fn check_q6k_window(data: &[u8], start: usize, phase: usize) -> bool {
    let rem = start % 210;
    let delta = (phase + 210 - rem) % 210;
    let base = start + delta;
    if base + 210 * 47 > data.len() {
        return false;
    }
    let slice = &data[base..base + 210 * 47];
    let mut ok = 0usize;
    for r in 0..47 {
        let b = slice[r * 210 + 209];
        if (b & 0x7F) <= 0x48 {
            ok += 1;
        }
    }
    if ok < 42 {
        return false;
    }
    let hd = entropy_at(slice, 210, 209, 47);
    if hd >= 4.2 {
        return false;
    }
    let h10 = entropy_at(slice, 210, 10, 47);
    let h11 = entropy_at(slice, 210, 11, 47);
    let h12 = entropy_at(slice, 210, 12, 47);
    let h13 = entropy_at(slice, 210, 13, 47);
    h10 > 4.2 && h11 > 4.2 && h12 > 4.2 && h13 > 4.2 && (h10 + h11 + h12 + h13) > 18.0
}

fn detect_q6k_phase(data: &[u8]) -> Option<usize> {
    if data.len() < 210 * 48 {
        return None;
    }
    let start = (data.len() / 2).saturating_sub(210 * 24);
    let sample = &data[start..start + 210 * 48];
    for p in 0..210 {
        let mut ok = 0usize;
        for r in 0..47 {
            let b = sample[r * 210 + p + 209];
            // В llama.cpp FP16 d у Q6_K знаковый (0x00, 0x01, 0x80, 0x81...), поэтому проверяем (b & 0x7F) <= 0x48
            if (b & 0x7F) <= 0x48 {
                ok += 1;
            }
        }
        if ok >= 42 {
            let hd = entropy_at(&sample[p..], 210, 209, 47);
            if hd < 4.2 {
                let h10 = entropy_at(&sample[p..], 210, 10, 47);
                let h11 = entropy_at(&sample[p..], 210, 11, 47);
                let h12 = entropy_at(&sample[p..], 210, 12, 47);
                let h13 = entropy_at(&sample[p..], 210, 13, 47);
                if h10 > 4.6 && h11 > 4.6 && h12 > 4.6 && h13 > 4.6 {
                    let phase = (start + p) % 210;
                    // Подтверждаем ту же фазу в первой и третьей четверти блока.
                    if data.len() >= 210 * 160 {
                        let q1 = (data.len() / 4).saturating_sub(210 * 24);
                        let q3 = (data.len() * 3 / 4).saturating_sub(210 * 24);
                        if !check_q6k_window(data, q1, phase) || !check_q6k_window(data, q3, phase) {
                            continue;
                        }
                    }
                    return Some(phase);
                }
            }
        }
    }
    None
}

fn check_q5k_window(data: &[u8], start: usize, phase: usize) -> bool {
    let rem = start % 176;
    let delta = (phase + 176 - rem) % 176;
    let base = start + delta;
    if base + 176 * 63 > data.len() {
        return false;
    }
    let slice = &data[base..base + 176 * 63];
    let mut ok = 0usize;
    for r in 0..63 {
        let b1 = slice[r * 176 + 1];
        let b3 = slice[r * 176 + 3];
        if (b1 & 0x7F) <= 0x48 && (b3 & 0x7F) <= 0x48 {
            ok += 1;
        }
    }
    if ok < 55 {
        return false;
    }
    let h1 = entropy_at(slice, 176, 1, 63);
    let h3 = entropy_at(slice, 176, 3, 63);
    if h1 >= 4.2 || h3 >= 4.2 {
        return false;
    }
    let h52 = entropy_at(slice, 176, 52, 63);
    let h53 = entropy_at(slice, 176, 53, 63);
    let h54 = entropy_at(slice, 176, 54, 63);
    let h55 = entropy_at(slice, 176, 55, 63);
    h52 > 4.4 && h53 > 4.4 && h54 > 4.4 && h55 > 4.4 && (h52 + h53 + h54 + h55) > 19.2
}

fn detect_q5k_phase(data: &[u8]) -> Option<usize> {
    if data.len() < 176 * 64 {
        return None;
    }
    let start = (data.len() / 2).saturating_sub(176 * 32);
    let sample = &data[start..start + 176 * 64];
    for p in 0..176 {
        let mut ok = 0usize;
        for r in 0..63 {
            let b1 = sample[r * 176 + p + 1];
            let b3 = sample[r * 176 + p + 3];
            if (b1 & 0x7F) <= 0x48 && (b3 & 0x7F) <= 0x48 {
                ok += 1;
            }
        }
        if ok >= 55 {
            let h1 = entropy_at(&sample[p..], 176, 1, 63);
            let h3 = entropy_at(&sample[p..], 176, 3, 63);
            if h1 < 4.2 && h3 < 4.2 {
                let h52 = entropy_at(&sample[p..], 176, 52, 63);
                let h53 = entropy_at(&sample[p..], 176, 53, 63);
                let h54 = entropy_at(&sample[p..], 176, 54, 63);
                let h55 = entropy_at(&sample[p..], 176, 55, 63);
                if h52 > 5.0 && h53 > 5.0 && h54 > 5.0 && h55 > 5.0 {
                    let phase = (start + p) % 176;
                    if data.len() >= 176 * 200 {
                        let q1 = (data.len() / 4).saturating_sub(176 * 32);
                        let q3 = (data.len() * 3 / 4).saturating_sub(176 * 32);
                        if !check_q5k_window(data, q1, phase) || !check_q5k_window(data, q3, phase) {
                            continue;
                        }
                    }
                    return Some(phase);
                }
            }
        }
    }
    None
}

fn check_iq4xs_window(data: &[u8], start: usize, phase: usize) -> bool {
    let rem = start % 136;
    let delta = (phase + 136 - rem) % 136;
    let base = start + delta;
    if base + 136 * 63 > data.len() {
        return false;
    }
    let slice = &data[base..base + 136 * 63];
    let mut ok = 0usize;
    for r in 0..63 {
        let b1 = slice[r * 136 + 1];
        if (b1 & 0x7F) <= 0x48 {
            ok += 1;
        }
    }
    if ok < 55 {
        return false;
    }
    let h0 = entropy_at(slice, 136, 0, 63);
    let h1 = entropy_at(slice, 136, 1, 63);
    if h1 >= 4.2 || h0 <= h1 + 0.4 {
        return false;
    }
    let h2 = entropy_at(slice, 136, 2, 63);
    let h3 = entropy_at(slice, 136, 3, 63);
    if h2 >= 5.6 || h3 >= 5.6 {
        return false;
    }
    let h12 = entropy_at(slice, 136, 12, 63);
    let h13 = entropy_at(slice, 136, 13, 63);
    let h14 = entropy_at(slice, 136, 14, 63);
    let h15 = entropy_at(slice, 136, 15, 63);
    h12 > 4.4 && h13 > 4.4 && h14 > 4.4 && h15 > 4.4 && (h12 + h13 + h14 + h15) > 19.2
}

fn detect_iq4xs_phase(data: &[u8]) -> Option<usize> {
    if data.len() < 136 * 64 {
        return None;
    }
    let start = (data.len() / 2).saturating_sub(136 * 32);
    let sample = &data[start..start + 136 * 64];
    for p in 0..136 {
        let mut ok = 0usize;
        for r in 0..63 {
            let b1 = sample[r * 136 + p + 1];
            if (b1 & 0x7F) <= 0x48 {
                ok += 1;
            }
        }
        if ok >= 55 {
            let h0 = entropy_at(&sample[p..], 136, 0, 63);
            let h1 = entropy_at(&sample[p..], 136, 1, 63);
            let h2 = entropy_at(&sample[p..], 136, 2, 63);
            let h3 = entropy_at(&sample[p..], 136, 3, 63);
            if h1 < 4.2 && h0 > h1 + 0.5 && h2 < 5.6 && h3 < 5.6 {
                let h12 = entropy_at(&sample[p..], 136, 12, 63);
                let h13 = entropy_at(&sample[p..], 136, 13, 63);
                let h14 = entropy_at(&sample[p..], 136, 14, 63);
                let h15 = entropy_at(&sample[p..], 136, 15, 63);
                if h12 > 5.0 && h13 > 5.0 && h14 > 5.0 && h15 > 5.0 {
                    let phase = (start + p) % 136;
                    if data.len() >= 136 * 200 {
                        let q1 = (data.len() / 4).saturating_sub(136 * 32);
                        let q3 = (data.len() * 3 / 4).saturating_sub(136 * 32);
                        if !check_iq4xs_window(data, q1, phase) || !check_iq4xs_window(data, q3, phase) {
                            continue;
                        }
                    }
                    return Some(phase);
                }
            }
        }
    }
    None
}

fn check_q8_0_window(data: &[u8], start: usize, phase: usize) -> bool {
    let rem = start % 34;
    let delta = (phase + 34 - rem) % 34;
    let base = start + delta;
    if base + 34 * 127 > data.len() {
        return false;
    }
    let slice = &data[base..base + 34 * 127];
    let mut ok = 0usize;
    let mut abs_sum = 0u64;
    for r in 0..127 {
        let row = &slice[r * 34..(r + 1) * 34];
        if (row[1] & 0x7F) <= 0x48 {
            ok += 1;
        }
        for &b in &row[2..34] {
            abs_sum += (b as i8).unsigned_abs() as u64;
        }
    }
    if ok < 114 {
        return false;
    }
    // В реальных Q8_0-тензорах веса центрированы вокруг 0 (mean(|i8|) << 64.0)
    if abs_sum >= (127 * 32 * 58) as u64 {
        return false;
    }
    let h0 = entropy_at(slice, 34, 0, 127);
    let h1 = entropy_at(slice, 34, 1, 127);
    if h1 >= 3.8 || h0 <= h1 + 0.8 {
        return false;
    }
    let ha = entropy_at(slice, 34, 2, 127);
    let hb = entropy_at(slice, 34, 9, 127);
    let hc = entropy_at(slice, 34, 16, 127);
    let hd = entropy_at(slice, 34, 23, 127);
    ha > 4.5 && hb > 4.5 && hc > 4.5 && hd > 4.5 && (ha + hb + hc + hd) > 19.5
}

fn detect_q8_0_phase(data: &[u8]) -> Option<usize> {
    if data.len() < 34 * 128 {
        return None;
    }
    let start = (data.len() / 2).saturating_sub(34 * 64);
    let sample = &data[start..start + 34 * 128];
    for p in 0..34 {
        let mut ok = 0usize;
        for r in 0..127 {
            let b1 = sample[r * 34 + p + 1];
            if (b1 & 0x7F) <= 0x48 {
                ok += 1;
            }
        }
        if ok >= 114 {
            let h0 = entropy_at(&sample[p..], 34, 0, 127);
            let h1 = entropy_at(&sample[p..], 34, 1, 127);
            if h1 < 3.8 && h0 > h1 + 0.8 {
                let ha = entropy_at(&sample[p..], 34, 2, 127);
                let hb = entropy_at(&sample[p..], 34, 9, 127);
                let hc = entropy_at(&sample[p..], 34, 16, 127);
                let hd = entropy_at(&sample[p..], 34, 23, 127);
                if ha > 5.0 && hb > 5.0 && hc > 5.0 && hd > 5.0 {
                    let mut abs_sum = 0u64;
                    for r in 0..127 {
                        let row = &sample[r * 34 + p..r * 34 + p + 34];
                        for &b in &row[2..34] {
                            abs_sum += (b as i8).unsigned_abs() as u64;
                        }
                    }
                    if abs_sum >= (127 * 32 * 58) as u64 {
                        continue;
                    }
                    let phase = (start + p) % 34;
                    if data.len() >= 34 * 400 {
                        let q1 = (data.len() / 4).saturating_sub(34 * 64);
                        let q3 = (data.len() * 3 / 4).saturating_sub(34 * 64);
                        if !check_q8_0_window(data, q1, phase) || !check_q8_0_window(data, q3, phase) {
                            continue;
                        }
                    }
                    return Some(phase);
                }
            }
        }
    }
    None
}

/// Быстро определяет, является ли бинарный блок потоком GGUF
/// (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` или `Q8_0`), возвращая `(kind, head_phase)`.
pub fn detect_gguf_block(data: &[u8]) -> Option<(u8, usize)> {
    if data.len() < 65_536 {
        return None;
    }
    if let Some(phase) = detect_q4k_phase(data) {
        return Some((GGUF_KIND_Q4K, phase));
    }
    if let Some(phase) = detect_q5k_phase(data) {
        return Some((GGUF_KIND_Q5K, phase));
    }
    if let Some(phase) = detect_q6k_phase(data) {
        return Some((GGUF_KIND_Q6K, phase));
    }
    if let Some(phase) = detect_iq4xs_phase(data) {
        return Some((GGUF_KIND_IQ4XS, phase));
    }
    if let Some(phase) = detect_q8_0_phase(data) {
        return Some((GGUF_KIND_Q8_0, phase));
    }
    None
}

fn encode_q4k_aligned(data: &[u8]) -> Option<Vec<u8>> {
    let count = data.len() / 144;
    let mut rc = RcEnc::with_capacity(data.len());
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut m_hi_p = [DualProb::new(2048); 256];
    let mut m_lo_p = [DualProb::new(2048); 256];
    let mut sc_p = [DualProb::new(2048); 64];
    let mut mn_p = [DualProb::new(2048); 64];
    let mut q_p = [[DualProb::new(2048); 16]; 16];

    for b in 0..count {
        if (b & 1023) == 0 && is_cancelled() {
            return None;
        }
        let s = &data[b * 144..(b + 1) * 144];
        enc_tree(&mut rc, &mut d_hi_p, 8, s[1] as usize);
        enc_tree(&mut rc, &mut d_lo_p, 8, s[0] as usize);
        enc_tree(&mut rc, &mut m_hi_p, 8, s[3] as usize);
        enc_tree(&mut rc, &mut m_lo_p, 8, s[2] as usize);
        let d_bits = u16::from_le_bytes([s[0], s[1]]);
        let dmin_bits = u16::from_le_bytes([s[2], s[3]]);

        let sc_raw = &s[4..16];
        let mut sc = [0usize; 8];
        let mut mn = [0usize; 8];
        for j in 0..4 {
            sc[j] = (sc_raw[j] & 63) as usize;
            mn[j] = (sc_raw[j + 4] & 63) as usize;
            sc[j + 4] = ((sc_raw[j + 8] & 15) | ((sc_raw[j] >> 6) << 4)) as usize;
            mn[j + 4] = ((sc_raw[j + 8] >> 4) | ((sc_raw[j + 4] >> 6) << 4)) as usize;
        }
        for j in 0..8 {
            enc_tree(&mut rc, &mut sc_p, 6, sc[j]);
            enc_tree(&mut rc, &mut mn_p, 6, mn[j]);
        }

        let qs = &s[16..144];
        for g in 0..4 {
            let c_lo = q4k_zero_ctx(d_bits, dmin_bits, sc[g * 2], mn[g * 2]);
            let c_hi = q4k_zero_ctx(d_bits, dmin_bits, sc[g * 2 + 1], mn[g * 2 + 1]);
            let qslice = &qs[g * 32..(g + 1) * 32];
            for &byte in qslice {
                enc_tree(&mut rc, &mut q_p[c_lo], 4, (byte & 0xF) as usize);
                enc_tree(&mut rc, &mut q_p[c_hi], 4, (byte >> 4) as usize);
            }
        }
    }
    Some(rc.finish())
}

fn decode_q4k_aligned(comp: &[u8], count: usize) -> Vec<u8> {
    let mut rc = RcDec::new_padded(comp);
    let mut out = vec![0u8; count * 144];
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut m_hi_p = [DualProb::new(2048); 256];
    let mut m_lo_p = [DualProb::new(2048); 256];
    let mut sc_p = [DualProb::new(2048); 64];
    let mut mn_p = [DualProb::new(2048); 64];
    let mut q_p = [[DualProb::new(2048); 16]; 16];

    for b in 0..count {
        let s = &mut out[b * 144..(b + 1) * 144];
        s[1] = dec_tree(&mut rc, &mut d_hi_p, 8) as u8;
        s[0] = dec_tree(&mut rc, &mut d_lo_p, 8) as u8;
        s[3] = dec_tree(&mut rc, &mut m_hi_p, 8) as u8;
        s[2] = dec_tree(&mut rc, &mut m_lo_p, 8) as u8;
        let d_bits = u16::from_le_bytes([s[0], s[1]]);
        let dmin_bits = u16::from_le_bytes([s[2], s[3]]);

        let mut sc = [0usize; 8];
        let mut mn = [0usize; 8];
        for j in 0..8 {
            sc[j] = dec_tree(&mut rc, &mut sc_p, 6);
            mn[j] = dec_tree(&mut rc, &mut mn_p, 6);
        }
        for j in 0..4 {
            s[4 + j] = (sc[j] as u8) | (((sc[j + 4] >> 4) as u8) << 6);
            s[8 + j] = (mn[j] as u8) | (((mn[j + 4] >> 4) as u8) << 6);
            s[12 + j] = ((sc[j + 4] & 15) as u8) | (((mn[j + 4] & 15) as u8) << 4);
        }

        for g in 0..4 {
            let c_lo = q4k_zero_ctx(d_bits, dmin_bits, sc[g * 2], mn[g * 2]);
            let c_hi = q4k_zero_ctx(d_bits, dmin_bits, sc[g * 2 + 1], mn[g * 2 + 1]);
            for k in 0..32 {
                let lo = dec_tree(&mut rc, &mut q_p[c_lo], 4) as u8;
                let hi = dec_tree(&mut rc, &mut q_p[c_hi], 4) as u8;
                s[16 + g * 32 + k] = lo | (hi << 4);
            }
        }
    }
    out
}

fn encode_q6k_aligned(data: &[u8]) -> Option<Vec<u8>> {
    let count = data.len() / 210;
    let mut rc = RcEnc::with_capacity(data.len());
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut sc_p = [DualProb::new(2048); 256];
    let mut q_p = [[DualProb::new(2048); 64]; 4];

    for b in 0..count {
        if (b & 1023) == 0 && is_cancelled() {
            return None;
        }
        let s = &data[b * 210..(b + 1) * 210];
        enc_tree(&mut rc, &mut d_hi_p, 8, s[209] as usize);
        enc_tree(&mut rc, &mut d_lo_p, 8, s[208] as usize);
        let mut sc_bucket = [0usize; 16];
        for j in 0..16 {
            let v = s[192 + j] as i8;
            let zz = ((v << 1) ^ (v >> 7)) as u8;
            enc_tree(&mut rc, &mut sc_p, 8, zz as usize);
            let av = v.unsigned_abs();
            sc_bucket[j] = if av < 8 { 0 } else if av < 16 { 1 } else if av < 32 { 2 } else { 3 };
        }
        let ql = &s[0..128];
        let qh = &s[128..192];
        for half in 0..2 {
            let qlo = &ql[half * 64..(half + 1) * 64];
            let qhi = &qh[half * 32..(half + 1) * 32];
            let sb = half * 8;
            for l in 0..32 {
                let is_hi = l >> 4;
                let h = qhi[l];
                let q1 = ((qlo[l] & 0xF) | ((h & 3) << 4)) as usize;
                let q2 = ((qlo[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) as usize;
                let q3 = ((qlo[l] >> 4) | (((h >> 4) & 3) << 4)) as usize;
                let q4 = ((qlo[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as usize;
                enc_tree(&mut rc, &mut q_p[sc_bucket[sb + is_hi]], 6, q1);
                enc_tree(&mut rc, &mut q_p[sc_bucket[sb + is_hi + 2]], 6, q2);
                enc_tree(&mut rc, &mut q_p[sc_bucket[sb + is_hi + 4]], 6, q3);
                enc_tree(&mut rc, &mut q_p[sc_bucket[sb + is_hi + 6]], 6, q4);
            }
        }
    }
    Some(rc.finish())
}

fn decode_q6k_aligned(comp: &[u8], count: usize) -> Vec<u8> {
    let mut rc = RcDec::new_padded(comp);
    let mut out = vec![0u8; count * 210];
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut sc_p = [DualProb::new(2048); 256];
    let mut q_p = [[DualProb::new(2048); 64]; 4];

    for b in 0..count {
        let s = &mut out[b * 210..(b + 1) * 210];
        s[209] = dec_tree(&mut rc, &mut d_hi_p, 8) as u8;
        s[208] = dec_tree(&mut rc, &mut d_lo_p, 8) as u8;
        let mut sc_bucket = [0usize; 16];
        for j in 0..16 {
            let zz = dec_tree(&mut rc, &mut sc_p, 8) as u8;
            let v = ((zz >> 1) as i8) ^ (-((zz & 1) as i8));
            s[192 + j] = v as u8;
            let av = v.unsigned_abs();
            sc_bucket[j] = if av < 8 { 0 } else if av < 16 { 1 } else if av < 32 { 2 } else { 3 };
        }
        for half in 0..2 {
            let ql_base = half * 64;
            let qh_base = 128 + half * 32;
            let sb = half * 8;
            for l in 0..32 {
                let is_hi = l >> 4;
                let q1 = dec_tree(&mut rc, &mut q_p[sc_bucket[sb + is_hi]], 6) as u8;
                let q2 = dec_tree(&mut rc, &mut q_p[sc_bucket[sb + is_hi + 2]], 6) as u8;
                let q3 = dec_tree(&mut rc, &mut q_p[sc_bucket[sb + is_hi + 4]], 6) as u8;
                let q4 = dec_tree(&mut rc, &mut q_p[sc_bucket[sb + is_hi + 6]], 6) as u8;
                s[ql_base + l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
                s[ql_base + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
                s[qh_base + l] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
            }
        }
    }
    out
}

fn encode_q8_0_aligned(data: &[u8]) -> Option<Vec<u8>> {
    let count = data.len() / 34;
    let mut rc = RcEnc::with_capacity(data.len());
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut mag_p = [[DualProb::new(2048); 128]; 2];
    let mut neg128_p = DualProb::new(16);
    let mut sign_p = [DualProb::new(2048); 2];

    for b in 0..count {
        if (b & 4095) == 0 && is_cancelled() {
            return None;
        }
        let s = &data[b * 34..(b + 1) * 34];
        enc_tree(&mut rc, &mut d_hi_p, 8, s[1] as usize);
        enc_tree(&mut rc, &mut d_lo_p, 8, s[0] as usize);
        let d_exp = ((u16::from_le_bytes([s[0], s[1]]) >> 10) & 0x1F) as usize;
        let exp_ctx = usize::from(d_exp >= 12);
        let mp = &mut mag_p[exp_ctx];
        let mut prev_sign = 0usize;
        for &raw in &s[2..34] {
            let v = raw as i8;
            if v == 0 {
                enc_tree(&mut rc, mp, 7, 0);
                enc_dp12::<false>(&mut rc, &mut neg128_p, false);
            } else if v == i8::MIN {
                enc_tree(&mut rc, mp, 7, 0);
                enc_dp12::<false>(&mut rc, &mut neg128_p, true);
                prev_sign = 1;
            } else {
                let mag = v.unsigned_abs() as usize;
                let neg = v < 0;
                enc_tree(&mut rc, mp, 7, mag);
                enc_dp12::<false>(&mut rc, &mut sign_p[prev_sign], neg);
                prev_sign = usize::from(neg);
            }
        }
    }
    Some(rc.finish())
}

fn decode_q8_0_aligned(comp: &[u8], count: usize) -> Vec<u8> {
    let mut rc = RcDec::new_padded(comp);
    let mut out = vec![0u8; count * 34];
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut mag_p = [[DualProb::new(2048); 128]; 2];
    let mut neg128_p = DualProb::new(16);
    let mut sign_p = [DualProb::new(2048); 2];

    for b in 0..count {
        let s = &mut out[b * 34..(b + 1) * 34];
        s[1] = dec_tree(&mut rc, &mut d_hi_p, 8) as u8;
        s[0] = dec_tree(&mut rc, &mut d_lo_p, 8) as u8;
        let d_exp = ((u16::from_le_bytes([s[0], s[1]]) >> 10) & 0x1F) as usize;
        let exp_ctx = usize::from(d_exp >= 12);
        let mp = &mut mag_p[exp_ctx];
        let mut prev_sign = 0usize;
        for k in 0..32 {
            let mag = dec_tree(&mut rc, mp, 7) as i8;
            let v: i8 = if mag == 0 {
                if dec_dp12::<false>(&mut rc, &mut neg128_p) {
                    prev_sign = 1;
                    i8::MIN
                } else {
                    0
                }
            } else {
                let neg = dec_dp12::<false>(&mut rc, &mut sign_p[prev_sign]);
                prev_sign = usize::from(neg);
                if neg { -mag } else { mag }
            };
            s[2 + k] = v as u8;
        }
    }
    out
}

fn encode_q5k_aligned(data: &[u8]) -> Option<Vec<u8>> {
    let count = data.len() / 176;
    let mut rc = RcEnc::with_capacity(data.len());
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut m_hi_p = [DualProb::new(2048); 256];
    let mut m_lo_p = [DualProb::new(2048); 256];
    let mut sc_p = [DualProb::new(2048); 64];
    let mut mn_p = [DualProb::new(2048); 64];
    let mut q_p = [[DualProb::new(2048); 32]; 16];

    for b in 0..count {
        if (b & 1023) == 0 && is_cancelled() {
            return None;
        }
        let s = &data[b * 176..(b + 1) * 176];
        enc_tree(&mut rc, &mut d_hi_p, 8, s[1] as usize);
        enc_tree(&mut rc, &mut d_lo_p, 8, s[0] as usize);
        enc_tree(&mut rc, &mut m_hi_p, 8, s[3] as usize);
        enc_tree(&mut rc, &mut m_lo_p, 8, s[2] as usize);
        let d_bits = u16::from_le_bytes([s[0], s[1]]);
        let dmin_bits = u16::from_le_bytes([s[2], s[3]]);

        let sc_raw = &s[4..16];
        let mut sc = [0usize; 8];
        let mut mn = [0usize; 8];
        for j in 0..4 {
            sc[j] = (sc_raw[j] & 63) as usize;
            mn[j] = (sc_raw[j + 4] & 63) as usize;
            sc[j + 4] = ((sc_raw[j + 8] & 15) | ((sc_raw[j] >> 6) << 4)) as usize;
            mn[j + 4] = ((sc_raw[j + 8] >> 4) | ((sc_raw[j + 4] >> 6) << 4)) as usize;
        }
        for j in 0..8 {
            enc_tree(&mut rc, &mut sc_p, 6, sc[j]);
            enc_tree(&mut rc, &mut mn_p, 6, mn[j]);
        }

        let qh = &s[16..48];
        let qs = &s[48..176];
        for g in 0..4 {
            let c_lo = q5k_zero_ctx(d_bits, dmin_bits, sc[g * 2], mn[g * 2]);
            let c_hi = q5k_zero_ctx(d_bits, dmin_bits, sc[g * 2 + 1], mn[g * 2 + 1]);
            let sh_lo = g * 2;
            let sh_hi = g * 2 + 1;
            let qslice = &qs[g * 32..(g + 1) * 32];
            for k in 0..32 {
                let byte = qslice[k];
                let hb = qh[k];
                let q_lo = ((byte & 0xF) | (((hb >> sh_lo) & 1) << 4)) as usize;
                let q_hi = ((byte >> 4) | (((hb >> sh_hi) & 1) << 4)) as usize;
                enc_tree(&mut rc, &mut q_p[c_lo], 5, q_lo);
                enc_tree(&mut rc, &mut q_p[c_hi], 5, q_hi);
            }
        }
    }
    Some(rc.finish())
}

fn decode_q5k_aligned(comp: &[u8], count: usize) -> Vec<u8> {
    let mut rc = RcDec::new_padded(comp);
    let mut out = vec![0u8; count * 176];
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut m_hi_p = [DualProb::new(2048); 256];
    let mut m_lo_p = [DualProb::new(2048); 256];
    let mut sc_p = [DualProb::new(2048); 64];
    let mut mn_p = [DualProb::new(2048); 64];
    let mut q_p = [[DualProb::new(2048); 32]; 16];

    for b in 0..count {
        let s = &mut out[b * 176..(b + 1) * 176];
        s[1] = dec_tree(&mut rc, &mut d_hi_p, 8) as u8;
        s[0] = dec_tree(&mut rc, &mut d_lo_p, 8) as u8;
        s[3] = dec_tree(&mut rc, &mut m_hi_p, 8) as u8;
        s[2] = dec_tree(&mut rc, &mut m_lo_p, 8) as u8;
        let d_bits = u16::from_le_bytes([s[0], s[1]]);
        let dmin_bits = u16::from_le_bytes([s[2], s[3]]);

        let mut sc = [0usize; 8];
        let mut mn = [0usize; 8];
        for j in 0..8 {
            sc[j] = dec_tree(&mut rc, &mut sc_p, 6);
            mn[j] = dec_tree(&mut rc, &mut mn_p, 6);
        }
        for j in 0..4 {
            s[4 + j] = (sc[j] as u8) | (((sc[j + 4] >> 4) as u8) << 6);
            s[8 + j] = (mn[j] as u8) | (((mn[j + 4] >> 4) as u8) << 6);
            s[12 + j] = ((sc[j + 4] & 15) as u8) | (((mn[j + 4] & 15) as u8) << 4);
        }

        for g in 0..4 {
            let c_lo = q5k_zero_ctx(d_bits, dmin_bits, sc[g * 2], mn[g * 2]);
            let c_hi = q5k_zero_ctx(d_bits, dmin_bits, sc[g * 2 + 1], mn[g * 2 + 1]);
            let sh_lo = g * 2;
            let sh_hi = g * 2 + 1;
            for k in 0..32 {
                let q_lo = dec_tree(&mut rc, &mut q_p[c_lo], 5) as u8;
                let q_hi = dec_tree(&mut rc, &mut q_p[c_hi], 5) as u8;
                s[48 + g * 32 + k] = (q_lo & 0xF) | ((q_hi & 0xF) << 4);
                s[16 + k] |= ((q_lo >> 4) << sh_lo) | ((q_hi >> 4) << sh_hi);
            }
        }
    }
    out
}

fn encode_iq4xs_aligned(data: &[u8]) -> Option<Vec<u8>> {
    let count = data.len() / 136;
    let mut rc = RcEnc::with_capacity(data.len());
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut sc_p = [DualProb::new(2048); 64];
    let mut q_p = [[DualProb::new(2048); 16]; 4];

    for b in 0..count {
        if (b & 1023) == 0 && is_cancelled() {
            return None;
        }
        let s = &data[b * 136..(b + 1) * 136];
        enc_tree(&mut rc, &mut d_hi_p, 8, s[1] as usize);
        enc_tree(&mut rc, &mut d_lo_p, 8, s[0] as usize);
        let scales_h = u16::from_le_bytes([s[2], s[3]]);
        let scales_l = &s[4..8];
        let mut sb_ctx = [0usize; 8];
        for ib in 0..8 {
            let lo4 = ((scales_l[ib >> 1] >> ((ib & 1) * 4)) & 0xF) as usize;
            let hi2 = ((scales_h >> (2 * ib)) & 3) as usize;
            let sc = lo4 | (hi2 << 4);
            enc_tree(&mut rc, &mut sc_p, 6, sc);
            let mag = (sc as i32 - 32).unsigned_abs();
            sb_ctx[ib] = if mag < 4 { 0 } else if mag < 10 { 1 } else if mag < 20 { 2 } else { 3 };
        }
        let qs = &s[8..136];
        for ib in 0..8 {
            let qp = &mut q_p[sb_ctx[ib]];
            let qslice = &qs[ib * 16..(ib + 1) * 16];
            for &byte in qslice {
                enc_tree(&mut rc, qp, 4, (byte & 0xF) as usize);
                enc_tree(&mut rc, qp, 4, (byte >> 4) as usize);
            }
        }
    }
    Some(rc.finish())
}

fn decode_iq4xs_aligned(comp: &[u8], count: usize) -> Vec<u8> {
    let mut rc = RcDec::new_padded(comp);
    let mut out = vec![0u8; count * 136];
    let mut d_hi_p = [DualProb::new(2048); 256];
    let mut d_lo_p = [DualProb::new(2048); 256];
    let mut sc_p = [DualProb::new(2048); 64];
    let mut q_p = [[DualProb::new(2048); 16]; 4];

    for b in 0..count {
        let s = &mut out[b * 136..(b + 1) * 136];
        s[1] = dec_tree(&mut rc, &mut d_hi_p, 8) as u8;
        s[0] = dec_tree(&mut rc, &mut d_lo_p, 8) as u8;
        let mut scales_h = 0u16;
        let mut sb_ctx = [0usize; 8];
        for ib in 0..8 {
            let sc = dec_tree(&mut rc, &mut sc_p, 6);
            let lo4 = (sc & 0xF) as u8;
            let hi2 = ((sc >> 4) & 3) as u16;
            scales_h |= hi2 << (2 * ib);
            s[4 + (ib >> 1)] |= lo4 << ((ib & 1) * 4);
            let mag = (sc as i32 - 32).unsigned_abs();
            sb_ctx[ib] = if mag < 4 { 0 } else if mag < 10 { 1 } else if mag < 20 { 2 } else { 3 };
        }
        let sh_le = scales_h.to_le_bytes();
        s[2] = sh_le[0];
        s[3] = sh_le[1];
        for ib in 0..8 {
            let qp = &mut q_p[sb_ctx[ib]];
            for k in 0..16 {
                let lo = dec_tree(&mut rc, qp, 4) as u8;
                let hi = dec_tree(&mut rc, qp, 4) as u8;
                s[8 + ib * 16 + k] = lo | (hi << 4);
            }
        }
    }
    out
}

/// Кодирует блок `data` как `mode = 9` (NS-GGUF) с заданным `(kind, head_phase)`.
pub fn encode_gguf_block(data: &[u8], kind: u8, head: usize) -> Option<Vec<u8>> {
    let stride = match kind {
        GGUF_KIND_Q4K => 144usize,
        GGUF_KIND_Q6K => 210usize,
        GGUF_KIND_Q8_0 => 34usize,
        GGUF_KIND_Q5K => 176usize,
        GGUF_KIND_IQ4XS => 136usize,
        _ => return None,
    };
    if head >= stride || data.len() < head + stride {
        return None;
    }
    let count = (data.len() - head) / stride;
    let body_end = head + count * stride;
    let tail = data.len() - body_end;
    if tail >= stride {
        return None;
    }
    let body = &data[head..body_end];
    let rc_bytes = match kind {
        GGUF_KIND_Q4K => encode_q4k_aligned(body)?,
        GGUF_KIND_Q6K => encode_q6k_aligned(body)?,
        GGUF_KIND_Q8_0 => encode_q8_0_aligned(body)?,
        GGUF_KIND_Q5K => encode_q5k_aligned(body)?,
        GGUF_KIND_IQ4XS => encode_iq4xs_aligned(body)?,
        _ => return None,
    };
    let mut out = Vec::with_capacity(3 + head + tail + rc_bytes.len());
    out.push(kind);
    out.push(head as u8);
    out.push(tail as u8);
    out.extend_from_slice(&data[..head]);
    out.extend_from_slice(&data[body_end..]);
    out.extend_from_slice(&rc_bytes);
    Some(out)
}

/// Декодирует полезную нагрузку блока `mode = 9` (NS-GGUF).
pub fn decode_gguf_block(payload: &[u8], orig_n: usize) -> Result<Vec<u8>, String> {
    if payload.len() < 3 {
        return Err("Повреждённый заголовок блока NS-GGUF".into());
    }
    let kind = payload[0];
    let head = payload[1] as usize;
    let tail = payload[2] as usize;
    let stride = match kind {
        GGUF_KIND_Q4K => 144usize,
        GGUF_KIND_Q6K => 210usize,
        GGUF_KIND_Q8_0 => 34usize,
        GGUF_KIND_Q5K => 176usize,
        GGUF_KIND_IQ4XS => 136usize,
        _ => return Err(format!("Неизвестный тип блока NS-GGUF: {}", kind)),
    };
    if orig_n > 128 * 1024 * 1024
        || head >= stride
        || tail >= stride
        || head + tail > orig_n
        || 3 + head + tail + 5 > payload.len()
    {
        return Err("Некорректные границы блока NS-GGUF".into());
    }
    let body_len = orig_n - head - tail;
    if body_len % stride != 0 {
        return Err("Невыровненный размер тела блока NS-GGUF".into());
    }
    let count = body_len / stride;
    let head_bytes = &payload[3..3 + head];
    let tail_bytes = &payload[3 + head..3 + head + tail];
    let rc_bytes = &payload[3 + head + tail..];

    let body = match kind {
        GGUF_KIND_Q4K => decode_q4k_aligned(rc_bytes, count),
        GGUF_KIND_Q6K => decode_q6k_aligned(rc_bytes, count),
        GGUF_KIND_Q8_0 => decode_q8_0_aligned(rc_bytes, count),
        GGUF_KIND_Q5K => decode_q5k_aligned(rc_bytes, count),
        GGUF_KIND_IQ4XS => decode_iq4xs_aligned(rc_bytes, count),
        _ => unreachable!(),
    };
    let mut out = Vec::with_capacity(orig_n);
    out.extend_from_slice(head_bytes);
    out.extend_from_slice(&body);
    out.extend_from_slice(tail_bytes);
    Ok(out)
}
