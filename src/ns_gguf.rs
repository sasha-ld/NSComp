// Самодетектирующийся многопоточный блочный кодек NS-GGUF (mode = 9 в NS12)
// для 100% биективного сжатия квантованных тензоров LLM: Q4_K (144 Б) и Q6_K (210 Б).
// Работает на ВСЕХ чанках многогигабайтных GGUF-моделей (не требует заголовка "GGUF" в чанке)
// и распараллеливается на все ядра CPU.

use crate::codec::is_cancelled;

const RC_TOP: u32 = 1 << 24;

pub const GGUF_KIND_Q4K: u8 = 1;
pub const GGUF_KIND_Q6K: u8 = 2;

#[derive(Clone, Copy)]
struct DualProb {
    p1: u16,
    p2: u16,
}

impl DualProb {
    #[inline(always)]
    const fn new(p: u16) -> Self {
        Self { p1: p, p2: p }
    }

    #[inline(always)]
    fn prob(&self) -> u32 {
        ((self.p1 as u32 + self.p2 as u32) >> 1).clamp(1, 4095)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool) {
        if bit {
            self.p1 += (4096 - self.p1) >> 4;
            self.p2 += (4096 - self.p2) >> 7;
        } else {
            self.p1 -= self.p1 >> 4;
            self.p2 -= self.p2 >> 7;
        }
    }
}

struct RcEnc {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl RcEnc {
    fn with_capacity(cap: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    fn shift_low(&mut self) {
        let low_hi = (self.low >> 32) as u32;
        if (self.low as u32) < 0xFF00_0000 || low_hi != 0 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(low_hi as u8));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low as u32) >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    #[inline(always)]
    fn enc_bit(&mut self, dp: &mut DualProb, bit: bool) {
        let p = dp.prob();
        let bound = (self.range >> 12) * p;
        if bit {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        dp.update(bit);
        while self.range < RC_TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

struct RcDec<'a> {
    data: &'a [u8],
    pos: usize,
    code: u32,
    range: u32,
}

impl<'a> RcDec<'a> {
    fn new(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            pos: 0,
            code: 0,
            range: u32::MAX,
        };
        for _ in 0..5 {
            let b = d.read_byte();
            d.code = (d.code << 8) | b as u32;
        }
        d
    }

    #[inline(always)]
    fn read_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    #[inline(always)]
    fn dec_bit(&mut self, dp: &mut DualProb) -> bool {
        let p = dp.prob();
        let bound = (self.range >> 12) * p;
        let bit = if self.code < bound {
            self.range = bound;
            true
        } else {
            self.code -= bound;
            self.range -= bound;
            false
        };
        dp.update(bit);
        while self.range < RC_TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | self.read_byte() as u32;
        }
        bit
    }
}

#[inline(always)]
fn enc_tree(rc: &mut RcEnc, probs: &mut [DualProb], nbits: usize, val: usize) {
    let mut sym = 1usize;
    for i in (0..nbits).rev() {
        let bit = ((val >> i) & 1) != 0;
        rc.enc_bit(&mut probs[sym], bit);
        sym = (sym << 1) | (bit as usize);
    }
}

#[inline(always)]
fn dec_tree(rc: &mut RcDec, probs: &mut [DualProb], nbits: usize) -> usize {
    let mut sym = 1usize;
    for _ in 0..nbits {
        let bit = rc.dec_bit(&mut probs[sym]);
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

/// Быстро определяет, является ли бинарный блок потоком GGUF Q4_K (kind=1) или Q6_K (kind=2),
/// возвращая `(kind, head_phase)`.
pub fn detect_gguf_block(data: &[u8]) -> Option<(u8, usize)> {
    if data.len() < 65_536 {
        return None;
    }
    if let Some(phase) = detect_q4k_phase(data) {
        return Some((GGUF_KIND_Q4K, phase));
    }
    if let Some(phase) = detect_q6k_phase(data) {
        return Some((GGUF_KIND_Q6K, phase));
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
    let mut rc = RcDec::new(comp);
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
    let mut rc = RcDec::new(comp);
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

/// Кодирует блок `data` как `mode = 9` (NS-GGUF) с заданным `(kind, head_phase)`.
pub fn encode_gguf_block(data: &[u8], kind: u8, head: usize) -> Option<Vec<u8>> {
    let stride = match kind {
        GGUF_KIND_Q4K => 144usize,
        GGUF_KIND_Q6K => 210usize,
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
        _ => unreachable!(),
    };
    let mut out = Vec::with_capacity(orig_n);
    out.extend_from_slice(head_bytes);
    out.extend_from_slice(&body);
    out.extend_from_slice(tail_bytes);
    Ok(out)
}
