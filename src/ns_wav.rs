//! NS-WAV-LPC: биективный lossless-кодек для WAV PCM-16 / PCM-24 (моно и стерео).
//! Архитектура: блоки по 4096 фреймов -> 4-режимная стерео-декорреляция (L/R, L/S, S/R, FLAC Mid/Side)
//! -> wasted LSBs -> адаптивный LPC (Левинсон–Дурбин, порядок 0..=12, 12-битное квантование)
//! -> DualProb 32-bit Range Coder по контексту локальной амплитуды EMA(|r|).

const BLOCK_FRAMES: usize = 4096;
const MAX_ORDER: usize = 12;
pub const MAX_WAV_LPC_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy)]
struct DualProb {
    fast: u16,
    slow: u16,
}

impl DualProb {
    #[inline]
    fn new() -> Self {
        Self { fast: 2048, slow: 2048 }
    }
    #[inline]
    fn prob(&self) -> u32 {
        (((self.fast as u32) + (self.slow as u32)) >> 1).clamp(1, 4095)
    }
    #[inline]
    fn update(&mut self, bit: u32) {
        if bit == 0 {
            self.fast += (4096 - self.fast) >> 4;
            self.slow += (4096 - self.slow) >> 7;
        } else {
            self.fast -= self.fast >> 4;
            self.slow -= self.slow >> 7;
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
    fn new(cap: usize) -> Self {
        Self {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(cap),
        }
    }
    #[inline]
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
    #[inline]
    fn enc_bit(&mut self, p: &mut DualProb, bit: u32) {
        let prob = p.prob();
        let bound = (self.range >> 12) * prob;
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        p.update(bit);
        while self.range < 0x0100_0000 {
            self.range <<= 8;
            self.shift_low();
        }
    }
    #[inline]
    fn enc_raw(&mut self, bit: u32) {
        self.range >>= 1;
        if bit != 0 {
            self.low += self.range as u64;
        }
        if self.range < 0x0100_0000 {
            self.range <<= 8;
            self.shift_low();
        }
    }
    #[inline]
    fn enc_bits(&mut self, val: u32, nbits: u32) {
        for i in (0..nbits).rev() {
            self.enc_raw((val >> i) & 1);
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
    range: u32,
    code: u32,
}

impl<'a> RcDec<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 5 {
            return Err("Повреждённый поток NS-WAV-LPC (меньше 5 байт)".into());
        }
        let mut code = 0u32;
        for &b in &data[..5] {
            code = (code << 8) | (b as u32);
        }
        Ok(Self { data, pos: 5, range: 0xFFFF_FFFF, code })
    }
    #[inline]
    fn next_byte(&mut self) -> u32 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos] as u32;
            self.pos += 1;
            b
        } else {
            0
        }
    }
    #[inline]
    fn dec_bit(&mut self, p: &mut DualProb) -> u32 {
        let prob = p.prob();
        let bound = (self.range >> 12) * prob;
        let bit;
        if self.code < bound {
            self.range = bound;
            bit = 0;
        } else {
            self.code -= bound;
            self.range -= bound;
            bit = 1;
        }
        p.update(bit);
        while self.range < 0x0100_0000 {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next_byte();
        }
        bit
    }
    #[inline]
    fn dec_raw(&mut self) -> u32 {
        self.range >>= 1;
        let bit = if self.code >= self.range {
            self.code -= self.range;
            1
        } else {
            0
        };
        if self.range < 0x0100_0000 {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next_byte();
        }
        bit
    }
    #[inline]
    fn dec_bits(&mut self, nbits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..nbits {
            v = (v << 1) | self.dec_raw();
        }
        v
    }
}

#[inline]
fn sext24(v: i32) -> i32 {
    (v << 8) >> 8
}

fn compute_lpc_all_orders(samples: &[i32]) -> [[f64; MAX_ORDER]; MAX_ORDER + 1] {
    let n = samples.len();
    let mut win = vec![0.0f64; n];
    let inv = 2.0 * std::f64::consts::PI / ((n - 1).max(1) as f64);
    for i in 0..n {
        let w = 0.5 - 0.5 * (inv * (i as f64)).cos();
        win[i] = (samples[i] as f64) * w;
    }

    let mut r = [0.0f64; MAX_ORDER + 1];
    for lag in 0..=MAX_ORDER {
        let mut s = 0.0f64;
        let lim = n.saturating_sub(lag);
        for i in 0..lim {
            s += win[i] * win[i + lag];
        }
        r[lag] = s;
    }

    let mut all = [[0.0f64; MAX_ORDER]; MAX_ORDER + 1];
    if r[0] <= 1e-9 {
        return all;
    }
    r[0] *= 1.0 + 1e-9;

    let mut a = [0.0f64; MAX_ORDER];
    let mut err = r[0];
    for m in 1..=MAX_ORDER {
        let mut sum = r[m];
        for j in 0..(m - 1) {
            sum -= a[j] * r[m - 1 - j];
        }
        let k = (sum / err).clamp(-0.9999, 0.9999);
        let mut new_a = [0.0f64; MAX_ORDER];
        new_a[m - 1] = k;
        for j in 0..(m - 1) {
            new_a[j] = a[j] - k * a[m - 2 - j];
        }
        a = new_a;
        all[m] = a;
        err *= 1.0 - k * k;
        if err <= 1e-9 {
            for rest in (m + 1)..=MAX_ORDER {
                all[rest] = a;
            }
            break;
        }
    }
    all
}

fn quantize_lpc(coeffs: &[f64], order: usize) -> (i32, [i16; MAX_ORDER]) {
    let mut max_c = 0.0f64;
    for &c in &coeffs[..order] {
        max_c = max_c.max(c.abs());
    }
    if max_c <= 1e-9 {
        return (0, [0i16; MAX_ORDER]);
    }
    let log_max = max_c.log2().floor() as i32;
    let shift = (10 - log_max).clamp(0, 15);
    let scale = (1u32 << shift) as f64;
    let mut q = [0i16; MAX_ORDER];
    let mut err = 0.0f64;
    for i in 0..order {
        let val = coeffs[i] * scale + err;
        let qi = val.round().clamp(-2047.0, 2047.0) as i16;
        err = val - (qi as f64);
        q[i] = qi;
    }
    (shift, q)
}

#[inline]
fn est_res_bits(res: &[i32]) -> f64 {
    if res.is_empty() {
        return 0.0;
    }
    let mut sum_abs: u64 = 0;
    for &r in res {
        sum_abs += r.unsigned_abs() as u64;
    }
    let mean = (sum_abs as f64) / (res.len() as f64);
    let bits_per_sample = if mean < 1e-6 {
        0.1
    } else {
        (2.0 * mean + 1.0).log2() + 0.505
    };
    bits_per_sample * (res.len() as f64)
}

fn choose_best_lpc(samples: &[i32], warmup_bits: u32) -> (usize, i32, [i16; MAX_ORDER], Vec<i32>) {
    let n = samples.len();
    let mut best_order = 0usize;
    let mut best_shift = 0i32;
    let mut best_q = [0i16; MAX_ORDER];
    let mut best_res = samples.to_vec();
    let mut best_bits = est_res_bits(&best_res);

    let all = compute_lpc_all_orders(samples);
    let mut tmp = vec![0i32; n];
    let per_order_cost = (12 + warmup_bits) as f64;

    for order in 1..=MAX_ORDER.min(n.saturating_sub(1)) {
        let (shift, q) = quantize_lpc(&all[order], order);
        tmp[..order].copy_from_slice(&samples[..order]);
        for i in order..n {
            let mut acc: i64 = 0;
            for j in 0..order {
                acc += (q[j] as i64) * (samples[i - 1 - j] as i64);
            }
            let pred = (acc >> shift) as i32;
            tmp[i] = samples[i].wrapping_sub(pred);
        }
        let cost = est_res_bits(&tmp[order..]) + (order as f64) * per_order_cost;
        if cost < best_bits {
            best_bits = cost;
            best_order = order;
            best_shift = shift;
            best_q = q;
            best_res.copy_from_slice(&tmp);
        }
    }

    (best_order, best_shift, best_q, best_res)
}

struct ResModel {
    p_zero: [DualProb; 16 * 4],
    p_sign: [DualProb; 16 * 2],
    p_unary: [DualProb; 16 * 28],
    p_mant0: [DualProb; 28],
    p_mant1: [DualProb; 28 * 2],
}

impl ResModel {
    fn new() -> Self {
        Self {
            p_zero: [DualProb::new(); 16 * 4],
            p_sign: [DualProb::new(); 16 * 2],
            p_unary: [DualProb::new(); 16 * 28],
            p_mant0: [DualProb::new(); 28],
            p_mant1: [DualProb::new(); 28 * 2],
        }
    }

    fn encode_slice(&mut self, rc: &mut RcEnc, res: &[i32]) {
        let mut ema: u32 = 128;
        let mut zrun: usize = 0;
        let mut prev_sign: usize = 0;

        for &r in res {
            let ctx = (31 - ((ema >> 3) | 1).leading_zeros()).min(15) as usize;
            let zctx = (ctx << 2) | zrun.min(3);
            if r == 0 {
                rc.enc_bit(&mut self.p_zero[zctx], 1);
                zrun = (zrun + 1).min(3);
                ema -= ema >> 3;
            } else {
                rc.enc_bit(&mut self.p_zero[zctx], 0);
                zrun = 0;
                let sign = if r < 0 { 1u32 } else { 0u32 };
                rc.enc_bit(&mut self.p_sign[(ctx << 1) | prev_sign], sign);
                prev_sign = sign as usize;

                let abs_r = r.unsigned_abs();
                let mag = abs_r - 1;
                let k = (32 - mag.leading_zeros()) as usize;
                let ubase = ctx * 28;
                for j in 0..k {
                    rc.enc_bit(&mut self.p_unary[ubase + j.min(27)], 1);
                }
                rc.enc_bit(&mut self.p_unary[ubase + k.min(27)], 0);

                if k >= 2 {
                    let mbits = k - 1;
                    let m = mag & ((1u32 << mbits) - 1);
                    let b0 = (m >> (mbits - 1)) & 1;
                    rc.enc_bit(&mut self.p_mant0[k.min(27)], b0);
                    if mbits >= 2 {
                        let b1 = (m >> (mbits - 2)) & 1;
                        rc.enc_bit(&mut self.p_mant1[k.min(27) * 2 + (b0 as usize)], b1);
                        if mbits > 2 {
                            rc.enc_bits(m & ((1u32 << (mbits - 2)) - 1), (mbits - 2) as u32);
                        }
                    }
                }
                ema = ema - (ema >> 3) + abs_r.min(1 << 24);
            }
        }
    }

    fn decode_slice(&mut self, rc: &mut RcDec, n: usize) -> Result<Vec<i32>, String> {
        let mut out = Vec::with_capacity(n);
        let mut ema: u32 = 128;
        let mut zrun: usize = 0;
        let mut prev_sign: usize = 0;

        for _ in 0..n {
            let ctx = (31 - ((ema >> 3) | 1).leading_zeros()).min(15) as usize;
            let zctx = (ctx << 2) | zrun.min(3);
            if rc.dec_bit(&mut self.p_zero[zctx]) == 1 {
                out.push(0);
                zrun = (zrun + 1).min(3);
                ema -= ema >> 3;
            } else {
                zrun = 0;
                let sign = rc.dec_bit(&mut self.p_sign[(ctx << 1) | prev_sign]);
                prev_sign = sign as usize;

                let ubase = ctx * 28;
                let mut k = 0usize;
                while rc.dec_bit(&mut self.p_unary[ubase + k.min(27)]) == 1 {
                    k += 1;
                    if k >= 31 {
                        return Err("Повреждённый поток остатков NS-WAV-LPC".into());
                    }
                }
                let mag = if k == 0 {
                    0u32
                } else if k == 1 {
                    1u32
                } else {
                    let mbits = k - 1;
                    let b0 = rc.dec_bit(&mut self.p_mant0[k.min(27)]);
                    let mut m = b0 << (mbits - 1);
                    if mbits >= 2 {
                        let b1 = rc.dec_bit(&mut self.p_mant1[k.min(27) * 2 + (b0 as usize)]);
                        m |= b1 << (mbits - 2);
                        if mbits > 2 {
                            m |= rc.dec_bits((mbits - 2) as u32);
                        }
                    }
                    (1u32 << (k - 1)) | m
                };
                let abs_r = mag + 1;
                let r = if sign == 1 { -(abs_r as i32) } else { abs_r as i32 };
                out.push(r);
                ema = ema - (ema >> 3) + abs_r.min(1 << 24);
            }
        }
        Ok(out)
    }
}

fn delta2_energy(s: &[i32]) -> u64 {
    if s.len() < 3 {
        return 0;
    }
    let mut e = 0u64;
    for i in 2..s.len() {
        e += (s[i] - 2 * s[i - 1] + s[i - 2]).unsigned_abs() as u64;
    }
    e
}

/// Сжимает сырые PCM-16 / PCM-24 (моно или стерео) с помощью NS-WAV-LPC.
pub fn compress_wav_lpc(raw: &[u8], channels: u8, bps_bytes: u8) -> Option<Vec<u8>> {
    let ch = channels as usize;
    let bps = bps_bytes as usize;
    if (ch != 1 && ch != 2)
        || (bps != 2 && bps != 3)
        || raw.is_empty()
        || raw.len() > MAX_WAV_LPC_BYTES
        || raw.len() % (ch * bps) != 0
    {
        return None;
    }
    let frames = raw.len() / (ch * bps);
    if frames == 0 {
        return None;
    }

    let wasted_bits: u32 = if bps == 3 { 5 } else { 4 };
    let max_wasted: u32 = if bps == 3 { 23 } else { 15 };
    let warmup_bits: u32 = if bps == 3 { 26 } else { 18 };
    let warmup_bias: i32 = 1i32 << (warmup_bits - 1);

    let mut rc = RcEnc::new(raw.len() / 2);
    let mut models: Vec<ResModel> = (0..ch).map(|_| ResModel::new()).collect();
    let mut ch_bufs: Vec<Vec<i32>> = (0..ch).map(|_| vec![0i32; BLOCK_FRAMES]).collect();
    let mut dec_bufs: Vec<Vec<i32>> = (0..ch).map(|_| vec![0i32; BLOCK_FRAMES]).collect();
    let mut side = vec![0i32; BLOCK_FRAMES];
    let mut mid = vec![0i32; BLOCK_FRAMES];

    let mut pos = 0usize;
    while pos < frames {
        let bframes = (frames - pos).min(BLOCK_FRAMES);
        if bps == 2 {
            for f in 0..bframes {
                let base = (pos + f) * ch * 2;
                for c in 0..ch {
                    ch_bufs[c][f] = i16::from_le_bytes([raw[base + c * 2], raw[base + c * 2 + 1]]) as i32;
                }
            }
        } else {
            for f in 0..bframes {
                let base = (pos + f) * ch * 3;
                for c in 0..ch {
                    let o = base + c * 3;
                    ch_bufs[c][f] = sext24((raw[o] as i32) | ((raw[o + 1] as i32) << 8) | ((raw[o + 2] as i32) << 16));
                }
            }
        }

        if ch == 2 {
            let l = &ch_bufs[0][..bframes];
            let r = &ch_bufs[1][..bframes];
            for i in 0..bframes {
                side[i] = l[i] - r[i];
                mid[i] = (l[i] + r[i]) >> 1;
            }
            let e_l = delta2_energy(l);
            let e_r = delta2_energy(r);
            let e_s = delta2_energy(&side[..bframes]);
            let e_m = delta2_energy(&mid[..bframes]);
            let cands = [e_l + e_r, e_l + e_s, e_s + e_r, e_m + e_s];
            let mut best = 0u32;
            for m in 1..4 {
                if cands[m] < cands[best as usize] {
                    best = m as u32;
                }
            }
            rc.enc_bits(best, 2);
            match best {
                0 => {
                    dec_bufs[0][..bframes].copy_from_slice(l);
                    dec_bufs[1][..bframes].copy_from_slice(r);
                }
                1 => {
                    dec_bufs[0][..bframes].copy_from_slice(l);
                    dec_bufs[1][..bframes].copy_from_slice(&side[..bframes]);
                }
                2 => {
                    dec_bufs[0][..bframes].copy_from_slice(&side[..bframes]);
                    dec_bufs[1][..bframes].copy_from_slice(r);
                }
                _ => {
                    dec_bufs[0][..bframes].copy_from_slice(&mid[..bframes]);
                    dec_bufs[1][..bframes].copy_from_slice(&side[..bframes]);
                }
            }
        } else {
            dec_bufs[0][..bframes].copy_from_slice(&ch_bufs[0][..bframes]);
        }

        for c in 0..ch {
            let sig = &mut dec_bufs[c][..bframes];
            let mut or_all = 0u32;
            for &v in sig.iter() {
                or_all |= v as u32;
            }
            if or_all == 0 {
                rc.enc_raw(1); // silent block
                continue;
            }
            rc.enc_raw(0);
            let wasted = or_all.trailing_zeros().min(max_wasted);
            rc.enc_bits(wasted, wasted_bits);
            if wasted > 0 {
                for v in sig.iter_mut() {
                    *v >>= wasted;
                }
            }

            let (order, shift, q, res) = choose_best_lpc(sig, warmup_bits);
            rc.enc_bits(order as u32, 4);
            if order > 0 {
                rc.enc_bits(shift as u32, 4);
                for &qj in &q[..order] {
                    rc.enc_bits((qj as i32 + 2048) as u32, 12);
                }
                for &ws in &sig[..order] {
                    rc.enc_bits((ws + warmup_bias) as u32, warmup_bits);
                }
            }
            models[c].encode_slice(&mut rc, &res[order..]);
        }
        pos += bframes;
    }

    Some(rc.finish())
}

/// Восстанавливает сырые PCM-16 / PCM-24 (моно или стерео) из потока NS-WAV-LPC со 100% побитовой точностью.
pub fn decompress_wav_lpc(
    comp: &[u8],
    data_len: usize,
    channels: u8,
    bps_bytes: u8,
) -> Result<Vec<u8>, String> {
    let ch = channels as usize;
    let bps = bps_bytes as usize;
    if (ch != 1 && ch != 2) || (bps != 2 && bps != 3) {
        return Err("Некорректные параметры каналов/разрядности NS-WAV-LPC".into());
    }
    let frame_sz = ch * bps;
    if data_len == 0 || data_len > MAX_WAV_LPC_BYTES || data_len % frame_sz != 0 {
        return Err("Некорректная длина потока NS-WAV-LPC".into());
    }
    let total_frames = data_len / frame_sz;
    let wasted_bits: u32 = if bps == 3 { 5 } else { 4 };
    let max_wasted: u32 = if bps == 3 { 23 } else { 15 };
    let warmup_bits: u32 = if bps == 3 { 26 } else { 18 };
    let warmup_bias: i32 = 1i32 << (warmup_bits - 1);

    let mut rc = RcDec::new(comp)?;
    let mut models: Vec<ResModel> = (0..ch).map(|_| ResModel::new()).collect();
    let mut out = vec![0u8; data_len];
    let mut pos = 0usize;

    while pos < total_frames {
        let bframes = (total_frames - pos).min(BLOCK_FRAMES);
        let stereo_mode = if ch == 2 { rc.dec_bits(2) } else { 0 };
        let mut ch_sig: Vec<Vec<i32>> = vec![Vec::new(); ch];

        for c in 0..ch {
            let is_silent = rc.dec_raw();
            if is_silent == 1 {
                ch_sig[c] = vec![0i32; bframes];
                continue;
            }
            let wasted = rc.dec_bits(wasted_bits);
            if wasted > max_wasted {
                return Err("Некорректное значение wasted_lsb в NS-WAV-LPC".into());
            }
            let order = rc.dec_bits(4) as usize;
            if order > MAX_ORDER || order > bframes {
                return Err("Некорректный порядок LPC в NS-WAV-LPC".into());
            }
            let mut shift = 0i32;
            let mut q = [0i16; MAX_ORDER];
            let mut sig = vec![0i32; bframes];
            if order > 0 {
                shift = rc.dec_bits(4) as i32;
                for qj in &mut q[..order] {
                    *qj = (rc.dec_bits(12) as i32 - 2048) as i16;
                }
                for ws in &mut sig[..order] {
                    *ws = (rc.dec_bits(warmup_bits) as i32) - warmup_bias;
                }
            }
            let res = models[c].decode_slice(&mut rc, bframes - order)?;
            if order == 0 {
                sig.copy_from_slice(&res);
            } else {
                for i in order..bframes {
                    let mut acc: i64 = 0;
                    for j in 0..order {
                        acc += (q[j] as i64) * (sig[i - 1 - j] as i64);
                    }
                    let pred = (acc >> shift) as i32;
                    sig[i] = res[i - order].wrapping_add(pred);
                }
            }
            if wasted > 0 {
                for v in sig.iter_mut() {
                    *v = v.wrapping_shl(wasted);
                }
            }
            ch_sig[c] = sig;
        }

        if ch == 2 {
            for f in 0..bframes {
                let (l, r) = match stereo_mode {
                    0 => (ch_sig[0][f], ch_sig[1][f]),
                    1 => (ch_sig[0][f], ch_sig[0][f].wrapping_sub(ch_sig[1][f])),
                    2 => (ch_sig[1][f].wrapping_add(ch_sig[0][f]), ch_sig[1][f]),
                    _ => {
                        let mid = ch_sig[0][f];
                        let side = ch_sig[1][f];
                        let m = (mid << 1) | (side & 1);
                        ((m + side) >> 1, (m - side) >> 1)
                    }
                };
                if bps == 2 {
                    let base = (pos + f) * 4;
                    let lb = (l as i16).to_le_bytes();
                    let rb = (r as i16).to_le_bytes();
                    out[base] = lb[0];
                    out[base + 1] = lb[1];
                    out[base + 2] = rb[0];
                    out[base + 3] = rb[1];
                } else {
                    let base = (pos + f) * 6;
                    let lv = (l as u32) & 0x00FF_FFFF;
                    let rv = (r as u32) & 0x00FF_FFFF;
                    out[base] = (lv & 0xFF) as u8;
                    out[base + 1] = ((lv >> 8) & 0xFF) as u8;
                    out[base + 2] = ((lv >> 16) & 0xFF) as u8;
                    out[base + 3] = (rv & 0xFF) as u8;
                    out[base + 4] = ((rv >> 8) & 0xFF) as u8;
                    out[base + 5] = ((rv >> 16) & 0xFF) as u8;
                }
            }
        } else if bps == 2 {
            for f in 0..bframes {
                let base = (pos + f) * 2;
                let sb = (ch_sig[0][f] as i16).to_le_bytes();
                out[base] = sb[0];
                out[base + 1] = sb[1];
            }
        } else {
            for f in 0..bframes {
                let base = (pos + f) * 3;
                let sv = (ch_sig[0][f] as u32) & 0x00FF_FFFF;
                out[base] = (sv & 0xFF) as u8;
                out[base + 1] = ((sv >> 8) & 0xFF) as u8;
                out[base + 2] = ((sv >> 16) & 0xFF) as u8;
            }
        }
        pos += bframes;
    }

    Ok(out)
}
