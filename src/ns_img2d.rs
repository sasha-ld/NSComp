//! `NS-Img2D v2`: 2D-контекстный кодер 16-битных изображений (медицинский X-ray / MRI / 16-bit RAW).
//!
//! Особенности:
//! - Поддерживает LE и BE 16-битные кадры, опциональный 1-байтовый сдвиг фазы (для заголовков нечётной длины)
//!   и произвольную ширину строки `1..=8192`.
//! - 4 предиктора:
//!   - `0` (`ADAP`): самокорректирующийся взвешенный 2D-предиктор (как JPEG XL `Weighted`) поверх
//!     `W`, `N`, `AVG(W,N)`, `Planar(W+N-NW)`, `MED(W,N,NW)`, `SmoothGrad((2W+2N+NE-NW)/4)` + калибровка смещения (`bias`).
//!   - `1` (`AVG`): `(W + N + 1) >> 1` (округление к ближайшему).
//!   - `2` (`MED`): `MED(W, N, NW)` (JPEG-LS / LOCO-I).
//!   - `3` (`W`): 1D горизонтальная дельта.
//! - Прямое 2D-контекстное кодирование остатков через `RangeEncoder` + `AdapProb` без `BWT`:
//!   сохраняет пространственную оценку локальной дисперсии шума (`e_bin` из 24 уровней),
//!   кодирует нулевой бит, знак в 2D-контексте `(sign_W, sign_N)`, гибридный токен величины (`0..30`)
//!   5-битным деревом (учит любую форму распределения — Лапласа, Гаусса, квантованную) и адаптивную мантиссу.

use crate::codec::is_cancelled;
use crate::entropy::{AdapProb, RangeDecoder, RangeEncoder};

pub(crate) const IMG16_V2_FLAG: u8 = 0x08;
pub(crate) const IMG16_V2_PHASE_SHIFT: u8 = 0x10;

pub(crate) const IMG16_V2_PRED_ADAP: u8 = 0;
pub(crate) const IMG16_V2_PRED_AVG: u8 = 1;
pub(crate) const IMG16_V2_PRED_MED: u8 = 2;
pub(crate) const IMG16_V2_PRED_W: u8 = 3;

const E_BINS: usize = 24;
const NUM_SUBPREDS: usize = 7;
const BIAS_CTXS: usize = 64;
const CANCEL_MASK: usize = 4095;

/// Обратный вес `~1 / (e + e^2/32 + 4)` (приближение оптимальных весов Гаусса–Маркова `1 / σ²`).
const INV_W_LUT_LEN: usize = 2048;
const INV_W_LUT: [u32; INV_W_LUT_LEN] = {
    let mut t = [0u32; INV_W_LUT_LEN];
    let mut i = 0usize;
    while i < INV_W_LUT_LEN {
        let e = i as u64;
        let denom = 4 + e + ((e * e) >> 5);
        let w = 262_144u64 / denom;
        t[i] = if w == 0 { 1 } else { w as u32 };
        i += 1;
    }
    t
};

#[inline(always)]
fn inv_weight(err: u32) -> u32 {
    let e = err as usize;
    if e < INV_W_LUT_LEN {
        INV_W_LUT[e]
    } else {
        let eu = err as u64;
        let denom = 4 + eu + ((eu * eu) >> 5);
        (262_144u64 / denom).max(1) as u32
    }
}

#[inline(always)]
fn med16_i32(w: i32, n: i32, nw: i32) -> i32 {
    let (mn, mx) = if w < n { (w, n) } else { (n, w) };
    if nw >= mx {
        mn
    } else if nw <= mn {
        mx
    } else {
        (w + n - nw).clamp(0, 65535)
    }
}

#[inline(always)]
fn read_u16_end(data: &[u8], byte_off: usize, is_be: bool) -> u16 {
    let b0 = data[byte_off];
    let b1 = data[byte_off + 1];
    if is_be {
        u16::from_be_bytes([b0, b1])
    } else {
        u16::from_le_bytes([b0, b1])
    }
}

/// Квантует локальную энергию ошибки/градиента в `0..E_BINS` (мелкая сетка в диапазоне 0..64 для MRI/X-ray).
#[inline(always)]
fn quant_energy(e: u32) -> usize {
    match e {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 5,
        6..=7 => 6,
        8..=10 => 7,
        11..=14 => 8,
        15..=19 => 9,
        20..=26 => 10,
        27..=35 => 11,
        36..=47 => 12,
        48..=63 => 13,
        64..=85 => 14,
        86..=115 => 15,
        116..=155 => 16,
        156..=210 => 17,
        211..=290 => 18,
        291..=410 => 19,
        411..=600 => 20,
        601..=950 => 21,
        951..=1600 => 22,
        _ => 23,
    }
}

/// Гибридный токен для `mag = |d| - 1` (`0..=32767`):
/// - `0..=3` -> `(mag, 0, 0)`
/// - `>= 4` -> `(tok 4..=29, ebits 1..=13, extra)`
#[inline(always)]
fn mag_to_token(mag: u16) -> (usize, usize, u16) {
    if mag < 4 {
        return (mag as usize, 0, 0);
    }
    let msb = (15 - mag.leading_zeros()) as usize; // 2..=14
    let sub = ((mag >> (msb - 1)) & 1) as usize;
    let tok = 4 + (msb - 2) * 2 + sub; // 4..=29
    let ebits = msb - 1; // 1..=13
    let extra = mag & ((1u16 << ebits) - 1);
    (tok, ebits, extra)
}

#[inline(always)]
fn token_base_and_bits(tok: usize) -> (u16, usize) {
    if tok < 4 {
        return (tok as u16, 0);
    }
    let t = tok - 4;
    let msb = (t >> 1) + 2; // 2..=14
    let sub = (t & 1) as u16;
    let ebits = msb - 1;
    let base = (2u16 | sub) << ebits;
    (base, ebits)
}

#[inline(always)]
fn bias_ctx_from_grad(w: i32, n: i32, nw: i32, ne: i32) -> usize {
    let g1 = w - nw;
    let g2 = n - nw;
    let g3 = ne - n;
    let q = |g: i32| -> usize {
        if g < -24 {
            0
        } else if g < 0 {
            1
        } else if g <= 24 {
            2
        } else {
            3
        }
    };
    (q(g1) << 4) | (q(g2) << 2) | q(g3)
}

struct AdapPredState {
    w_stride: usize,
    err_left: [u32; NUM_SUBPREDS],
    err_row: Vec<[u16; NUM_SUBPREDS]>,
    bias_sum: [i32; BIAS_CTXS],
    bias_cnt: [u16; BIAS_CTXS],
}

impl AdapPredState {
    fn new(w_stride: usize) -> Self {
        Self {
            w_stride,
            err_left: [4; NUM_SUBPREDS],
            err_row: vec![[4u16; NUM_SUBPREDS]; w_stride],
            bias_sum: [0; BIAS_CTXS],
            bias_cnt: [1; BIAS_CTXS],
        }
    }

    #[inline(always)]
    fn subpreds(w: i32, n: i32, nw: i32, ne: i32) -> [i32; NUM_SUBPREDS] {
        let p_w = w;
        let p_n = n;
        let p_avg = (w + n + 1) >> 1;
        let p_planar = (w + n - nw).clamp(0, 65535);
        let p_med = med16_i32(w, n, nw);
        let p_sgrad = ((2 * w + 2 * n + ne - nw + 2) >> 2).clamp(0, 65535);
        let p_avg4 = (3 * w + 3 * n + nw + ne + 4) >> 3;
        [p_w, p_n, p_avg, p_planar, p_med, p_sgrad, p_avg4]
    }

    #[inline(always)]
    fn predict(&self, col: usize, w: i32, n: i32, nw: i32, ne: i32) -> (u16, i32, [i32; NUM_SUBPREDS], usize) {
        let subs = Self::subpreds(w, n, nw, ne);
        let c_ne = if col + 1 < self.w_stride { col + 1 } else { col };
        let row_n = self.err_row[col];
        let row_ne = self.err_row[c_ne];
        let mut w_sum = 0u64;
        let mut p_sum = 0u64;
        for k in 0..NUM_SUBPREDS {
            let e = self.err_left[k] + row_n[k] as u32 + (row_ne[k] as u32 >> 1);
            let wk = inv_weight(e) as u64;
            w_sum += wk;
            p_sum += wk * (subs[k] as u64);
        }
        let pred_raw = ((p_sum + (w_sum >> 1)) / w_sum) as i32;
        let bctx = bias_ctx_from_grad(w, n, nw, ne);
        let corr = (self.bias_sum[bctx] / (self.bias_cnt[bctx] as i32)).clamp(-64, 64);
        let pred = (pred_raw + corr).clamp(0, 65535) as u16;
        (pred, pred_raw, subs, bctx)
    }

    #[inline(always)]
    fn update(&mut self, col: usize, cur: u16, pred_raw: i32, subs: &[i32; NUM_SUBPREDS], bctx: usize) {
        let ci = cur as i32;
        for k in 0..NUM_SUBPREDS {
            let ae = (ci - subs[k]).unsigned_abs().min(4095);
            self.err_left[k] = (self.err_left[k] * 3 + ae + 2) >> 2;
            self.err_row[col][k] = ((self.err_row[col][k] as u32 * 3 + ae + 2) >> 2) as u16;
        }
        let raw_err = (ci - pred_raw).clamp(-256, 256);
        self.bias_sum[bctx] += raw_err;
        self.bias_cnt[bctx] += 1;
        if self.bias_cnt[bctx] >= 64 {
            self.bias_sum[bctx] >>= 1;
            self.bias_cnt[bctx] >>= 1;
        }
    }
}

/// Контекстная 2D-модель остатков `NS-Img2D v2` (~16 КБ, целиком помещается в L1-кэш).
struct Img2dModel {
    is_zero: [AdapProb; E_BINS * 4],
    sign_p: [AdapProb; 3 * 3 * 4],
    /// 5-битное бинарное дерево для `tok` (`0..30`) на каждый из 24 уровней локальной энергии `e_bin`.
    tok_tree: [[AdapProb; 32]; E_BINS],
    /// Контекст старшего бита мантиссы (для `ebits >= 1`) по `(e_bin / 2, tok)`.
    mant_b0: [[AdapProb; 30]; 12],
    /// Контекст второго старшего бита мантиссы (для `ebits >= 2`) по `(e_bin / 4, tok, b0)`.
    mant_b1: [[[AdapProb; 2]; 30]; 6],
    /// Контекст младших бит мантиссы по позиции бита (ловит 12-bit сдвиг / квантование!).
    mant_lo: [AdapProb; 13],
}

impl Img2dModel {
    fn new() -> Self {
        Self {
            is_zero: [AdapProb::new(2048); E_BINS * 4],
            sign_p: [AdapProb::new(2048); 36],
            tok_tree: [[AdapProb::new(2048); 32]; E_BINS],
            mant_b0: [[AdapProb::new(2048); 30]; 12],
            mant_b1: [[[AdapProb::new(2048); 2]; 30]; 6],
            mant_lo: [AdapProb::new(2048); 13],
        }
    }

    #[inline(always)]
    fn enc_bit(rc: &mut RangeEncoder, p: &mut AdapProb, bit: bool) {
        rc.encode_bit(bit, p.prob());
        p.update(bit);
    }

    #[inline(always)]
    fn dec_bit(rc: &mut RangeDecoder, p: &mut AdapProb) -> bool {
        let bit = rc.decode_bit(p.prob());
        p.update(bit);
        bit
    }

    #[inline(always)]
    fn encode_residual(
        &mut self,
        rc: &mut RangeEncoder,
        d: i16,
        e_bin: usize,
        zero_cls: usize,
        sign_w: u8,
        sign_n: u8,
    ) {
        let is_z = d == 0;
        Self::enc_bit(rc, &mut self.is_zero[e_bin * 4 + zero_cls], is_z);
        if is_z {
            return;
        }
        let neg = d < 0;
        let sctx = (sign_w as usize) * 12 + (sign_n as usize) * 4 + (e_bin / 6).min(3);
        Self::enc_bit(rc, &mut self.sign_p[sctx], neg);

        let mag = (d.unsigned_abs() - 1) as u16;
        let (tok, ebits, extra) = mag_to_token(mag);
        let mut node = 1usize;
        let tree = &mut self.tok_tree[e_bin];
        for shift in (0..5).rev() {
            let bit = ((tok >> shift) & 1) != 0;
            Self::enc_bit(rc, &mut tree[node], bit);
            node = (node << 1) | (bit as usize);
        }
        if ebits >= 1 {
            let b0 = ((extra >> (ebits - 1)) & 1) != 0;
            Self::enc_bit(rc, &mut self.mant_b0[(e_bin >> 1).min(11)][tok], b0);
            if ebits >= 2 {
                let b1 = ((extra >> (ebits - 2)) & 1) != 0;
                Self::enc_bit(rc, &mut self.mant_b1[(e_bin >> 2).min(5)][tok][b0 as usize], b1);
                for bp in (0..(ebits - 2)).rev() {
                    let bit = ((extra >> bp) & 1) != 0;
                    Self::enc_bit(rc, &mut self.mant_lo[bp], bit);
                }
            }
        }
    }

    #[inline(always)]
    fn decode_residual(
        &mut self,
        rc: &mut RangeDecoder,
        e_bin: usize,
        zero_cls: usize,
        sign_w: u8,
        sign_n: u8,
    ) -> Result<i16, String> {
        if Self::dec_bit(rc, &mut self.is_zero[e_bin * 4 + zero_cls]) {
            return Ok(0);
        }
        let sctx = (sign_w as usize) * 12 + (sign_n as usize) * 4 + (e_bin / 6).min(3);
        let neg = Self::dec_bit(rc, &mut self.sign_p[sctx]);

        let mut node = 1usize;
        let tree = &mut self.tok_tree[e_bin];
        for _ in 0..5 {
            let bit = Self::dec_bit(rc, &mut tree[node]);
            node = (node << 1) | (bit as usize);
        }
        let tok = node - 32;
        if tok >= 30 {
            return Err("Некорректный токен остатка NS-Img2D v2".into());
        }
        let (base, ebits) = token_base_and_bits(tok);
        let mut extra = 0u16;
        if ebits >= 1 {
            let b0 = Self::dec_bit(rc, &mut self.mant_b0[(e_bin >> 1).min(11)][tok]);
            if b0 {
                extra |= 1u16 << (ebits - 1);
            }
            if ebits >= 2 {
                let b1 = Self::dec_bit(rc, &mut self.mant_b1[(e_bin >> 2).min(5)][tok][b0 as usize]);
                if b1 {
                    extra |= 1u16 << (ebits - 2);
                }
                for bp in (0..(ebits - 2)).rev() {
                    if Self::dec_bit(rc, &mut self.mant_lo[bp]) {
                        extra |= 1u16 << bp;
                    }
                }
            }
        }
        let mag = base.wrapping_add(extra);
        let abs_v = (mag as u32) + 1; // 1..=32768
        let d = if neg {
            (0u32.wrapping_sub(abs_v)) as i16
        } else {
            if abs_v > 32767 {
                return Err("Переполнение положительного остатка NS-Img2D v2".into());
            }
            abs_v as i16
        };
        Ok(d)
    }
}

#[inline(always)]
fn fixed_pred(predictor: u8, w: i32, n: i32, nw: i32) -> u16 {
    match predictor {
        IMG16_V2_PRED_AVG => ((w + n + 1) >> 1) as u16,
        IMG16_V2_PRED_MED => med16_i32(w, n, nw) as u16,
        _ => w as u16,
    }
}

/// Кодирует блок 16-битного изображения в формат `NS-Img2D v2` (`mode = 16`, `flags & 0x08 != 0`).
pub(crate) fn encode_img16_v2_payload(
    data: &[u8],
    is_be: bool,
    predictor: u8,
    width: u16,
    phase_shift: bool,
) -> Option<Vec<u8>> {
    if is_cancelled() {
        return None;
    }
    let n = data.len();
    let shift = if phase_shift && n >= 1 { 1usize } else { 0usize };
    let body_len = n - shift;
    let pairs = body_len / 2;
    let tail = body_len & 1;
    let w_stride = (width as usize).max(1);

    let mut rc = RangeEncoder::with_capacity(n / 2 + 64);
    let mut model = Img2dModel::new();
    let mut adap = if predictor == IMG16_V2_PRED_ADAP {
        Some(AdapPredState::new(w_stride))
    } else {
        None
    };

    let mut prev_row = vec![0u16; w_stride];
    let mut abs_err_row = vec![0u16; w_stride];
    let mut ema_err_row = vec![0u16; w_stride];
    let mut sign_row = vec![0u8; w_stride];

    let mut col = 0usize;
    let mut row = 0usize;
    let mut left = 0u16;
    let mut up_left = 0u16;
    let mut abs_err_left = 0u32;
    let mut abs_err_left2 = 0u32;
    let mut abs_err_nw = 0u32;
    let mut ema_err_left = 0u32;
    let mut sign_left = 0u8;
    let mut zero_run = 0usize;

    for i in 0..pairs {
        if (i & CANCEL_MASK) == 0 && is_cancelled() {
            return None;
        }
        let cur = read_u16_end(data, shift + i * 2, is_be);
        let up = prev_row[col];
        let (pw, pn, pnw, pne) = if row == 0 {
            if col == 0 {
                (0i32, 0i32, 0i32, 0i32)
            } else {
                let l = left as i32;
                (l, l, l, l)
            }
        } else if col == 0 {
            let u = up as i32;
            let ne = if w_stride > 1 { prev_row[1] as i32 } else { u };
            (u, u, u, ne)
        } else {
            let ne = if col + 1 < w_stride {
                prev_row[col + 1] as i32
            } else {
                up as i32
            };
            (left as i32, up as i32, up_left as i32, ne)
        };

        let (pred, adap_ctx) = if let Some(ref ap) = adap {
            let (pr, raw_p, subs, bctx) = ap.predict(col, pw, pn, pnw, pne);
            (pr, Some((raw_p, subs, bctx)))
        } else {
            (fixed_pred(predictor, pw, pn, pnw), None)
        };

        let ae_n = if row > 0 { abs_err_row[col] as u32 } else { abs_err_left };
        let ae_ne = if row > 0 && col + 1 < w_stride {
            abs_err_row[col + 1] as u32
        } else {
            ae_n
        };
        let ema_n = if row > 0 { ema_err_row[col] as u32 } else { ema_err_left };
        let e_loc = (3 * abs_err_left + 3 * ae_n + abs_err_nw + ae_ne + abs_err_left2) / 9;
        let e_ema = (ema_err_left + ema_n) >> 1;
        let g_loc = ((pw - pnw).abs() + (pn - pnw).abs() + (pne - pn).abs()) as u32;
        let e_bin = quant_energy(((e_loc + e_ema * 2) / 3) + (g_loc >> 3));
        let zero_cls = match zero_run {
            0 => 0,
            1 => 1,
            2..=5 => 2,
            _ => 3,
        };
        let sign_n = if row > 0 { sign_row[col] } else { sign_left };

        let d = cur.wrapping_sub(pred) as i16;
        model.encode_residual(&mut rc, d, e_bin, zero_cls, sign_left, sign_n);

        if let (Some(ref mut ap), Some((raw_p, subs, bctx))) = (&mut adap, adap_ctx) {
            ap.update(col, cur, raw_p, &subs, bctx);
        }

        let ae_cur = d.unsigned_abs() as u32;
        let s_cur = if d == 0 {
            zero_run = zero_run.saturating_add(1);
            0u8
        } else {
            zero_run = 0;
            if d > 0 { 1u8 } else { 2u8 }
        };

        let new_ema = (ema_err_left * 3 + ema_n * 3 + ae_cur * 2 + 4) >> 3;
        up_left = up;
        abs_err_nw = abs_err_row[col] as u32;
        prev_row[col] = cur;
        abs_err_row[col] = ae_cur.min(65535) as u16;
        ema_err_row[col] = new_ema.min(65535) as u16;
        sign_row[col] = s_cur;
        left = cur;
        abs_err_left2 = abs_err_left;
        abs_err_left = ae_cur;
        ema_err_left = new_ema;
        sign_left = s_cur;

        col += 1;
        if col == w_stride {
            col = 0;
            row += 1;
            abs_err_nw = abs_err_row[0] as u32;
        }
    }

    let rc_bytes = rc.finish();
    let flags: u8 = IMG16_V2_FLAG
        | (if is_be { 1 } else { 0 })
        | ((predictor & 3) << 1)
        | (if shift == 1 { IMG16_V2_PHASE_SHIFT } else { 0 });
    let mut payload = Vec::with_capacity(3 + shift + tail + rc_bytes.len());
    payload.push(flags);
    payload.extend_from_slice(&width.to_le_bytes());
    if shift == 1 {
        payload.push(data[0]);
    }
    if tail == 1 {
        payload.push(data[n - 1]);
    }
    payload.extend_from_slice(&rc_bytes);
    Some(payload)
}

/// Декодирует блок `NS-Img2D v2` (`mode = 16`, `flags & 0x08 != 0`).
/// На вход передаётся уже прочитанный `flags`, `width` и оставшийся буфер `data[*pos..]`.
pub(crate) fn decode_img16_v2_payload(
    flags: u8,
    width: u16,
    data: &[u8],
    pos: &mut usize,
    orig_n: usize,
) -> Result<Vec<u8>, String> {
    if (flags & !0x1F) != 0 {
        return Err(format!("Неизвестные флаги NS-Img2D v2: 0x{:02x}", flags));
    }
    let is_be = (flags & 1) != 0;
    let predictor = (flags >> 1) & 3;
    let phase_shift = (flags & IMG16_V2_PHASE_SHIFT) != 0;
    if width == 0 || width > 8192 {
        return Err(format!("Некорректная ширина NS-Img2D v2: {}", width));
    }
    if phase_shift && orig_n == 0 {
        return Err("Некорректный phase_shift при пустом блоке NS-Img2D v2".into());
    }
    let shift = if phase_shift { 1usize } else { 0usize };
    let body_len = orig_n - shift;
    let pairs = body_len / 2;
    let tail = body_len & 1;

    if *pos + shift + tail > data.len() {
        return Err("Обрезанный заголовок NS-Img2D v2".into());
    }
    let first_byte = if shift == 1 {
        let b = data[*pos];
        *pos += 1;
        b
    } else {
        0
    };
    let tail_byte = if tail == 1 {
        let b = data[*pos];
        *pos += 1;
        b
    } else {
        0
    };

    let mut rc = RangeDecoder::new(&data[*pos..])?;
    *pos = data.len();
    let rc_limit = rc.data.len().saturating_add(8);

    let mut out = Vec::new();
    out.try_reserve_exact(orig_n)
        .map_err(|_| "Недостаточно памяти для распаковки NS-Img2D v2".to_string())?;
    out.resize(orig_n, 0);
    if shift == 1 {
        out[0] = first_byte;
    }

    let w_stride = (width as usize).max(1);
    let mut model = Img2dModel::new();
    let mut adap = if predictor == IMG16_V2_PRED_ADAP {
        Some(AdapPredState::new(w_stride))
    } else {
        None
    };

    let mut prev_row = vec![0u16; w_stride];
    let mut abs_err_row = vec![0u16; w_stride];
    let mut ema_err_row = vec![0u16; w_stride];
    let mut sign_row = vec![0u8; w_stride];

    let mut col = 0usize;
    let mut row = 0usize;
    let mut left = 0u16;
    let mut up_left = 0u16;
    let mut abs_err_left = 0u32;
    let mut abs_err_left2 = 0u32;
    let mut abs_err_nw = 0u32;
    let mut ema_err_left = 0u32;
    let mut sign_left = 0u8;
    let mut zero_run = 0usize;

    for i in 0..pairs {
        if (i & 255) == 0 {
            if rc.ptr > rc_limit {
                return Err("Обрезанный или повреждённый поток NS-Img2D v2".into());
            }
            if (i & CANCEL_MASK) == 0 && is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
        }
        let up = prev_row[col];
        let (pw, pn, pnw, pne) = if row == 0 {
            if col == 0 {
                (0i32, 0i32, 0i32, 0i32)
            } else {
                let l = left as i32;
                (l, l, l, l)
            }
        } else if col == 0 {
            let u = up as i32;
            let ne = if w_stride > 1 { prev_row[1] as i32 } else { u };
            (u, u, u, ne)
        } else {
            let ne = if col + 1 < w_stride {
                prev_row[col + 1] as i32
            } else {
                up as i32
            };
            (left as i32, up as i32, up_left as i32, ne)
        };

        let (pred, adap_ctx) = if let Some(ref ap) = adap {
            let (pr, raw_p, subs, bctx) = ap.predict(col, pw, pn, pnw, pne);
            (pr, Some((raw_p, subs, bctx)))
        } else {
            (fixed_pred(predictor, pw, pn, pnw), None)
        };

        let ae_n = if row > 0 { abs_err_row[col] as u32 } else { abs_err_left };
        let ae_ne = if row > 0 && col + 1 < w_stride {
            abs_err_row[col + 1] as u32
        } else {
            ae_n
        };
        let ema_n = if row > 0 { ema_err_row[col] as u32 } else { ema_err_left };
        let e_loc = (3 * abs_err_left + 3 * ae_n + abs_err_nw + ae_ne + abs_err_left2) / 9;
        let e_ema = (ema_err_left + ema_n) >> 1;
        let g_loc = ((pw - pnw).abs() + (pn - pnw).abs() + (pne - pn).abs()) as u32;
        let e_bin = quant_energy(((e_loc + e_ema * 2) / 3) + (g_loc >> 3));
        let zero_cls = match zero_run {
            0 => 0,
            1 => 1,
            2..=5 => 2,
            _ => 3,
        };
        let sign_n = if row > 0 { sign_row[col] } else { sign_left };

        let d = model.decode_residual(&mut rc, e_bin, zero_cls, sign_left, sign_n)?;
        let cur = pred.wrapping_add(d as u16);

        let bytes = if is_be { cur.to_be_bytes() } else { cur.to_le_bytes() };
        let out_off = shift + i * 2;
        out[out_off] = bytes[0];
        out[out_off + 1] = bytes[1];

        if let (Some(ref mut ap), Some((raw_p, subs, bctx))) = (&mut adap, adap_ctx) {
            ap.update(col, cur, raw_p, &subs, bctx);
        }

        let ae_cur = d.unsigned_abs() as u32;
        let s_cur = if d == 0 {
            zero_run = zero_run.saturating_add(1);
            0u8
        } else {
            zero_run = 0;
            if d > 0 { 1u8 } else { 2u8 }
        };

        let new_ema = (ema_err_left * 3 + ema_n * 3 + ae_cur * 2 + 4) >> 3;
        up_left = up;
        abs_err_nw = abs_err_row[col] as u32;
        prev_row[col] = cur;
        abs_err_row[col] = ae_cur.min(65535) as u16;
        ema_err_row[col] = new_ema.min(65535) as u16;
        sign_row[col] = s_cur;
        left = cur;
        abs_err_left2 = abs_err_left;
        abs_err_left = ae_cur;
        ema_err_left = new_ema;
        sign_left = s_cur;

        col += 1;
        if col == w_stride {
            col = 0;
            row += 1;
            abs_err_nw = abs_err_row[0] as u32;
        }
    }

    if rc.ptr > rc_limit {
        return Err("Обрезанный или повреждённый поток NS-Img2D v2".into());
    }
    if tail == 1 {
        out[orig_n - 1] = tail_byte;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{compress_bytes_with_progress, decompress_bytes_with_progress, CompressMode};
    use crate::prefilters::{img16_2d_planar_encode, IMG16_PRED_AVG, IMG16_PRED_MED};
    use std::time::Instant;

    #[test]
    fn test_img2d_v2_all_predictors_edges_and_malformed() {
        // Экстремальные скачки 0 <-> 32768 <-> 65535 (проверка d = -32768 и +32767) + нечётные длины/phase_shift
        let mut edge_data = Vec::new();
        let vals: [u16; 12] = [0, 32768, 0, 32767, 65535, 32767, 1, 32769, 65534, 0, 12345, 54321];
        for _ in 0..80 {
            for &v in &vals {
                edge_data.extend_from_slice(&v.to_le_bytes());
            }
        }
        edge_data.push(0xAB); // нечётная длина!

        for &is_be in &[false, true] {
            for &phase_shift in &[false, true] {
                for &pred in &[
                    IMG16_V2_PRED_ADAP,
                    IMG16_V2_PRED_AVG,
                    IMG16_V2_PRED_MED,
                    IMG16_V2_PRED_W,
                ] {
                    let enc = encode_img16_v2_payload(&edge_data, is_be, pred, 16, phase_shift).unwrap();
                    let flags = enc[0];
                    let width = u16::from_le_bytes([enc[1], enc[2]]);
                    let mut pos = 3usize;
                    let dec = decode_img16_v2_payload(flags, width, &enc, &mut pos, edge_data.len()).unwrap();
                    assert_eq!(dec, edge_data, "mismatch is_be={} shift={} pred={}", is_be, phase_shift, pred);
                    assert_eq!(pos, enc.len());
                }
            }
        }

        // Невалидные флаги, пустой блок с phase_shift, обрезанный/DoS поток с огромным orig_n
        let mut p = 0;
        assert!(decode_img16_v2_payload(0x28, 16, &[0; 16], &mut p, 100).is_err());
        let mut p = 0;
        assert!(decode_img16_v2_payload(IMG16_V2_FLAG | IMG16_V2_PHASE_SHIFT, 16, &[0; 16], &mut p, 0).is_err());
        let mut p = 0;
        assert!(decode_img16_v2_payload(IMG16_V2_FLAG, 0, &[0; 16], &mut p, 100).is_err());
        let mut p = 0;
        assert!(decode_img16_v2_payload(IMG16_V2_FLAG, 512, &[1, 2, 3, 4, 5, 6, 7, 8], &mut p, 4 * 1024 * 1024).is_err());
    }

    #[test]
    fn test_img2d_v2_beats_v1_on_mr_and_xray_and_handles_odd_pgm_header() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_gauss = |sigma: i32| -> i32 {
            // Сумма 4 равномерных (центральная предельная теорема -> реалистичный гауссовский шум!)
            let mut sum = 0i32;
            for _ in 0..4 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                sum += ((rng & 0xFF) as i32) - 128;
            }
            (sum * sigma) / 148
        };

        // 1. Синтетический MR (512x512, 16-bit BE): тёмный фон + контрастный эллипс-орган + текстура
        let (w_mr, h_mr) = (512usize, 512usize);
        let mut mr = Vec::with_capacity(w_mr * h_mr * 2);
        for y in 0..h_mr {
            for x in 0..w_mr {
                let dx = (x as i32) - 256;
                let dy = (y as i32) - 256;
                let r2 = dx * dx + dy * dy;
                let val = if r2 > 190 * 190 {
                    // Тёмный фон с минимальным шумом
                    (20 + next_gauss(2)).clamp(0, 65535)
                } else if r2 < 70 * 70 {
                    let base = 18000 + dx * 18 + dy * 24;
                    (base + next_gauss(14)).clamp(0, 65535)
                } else {
                    let base = 8000 + (dx * dx) / 8 + dy * 12;
                    (base + next_gauss(9)).clamp(0, 65535)
                } as u16;
                mr.extend_from_slice(&val.to_be_bytes());
            }
        }

        // 2. Синтетический X-ray (1900x400, 16-bit LE): широкий градиент + костные рёбра + пуассоновский шум
        let (w_xr, h_xr) = (1900usize, 400usize);
        let mut xr = Vec::with_capacity(w_xr * h_xr * 2);
        for y in 0..h_xr {
            for x in 0..w_xr {
                let rib = if ((x + y / 3) % 140) < 42 { 2400i32 } else { 0 };
                let base = 6000 + (x as i32) * 5 + (y as i32) * 18 + rib;
                // Квантовый шум: дисперсия растёт с яркостью (реальный рентген!)
                let sigma = 14 + (base / 600).min(42);
                let val = (base + next_gauss(sigma)).clamp(0, 65535) as u16;
                xr.extend_from_slice(&val.to_le_bytes());
            }
        }

        // Сравниваем v1 (Planar + BWT-NS) vs v2 (ADAP / AVG / MED)
        let v1_mr_raw = img16_2d_planar_encode(&mr, true, IMG16_PRED_MED, w_mr as u16);
        let (v1_mr_comp, _) = compress_bytes_with_progress(&v1_mr_raw, CompressMode::BwtNs, 4 * 1024 * 1024, |_, _, _, _| {});
        let t0 = Instant::now();
        let v2_mr_adap = encode_img16_v2_payload(&mr, true, IMG16_V2_PRED_ADAP, w_mr as u16, false).unwrap();
        let dt_mr = t0.elapsed().as_secs_f64();

        let v1_xr_raw = img16_2d_planar_encode(&xr, false, IMG16_PRED_AVG, w_xr as u16);
        let (v1_xr_comp, _) = compress_bytes_with_progress(&v1_xr_raw, CompressMode::BwtNs, 4 * 1024 * 1024, |_, _, _, _| {});
        let t1 = Instant::now();
        let v2_xr_adap = encode_img16_v2_payload(&xr, false, IMG16_V2_PRED_ADAP, w_xr as u16, false).unwrap();
        let dt_xr = t1.elapsed().as_secs_f64();
        let v2_xr_avg = encode_img16_v2_payload(&xr, false, IMG16_V2_PRED_AVG, w_xr as u16, false).unwrap();

        println!(
            "MR  ({} B): v1_MED+BWT={} B | v2_ADAP={} B ({:+.2}%, {:.1} ms)",
            mr.len(),
            v1_mr_comp.len(),
            v2_mr_adap.len(),
            (v2_mr_adap.len() as f64 / v1_mr_comp.len() as f64 - 1.0) * 100.0,
            dt_mr * 1000.0,
        );
        println!(
            "XRY ({} B): v1_AVG+BWT={} B | v2_ADAP={} B ({:+.2}%, {:.1} ms) | v2_AVG={} B ({:+.2}%)",
            xr.len(),
            v1_xr_comp.len(),
            v2_xr_adap.len(),
            (v2_xr_adap.len() as f64 / v1_xr_comp.len() as f64 - 1.0) * 100.0,
            dt_xr * 1000.0,
            v2_xr_avg.len(),
            (v2_xr_avg.len() as f64 / v1_xr_comp.len() as f64 - 1.0) * 100.0,
        );

        assert!(
            v2_mr_adap.len() < v1_mr_comp.len(),
            "v2 ADAP ({}) must beat v1 BWT-NS ({}) on MR",
            v2_mr_adap.len(),
            v1_mr_comp.len()
        );
        assert!(
            v2_xr_adap.len() < v1_xr_comp.len(),
            "v2 ADAP ({}) must beat v1 BWT-NS ({}) on X-ray",
            v2_xr_adap.len(),
            v1_xr_comp.len()
        );

        // Проверяем полный сквозной roundtrip через Auto/Ultra (включая автодетект)
        for &mode in &[CompressMode::Auto, CompressMode::Ultra] {
            let (c_xr, _) = compress_bytes_with_progress(&xr, mode, 4 * 1024 * 1024, |_, _, _, _| {});
            let d_xr = decompress_bytes_with_progress(&c_xr, |_, _, _, _| {}).unwrap();
            assert_eq!(d_xr, xr);
            assert!(c_xr.len() < v1_xr_comp.len(), "Auto/Ultra ({}) should beat v1 ({}) on X-ray", c_xr.len(), v1_xr_comp.len());
        }

        // 3. 16-битный PGM с нечётным 19-байтным заголовком (проверка phase_shift=true!)
        let mut pgm = b"P5\n512 128\n65535\n".to_vec(); // 17 байт — нечётная длина!
        assert_eq!(pgm.len() & 1, 1);
        pgm.extend_from_slice(&mr[..512 * 128 * 2]);
        let (c_pgm, _) = compress_bytes_with_progress(&pgm, CompressMode::Auto, 4 * 1024 * 1024, |_, _, _, _| {});
        let d_pgm = decompress_bytes_with_progress(&c_pgm, |_, _, _, _| {}).unwrap();
        assert_eq!(d_pgm, pgm);
    }
}

