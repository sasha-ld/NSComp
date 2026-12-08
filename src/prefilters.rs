//! Биективные префильтры перед BWT: детектор бинарных блоков, Byte-Shuffle, Delta16-Planar,
//! Float32-Planar, x86/x64 E8/E9 + RIP-relative, Pre-BWT LZP(12).

use crate::codec::lzp_hash4;
use crate::entropy::write_varint;

pub(crate) const PRE_LZP_MIN_MATCH: usize = 12;

// --- UTF-8-безопасный детектор бинарного блока по 8 срезам (~0.1 мс) ---
// Не ломается на 30-байтных заголовках PK\x03\x04 внутри .xlsx/.docx/Preflate и на русском/CJK UTF-8 тексте!
pub(crate) fn is_binary_block(data: &[u8]) -> bool {
    let n = data.len();
    if n < 256 {
        return false;
    }
    if e8e9_should_apply(data) {
        return true;
    }

    const WINDOWS: usize = 8;
    const SL: usize = 2048;
    let mut total_bytes = 0usize;
    let mut text_bytes = 0usize;
    let mut zero_bytes = 0usize;

    let count_slice = |s: &[u8], total: &mut usize, text: &mut usize, zeros: &mut usize| {
        let len = s.len();
        *total += len;
        let mut i = 0usize;
        while i < len {
            let b = s[i];
            if b == 0 {
                *zeros += 1;
                i += 1;
            } else if (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\r' || b == b'\t' {
                *text += 1;
                i += 1;
            } else if (b & 0xE0) == 0xC0 && i + 1 < len && (s[i + 1] & 0xC0) == 0x80 && b >= 0xC2 {
                *text += 2;
                i += 2;
            } else if (b & 0xF0) == 0xE0
                && i + 2 < len
                && (s[i + 1] & 0xC0) == 0x80
                && (s[i + 2] & 0xC0) == 0x80
            {
                *text += 3;
                i += 3;
            } else if (b & 0xF8) == 0xF0
                && i + 3 < len
                && b <= 0xF4
                && (s[i + 1] & 0xC0) == 0x80
                && (s[i + 2] & 0xC0) == 0x80
                && (s[i + 3] & 0xC0) == 0x80
            {
                *text += 4;
                i += 4;
            } else {
                i += 1;
            }
        }
    };

    if n <= WINDOWS * SL {
        count_slice(data, &mut total_bytes, &mut text_bytes, &mut zero_bytes);
    } else {
        let step = (n - SL) / (WINDOWS - 1);
        for w in 0..WINDOWS {
            let off = w * step;
            count_slice(&data[off..off + SL], &mut total_bytes, &mut text_bytes, &mut zero_bytes);
        }
    }

    // Если >= 80% байтов по всему блоку — текст/UTF-8 (даже при наличии PK-заголовков!), это текстовый блок -> BWT-NS!
    if text_bytes * 100 >= total_bytes * 80 {
        return false;
    }
    zero_bytes > total_bytes / 512 || text_bytes * 100 < total_bytes * 70
}

// --- Биективный Byte-Shuffle (stride = 2, 4, 8) для массивов f16/f32/f64, PCM и таблиц ---
pub(crate) fn stride_delta_entropy(s: &[u8], stride: usize) -> f64 {
    let n = s.len();
    if n <= stride {
        return 8.0;
    }
    let mut cnt = [0u32; 256];
    let total = n - stride;
    for i in stride..n {
        cnt[s[i].wrapping_sub(s[i - stride]) as usize] += 1;
    }
    let tf = total as f64;
    let mut h = 0.0f64;
    for &c in &cnt {
        if c > 0 {
            let p = (c as f64) / tf;
            h -= p * p.log2();
        }
    }
    h
}

pub(crate) fn choose_byte_shuffle_stride(data: &[u8]) -> usize {
    let n = data.len();
    if n < 4096 {
        return 1;
    }
    let sl = n.min(16_384);
    let off = (n - sl) / 2;
    let sample = &data[off..off + sl];
    let hd1 = stride_delta_entropy(sample, 1);
    let mut best_s = 1usize;
    let mut best_h = hd1 - 0.45;
    for &s in &[2usize, 4, 8, 16] {
        let hs = stride_delta_entropy(sample, s);
        if hs < best_h {
            best_h = hs;
            best_s = s;
        }
    }
    best_s
}

pub(crate) fn byte_shuffle_encode(data: &[u8], stride: usize) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::with_capacity(n);
    for lane in 0..stride {
        let mut i = lane;
        while i < n {
            out.push(data[i]);
            i += stride;
        }
    }
    out
}

pub(crate) fn byte_shuffle_decode(data: &[u8], stride: usize) -> Vec<u8> {
    let n = data.len();
    let mut out = vec![0u8; n];
    let mut pos = 0usize;
    for lane in 0..stride {
        let mut i = lane;
        while i < n {
            out[i] = data[pos];
            pos += 1;
            i += stride;
        }
    }
    out
}

// --- Биективный префильтр 16-bit LE Delta + ZigZag + Planar(2) (shuf_code = 7) для x-ray/mr/16-bit сенсоров ---
pub(crate) fn byte_order0_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 8.0;
    }
    let mut cnt = [0u32; 256];
    for &b in data {
        cnt[b as usize] += 1;
    }
    let tf = data.len() as f64;
    let mut h = 0.0f64;
    for &c in &cnt {
        if c > 0 {
            let p = (c as f64) / tf;
            h -= p * p.log2();
        }
    }
    h
}

pub(crate) fn delta16_planar_encode(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let pairs = n / 2;
    let tail = n & 1;
    let mut out = vec![0u8; n];
    let (hi_plane, lo_rest) = out.split_at_mut(pairs);
    let mut prev = 0u16;
    for i in 0..pairs {
        let cur = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
        let d = cur.wrapping_sub(prev) as i16;
        prev = cur;
        let zz = ((d << 1) ^ (d >> 15)) as u16;
        hi_plane[i] = (zz >> 8) as u8;
        lo_rest[i] = zz as u8;
    }
    if tail == 1 {
        lo_rest[pairs] = data[n - 1];
    }
    out
}

pub(crate) fn delta16_planar_decode(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let pairs = n / 2;
    let tail = n & 1;
    let mut out = vec![0u8; n];
    let hi_plane = &data[..pairs];
    let lo_rest = &data[pairs..];
    let mut prev = 0u16;
    for i in 0..pairs {
        let zz = ((hi_plane[i] as u16) << 8) | (lo_rest[i] as u16);
        let d = ((zz >> 1) ^ (0u16.wrapping_sub(zz & 1))) as i16;
        let cur = prev.wrapping_add(d as u16);
        prev = cur;
        let le = cur.to_le_bytes();
        out[i * 2] = le[0];
        out[i * 2 + 1] = le[1];
    }
    if tail == 1 {
        out[n - 1] = lo_rest[pairs];
    }
    out
}

pub(crate) fn is_delta16_block(data: &[u8]) -> bool {
    let n = data.len();
    if n < 16_384 {
        return false;
    }
    let sl = n.min(65_536) & !1;
    let off = ((n - sl) / 2) & !1;
    let sample = &data[off..off + sl];
    let h_raw = byte_order0_entropy(sample);
    let h_s2 = stride_delta_entropy(sample, 2);
    let enc = delta16_planar_encode(sample);
    let pairs = sl / 2;
    let h_d16 = byte_order0_entropy(&enc);
    let h_hi = byte_order0_entropy(&enc[..pairs]);
    let h_lo = byte_order0_entropy(&enc[pairs..]);
    // 16-bit LE плавный сигнал: дельта+ZigZag резко снижает энтропию относительно сырых байт,
    // не проигрывает побайтовой stride-2 дельте, а старшая плоскость намного разреженнее младшей.
    h_d16 + 0.60 < h_raw && h_d16 <= h_s2 + 0.10 && h_hi + 1.0 < h_lo
}

// --- 2D-префильтр для 16-битных изображений (NS-Img2D, mode = 16): LE/BE + MED/AVG/W + ZigZag + Planar(2) ---

pub(crate) const IMG16_PRED_MED: u8 = 0;
pub(crate) const IMG16_PRED_AVG: u8 = 1;
pub(crate) const IMG16_PRED_W: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Img16Candidate {
    pub is_be: bool,
    pub predictor: u8,
    pub width: u16,
    pub is_v2: bool,
    pub phase_shift: bool,
}

#[inline(always)]
fn read_u16_endian(data: &[u8], i: usize, is_be: bool) -> u16 {
    let b0 = data[i * 2];
    let b1 = data[i * 2 + 1];
    if is_be {
        u16::from_be_bytes([b0, b1])
    } else {
        u16::from_le_bytes([b0, b1])
    }
}

#[inline(always)]
fn med16(w: u16, n: u16, nw: u16) -> u16 {
    let w = w as i32;
    let n = n as i32;
    let nw = nw as i32;
    let (mn, mx) = if w < n { (w, n) } else { (n, w) };
    if nw >= mx {
        mn as u16
    } else if nw <= mn {
        mx as u16
    } else {
        (w + n - nw).clamp(0, 65535) as u16
    }
}

#[inline(always)]
fn predict_img16(predictor: u8, w: u16, n: u16, nw: u16) -> u16 {
    match predictor {
        IMG16_PRED_MED => med16(w, n, nw),
        IMG16_PRED_AVG => ((w as u32 + n as u32) >> 1) as u16,
        _ => w,
    }
}

/// Биективный 2D-префильтр 16-битного изображения: предиктор (`MED`/`AVG`/`W`) -> ZigZag -> `[hi_plane][lo_plane][tail]`.
pub(crate) fn img16_2d_planar_encode(data: &[u8], is_be: bool, predictor: u8, width: u16) -> Vec<u8> {
    let n = data.len();
    let pairs = n / 2;
    let tail = n & 1;
    let mut out = vec![0u8; n];
    let (hi_plane, lo_rest) = out.split_at_mut(pairs);
    let w_stride = (width as usize).max(1);

    // Кольцевой буфер предыдущей строки (экономим память, 0 лишних чтений из data)
    let mut prev_row = vec![0u16; w_stride];
    let mut col = 0usize;
    let mut row = 0usize;
    let mut left = 0u16;
    let mut up_left = 0u16;

    for i in 0..pairs {
        let cur = read_u16_endian(data, i, is_be);
        let up = prev_row[col];
        let (pw, pn, pnw) = if row == 0 {
            if col == 0 {
                (0u16, 0u16, 0u16)
            } else {
                (left, left, left)
            }
        } else if col == 0 {
            (up, up, up)
        } else {
            (left, up, up_left)
        };
        let pred = predict_img16(predictor, pw, pn, pnw);
        let d = cur.wrapping_sub(pred) as i16;
        let zz = ((d << 1) ^ (d >> 15)) as u16;
        hi_plane[i] = (zz >> 8) as u8;
        lo_rest[i] = zz as u8;

        up_left = up;
        prev_row[col] = cur;
        left = cur;
        col += 1;
        if col == w_stride {
            col = 0;
            row += 1;
        }
    }
    if tail == 1 {
        lo_rest[pairs] = data[n - 1];
    }
    out
}

/// Обратное преобразование 2D-префильтра `NS-Img2D` (`mode = 16`).
pub(crate) fn img16_2d_planar_decode(data: &[u8], is_be: bool, predictor: u8, width: u16) -> Vec<u8> {
    let n = data.len();
    let pairs = n / 2;
    let tail = n & 1;
    let mut out = vec![0u8; n];
    let hi_plane = &data[..pairs];
    let lo_rest = &data[pairs..];
    let w_stride = (width as usize).max(1);

    let mut prev_row = vec![0u16; w_stride];
    let mut col = 0usize;
    let mut row = 0usize;
    let mut left = 0u16;
    let mut up_left = 0u16;

    for i in 0..pairs {
        let zz = ((hi_plane[i] as u16) << 8) | (lo_rest[i] as u16);
        let d = ((zz >> 1) ^ (0u16.wrapping_sub(zz & 1))) as i16;
        let up = prev_row[col];
        let (pw, pn, pnw) = if row == 0 {
            if col == 0 {
                (0u16, 0u16, 0u16)
            } else {
                (left, left, left)
            }
        } else if col == 0 {
            (up, up, up)
        } else {
            (left, up, up_left)
        };
        let pred = predict_img16(predictor, pw, pn, pnw);
        let cur = pred.wrapping_add(d as u16);
        let bytes = if is_be { cur.to_be_bytes() } else { cur.to_le_bytes() };
        out[i * 2] = bytes[0];
        out[i * 2 + 1] = bytes[1];

        up_left = up;
        prev_row[col] = cur;
        left = cur;
        col += 1;
        if col == w_stride {
            col = 0;
            row += 1;
        }
    }
    if tail == 1 {
        out[n - 1] = lo_rest[pairs];
    }
    out
}

/// Детектирует 16-битное изображение (LE или BE, с опциональным 1-байтовым сдвигом фазы)
/// и возвращает короткий список кандидатов для окончательного выбора на срезах.
pub(crate) fn detect_img16_2d_candidates(data: &[u8]) -> Vec<Img16Candidate> {
    use crate::ns_img2d::{IMG16_V2_PRED_ADAP, IMG16_V2_PRED_AVG, IMG16_V2_PRED_MED, IMG16_V2_PRED_W};

    let n = data.len();
    if n < 32_768 {
        return Vec::new();
    }
    // 1. Быстрая проверка 16-битной плавности для LE/BE и phase_shift (0 или 1 байт) на 64 КиБ выборке
    let mut best_endian: Option<(bool, bool, f64)> = None;
    for &phase_shift in &[false, true] {
        let shift = usize::from(phase_shift);
        let body = &data[shift..];
        let sl0 = body.len().min(65_536) & !1;
        if sl0 < 16_384 {
            continue;
        }
        let off0 = ((body.len() - sl0) / 2) & !1;
        let s0 = &body[off0..off0 + sl0];
        let h_raw = byte_order0_entropy(s0);
        let h_s2 = stride_delta_entropy(s0, 2);
        let pairs0 = sl0 / 2;
        for &is_be in &[false, true] {
            let enc = img16_2d_planar_encode(s0, is_be, IMG16_PRED_W, 1);
            let h_d16 = byte_order0_entropy(&enc);
            let h_hi = byte_order0_entropy(&enc[..pairs0]);
            let h_lo = byte_order0_entropy(&enc[pairs0..]);
            // Небольшой штраф (+0.08) на phase_shift=true, чтобы при равной энтропии всегда выбирать phase_shift=false
            let score = h_d16 + if phase_shift { 0.08 } else { 0.0 };
            if h_d16 + 0.55 < h_raw && h_d16 <= h_s2 + 0.15 && h_hi + 0.90 < h_lo {
                if best_endian.is_none_or(|(_, _, bh)| score < bh) {
                    best_endian = Some((is_be, phase_shift, score));
                }
            }
        }
    }
    let Some((is_be, phase_shift, _)) = best_endian else {
        return Vec::new();
    };

    let body = &data[usize::from(phase_shift)..];
    // 2. Поиск ширины строки W (64..=4096) автокорреляцией SAD на непрерывном фрагменте до 256 КиБ
    let sl = body.len().min(262_144) & !1;
    let off = ((body.len() - sl) / 2) & !1;
    let sample = &body[off..off + sl];
    let num_pix = sl / 2;
    let max_w = (num_pix / 8).min(4096);
    if max_w < 64 {
        let mut out = vec![Img16Candidate {
            is_be,
            predictor: IMG16_V2_PRED_W,
            width: 1,
            is_v2: true,
            phase_shift,
        }];
        if !phase_shift {
            out.push(Img16Candidate {
                is_be,
                predictor: IMG16_PRED_W,
                width: 1,
                is_v2: false,
                phase_shift: false,
            });
        }
        return out;
    }

    let mut pix = Vec::with_capacity(num_pix);
    for i in 0..num_pix {
        pix.push(read_u16_endian(sample, i, is_be) as i32);
    }
    // Горизонтальная производная dx[i] = pix[i] - pix[i - 1] убирает плавный 1D-тренд малых w (напр. w=64),
    // который иначе перебивает истинную большую ширину строки (напр. x-ray w=1900).
    let mut dx = vec![0i32; num_pix];
    for i in 1..num_pix {
        dx[i] = pix[i] - pix[i - 1];
    }

    // Выбираем до 2048 равномерных опорных позиций >= max_w + 1
    let start_p = max_w + 1;
    if num_pix <= start_p + 64 {
        let mut out = vec![Img16Candidate {
            is_be,
            predictor: IMG16_V2_PRED_W,
            width: 1,
            is_v2: true,
            phase_shift,
        }];
        if !phase_shift {
            out.push(Img16Candidate {
                is_be,
                predictor: IMG16_PRED_W,
                width: 1,
                is_v2: false,
                phase_shift: false,
            });
        }
        return out;
    }
    let usable = num_pix - start_p;
    let n_pts = usable.min(2048);
    let mut pts = Vec::with_capacity(n_pts);
    for k in 0..n_pts {
        pts.push(start_p + (k * usable) / n_pts);
    }

    let mut sads_dx = vec![0u64; max_w + 1];
    let mut sads_pix = vec![0u64; max_w + 1];
    let mut sum_dx = 0u64;
    let mut min_dx = u64::MAX;
    let mut best_w_dx = 0usize;
    for w in 64..=max_w {
        let mut s_dx = 0u64;
        let mut s_pix = 0u64;
        for &p in &pts {
            s_dx += (dx[p] - dx[p - w]).unsigned_abs() as u64;
            s_pix += (pix[p] - pix[p - w]).unsigned_abs() as u64;
        }
        sads_dx[w] = s_dx;
        sads_pix[w] = s_pix;
        sum_dx += s_dx;
        if s_dx < min_dx {
            min_dx = s_dx;
            best_w_dx = w;
        }
    }
    let avg_dx = (sum_dx / ((max_w - 64 + 1) as u64)).max(1);

    // Ищем самый острый локальный провал в sads_pix относительно соседей (узкий ±6 и широкий ±24),
    // что ловит и резкие 2D-кадры (mr), и широкие размытые рентгеновские снимки (x-ray).
    let dip_ratio_at = |w: usize| -> u64 {
        let mut best_r = 1000u64;
        if w >= 70 && w + 6 <= max_w {
            let bg6 = ((sads_pix[w - 6] + sads_pix[w + 6]) / 2).max(1);
            best_r = best_r.min(sads_pix[w].saturating_mul(1000) / bg6);
        }
        if w >= 88 && w + 24 <= max_w {
            let bg24 = ((sads_pix[w - 24] + sads_pix[w + 24]) / 2).max(1);
            best_r = best_r.min(sads_pix[w].saturating_mul(1000) / bg24);
        }
        best_r
    };

    let mut best_w_dip = 0usize;
    let mut best_dip_ratio = 1000u64;
    if max_w >= 80 {
        for w in 70..=(max_w - 6) {
            let ratio = dip_ratio_at(w);
            if ratio < best_dip_ratio {
                best_dip_ratio = ratio;
                best_w_dip = w;
            }
        }
    }

    let refine_div = |bw: usize, table: &[u64]| -> usize {
        let mut cw = bw;
        let base = table[bw];
        for div in [5usize, 4, 3, 2] {
            if bw % div == 0 {
                let sub = bw / div;
                if sub >= 64 && table[sub] * 100 <= base * 105 {
                    cw = sub;
                    break;
                }
            }
        }
        cw
    };

    let mut chosen_widths: Vec<u16> = Vec::with_capacity(2);
    if best_w_dx >= 64 && min_dx * 100 < avg_dx * 96 {
        let cw = refine_div(best_w_dx, &sads_dx);
        chosen_widths.push(cw as u16);
    }
    if best_w_dip >= 70 && best_dip_ratio < 950 {
        let mut cw = best_w_dip;
        for div in [5usize, 4, 3, 2] {
            if best_w_dip % div == 0 {
                let sub = best_w_dip / div;
                if sub >= 70 && sub + 6 <= max_w {
                    let r_sub = dip_ratio_at(sub);
                    if r_sub <= best_dip_ratio + 25 {
                        cw = sub;
                        break;
                    }
                }
            }
        }
        if !chosen_widths.contains(&(cw as u16)) {
            chosen_widths.push(cw as u16);
        }
    }

    let mut cands = Vec::new();
    for w in chosen_widths {
        // v2: 2D-контекстный Range Coder (ADAP / AVG / MED)
        cands.push(Img16Candidate {
            is_be,
            predictor: IMG16_V2_PRED_ADAP,
            width: w,
            is_v2: true,
            phase_shift,
        });
        cands.push(Img16Candidate {
            is_be,
            predictor: IMG16_V2_PRED_AVG,
            width: w,
            is_v2: true,
            phase_shift,
        });
        cands.push(Img16Candidate {
            is_be,
            predictor: IMG16_V2_PRED_MED,
            width: w,
            is_v2: true,
            phase_shift,
        });
        // v1: BWT-NS fallback для гарантии отсутствия регрессий на повторяющихся 16-битных таблицах
        if !phase_shift {
            cands.push(Img16Candidate {
                is_be,
                predictor: IMG16_PRED_MED,
                width: w,
                is_v2: false,
                phase_shift: false,
            });
            cands.push(Img16Candidate {
                is_be,
                predictor: IMG16_PRED_AVG,
                width: w,
                is_v2: false,
                phase_shift: false,
            });
        }
    }

    // Всегда добавляем 1D W-дельту (v2 и v1)
    cands.push(Img16Candidate {
        is_be,
        predictor: IMG16_V2_PRED_W,
        width: 1,
        is_v2: true,
        phase_shift,
    });
    if !phase_shift {
        cands.push(Img16Candidate {
            is_be,
            predictor: IMG16_PRED_W,
            width: 1,
            is_v2: false,
            phase_shift: false,
        });
    }
    cands
}

// --- Биективный префильтр IEEE-754 Float32: rotate_left(1) совмещает всю 8-битную экспоненту в 1 байт + Planar(4) ---
pub(crate) fn is_float32_block(data: &[u8]) -> bool {
    let n = data.len();
    if n < 4096 {
        return false;
    }
    let sl = (n.min(16_384)) & !3;
    let off = ((n - sl) / 2) & !3;
    let sample = &data[off..off + sl];
    let count = sl / 4;
    if count < 512 {
        return false;
    }

    let mut plausible = 0usize;
    let mut non_zero = 0usize;
    let mut cnt_rot_b3 = [0u32; 256];
    let mut cnt_b1 = [0u32; 256];
    for i in 0..count {
        let v = u32::from_le_bytes(sample[i * 4..i * 4 + 4].try_into().unwrap());
        let exp = (v >> 23) & 0xFF;
        if v == 0 || v == 0x8000_0000 {
            plausible += 1;
        } else if (105..=145).contains(&exp) {
            plausible += 1;
            non_zero += 1;
        }
        cnt_rot_b3[(v.rotate_left(1) >> 24) as usize] += 1;
        cnt_b1[sample[i * 4 + 1] as usize] += 1;
    }

    if plausible * 100 < count * 75 || non_zero * 4 < count {
        return false;
    }
    let cf = count as f64;
    let mut h_rot = 0.0f64;
    let mut h_b1 = 0.0f64;
    for b in 0..256 {
        if cnt_rot_b3[b] > 0 {
            let p = (cnt_rot_b3[b] as f64) / cf;
            h_rot -= p * p.log2();
        }
        if cnt_b1[b] > 0 {
            let p = (cnt_b1[b] as f64) / cf;
            h_b1 -= p * p.log2();
        }
    }
    // В паре BF16 байт b1 (биты 8..15) — такая же экспонента, как b3 (h_b1 ≈ h_rot);
    // в настоящем FP32 байт b1 — средняя мантисса с заметно более высокой энтропией.
    h_rot < 4.8 && h_b1 > h_rot + 1.0
}

pub(crate) fn float32_planar_encode(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let count = n / 4;
    let mut out = vec![0u8; n];
    for i in 0..count {
        let v = u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()).rotate_left(1);
        out[i] = (v >> 24) as u8;
        out[count + i] = (v >> 16) as u8;
        out[2 * count + i] = (v >> 8) as u8;
        out[3 * count + i] = v as u8;
    }
    let rem = count * 4;
    if rem < n {
        out[rem..].copy_from_slice(&data[rem..]);
    }
    out
}

pub(crate) fn float32_planar_decode(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let count = n / 4;
    let mut out = vec![0u8; n];
    for i in 0..count {
        let rot = ((data[i] as u32) << 24)
            | ((data[count + i] as u32) << 16)
            | ((data[2 * count + i] as u32) << 8)
            | (data[3 * count + i] as u32);
        let v = rot.rotate_right(1);
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let rem = count * 4;
    if rem < n {
        out[rem..].copy_from_slice(&data[rem..]);
    }
    out
}

// --- Биективный x86/x64 фильтр (E8/E9 + 0F 80..8F Jcc + 48/4C 8D RIP-LEA + FF 15/25 RIP-CALL/JMP) ---
#[inline]
pub(crate) fn x64_transform_rel32(buf: &mut [u8], disp_off: usize, pos: i32, n: i32, encode: bool) {
    let v = i32::from_le_bytes(buf[disp_off..disp_off + 4].try_into().unwrap());
    let nv = if encode {
        if v >= -pos && v < n - pos {
            v + pos
        } else if v >= n - pos && v < n {
            v - n
        } else {
            return;
        }
    } else {
        if v >= 0 && v < n {
            v - pos
        } else if v >= -pos && v < 0 {
            v + n
        } else {
            return;
        }
    };
    buf[disp_off..disp_off + 4].copy_from_slice(&nv.to_le_bytes());
}

pub(crate) fn x64_filter_pass(buf: &mut [u8], encode: bool) {
    let n = buf.len() as i32;
    let len = buf.len();
    let mut i = 0usize;
    while i < len {
        let b0 = buf[i];
        if (b0 == 0xE8 || b0 == 0xE9) && i + 5 <= len {
            x64_transform_rel32(buf, i + 1, i as i32, n, encode);
            i += 5;
        } else if b0 == 0x0F && i + 6 <= len && (0x80..=0x8F).contains(&buf[i + 1]) {
            x64_transform_rel32(buf, i + 2, i as i32, n, encode);
            i += 6;
        } else if (b0 == 0x48 || b0 == 0x4C)
            && i + 7 <= len
            && buf[i + 1] == 0x8D
            && (buf[i + 2] & 0xC7) == 0x05
        {
            x64_transform_rel32(buf, i + 3, i as i32, n, encode);
            i += 7;
        } else if b0 == 0xFF && i + 6 <= len && (buf[i + 1] == 0x15 || buf[i + 1] == 0x25) {
            x64_transform_rel32(buf, i + 2, i as i32, n, encode);
            i += 6;
        } else {
            i += 1;
        }
    }
}

// --- Биективный x86/x64 фильтр E8/E9 (CALL/JMP, 0 бит оверхеда) ---
pub(crate) fn e8e9_should_apply(data: &[u8]) -> bool {
    let n = data.len();
    if n < 16_384 {
        return false;
    }
    let mut real_hits = 0usize;
    let mut neg_hits = 0usize;
    let mut zero_hits = 0usize;
    let mut i = 0usize;
    while i + 5 <= n {
        let op = data[i];
        if op == 0xE8 || op == 0xE9 {
            let v = u32::from_le_bytes([data[i + 1], data[i + 2], data[i + 3], data[i + 4]]);
            if v == 0 {
                // Неслинкованные релокации E8 00 00 00 00 в .rlib/.lib/.o/.obj — x64_filter_pass их портит!
                zero_hits += 1;
            } else {
                let hi = data[i + 4];
                if hi == 0x00 {
                    real_hits += 1;
                } else if hi == 0xFF {
                    real_hits += 1;
                    neg_hits += 1;
                }
            }
            i += 5;
        } else {
            i += 1;
        }
    }
    // В реальном x86/x64 коде переходы назад (hi == 0xFF) составляют ~25-50% вызовов;
    // в таблицах положительных 32-битных индексов (.rmeta, .pdb) hi == 0xFF < 1%.
    real_hits >= 64
        && real_hits * 2000 >= n
        && zero_hits.saturating_mul(3) < real_hits
        && neg_hits.saturating_mul(12) >= real_hits
}

pub(crate) fn e8e9_encode(buf: &mut [u8]) {
    let n = buf.len() as i32;
    let mut i = 0usize;
    while i + 5 <= buf.len() {
        let op = buf[i];
        if op == 0xE8 || op == 0xE9 {
            let pos = i as i32;
            let v = i32::from_le_bytes(buf[i + 1..i + 5].try_into().unwrap());
            if v >= -pos && v < n - pos {
                buf[i + 1..i + 5].copy_from_slice(&(v + pos).to_le_bytes());
            } else if v >= n - pos && v < n {
                buf[i + 1..i + 5].copy_from_slice(&(v - n).to_le_bytes());
            }
            i += 5;
        } else {
            i += 1;
        }
    }
}

pub(crate) fn e8e9_decode(buf: &mut [u8]) {
    let n = buf.len() as i32;
    let mut i = 0usize;
    while i + 5 <= buf.len() {
        let op = buf[i];
        if op == 0xE8 || op == 0xE9 {
            let pos = i as i32;
            let v = i32::from_le_bytes(buf[i + 1..i + 5].try_into().unwrap());
            if v >= 0 && v < n {
                buf[i + 1..i + 5].copy_from_slice(&(v - pos).to_le_bytes());
            } else if v >= -pos && v < 0 {
                buf[i + 1..i + 5].copy_from_slice(&(v + n).to_le_bytes());
            }
            i += 5;
        } else {
            i += 1;
        }
    }
}

// --- Биективный in-place ARM64 (AArch64) BCJ-фильтр (BL/B imm26 + ADRP imm21) ---
pub(crate) fn arm64_filter_pass(buf: &mut [u8], encode: bool) {
    let k = buf.len() / 4;
    for idx in 0..k {
        let off = idx * 4;
        let mut w = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let top6 = w & 0xFC00_0000;
        if top6 == 0x9400_0000 || top6 == 0x1400_0000 {
            let imm26 = w & 0x03FF_FFFF;
            let new26 = if encode {
                imm26.wrapping_add(idx as u32)
            } else {
                imm26.wrapping_sub(idx as u32)
            } & 0x03FF_FFFF;
            w = top6 | new26;
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        } else if (w & 0x9F00_0000) == 0x9000_0000 {
            let immlo = (w >> 29) & 3;
            let immhi = (w >> 5) & 0x0007_FFFF;
            let imm21 = (immhi << 2) | immlo;
            let pc_page = (idx as u32) >> 10;
            let new21 = if encode {
                imm21.wrapping_add(pc_page)
            } else {
                imm21.wrapping_sub(pc_page)
            } & 0x001F_FFFF;
            w = (w & 0x9F00_001F) | ((new21 & 3) << 29) | (((new21 >> 2) & 0x0007_FFFF) << 5);
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

// --- Префильтр Pre-BWT LZP(min_match = 12) с редчайшим байтом как escape (архитектура libbsc) ---
pub(crate) fn pre_lzp_encode(data: &[u8]) -> Option<(Vec<u8>, u8)> {
    let n = data.len();
    if n < 4096 {
        return None;
    }
    let mut counts = [0u32; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let mut esc = 0u8;
    let mut min_c = u32::MAX;
    for b in 0..256usize {
        if counts[b] < min_c {
            min_c = counts[b];
            esc = b as u8;
            if min_c == 0 {
                break;
            }
        }
    }

    let mut table = vec![u32::MAX; 262_144];
    let mut out = Vec::with_capacity(n);

    let init = n.min(4);
    for &b in &data[..init] {
        out.push(b);
        if b == esc {
            out.push(0);
        }
    }

    let mut i = init;
    while i < n {
        let h = lzp_hash4(data, i);
        let pred = table[h];
        table[h] = i as u32;

        let mut mlen = 0usize;
        if pred != u32::MAX {
            let p = pred as usize;
            while i + mlen < n && data[p + mlen] == data[i + mlen] {
                mlen += 1;
            }
        }

        if mlen >= PRE_LZP_MIN_MATCH {
            out.push(esc);
            let mut rem = mlen - PRE_LZP_MIN_MATCH + 1;
            while rem >= 255 {
                out.push(255);
                rem -= 255;
            }
            out.push(rem as u8);
            i += mlen;
        } else {
            let b = data[i];
            out.push(b);
            if b == esc {
                out.push(0);
            }
            i += 1;
        }
    }

    if out.len() < n * 95 / 100 {
        Some((out, esc))
    } else {
        None
    }
}

pub(crate) fn pre_lzp_decode(inp: &[u8], esc: u8, orig_len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(orig_len);
    let mut table = vec![u32::MAX; 262_144];
    let mut ptr = 0usize;

    let init = orig_len.min(4);
    for _ in 0..init {
        if ptr >= inp.len() {
            return Err("Повреждённый Pre-LZP поток (init)".into());
        }
        let b = inp[ptr];
        ptr += 1;
        if b == esc {
            if ptr >= inp.len() || inp[ptr] != 0 {
                return Err("Некорректный escape в Pre-LZP (init)".into());
            }
            ptr += 1;
        }
        out.push(b);
    }

    while out.len() < orig_len {
        let pos = out.len();
        let h = lzp_hash4(&out, pos);
        let pred = table[h];
        table[h] = pos as u32;

        if ptr >= inp.len() {
            return Err("Неожиданный конец Pre-LZP потока".into());
        }
        let b = inp[ptr];
        ptr += 1;

        if b != esc {
            out.push(b);
        } else {
            if ptr >= inp.len() {
                return Err("Неожиданный конец escape в Pre-LZP".into());
            }
            let code = inp[ptr];
            ptr += 1;
            if code == 0 {
                out.push(esc);
            } else {
                if pred == u32::MAX {
                    return Err("Пустая ссылка в Pre-LZP декодере".into());
                }
                let mut total = 0usize;
                let mut cur = code;
                while cur == 255 {
                    total += 255;
                    if ptr >= inp.len() {
                        return Err("Повреждённая длина совпадения Pre-LZP".into());
                    }
                    cur = inp[ptr];
                    ptr += 1;
                }
                total += cur as usize;
                let mlen = PRE_LZP_MIN_MATCH - 1 + total;
                let p = pred as usize;
                for k in 0..mlen {
                    let byte = out[p + k];
                    out.push(byte);
                }
            }
        }
    }

    if out.len() != orig_len {
        return Err(format!("Ошибка длины Pre-LZP: {} != {}", out.len(), orig_len));
    }
    Ok(out)
}

pub(crate) fn apply_bwt_prefilters(data: &[u8]) -> (Vec<u8>, u8, u8) {
    let mut flags = 0u8;
    let mut esc = 0u8;

    let mut work_buf: Option<Vec<u8>> = None;
    if e8e9_should_apply(data) {
        let mut buf = data.to_vec();
        x64_filter_pass(&mut buf, true);
        work_buf = Some(buf);
        flags |= 4; // расширенный x86-64 фильтр (E8/E9 + Jcc + RIP-LEA + FF 15/25)
    } else if is_binary_block(data) {
        if is_float32_block(data) {
            // IEEE-754 Float32: rotate_left(1) + Planar(4) (shuf_code = 5)
            work_buf = Some(float32_planar_encode(data));
            flags |= 5 << 3;
        } else if is_delta16_block(data) {
            // 16-bit LE Delta + ZigZag + Planar(2) (shuf_code = 7) для x-ray/mr/16-bit сенсоров
            work_buf = Some(delta16_planar_encode(data));
            flags |= 7 << 3;
        } else {
            // Byte-Shuffle (stride 2/4/8/16) только для бинарных блоков (не ломает 2-байтный русский UTF-8!)
            let stride = choose_byte_shuffle_stride(data);
            if stride > 1 {
                work_buf = Some(byte_shuffle_encode(data, stride));
                flags |= match stride {
                    2 => 1 << 3,
                    4 => 2 << 3,
                    8 => 3 << 3,
                    16 => 4 << 3,
                    _ => 0,
                };
            }
        }
    }

    let cur_slice: &[u8] = match &work_buf {
        Some(b) => b.as_slice(),
        None => data,
    };
    if let Some((lzp_buf, e)) = pre_lzp_encode(cur_slice) {
        work_buf = Some(lzp_buf);
        esc = e;
        flags |= 2;
    }

    let final_buf = match work_buf {
        Some(b) => b,
        None => data.to_vec(),
    };
    (final_buf, flags, esc)
}

pub(crate) fn wrap_filtered_payload(flags: u8, esc: u8, filtered_len: usize, inner: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(10 + inner.len());
    out.push(flags);
    if (flags & 2) != 0 {
        out.push(esc);
        write_varint(&mut out, filtered_len);
    }
    out.extend_from_slice(inner);
    out
}
