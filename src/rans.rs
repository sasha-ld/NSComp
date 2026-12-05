//! 14-битный сегментный и контекстный rANS (используется LZP и legacy BWT-NS v1).

use crate::entropy::{read_varint, write_varint};

const RANS_SCALE_BITS: u32 = 14;
const RANS_M: usize = 1 << RANS_SCALE_BITS;
const RANS_L: u32 = 1 << 23;

pub(crate) fn normalize_freqs(counts: &[usize]) -> Vec<u16> {
    let total: usize = counts.iter().sum();
    let mut freqs = vec![0u16; counts.len()];
    if total == 0 {
        return freqs;
    }

    let mut sum = 0usize;
    let mut rem: Vec<(usize, u128)> = Vec::new();
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            let scaled = (c as u128) * (RANS_M as u128);
            let f = (scaled / (total as u128)).max(1) as usize;
            freqs[i] = f as u16;
            sum += f;
            rem.push((i, scaled % (total as u128)));
        }
    }

    if sum < RANS_M {
        // Раздаём остаток символам с наибольшим дробным остатком
        rem.sort_by(|a, b| b.1.cmp(&a.1));
        let mut need = RANS_M - sum;
        let mut idx = 0;
        while need > 0 {
            let sym = rem[idx % rem.len()].0;
            freqs[sym] += 1;
            need -= 1;
            idx += 1;
        }
    } else if sum > RANS_M {
        let mut excess = sum - RANS_M;
        while excess > 0 {
            let best = freqs
                .iter()
                .enumerate()
                .filter(|&(_, &f)| f > 1)
                .max_by_key(|&(_, &f)| f)
                .map(|(i, _)| i)
                .unwrap();
            let take = excess.min((freqs[best] - 1) as usize);
            freqs[best] -= take as u16;
            excess -= take;
        }
    }
    freqs
}

// --- Универсальный u16 rANS (14-бит, последняя частота = M - sum) ---
pub(crate) fn rans_encode_u16(tokens: &[u16], alphabet_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, tokens.len());
    if tokens.is_empty() {
        return out;
    }

    let mut counts = vec![0usize; alphabet_size];
    for &t in tokens {
        counts[t as usize] += 1;
    }
    let freqs = normalize_freqs(&counts);

    let nonzero: Vec<(usize, u16)> = freqs
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f > 0)
        .map(|(i, &f)| (i, f))
        .collect();

    if nonzero.len() == 1 {
        write_varint(&mut out, 1);
        write_varint(&mut out, nonzero[0].0);
        return out;
    }

    write_varint(&mut out, nonzero.len());
    for (idx, &(sym, f)) in nonzero.iter().enumerate() {
        write_varint(&mut out, sym);
        if idx + 1 < nonzero.len() {
            write_varint(&mut out, f as usize);
        }
    }

    let mut cum = vec![0u32; alphabet_size + 1];
    for i in 0..alphabet_size {
        cum[i + 1] = cum[i] + freqs[i] as u32;
    }

    let mut x: u32 = RANS_L;
    let mut buf: Vec<u8> = Vec::with_capacity(tokens.len() / 2 + 8);
    let step_shift = (RANS_L >> RANS_SCALE_BITS) << 8;

    for &t in tokens.iter().rev() {
        let s = t as usize;
        let freq = freqs[s] as u32;
        let start = cum[s];
        let x_max = step_shift * freq;
        while x >= x_max {
            buf.push((x & 0xFF) as u8);
            x >>= 8;
        }
        x = ((x / freq) << RANS_SCALE_BITS) + (x % freq) + start;
    }

    buf.push((x & 0xFF) as u8);
    buf.push(((x >> 8) & 0xFF) as u8);
    buf.push(((x >> 16) & 0xFF) as u8);
    buf.push(((x >> 24) & 0xFF) as u8);
    buf.reverse();

    write_varint(&mut out, buf.len());
    out.extend_from_slice(&buf);
    out
}

pub(crate) fn rans_decode_u16(data: &[u8], pos: &mut usize, alphabet_size: usize) -> Result<Vec<u16>, String> {
    let count = read_varint(data, pos)?;
    if count == 0 {
        return Ok(Vec::new());
    }

    let nonzero_len = read_varint(data, pos)?;
    if nonzero_len == 0 {
        return Err("Пустая таблица частот rANS".into());
    }
    if nonzero_len == 1 {
        let sym = read_varint(data, pos)? as u16;
        return Ok(vec![sym; count]);
    }

    let mut freqs = vec![0u32; alphabet_size];
    let mut sum_prev = 0u32;
    for idx in 0..nonzero_len {
        let sym = read_varint(data, pos)?;
        if sym >= alphabet_size {
            return Err("Символ вне алфавита rANS".into());
        }
        let f = if idx + 1 < nonzero_len {
            let v = read_varint(data, pos)? as u32;
            sum_prev += v;
            v
        } else {
            if sum_prev >= RANS_M as u32 {
                return Err("Сумма частот rANS >= M".into());
            }
            (RANS_M as u32) - sum_prev
        };
        freqs[sym] = f;
    }

    let mut cum = vec![0u32; alphabet_size + 1];
    let mut slot_to_sym = vec![0u16; RANS_M];
    for s in 0..alphabet_size {
        cum[s + 1] = cum[s] + freqs[s];
        let start = cum[s] as usize;
        let end = cum[s + 1] as usize;
        if end > RANS_M {
            return Err("Некорректная сумма частот rANS".into());
        }
        for slot in start..end {
            slot_to_sym[slot] = s as u16;
        }
    }
    if cum[alphabet_size] as usize != RANS_M {
        return Err("Сумма частот rANS не равна M".into());
    }

    let buf_len = read_varint(data, pos)?;
    if buf_len < 4 || buf_len > data.len().saturating_sub(*pos) {
        return Err("Повреждённый rANS-поток".into());
    }
    let buf = &data[*pos..*pos + buf_len];
    *pos += buf_len;

    let mut x = u32::from_be_bytes(buf[0..4].try_into().unwrap());
    let mut ptr = 4usize;
    let mask = (RANS_M - 1) as u32;

    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let slot = (x & mask) as usize;
        let sym = slot_to_sym[slot];
        let s = sym as usize;
        let freq = freqs[s];
        let start = cum[s];
        x = freq * (x >> RANS_SCALE_BITS) + (slot as u32 - start);
        while x < RANS_L && ptr < buf.len() {
            x = (x << 8) | (buf[ptr] as u32);
            ptr += 1;
        }
        out.push(sym);
    }

    Ok(out)
}

// --- Сегментный Order-0 rANS (адаптация к локальным зонам BWT) ---
pub(crate) fn rans_encode_seg0(tokens: &[u16], alphabet_size: usize, seg_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    if tokens.is_empty() {
        write_varint(&mut out, 0);
        return out;
    }
    let num_segs = (tokens.len() + seg_size - 1) / seg_size;
    write_varint(&mut out, num_segs);
    for chunk in tokens.chunks(seg_size) {
        let seg = rans_encode_u16(chunk, alphabet_size);
        out.extend_from_slice(&seg);
    }
    out
}

pub(crate) fn rans_decode_seg0(data: &[u8], pos: &mut usize, alphabet_size: usize) -> Result<Vec<u16>, String> {
    let num_segs = read_varint(data, pos)?;
    let mut out = Vec::new();
    for _ in 0..num_segs {
        let seg = rans_decode_u16(data, pos, alphabet_size)?;
        out.extend_from_slice(&seg);
    }
    Ok(out)
}

// --- Обобщённый контекстный rANS (1 сегмент с явными контекстами ctx_of) ---
#[allow(dead_code)]
pub(crate) fn rans_encode_ctx_chunk(
    tokens: &[u16],
    ctx_of: &[u8],
    alphabet_size: usize,
    num_ctx: usize,
) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, tokens.len());
    if tokens.is_empty() {
        return out;
    }

    let mut counts = vec![vec![0usize; alphabet_size]; num_ctx];
    for i in 0..tokens.len() {
        counts[ctx_of[i] as usize][tokens[i] as usize] += 1;
    }

    let mut freqs = Vec::with_capacity(num_ctx);
    let mut cums = Vec::with_capacity(num_ctx);
    for c in 0..num_ctx {
        let f = normalize_freqs(&counts[c]);
        let nonzero: Vec<(usize, u16)> = f
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > 0)
            .map(|(i, &v)| (i, v))
            .collect();
        write_varint(&mut out, nonzero.len());
        for (idx, &(sym, v)) in nonzero.iter().enumerate() {
            write_varint(&mut out, sym);
            if idx + 1 < nonzero.len() {
                write_varint(&mut out, v as usize);
            }
        }

        let mut cum = vec![0u32; alphabet_size + 1];
        for i in 0..alphabet_size {
            cum[i + 1] = cum[i] + f[i] as u32;
        }
        freqs.push(f);
        cums.push(cum);
    }

    let mut x: u32 = RANS_L;
    let mut buf: Vec<u8> = Vec::with_capacity(tokens.len() / 2 + 8);
    let step_shift = (RANS_L >> RANS_SCALE_BITS) << 8;

    for i in (0..tokens.len()).rev() {
        let c = ctx_of[i] as usize;
        let s = tokens[i] as usize;
        let freq = freqs[c][s] as u32;
        let start = cums[c][s];
        let x_max = step_shift * freq;
        while x >= x_max {
            buf.push((x & 0xFF) as u8);
            x >>= 8;
        }
        x = ((x / freq) << RANS_SCALE_BITS) + (x % freq) + start;
    }

    buf.push((x & 0xFF) as u8);
    buf.push(((x >> 8) & 0xFF) as u8);
    buf.push(((x >> 16) & 0xFF) as u8);
    buf.push(((x >> 24) & 0xFF) as u8);
    buf.reverse();

    write_varint(&mut out, buf.len());
    out.extend_from_slice(&buf);
    out
}

#[allow(dead_code)]
pub(crate) fn rans_encode_seg_order1(
    tokens: &[u16],
    alphabet_size: usize,
    num_ctx: usize,
    seg_size: usize,
    ctx_fn: fn(u16) -> usize,
    init_prev: u16,
) -> Vec<u8> {
    let mut out = Vec::new();
    if tokens.is_empty() {
        write_varint(&mut out, 0);
        return out;
    }
    let num_segs = (tokens.len() + seg_size - 1) / seg_size;
    write_varint(&mut out, num_segs);
    let mut ctx_of = Vec::with_capacity(seg_size);
    for chunk in tokens.chunks(seg_size) {
        ctx_of.clear();
        let mut prev = init_prev;
        for &t in chunk {
            ctx_of.push(ctx_fn(prev) as u8);
            prev = t;
        }
        let seg = rans_encode_ctx_chunk(chunk, &ctx_of, alphabet_size, num_ctx);
        out.extend_from_slice(&seg);
    }
    out
}

pub(crate) fn rans_decode_seg_order1(
    data: &[u8],
    pos: &mut usize,
    alphabet_size: usize,
    num_ctx: usize,
    ctx_fn: fn(u16) -> usize,
    init_prev: u16,
) -> Result<Vec<u16>, String> {
    let num_segs = read_varint(data, pos)?;
    let mut out = Vec::new();
    let mask = (RANS_M - 1) as u32;

    for _ in 0..num_segs {
        let count = read_varint(data, pos)?;
        if count == 0 {
            continue;
        }
        let mut freqs = vec![vec![0u32; alphabet_size]; num_ctx];
        let mut cums = vec![vec![0u32; alphabet_size + 1]; num_ctx];
        let mut slot_to_sym = vec![vec![0u16; RANS_M]; num_ctx];

        for c in 0..num_ctx {
            let nonzero_len = read_varint(data, pos)?;
            let mut sum_prev = 0u32;
            for idx in 0..nonzero_len {
                let sym = read_varint(data, pos)?;
                if sym >= alphabet_size {
                    return Err("Символ вне алфавита Order-1 rANS".into());
                }
                let f = if idx + 1 < nonzero_len {
                    let v = read_varint(data, pos)? as u32;
                    sum_prev += v;
                    v
                } else {
                    if sum_prev >= RANS_M as u32 {
                        return Err("Сумма частот Order-1 rANS >= M".into());
                    }
                    (RANS_M as u32) - sum_prev
                };
                freqs[c][sym] = f;
            }
            if nonzero_len > 0 {
                for s in 0..alphabet_size {
                    cums[c][s + 1] = cums[c][s] + freqs[c][s];
                    let start = cums[c][s] as usize;
                    let end = cums[c][s + 1] as usize;
                    if end > RANS_M {
                        return Err("Некорректная сумма частот Order-1 rANS".into());
                    }
                    for slot in start..end {
                        slot_to_sym[c][slot] = s as u16;
                    }
                }
            }
        }

        let buf_len = read_varint(data, pos)?;
        if buf_len < 4 || buf_len > data.len().saturating_sub(*pos) {
            return Err("Повреждённый Order-1 rANS-поток".into());
        }
        let buf = &data[*pos..*pos + buf_len];
        *pos += buf_len;

        let mut x = u32::from_be_bytes(buf[0..4].try_into().unwrap());
        let mut ptr = 4usize;
        let mut prev = init_prev;
        out.reserve(count);
        for _ in 0..count {
            let c = ctx_fn(prev);
            let slot = (x & mask) as usize;
            let sym = slot_to_sym[c][slot];
            let s = sym as usize;
            let freq = freqs[c][s];
            let start = cums[c][s];
            x = freq * (x >> RANS_SCALE_BITS) + (slot as u32 - start);
            while x < RANS_L && ptr < buf.len() {
                x = (x << 8) | (buf[ptr] as u32);
                ptr += 1;
            }
            out.push(sym);
            prev = sym;
        }
    }
    Ok(out)
}

// --- Сегментный контекстный rANS для sym_tokens (контекст = eligible.len()) ---
#[allow(dead_code)]
pub(crate) fn rans_encode_ctx_seg(
    tokens: &[u16],
    ctxs: &[u8],
    alphabet_size: usize,
    num_ctx: usize,
    seg_size: usize,
) -> Vec<u8> {
    let mut out = Vec::new();
    if tokens.is_empty() {
        write_varint(&mut out, 0);
        return out;
    }
    let num_segs = (tokens.len() + seg_size - 1) / seg_size;
    write_varint(&mut out, num_segs);
    for (t_chunk, c_chunk) in tokens.chunks(seg_size).zip(ctxs.chunks(seg_size)) {
        let seg = rans_encode_ctx_chunk(t_chunk, c_chunk, alphabet_size, num_ctx);
        out.extend_from_slice(&seg);
    }
    out
}

pub(crate) struct RansCtxSeg {
    count: usize,
    freqs: Vec<Vec<u32>>,
    cums: Vec<Vec<u32>>,
    slot_to_sym: Vec<Vec<u16>>,
    buf: Vec<u8>,
    x: u32,
    ptr: usize,
    rem: usize,
}

pub(crate) struct RansCtxSegDecoder {
    segs: Vec<RansCtxSeg>,
    seg_idx: usize,
}

impl RansCtxSegDecoder {
    pub(crate) fn parse(
        data: &[u8],
        pos: &mut usize,
        alphabet_size: usize,
        num_ctx: usize,
    ) -> Result<Self, String> {
        let num_segs = read_varint(data, pos)?;
        let mut segs = Vec::with_capacity(num_segs);
        for _ in 0..num_segs {
            let count = read_varint(data, pos)?;
            if count == 0 {
                continue;
            }
            let mut freqs = vec![vec![0u32; alphabet_size]; num_ctx];
            let mut cums = vec![vec![0u32; alphabet_size + 1]; num_ctx];
            let mut slot_to_sym = vec![vec![0u16; RANS_M]; num_ctx];

            for c in 0..num_ctx {
                let nonzero_len = read_varint(data, pos)?;
                let mut sum_prev = 0u32;
                for idx in 0..nonzero_len {
                    let sym = read_varint(data, pos)?;
                    if sym >= alphabet_size {
                        return Err("Символ вне алфавита ctx-rANS".into());
                    }
                    let f = if idx + 1 < nonzero_len {
                        let v = read_varint(data, pos)? as u32;
                        sum_prev += v;
                        v
                    } else {
                        if sum_prev >= RANS_M as u32 {
                            return Err("Сумма частот ctx-rANS >= M".into());
                        }
                        (RANS_M as u32) - sum_prev
                    };
                    freqs[c][sym] = f;
                }
                if nonzero_len > 0 {
                    for s in 0..alphabet_size {
                        cums[c][s + 1] = cums[c][s] + freqs[c][s];
                        let start = cums[c][s] as usize;
                        let end = cums[c][s + 1] as usize;
                        if end > RANS_M {
                            return Err("Некорректная сумма частот ctx-rANS".into());
                        }
                        for slot in start..end {
                            slot_to_sym[c][slot] = s as u16;
                        }
                    }
                }
            }

            let buf_len = read_varint(data, pos)?;
            if buf_len < 4 || buf_len > data.len().saturating_sub(*pos) {
                return Err("Повреждённый ctx-rANS поток".into());
            }
            let buf = data[*pos..*pos + buf_len].to_vec();
            *pos += buf_len;
            let x = u32::from_be_bytes(buf[0..4].try_into().unwrap());
            segs.push(RansCtxSeg {
                count,
                freqs,
                cums,
                slot_to_sym,
                buf,
                x,
                ptr: 4,
                rem: count,
            });
        }
        Ok(Self { segs, seg_idx: 0 })
    }

    #[inline]
    fn has_more(&mut self) -> bool {
        while self.seg_idx < self.segs.len() && self.segs[self.seg_idx].rem == 0 {
            self.seg_idx += 1;
        }
        self.seg_idx < self.segs.len()
    }

    #[inline]
    pub(crate) fn next_sym(&mut self, ctx: usize) -> Result<u16, String> {
        if !self.has_more() {
            return Err("Неожиданный конец потока ctx-rANS".into());
        }
        let seg = &mut self.segs[self.seg_idx];
        let mask = (RANS_M - 1) as u32;
        let slot = (seg.x & mask) as usize;
        let sym = seg.slot_to_sym[ctx][slot];
        let s = sym as usize;
        let freq = seg.freqs[ctx][s];
        let start = seg.cums[ctx][s];
        seg.x = freq * (seg.x >> RANS_SCALE_BITS) + (slot as u32 - start);
        while seg.x < RANS_L && seg.ptr < seg.buf.len() {
            seg.x = (seg.x << 8) | (seg.buf[seg.ptr] as u32);
            seg.ptr += 1;
        }
        seg.rem -= 1;
        let _ = seg.count;
        Ok(sym)
    }
}
