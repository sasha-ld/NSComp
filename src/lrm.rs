//! Межблочный дедупликатор длинных повторов (Long-Range Matcher, 4-way FIFO + XOR-мостики).

use crate::codec::{is_cancelled, CANCEL_CHECK_INTERVAL};
use crate::lz_dp::{decompress_lz_dp, encode_lz_dp_payload_fast_inner};
use crate::entropy::{read_varint, write_varint};
use std::convert::TryInto;

pub(crate) const LRM_MIN_MATCH: usize = 128;
pub(crate) const LRM_BRIDGE_MAX_GAP: usize = 16;
pub(crate) const LRM_BRIDGE_MIN_RUN: usize = 16;

// --- Межблочный дедупликатор длинных повторов (Long-Range Matcher, как zstd --long) ---
// Находит точные повторы >= 128 байт по ВСЕМУ файлу независимо от размера блока и фазы (якорь b & 0x1F == 0, SWAR 8 байт/такт, 4-way FIFO)
pub(crate) fn lrm_encode(
    data: &[u8],
    min_bridge_dist: Option<usize>,
    mut cancelled: impl FnMut() -> bool,
) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let n = data.len();
    if n < 262_144 || n >= (u32::MAX as usize) || cancelled() {
        return None;
    }

    let mut table = vec![[u32::MAX; 4]; 1 << 21]; // 2M × 4-way FIFO (ровно 32 МБ RAM) — в 4× меньше коллизий на 1.5–2.25 GiB solid-чанках!
    let mut literals: Vec<u8> = Vec::new(); // Ленивая аллокация: 0 МБ на несжимаемых чанках!
    let mut xor_patches: Vec<u8> = Vec::new();
    let mut matches: Vec<(usize, usize, usize)> = Vec::new(); // (lit_or_xor_len, dist_or_0, mlen_enc)
    let mut lit_start = 0usize;
    let mut i = 0usize;
    let limit = n - 8;
    let mut next_cancel_check = CANCEL_CHECK_INTERVAL;
    let mut scan_checkpoint = |pos: usize| {
        if pos < next_cancel_check {
            return false;
        }
        next_cancel_check = pos + CANCEL_CHECK_INTERVAL;
        true
    };

    while i <= limit {
        if scan_checkpoint(i) && cancelled() {
            return None;
        }
        // SWAR-пропуск 8 байт за итерацию, если ни у одного байта не выполняется (b & 0x1F) == 0
        let w = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        let m = w & 0x1F1F_1F1F_1F1F_1F1F;
        let z = m.wrapping_sub(0x0101_0101_0101_0101) & !m & 0x8080_8080_8080_8080;
        if z == 0 {
            i += 8;
            continue;
        }
        i += (z.trailing_zeros() >> 3) as usize;
        if i > limit {
            break;
        }

        let v = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        let h = (v.wrapping_mul(0x9E37_79B1_85EB_CA87) >> 43) as usize;
        let slots = table[h];
        {
            let bkt = &mut table[h];
            bkt[3] = bkt[2];
            bkt[2] = bkt[1];
            bkt[1] = bkt[0];
            bkt[0] = i as u32;
        }

        let mut best_mlen = 0usize;
        let mut best_m_start = 0usize;
        let mut best_p_start = 0usize;
        for &sp in &slots {
            if sp == u32::MAX {
                break;
            }
            let p = sp as usize;
            if p < i && data[p..p + 8] == data[i..i + 8] {
                // Расширяем назад (не залезая за lit_start и за 0)
                let mut m_start = i;
                let mut p_start = p;
                while m_start > lit_start && p_start > 0 && data[p_start - 1] == data[m_start - 1] {
                    m_start -= 1;
                    p_start -= 1;
                    let scanned = i - m_start;
                    if scanned % CANCEL_CHECK_INTERVAL == 0 && cancelled() {
                        return None;
                    }
                }
                // Расширяем вперёд (может протянуться на десятки мегабайт!)
                let mut m_end = i + 8;
                let mut p_end = p + 8;
                while m_end < n && data[p_end] == data[m_end] {
                    m_end += 1;
                    p_end += 1;
                    if (m_end - i) % CANCEL_CHECK_INTERVAL == 0 && cancelled() {
                        return None;
                    }
                }
                let raw_mlen = m_end - m_start;
                // Сохраняем 4-байтную фазу выравнивания (pos & 3) для LZ-DualProb,
                // не теряя до 12 байт в хвосте каждого матча, и строго гарантируя m_start + mlen > i
                let mlen = raw_mlen & !3;
                if mlen >= LRM_MIN_MATCH && m_start + mlen > i && mlen > best_mlen {
                    best_mlen = mlen;
                    best_m_start = m_start;
                    best_p_start = p_start;
                }
            }
        }
        if best_mlen >= LRM_MIN_MATCH {
            let mut m_end = best_m_start + best_mlen;
            let lit_len = best_m_start - lit_start;
            let dist = best_m_start - best_p_start;
            if literals.capacity() == 0 {
                literals.reserve(n / 2);
            }
            literals.extend_from_slice(&data[lit_start..best_m_start]);
            matches.push((lit_len, dist, best_mlen - LRM_MIN_MATCH));
            lit_start = m_end;

            // Склейка почти совпадающих дальних фрагментов (dist >= eff_block_size / 2) с 4-байтным выравниванием:
            // короткие отличия (1..=16 Б) уходят в XOR-поток, а совпадение продолжается по rep_dist (dist = 0).
            if min_bridge_dist.is_some_and(|min_dist| dist >= min_dist) {
                loop {
                    if scan_checkpoint(m_end) && cancelled() {
                        return None;
                    }
                    let mut found_gap = None;
                    for g in 1..=LRM_BRIDGE_MAX_GAP {
                        let nm = m_end + g;
                        let np = nm - dist;
                        if nm + LRM_BRIDGE_MIN_RUN > n {
                            break;
                        }
                        if data[np..np + 8] == data[nm..nm + 8] {
                            let mut run = 8usize;
                            while nm + run < n && data[np + run] == data[nm + run] {
                                run += 1;
                                if run % CANCEL_CHECK_INTERVAL == 0 && cancelled() {
                                    return None;
                                }
                            }
                            let span = (g + run) & !3;
                            if span > g && (span - g) >= LRM_BRIDGE_MIN_RUN {
                                found_gap = Some((g, span - g));
                                break;
                            }
                        }
                    }
                    if let Some((g, run)) = found_gap {
                        let base_off = m_end - dist;
                        for k in 0..g {
                            xor_patches.push(data[m_end + k] ^ data[base_off + k]);
                        }
                        matches.push((g, 0, run - LRM_BRIDGE_MIN_RUN));
                        m_end += g + run;
                        lit_start = m_end;
                    } else {
                        break;
                    }
                }
            }

            i = m_end;
            continue;
        }
        i += 1;
    }

    if matches.is_empty() || cancelled() {
        return None;
    }
    literals.extend_from_slice(&data[lit_start..n]);

    let mut meta = Vec::with_capacity(matches.len() * 6 + 8);
    write_varint(&mut meta, matches.len());
    for (idx, &(lit_len, dist, mlen_enc)) in matches.iter().enumerate() {
        if idx % (CANCEL_CHECK_INTERVAL / 16) == 0 && cancelled() {
            return None;
        }
        write_varint(&mut meta, lit_len);
        write_varint(&mut meta, dist);
        write_varint(&mut meta, mlen_enc);
    }

    if !xor_patches.is_empty() || literals.len() + meta.len() < n - n.div_ceil(50) {
        Some((literals, meta, xor_patches))
    } else {
        None
    }
}

pub(crate) struct LrmEncoding {
    pub(crate) literals: Vec<u8>,
    pub(crate) meta: Vec<u8>,
    pub(crate) meta_raw_len: usize,
    pub(crate) xor: Vec<u8>,
    pub(crate) xor_raw_len: usize,
}

pub(crate) fn prepare_lrm(
    (literals, meta, xor): (Vec<u8>, Vec<u8>, Vec<u8>),
) -> Option<LrmEncoding> {
    fn pack(raw: Vec<u8>, min_len: usize) -> Option<(Vec<u8>, usize)> {
        if raw.len() >= min_len {
            let compressed = encode_lz_dp_payload_fast_inner(&raw, is_cancelled)?;
            if compressed.len() + 16 < raw.len() {
                return Some((compressed, raw.len()));
            }
        }
        Some((raw, 0))
    }

    let (meta, meta_raw_len) = pack(meta, 1024)?;
    let (xor, xor_raw_len) = pack(xor, 256)?;
    Some(LrmEncoding { literals, meta, meta_raw_len, xor, xor_raw_len })
}

pub(crate) fn decode_lrm_lz_section(section: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
    if raw_len == 0 {
        return Err("Нулевая длина сжатой секции LRM".into());
    }
    let mut consumed = 0;
    let decoded = decompress_lz_dp::<true>(section, &mut consumed, raw_len)?;
    if consumed != section.len() {
        return Err("Обнаружены лишние данные в хвосте сжатой секции LRM".into());
    }
    Ok(decoded)
}

pub(crate) fn lrm_decode(
    literals: &[u8],
    meta: &[u8],
    xor_patches: Option<&[u8]>,
    orig_len: usize,
) -> Result<Vec<u8>, String> {
    if is_cancelled() {
        return Err("Операция отменена пользователем".into());
    }
    let mut mpos = 0usize;
    let count = read_varint(meta, &mut mpos)?;
    if count > (meta.len() - mpos) / 3 {
        return Err("Неожиданный конец метаданных LRM".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(orig_len)
        .map_err(|_| "Недостаточно памяти для распаковки LRM".to_string())?;
    let mut lit_ptr = 0usize;
    let mut xor_ptr = 0usize;
    let mut last_dist = 0usize;

    for _ in 0..count {
        if is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        let lit_len = read_varint(meta, &mut mpos)?;
        let dist_raw = read_varint(meta, &mut mpos)?;
        let mlen_enc = read_varint(meta, &mut mpos)?;

        let (dist, mlen) = if dist_raw == 0 {
            let patches = xor_patches.ok_or_else(|| "Некорректное смещение LRM".to_string())?;
            if !(1..=LRM_BRIDGE_MAX_GAP).contains(&lit_len) {
                return Err("Некорректная длина XOR-патча LRM".into());
            }
            if last_dist == 0 || last_dist > out.len() {
                return Err("Некорректное смещение LRM (rep_dist)".into());
            }
            let xor_end = xor_ptr
                .checked_add(lit_len)
                .ok_or_else(|| "Неожиданный конец XOR-патчей LRM".to_string())?;
            if xor_end > patches.len() {
                return Err("Неожиданный конец XOR-патчей LRM".into());
            }
            if out.len().checked_add(lit_len).map_or(true, |n| n > orig_len) {
                return Err("Переполнение выходного буфера LRM".into());
            }
            for &px in &patches[xor_ptr..xor_end] {
                let b = out[out.len() - last_dist] ^ px;
                out.push(b);
            }
            xor_ptr = xor_end;
            let mlen = mlen_enc
                .checked_add(LRM_BRIDGE_MIN_RUN)
                .ok_or_else(|| "Переполнение длины совпадения LRM".to_string())?;
            (last_dist, mlen)
        } else {
            let lit_end = lit_ptr
                .checked_add(lit_len)
                .ok_or_else(|| "Неожиданный конец литералов LRM".to_string())?;
            if lit_end > literals.len() {
                return Err("Неожиданный конец литералов LRM".into());
            }
            if out.len().checked_add(lit_len).map_or(true, |n| n > orig_len) {
                return Err("Переполнение выходного буфера LRM".into());
            }
            out.extend_from_slice(&literals[lit_ptr..lit_end]);
            lit_ptr = lit_end;
            if dist_raw > out.len() {
                return Err("Некорректное смещение LRM".into());
            }
            last_dist = dist_raw;
            let mlen = mlen_enc
                .checked_add(LRM_MIN_MATCH)
                .ok_or_else(|| "Переполнение длины совпадения LRM".to_string())?;
            (dist_raw, mlen)
        };

        if out.len().checked_add(mlen).map_or(true, |n| n > orig_len) {
            return Err("Переполнение выходного буфера LRM".into());
        }
        if dist >= mlen {
            let src = out.len() - dist;
            out.extend_from_within(src..src + mlen);
        } else {
            for idx in 0..mlen {
                if idx % CANCEL_CHECK_INTERVAL == 0 && is_cancelled() {
                    return Err("Операция отменена пользователем".into());
                }
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }

    if mpos != meta.len() {
        return Err("Обнаружены лишние данные в хвосте метаданных LRM".into());
    }
    if let Some(patches) = xor_patches {
        if xor_ptr != patches.len() {
            return Err("Обнаружены лишние данные в хвосте XOR-патчей LRM".into());
        }
    }
    if lit_ptr < literals.len() {
        let rem = literals.len() - lit_ptr;
        if out.len().checked_add(rem).map_or(true, |n| n > orig_len) {
            return Err("Переполнение выходного буфера LRM".into());
        }
        out.extend_from_slice(&literals[lit_ptr..]);
    }
    if out.len() != orig_len {
        return Err(format!("Ошибка длины LRM: {} != {}", out.len(), orig_len));
    }
    Ok(out)
}
