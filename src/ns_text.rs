//! NS-Text: обратимый словарный префильтр для натурального текста/XML/HTML/кода перед BWT.
//!
//! Поддерживает два 100% биективных режима (1-байтный флаг режима в заголовке словаря):
//! - `MODE_ASCII (0)`: для преимущественно ASCII-текстов (`enwik8`, английский XML/JSON/код).
//!   Кодирует частые слова `[A-Za-z]` (включая склейку с последующим пробелом `"the "`, `"a "`)
//!   и TitleCase (`0xFE`) в 1-байтные (`0x80..=0xDF`, до 96 слов) и 2-байтные
//!   (`0xE0..=0xFD` × `0x80..=0xFD`, до 3780 слов) токены; литеральные байты `>= 0x80` экранируются `0xFF`.
//! - `MODE_CYRILLIC (1)`: для русскоязычных UTF-8 текстов/XML/JSON (`xmltvg.xml`, 1С JSON).
//!   Байты `0x00..=0xBF` и `0xD0..=0xD1` проходят БЕЗ экранирования; свободные в UTF-8 байты
//!   `0xC0..=0xCF` и `0xD2..=0xFD` используются под 40 однобайтных и 2520 двухбайтных токенов
//!   (как для кириллических UTF-8 слов, так и для ASCII/XML-тегов, со склейкой пробела).

use std::collections::HashMap;
use crate::entropy::{read_varint, write_varint};

const MODE_ASCII: u8 = 0;
const MODE_CYRILLIC: u8 = 1;
const MODE_ASCII_V2: u8 = 2;
const MODE_CYRILLIC_V2: u8 = 3;

const ESC_BYTE: u8 = 0xFF;
const CAP_BYTE: u8 = 0xFE;

// ASCII-режим v1: 96 Tier-1 (0x80..=0xDF) + 30*126 = 3780 Tier-2 (0xE0..=0xFD × 0x80..=0xFD)
const ASCII_T1_BASE: u8 = 0x80;
const ASCII_T1_MAX: usize = 96;
const ASCII_T2_LEAD_BASE: u8 = 0xE0;
const ASCII_T2_LEADS: usize = 30;
const TAIL_BASE: u8 = 0x80;
const TAIL_COUNT: usize = 126; // 0x80..=0xFD
const ASCII_T2_MAX: usize = ASCII_T2_LEADS * TAIL_COUNT; // 3780

// ASCII-режим v2 (для крупных блоков >= 4 МБ с богатым словарём):
// 64 Tier-1 (0x80..=0xBF) + 60*126 = 7560 Tier-2 (0xC0..=0xFB × 0x80..=0xFD)
// + 2*126*126 = 31752 Tier-3 (0xFC..=0xFD × 0x80..=0xFD × 0x80..=0xFD)
const ASCII_V2_T1_MAX: usize = 64;
const ASCII_V2_T2_LEAD_BASE: u8 = 0xC0;
const ASCII_V2_T2_LEADS: usize = 60;
const ASCII_V2_T2_MAX: usize = ASCII_V2_T2_LEADS * TAIL_COUNT; // 7560
const ASCII_V2_T3_LEAD_BASE: u8 = 0xFC;
const ASCII_V2_T3_LEADS: usize = 2;
const ASCII_V2_T3_MAX: usize = ASCII_V2_T3_LEADS * TAIL_COUNT * TAIL_COUNT; // 31752
const ASCII_V2_MIN_BLOCK: usize = 4 * 1024 * 1024;

// Кириллический UTF-8 режим v1: 40 Tier-1 (0xC0..=0xCF, 0xD2..=0xE9) + 20*126 = 2520 Tier-2 (0xEA..=0xFD × 0x80..=0xFD)
const CYR_T1_MAX: usize = 40;
const CYR_T2_LEAD_BASE: u8 = 0xEA;
const CYR_T2_LEADS: usize = 20;
const CYR_T2_MAX: usize = CYR_T2_LEADS * TAIL_COUNT; // 2520

// Кириллический UTF-8 режим v2 (для крупных блоков >= 2 МБ с богатым русским/славянским словарём):
// 24 Tier-1 (0xC0..=0xCF, 0xD2..=0xD9) + 34*126 = 4284 Tier-2 (0xDA..=0xFB × 0x80..=0xFD)
// + 2*126*126 = 31752 Tier-3 (0xFC..=0xFD × 0x80..=0xFD × 0x80..=0xFD) + кириллический CAP_BYTE TitleCase
const CYR_V2_T1_MAX: usize = 24;
const CYR_V2_T2_LEAD_BASE: u8 = 0xDA;
const CYR_V2_T2_LEADS: usize = 34;
const CYR_V2_T2_MAX: usize = CYR_V2_T2_LEADS * TAIL_COUNT; // 4284
const CYR_V2_T3_LEAD_BASE: u8 = 0xFC;
const CYR_V2_T3_LEADS: usize = 2;
const CYR_V2_T3_MAX: usize = CYR_V2_T3_LEADS * TAIL_COUNT * TAIL_COUNT; // 31752
const CYR_V2_MIN_BLOCK: usize = 2 * 1024 * 1024;

const MAX_WORD_BYTES: usize = 34; // до 16 кириллических UTF-8 букв (32 Б) + пробел (1 Б)
const MIN_BLOCK_LEN: usize = 64 * 1024;

#[inline]
fn is_ascii_alpha(b: u8) -> bool {
    b.is_ascii_alphabetic()
}

#[inline]
fn is_cyrillic_utf8_at(data: &[u8], i: usize) -> bool {
    if i + 1 >= data.len() {
        return false;
    }
    let b0 = data[i];
    let b1 = data[i + 1];
    (b0 == 0xD0 && (0x80..=0xBF).contains(&b1)) || (b0 == 0xD1 && (0x80..=0x9F).contains(&b1))
}

#[inline]
fn is_latin_utf8_at(data: &[u8], i: usize) -> bool {
    if i + 1 >= data.len() {
        return false;
    }
    let b0 = data[i];
    let b1 = data[i + 1];
    (0xC3..=0xC5).contains(&b0) && (0x80..=0xBF).contains(&b1)
}

/// Однобайтные европейские буквы (Windows-1250 / Windows-1252 / ISO-8859-1/2),
/// включая польские ś/ź/Ś/Ź (`0x8C, 0x8F, 0x9C, 0x9F`) и `0xA0..=0xFF`.
#[inline]
fn is_single_byte_euro_letter(b: u8) -> bool {
    b >= 0xA0 || matches!(b, 0x8C | 0x8F | 0x9C | 0x9F)
}

fn is_single_byte_euro_text(data: &[u8]) -> bool {
    // Проверяем на срезе до 64 КиБ: настоящий однобайтный текст (Windows-1250 / Latin-1)
    // не содержит бинарных управляющих байтов (0x00..0x08, 0x0E..0x1F, как в БД вроде `osdb`),
    // но имеет заметную долю не-UTF8 байтов >= 0x80.
    let lim = data.len().min(65_536);
    let mut high = 0usize;
    let mut invalid_utf8_high = 0usize;
    let mut ctrl = 0usize;
    let mut i = 0usize;
    while i < lim {
        let b = data[i];
        if b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r') {
            ctrl += 1;
        } else if b >= 0x80 {
            high += 1;
            if (0xC2..=0xDF).contains(&b) && i + 1 < lim && (0x80..=0xBF).contains(&data[i + 1]) {
                i += 2;
                continue;
            }
            if (0xE0..=0xEF).contains(&b)
                && i + 2 < lim
                && (0x80..=0xBF).contains(&data[i + 1])
                && (0x80..=0xBF).contains(&data[i + 2])
            {
                i += 3;
                continue;
            }
            invalid_utf8_high += 1;
        }
        i += 1;
    }
    ctrl * 1000 < lim && high >= 32 && invalid_utf8_high * 100 >= high * 50
}

#[inline]
fn is_title_case_ascii(word: &[u8]) -> bool {
    word.len() >= 2
        && word[0].is_ascii_uppercase()
        && word[1..].iter().all(|&b| b.is_ascii_lowercase())
}

#[inline]
fn cyr_upper_to_lower(b0: u8, b1: u8) -> Option<(u8, u8)> {
    if b0 == 0xD0 {
        if (0x90..=0x9F).contains(&b1) {
            return Some((0xD0, b1 + 0x20));
        }
        if (0xA0..=0xAF).contains(&b1) {
            return Some((0xD1, b1 - 0x20));
        }
        if b1 == 0x81 {
            return Some((0xD1, 0x91));
        }
    }
    None
}

#[inline]
fn cyr_lower_to_upper(b0: u8, b1: u8) -> Option<(u8, u8)> {
    if b0 == 0xD0 && (0xB0..=0xBF).contains(&b1) {
        return Some((0xD0, b1 - 0x20));
    }
    if b0 == 0xD1 {
        if (0x80..=0x8F).contains(&b1) {
            return Some((0xD0, b1 + 0x20));
        }
        if b1 == 0x91 {
            return Some((0xD0, 0x81));
        }
    }
    None
}

#[inline]
fn is_cyrillic_lower(b0: u8, b1: u8) -> bool {
    (b0 == 0xD0 && (0xB0..=0xBF).contains(&b1))
        || (b0 == 0xD1 && ((0x80..=0x8F).contains(&b1) || b1 == 0x91))
}

#[inline]
fn is_title_case_cyrillic(word: &[u8]) -> bool {
    word.len() >= 4
        && (word.len() & 1) == 0
        && cyr_upper_to_lower(word[0], word[1]).is_some()
        && word[2..].chunks_exact(2).all(|c| is_cyrillic_lower(c[0], c[1]))
}

#[inline]
fn cyr_needs_escape(b: u8) -> bool {
    (0xC0..=0xCF).contains(&b) || b >= 0xD2
}

fn detect_text_mode(data: &[u8]) -> Option<u8> {
    let n = data.len();
    if n < MIN_BLOCK_LEN {
        return None;
    }
    let step = (n / 32_768).max(1);
    let mut checked = 0usize;
    let mut high_bytes = 0usize;
    let mut alpha_bytes = 0usize;
    let mut cyr_bytes = 0usize;
    let mut cyr_esc_bytes = 0usize;
    let mut i = 0usize;
    while i < n {
        let b = data[i];
        checked += 1;
        if b >= 0x80 {
            high_bytes += 1;
            if b == 0xD0 || b == 0xD1 {
                if is_cyrillic_utf8_at(data, i) {
                    cyr_bytes += 2;
                }
            } else if cyr_needs_escape(b) {
                cyr_esc_bytes += 1;
            }
        } else if b.is_ascii_alphabetic() {
            alpha_bytes += 1;
        }
        i += step;
    }
    if checked == 0 {
        return None;
    }
    // Режим 0: ASCII и европейские языки (enwik8, польский/немецкий/французский UTF-8/Latin-1, XML/JSON/код)
    if high_bytes * 100 < checked * 16 && alpha_bytes * 100 >= checked * 35 {
        return Some(MODE_ASCII);
    }
    // Режим 1: русскоязычный UTF-8 текст/XML/JSON (почти без байтов в 0xC0..=0xCF / 0xD2..=0xFF)
    if cyr_esc_bytes * 100 < checked * 3
        && cyr_bytes * 100 >= checked * 10
        && (alpha_bytes + cyr_bytes) * 100 >= checked * 30
    {
        return Some(MODE_CYRILLIC);
    }
    None
}

/// Быстрая проверка, подходит ли блок для NS-Text (ASCII или UTF-8 кириллица).
pub(crate) fn is_text_dict_candidate(data: &[u8]) -> bool {
    detect_text_mode(data).is_some()
}

/// Результат кодирования NS-Text: сериализованный словарь и преобразованный поток.
pub(crate) struct NsTextEncoded {
    pub(crate) dict_bytes: Vec<u8>,
    pub(crate) data: Vec<u8>,
}

/// Кодирует блок с помощью динамического словаря частых слов.
/// `suffix_sort = true` сортирует Tier-2 по окончанию слова (лучше для прозы: `enwik8`, `dickens`, `webster`),
/// `suffix_sort = false` — лексикографически по префиксу (лучше для XML/БД/кода: `osdb`, `xml`, `samba`).
/// Возвращает `None`, если словарь не даёт существенного выигрыша.
pub(crate) fn encode_ns_text(input: &[u8]) -> Option<NsTextEncoded> {
    encode_ns_text_with_order(input, false)
}

pub(crate) fn encode_ns_text_with_order(input: &[u8], suffix_sort: bool) -> Option<NsTextEncoded> {
    let mode_base = detect_text_mode(input)?;
    let n = input.len();
    let single_byte_euro = mode_base == MODE_ASCII && is_single_byte_euro_text(input);
    let mode_is_ascii = mode_base == MODE_ASCII;

    // 1. Подсчёт частот слов (без склейки пробелов — сохраняем выравнивание границ слов для BWT!).
    let mut counts: HashMap<Vec<u8>, (u32, u32)> = HashMap::with_capacity(24_576); // (exact_cnt, title_cnt)
    let mut tmp = [0u8; MAX_WORD_BYTES];
    let mut i = 0usize;
    while i < n {
        let b = input[i];
        if is_ascii_alpha(b)
            || (mode_is_ascii
                && ((single_byte_euro && is_single_byte_euro_letter(b))
                    || (!single_byte_euro && is_latin_utf8_at(input, i))))
        {
            let start = i;
            if is_ascii_alpha(b) || (mode_is_ascii && single_byte_euro) {
                i += 1;
            } else {
                i += 2;
            }
            while i < n {
                let c = input[i];
                if is_ascii_alpha(c) {
                    i += 1;
                } else if mode_is_ascii && single_byte_euro && is_single_byte_euro_letter(c) {
                    i += 1;
                } else if mode_is_ascii && !single_byte_euro && is_latin_utf8_at(input, i) {
                    i += 2;
                } else {
                    break;
                }
            }
            let len = i - start;
            if (2..=28).contains(&len) {
                let w = &input[start..i];
                if is_title_case_ascii(w) {
                    tmp[0] = w[0].to_ascii_lowercase();
                    tmp[1..len].copy_from_slice(&w[1..]);
                    let key = &tmp[..len];
                    if let Some(e) = counts.get_mut(key) {
                        e.1 = e.1.saturating_add(1);
                    } else {
                        counts.insert(key.to_vec(), (0, 1));
                    }
                } else if let Some(e) = counts.get_mut(w) {
                    e.0 = e.0.saturating_add(1);
                } else {
                    counts.insert(w.to_vec(), (1, 0));
                }
            }
        } else if !mode_is_ascii && is_cyrillic_utf8_at(input, i) {
            let start = i;
            i += 2;
            while is_cyrillic_utf8_at(input, i) {
                i += 2;
            }
            let len = i - start;
            if (4..=32).contains(&len) {
                let w = &input[start..i];
                if let Some(e) = counts.get_mut(w) {
                    e.0 = e.0.saturating_add(1);
                } else {
                    counts.insert(w.to_vec(), (1, 0));
                }
            }
        } else {
            i += 1;
        }
    }

    if counts.is_empty() {
        return None;
    }

    // 2. Ранжируем кандидатов по чистой экономии байтов.
    let mut cands: Vec<(usize, Vec<u8>, u32, u32)> = Vec::with_capacity(counts.len());
    for (w, (ex, ti)) in counts {
        let len = w.len();
        let gain1 = (ex as usize).saturating_mul(len.saturating_sub(1))
            + (ti as usize).saturating_mul(len.saturating_sub(2));
        if gain1 >= 32 {
            cands.push((gain1, w, ex, ti));
        }
    }
    if cands.len() < 16 {
        return None;
    }

    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // Переключаемся в v2 (MODE_ASCII_V2 или MODE_CYRILLIC_V2) на крупных блоках с богатым словарём,
    // когда чистая экономия от расширенных Tier-2/Tier-3 уверенно перекрывает потерю слотов Tier-1.
    let use_v2 = if mode_is_ascii && n >= ASCII_V2_MIN_BLOCK && cands.len() > ASCII_T1_MAX + ASCII_T2_MAX + 512 {
        let t1_loss: usize = cands[ASCII_V2_T1_MAX..ASCII_T1_MAX]
            .iter()
            .map(|c| (c.2 as usize).saturating_add(c.3 as usize))
            .sum();
        let mut extra_gain = 0usize;
        let mut t2_extra_seen = 0usize;
        for (_, w, ex, ti) in cands.iter().skip(ASCII_T1_MAX + ASCII_T2_MAX) {
            let len = w.len();
            if t2_extra_seen < ASCII_V2_T2_MAX - ASCII_T2_MAX {
                if len >= 3 {
                    let g2 = (*ex as usize).saturating_mul(len.saturating_sub(2))
                        + (*ti as usize).saturating_mul(len.saturating_sub(3));
                    if g2 >= len.saturating_add(48) {
                        extra_gain = extra_gain.saturating_add(g2 - len);
                        t2_extra_seen += 1;
                    }
                }
            } else if len >= 5 {
                let g3 = (*ex as usize).saturating_mul(len.saturating_sub(3))
                    + (*ti as usize).saturating_mul(len.saturating_sub(4));
                if g3 >= len.saturating_add(64) {
                    extra_gain = extra_gain.saturating_add(g3 - len);
                }
            }
        }
        extra_gain > t1_loss.saturating_mul(4)
    } else if !mode_is_ascii && n >= CYR_V2_MIN_BLOCK && cands.len() > CYR_T1_MAX + CYR_T2_MAX + 256 {
        let t1_loss: usize = cands[CYR_V2_T1_MAX..CYR_T1_MAX]
            .iter()
            .map(|c| (c.2 as usize).saturating_add(c.3 as usize))
            .sum();
        let mut extra_gain = 0usize;
        let mut t2_extra_seen = 0usize;
        for (_, w, ex, ti) in cands.iter().skip(CYR_T1_MAX + CYR_T2_MAX) {
            let len = w.len();
            if t2_extra_seen < CYR_V2_T2_MAX - CYR_T2_MAX {
                if len >= 3 {
                    let g2 = (*ex as usize).saturating_mul(len.saturating_sub(2))
                        + (*ti as usize).saturating_mul(len.saturating_sub(3));
                    if g2 >= len.saturating_add(48) {
                        extra_gain = extra_gain.saturating_add(g2 - len);
                        t2_extra_seen += 1;
                    }
                }
            } else if len >= 5 {
                let g3 = (*ex as usize).saturating_mul(len.saturating_sub(3))
                    + (*ti as usize).saturating_mul(len.saturating_sub(4));
                if g3 >= len.saturating_add(64) {
                    extra_gain = extra_gain.saturating_add(g3 - len);
                }
            }
        }
        extra_gain > t1_loss.saturating_mul(3)
    } else {
        false
    };
    let mode = if use_v2 {
        if mode_is_ascii { MODE_ASCII_V2 } else { MODE_CYRILLIC_V2 }
    } else {
        mode_base
    };
    let (t1_max, t2_max, t3_max) = match mode {
        MODE_ASCII_V2 => (ASCII_V2_T1_MAX, ASCII_V2_T2_MAX, ASCII_V2_T3_MAX),
        MODE_ASCII => (ASCII_T1_MAX, ASCII_T2_MAX, 0usize),
        MODE_CYRILLIC_V2 => (CYR_V2_T1_MAX, CYR_V2_T2_MAX, CYR_V2_T3_MAX),
        _ => (CYR_T1_MAX, CYR_T2_MAX, 0usize),
    };

    let t1_count = cands.len().min(t1_max);
    let mut tier1: Vec<Vec<u8>> = cands[..t1_count].iter().map(|c| c.1.clone()).collect();

    let mut tier2_cands: Vec<(usize, Vec<u8>, u32, u32)> = Vec::with_capacity(cands.len().saturating_sub(t1_count));
    for (_, w, ex, ti) in cands.into_iter().skip(t1_count) {
        let len = w.len();
        if len < 3 {
            continue;
        }
        let gain2 = (ex as usize).saturating_mul(len.saturating_sub(2))
            + (ti as usize).saturating_mul(len.saturating_sub(3));
        if gain2 >= len.saturating_add(48) {
            tier2_cands.push((gain2, w, ex, ti));
        }
    }
    tier2_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut tier3: Vec<Vec<u8>> = Vec::new();
    if use_v2 && tier2_cands.len() > t2_max {
        let mut tier3_cands: Vec<(usize, Vec<u8>)> = Vec::with_capacity(tier2_cands.len() - t2_max);
        for (_, w, ex, ti) in tier2_cands.drain(t2_max..) {
            let len = w.len();
            if len < 5 {
                continue;
            }
            let gain3 = (ex as usize).saturating_mul(len.saturating_sub(3))
                + (ti as usize).saturating_mul(len.saturating_sub(4));
            if gain3 >= len.saturating_add(64) {
                tier3_cands.push((gain3, w));
            }
        }
        tier3_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        tier3_cands.truncate(t3_max);
        tier3 = tier3_cands.into_iter().map(|(_, w)| w).collect();
    } else {
        tier2_cands.truncate(t2_max);
    }
    let mut tier2: Vec<Vec<u8>> = tier2_cands.into_iter().map(|(_, w, _, _)| w).collect();

    tier1.sort_unstable();
    if suffix_sort {
        tier2.sort_unstable_by(|a, b| a.iter().rev().cmp(b.iter().rev()));
        tier3.sort_unstable_by(|a, b| a.iter().rev().cmp(b.iter().rev()));
    } else {
        tier2.sort_unstable();
        tier3.sort_unstable();
    }

    let total_words = tier1.len() + tier2.len() + tier3.len();
    if total_words == 0 {
        return None;
    }

    let mut word_to_id: HashMap<&[u8], u32> = HashMap::with_capacity(total_words * 2);
    for (idx, w) in tier1.iter().enumerate() {
        word_to_id.insert(w.as_slice(), idx as u32);
    }
    for (idx, w) in tier2.iter().enumerate() {
        word_to_id.insert(w.as_slice(), (t1_max + idx) as u32);
    }
    for (idx, w) in tier3.iter().enumerate() {
        word_to_id.insert(w.as_slice(), (t1_max + t2_max + idx) as u32);
    }

    // 3. Кодируем поток
    let mut out = Vec::with_capacity(n * 3 / 4);
    let mut i = 0usize;
    while i < n {
        let b = input[i];
        if is_ascii_alpha(b)
            || (mode_is_ascii
                && ((single_byte_euro && is_single_byte_euro_letter(b))
                    || (!single_byte_euro && is_latin_utf8_at(input, i))))
        {
            let start = i;
            if is_ascii_alpha(b) || (mode_is_ascii && single_byte_euro) {
                i += 1;
            } else {
                i += 2;
            }
            while i < n {
                let c = input[i];
                if is_ascii_alpha(c) {
                    i += 1;
                } else if mode_is_ascii && single_byte_euro && is_single_byte_euro_letter(c) {
                    i += 1;
                } else if mode_is_ascii && !single_byte_euro && is_latin_utf8_at(input, i) {
                    i += 2;
                } else {
                    break;
                }
            }
            let w = &input[start..i];
            let len = w.len();
            let mut matched = false;
            if (2..=28).contains(&len) {
                if let Some(&id) = word_to_id.get(w) {
                    emit_code(&mut out, mode, id);
                    matched = true;
                } else if is_title_case_ascii(w) {
                    tmp[0] = w[0].to_ascii_lowercase();
                    tmp[1..len].copy_from_slice(&w[1..]);
                    if let Some(&id) = word_to_id.get(&tmp[..len]) {
                        let idx = id as usize;
                        let code_len = if idx < t1_max {
                            2
                        } else if idx < t1_max + t2_max {
                            3
                        } else {
                            4
                        };
                        if code_len < len {
                            out.push(CAP_BYTE);
                            emit_code(&mut out, mode, id);
                            matched = true;
                        }
                    }
                }
            }
            if !matched {
                if mode_is_ascii {
                    for &wb in w {
                        if wb >= 0x80 {
                            out.push(ESC_BYTE);
                        }
                        out.push(wb);
                    }
                } else {
                    out.extend_from_slice(w);
                }
            }
        } else if !mode_is_ascii && is_cyrillic_utf8_at(input, i) {
            let start = i;
            i += 2;
            while is_cyrillic_utf8_at(input, i) {
                i += 2;
            }
            let w = &input[start..i];
            let len = w.len();
            if (4..=32).contains(&len) {
                if let Some(&id) = word_to_id.get(w) {
                    emit_code(&mut out, mode, id);
                    continue;
                } else if mode == MODE_CYRILLIC_V2 && is_title_case_cyrillic(w) {
                    if let Some((l0, l1)) = cyr_upper_to_lower(w[0], w[1]) {
                        tmp[0] = l0;
                        tmp[1] = l1;
                        tmp[2..len].copy_from_slice(&w[2..]);
                        if let Some(&id) = word_to_id.get(&tmp[..len]) {
                            let idx = id as usize;
                            let code_len = if idx < t1_max {
                                2
                            } else if idx < t1_max + t2_max {
                                3
                            } else {
                                4
                            };
                            if code_len < len {
                                out.push(CAP_BYTE);
                                emit_code(&mut out, mode, id);
                                continue;
                            }
                        }
                    }
                }
            }
            // В MODE_CYRILLIC/MODE_CYRILLIC_V2 байты 0xD0/0xD1 и 0x80..=0xBF не нуждаются в экранировании!
            out.extend_from_slice(w);
        } else {
            if (mode_is_ascii && b >= 0x80) || (!mode_is_ascii && cyr_needs_escape(b)) {
                out.push(ESC_BYTE);
            }
            out.push(b);
            i += 1;
        }
    }

    // 4. Сериализуем словарь: [mode: u8] [t1_len] [t2_len] ([t3_len] для v2) [front-coded lists]
    let is_v2_mode = mode == MODE_ASCII_V2 || mode == MODE_CYRILLIC_V2;
    let mut dict_bytes = Vec::with_capacity(total_words * 6 + 16);
    dict_bytes.push(mode);
    write_varint(&mut dict_bytes, tier1.len());
    write_varint(&mut dict_bytes, tier2.len());
    if is_v2_mode {
        write_varint(&mut dict_bytes, tier3.len());
    }
    write_front_coded_list(&mut dict_bytes, &tier1);
    write_front_coded_list(&mut dict_bytes, &tier2);
    if is_v2_mode {
        write_front_coded_list(&mut dict_bytes, &tier3);
    }

    if out.len().saturating_add(dict_bytes.len()) >= n.saturating_mul(92) / 100 {
        return None;
    }

    Some(NsTextEncoded { dict_bytes, data: out })
}

#[inline]
fn emit_code(out: &mut Vec<u8>, mode: u8, id: u32) {
    let idx = id as usize;
    if mode == MODE_ASCII_V2 {
        if idx < ASCII_V2_T1_MAX {
            out.push(ASCII_T1_BASE + idx as u8);
        } else if idx < ASCII_V2_T1_MAX + ASCII_V2_T2_MAX {
            let t2 = idx - ASCII_V2_T1_MAX;
            out.push(ASCII_V2_T2_LEAD_BASE + (t2 / TAIL_COUNT) as u8);
            out.push(TAIL_BASE + (t2 % TAIL_COUNT) as u8);
        } else {
            let t3 = idx - ASCII_V2_T1_MAX - ASCII_V2_T2_MAX;
            let plane = TAIL_COUNT * TAIL_COUNT;
            out.push(ASCII_V2_T3_LEAD_BASE + (t3 / plane) as u8);
            let rem = t3 % plane;
            out.push(TAIL_BASE + (rem / TAIL_COUNT) as u8);
            out.push(TAIL_BASE + (rem % TAIL_COUNT) as u8);
        }
    } else if mode == MODE_ASCII {
        if idx < ASCII_T1_MAX {
            out.push(ASCII_T1_BASE + idx as u8);
        } else {
            let t2 = idx - ASCII_T1_MAX;
            out.push(ASCII_T2_LEAD_BASE + (t2 / TAIL_COUNT) as u8);
            out.push(TAIL_BASE + (t2 % TAIL_COUNT) as u8);
        }
    } else if mode == MODE_CYRILLIC_V2 {
        if idx < CYR_V2_T1_MAX {
            if idx < 16 {
                out.push(0xC0 + idx as u8);
            } else {
                out.push(0xD2 + (idx - 16) as u8);
            }
        } else if idx < CYR_V2_T1_MAX + CYR_V2_T2_MAX {
            let t2 = idx - CYR_V2_T1_MAX;
            out.push(CYR_V2_T2_LEAD_BASE + (t2 / TAIL_COUNT) as u8);
            out.push(TAIL_BASE + (t2 % TAIL_COUNT) as u8);
        } else {
            let t3 = idx - CYR_V2_T1_MAX - CYR_V2_T2_MAX;
            let plane = TAIL_COUNT * TAIL_COUNT;
            out.push(CYR_V2_T3_LEAD_BASE + (t3 / plane) as u8);
            let rem = t3 % plane;
            out.push(TAIL_BASE + (rem / TAIL_COUNT) as u8);
            out.push(TAIL_BASE + (rem % TAIL_COUNT) as u8);
        }
    } else if idx < CYR_T1_MAX {
        if idx < 16 {
            out.push(0xC0 + idx as u8);
        } else {
            out.push(0xD2 + (idx - 16) as u8);
        }
    } else {
        let t2 = idx - CYR_T1_MAX;
        out.push(CYR_T2_LEAD_BASE + (t2 / TAIL_COUNT) as u8);
        out.push(TAIL_BASE + (t2 % TAIL_COUNT) as u8);
    }
}

fn write_front_coded_list(out: &mut Vec<u8>, words: &[Vec<u8>]) {
    let mut prev: &[u8] = &[];
    for w in words {
        let max_p = prev.len().min(w.len()).min(255);
        let mut p = 0usize;
        while p < max_p && prev[p] == w[p] {
            p += 1;
        }
        let rem = w.len() - p;
        out.push(p as u8);
        out.push(rem as u8);
        out.extend_from_slice(&w[p..]);
        prev = w.as_slice();
    }
}

fn read_front_coded_list(data: &[u8], pos: &mut usize, count: usize) -> Result<Vec<Vec<u8>>, String> {
    let mut words: Vec<Vec<u8>> = Vec::with_capacity(count);
    let mut prev: Vec<u8> = Vec::new();
    for _ in 0..count {
        if *pos + 2 > data.len() {
            return Err("Повреждённый словарь NS-Text: неожиданный конец".into());
        }
        let p = data[*pos] as usize;
        let rem = data[*pos + 1] as usize;
        *pos += 2;
        if p > prev.len() || p + rem == 0 || p + rem > MAX_WORD_BYTES || rem > data.len().saturating_sub(*pos) {
            return Err("Повреждённый словарь NS-Text: некорректная длина слова".into());
        }
        let mut w = Vec::with_capacity(p + rem);
        w.extend_from_slice(&prev[..p]);
        w.extend_from_slice(&data[*pos..*pos + rem]);
        *pos += rem;
        prev = w.clone();
        words.push(w);
    }
    Ok(words)
}

pub(crate) struct NsTextDict {
    mode: u8,
    tier1: Vec<Vec<u8>>,
    tier2: Vec<Vec<u8>>,
    tier3: Vec<Vec<u8>>,
}

pub(crate) fn parse_ns_text_dict(data: &[u8], pos: &mut usize) -> Result<NsTextDict, String> {
    if *pos >= data.len() {
        return Err("Повреждённый словарь NS-Text: нет байта режима".into());
    }
    let mode = data[*pos];
    *pos += 1;
    let (t1_max, t2_max, t3_max) = match mode {
        MODE_ASCII => (ASCII_T1_MAX, ASCII_T2_MAX, 0usize),
        MODE_CYRILLIC => (CYR_T1_MAX, CYR_T2_MAX, 0usize),
        MODE_ASCII_V2 => (ASCII_V2_T1_MAX, ASCII_V2_T2_MAX, ASCII_V2_T3_MAX),
        MODE_CYRILLIC_V2 => (CYR_V2_T1_MAX, CYR_V2_T2_MAX, CYR_V2_T3_MAX),
        _ => return Err(format!("Неизвестный режим NS-Text: {}", mode)),
    };
    let t1_len = read_varint(data, pos)?;
    let t2_len = read_varint(data, pos)?;
    let t3_len = if mode == MODE_ASCII_V2 || mode == MODE_CYRILLIC_V2 {
        read_varint(data, pos)?
    } else {
        0
    };
    if t1_len > t1_max || t2_len > t2_max || t3_len > t3_max {
        return Err("Повреждённый заголовок словаря NS-Text".into());
    }
    let tier1 = read_front_coded_list(data, pos, t1_len)?;
    let tier2 = read_front_coded_list(data, pos, t2_len)?;
    let tier3 = if t3_len > 0 {
        read_front_coded_list(data, pos, t3_len)?
    } else {
        Vec::new()
    };
    Ok(NsTextDict { mode, tier1, tier2, tier3 })
}

pub(crate) fn decode_ns_text(dict: &NsTextDict, encoded: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len)
        .map_err(|_| "Недостаточно памяти для распаковки NS-Text".to_string())?;

    let mut i = 0usize;
    let m = encoded.len();
    let is_ascii = dict.mode == MODE_ASCII || dict.mode == MODE_ASCII_V2;
    while i < m {
        let b = encoded[i];
        i += 1;
        let is_raw = if is_ascii {
            b < 0x80
        } else {
            b < 0xC0 || b == 0xD0 || b == 0xD1
        };
        if is_raw {
            if out.len() >= expected_len {
                return Err("Переполнение буфера при распаковке NS-Text".into());
            }
            out.push(b);
        } else if b == ESC_BYTE {
            if i >= m {
                return Err("Повреждённый поток NS-Text: обрыв ESC".into());
            }
            if out.len() >= expected_len {
                return Err("Переполнение буфера при распаковке NS-Text".into());
            }
            out.push(encoded[i]);
            i += 1;
        } else if b == CAP_BYTE {
            if i >= m {
                return Err("Повреждённый поток NS-Text: обрыв CAP".into());
            }
            let c = encoded[i];
            i += 1;
            let word = decode_dict_word(dict, c, encoded, &mut i)?;
            if out.len().saturating_add(word.len()) > expected_len {
                return Err("Переполнение буфера при распаковке NS-Text".into());
            }
            if dict.mode == MODE_CYRILLIC_V2 && word.len() >= 2 {
                if let Some((u0, u1)) = cyr_lower_to_upper(word[0], word[1]) {
                    out.push(u0);
                    out.push(u1);
                    out.extend_from_slice(&word[2..]);
                } else {
                    out.push(word[0].to_ascii_uppercase());
                    out.extend_from_slice(&word[1..]);
                }
            } else {
                out.push(word[0].to_ascii_uppercase());
                out.extend_from_slice(&word[1..]);
            }
        } else {
            let word = decode_dict_word(dict, b, encoded, &mut i)?;
            if out.len().saturating_add(word.len()) > expected_len {
                return Err("Переполнение буфера при распаковке NS-Text".into());
            }
            out.extend_from_slice(word);
        }
    }

    if out.len() != expected_len {
        return Err(format!(
            "Ошибка длины NS-Text блока: {} != {}",
            out.len(),
            expected_len
        ));
    }
    Ok(out)
}

#[inline]
fn decode_dict_word<'a>(
    dict: &'a NsTextDict,
    first: u8,
    encoded: &[u8],
    i: &mut usize,
) -> Result<&'a [u8], String> {
    if dict.mode == MODE_ASCII_V2 {
        if first < ASCII_V2_T2_LEAD_BASE {
            let idx = (first - ASCII_T1_BASE) as usize;
            dict.tier1
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text v2: индекс Tier-1 вне диапазона".to_string())
        } else if first < ASCII_V2_T3_LEAD_BASE {
            if *i >= encoded.len() {
                return Err("Повреждённый поток NS-Text v2: обрыв 2-байтного токена".into());
            }
            let second = encoded[*i];
            *i += 1;
            if second < TAIL_BASE || second >= CAP_BYTE {
                return Err("Повреждённый поток NS-Text v2: некорректный второй байт токена".into());
            }
            let idx = (first - ASCII_V2_T2_LEAD_BASE) as usize * TAIL_COUNT + (second - TAIL_BASE) as usize;
            dict.tier2
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text v2: индекс Tier-2 вне диапазона".to_string())
        } else if first < CAP_BYTE {
            if *i + 2 > encoded.len() {
                return Err("Повреждённый поток NS-Text v2: обрыв 3-байтного токена".into());
            }
            let second = encoded[*i];
            let third = encoded[*i + 1];
            *i += 2;
            if second < TAIL_BASE || second >= CAP_BYTE || third < TAIL_BASE || third >= CAP_BYTE {
                return Err("Повреждённый поток NS-Text v2: некорректные байты 3-байтного токена".into());
            }
            let idx = (first - ASCII_V2_T3_LEAD_BASE) as usize * (TAIL_COUNT * TAIL_COUNT)
                + (second - TAIL_BASE) as usize * TAIL_COUNT
                + (third - TAIL_BASE) as usize;
            dict.tier3
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text v2: индекс Tier-3 вне диапазона".to_string())
        } else {
            Err("Повреждённый поток NS-Text v2: неожиданный управляющий байт".into())
        }
    } else if dict.mode == MODE_ASCII {
        if first < ASCII_T2_LEAD_BASE {
            let idx = (first - ASCII_T1_BASE) as usize;
            dict.tier1
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text: индекс Tier-1 вне диапазона".to_string())
        } else if first < CAP_BYTE {
            if *i >= encoded.len() {
                return Err("Повреждённый поток NS-Text: обрыв 2-байтного токена".into());
            }
            let second = encoded[*i];
            *i += 1;
            if second < TAIL_BASE || second >= CAP_BYTE {
                return Err("Повреждённый поток NS-Text: некорректный второй байт токена".into());
            }
            let idx = (first - ASCII_T2_LEAD_BASE) as usize * TAIL_COUNT + (second - TAIL_BASE) as usize;
            dict.tier2
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text: индекс Tier-2 вне диапазона".to_string())
        } else {
            Err("Повреждённый поток NS-Text: неожиданный управляющий байт".into())
        }
    } else if dict.mode == MODE_CYRILLIC_V2 {
        if (0xC0..=0xCF).contains(&first) {
            let idx = (first - 0xC0) as usize;
            dict.tier1
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text (CYR v2): индекс Tier-1 вне диапазона".to_string())
        } else if (0xD2..=0xD9).contains(&first) {
            let idx = 16 + (first - 0xD2) as usize;
            dict.tier1
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text (CYR v2): индекс Tier-1 вне диапазона".to_string())
        } else if (CYR_V2_T2_LEAD_BASE..CYR_V2_T3_LEAD_BASE).contains(&first) {
            if *i >= encoded.len() {
                return Err("Повреждённый поток NS-Text (CYR v2): обрыв 2-байтного токена".into());
            }
            let second = encoded[*i];
            *i += 1;
            if second < TAIL_BASE || second >= CAP_BYTE {
                return Err("Повреждённый поток NS-Text (CYR v2): некорректный второй байт токена".into());
            }
            let idx = (first - CYR_V2_T2_LEAD_BASE) as usize * TAIL_COUNT + (second - TAIL_BASE) as usize;
            dict.tier2
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text (CYR v2): индекс Tier-2 вне диапазона".to_string())
        } else if (CYR_V2_T3_LEAD_BASE..CAP_BYTE).contains(&first) {
            if *i + 2 > encoded.len() {
                return Err("Повреждённый поток NS-Text (CYR v2): обрыв 3-байтного токена".into());
            }
            let second = encoded[*i];
            let third = encoded[*i + 1];
            *i += 2;
            if second < TAIL_BASE || second >= CAP_BYTE || third < TAIL_BASE || third >= CAP_BYTE {
                return Err("Повреждённый поток NS-Text (CYR v2): некорректные байты 3-байтного токена".into());
            }
            let idx = (first - CYR_V2_T3_LEAD_BASE) as usize * (TAIL_COUNT * TAIL_COUNT)
                + (second - TAIL_BASE) as usize * TAIL_COUNT
                + (third - TAIL_BASE) as usize;
            dict.tier3
                .get(idx)
                .map(|w| w.as_slice())
                .ok_or_else(|| "Повреждённый поток NS-Text (CYR v2): индекс Tier-3 вне диапазона".to_string())
        } else {
            Err("Повреждённый поток NS-Text (CYR v2): неожиданный управляющий байт".into())
        }
    } else if (0xC0..=0xCF).contains(&first) {
        let idx = (first - 0xC0) as usize;
        dict.tier1
            .get(idx)
            .map(|w| w.as_slice())
            .ok_or_else(|| "Повреждённый поток NS-Text (CYR): индекс Tier-1 вне диапазона".to_string())
    } else if (0xD2..=0xE9).contains(&first) {
        let idx = 16 + (first - 0xD2) as usize;
        dict.tier1
            .get(idx)
            .map(|w| w.as_slice())
            .ok_or_else(|| "Повреждённый поток NS-Text (CYR): индекс Tier-1 вне диапазона".to_string())
    } else if (CYR_T2_LEAD_BASE..CAP_BYTE).contains(&first) {
        if *i >= encoded.len() {
            return Err("Повреждённый поток NS-Text (CYR): обрыв 2-байтного токена".into());
        }
        let second = encoded[*i];
        *i += 1;
        if second < TAIL_BASE || second >= CAP_BYTE {
            return Err("Повреждённый поток NS-Text (CYR): некорректный второй байт токена".into());
        }
        let idx = (first - CYR_T2_LEAD_BASE) as usize * TAIL_COUNT + (second - TAIL_BASE) as usize;
        dict.tier2
            .get(idx)
            .map(|w| w.as_slice())
            .ok_or_else(|| "Повреждённый поток NS-Text (CYR): индекс Tier-2 вне диапазона".to_string())
    } else {
        Err("Повреждённый поток NS-Text (CYR): неожиданный управляющий байт".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ns_text_roundtrip_ascii_utf8_and_titlecase() {
        let mut src = Vec::new();
        for i in 0..4000usize {
            let line = format!(
                "<page><title>Wikipedia Article {}</title><text>The quick brown fox jumps over a lazy dog and the Wikipedia community writes articles about science, history, and technology. Café naïve résumé — {}</text></page>\n",
                i, i % 97
            );
            src.extend_from_slice(line.as_bytes());
        }
        src.extend_from_slice(&[0x80, 0xDF, 0xE0, 0xFD, 0xFE, 0xFF, b'T', b'h', b'e', b' ']);

        let enc = encode_ns_text(&src).expect("expected NS-Text to trigger on Wikipedia-like text");
        assert_eq!(enc.dict_bytes[0], MODE_ASCII);
        assert!(enc.data.len() + enc.dict_bytes.len() < src.len() * 75 / 100);

        let mut pos = 0usize;
        let dict = parse_ns_text_dict(&enc.dict_bytes, &mut pos).unwrap();
        assert_eq!(pos, enc.dict_bytes.len());
        let dec = decode_ns_text(&dict, &enc.data, src.len()).unwrap();
        assert_eq!(dec, src);
    }

    #[test]
    fn test_ns_text_roundtrip_cyrillic_utf8_xml() {
        let mut src = Vec::new();
        for i in 0..2500usize {
            let line = format!(
                "  <programme start=\"20261205120000 +0300\" channel=\"ch{}\"><title lang=\"ru\">Художественный фильм и сериал для всей семьи {}</title><desc lang=\"ru\">В программе передач новости, спорт и кино на главном канале страны.</desc></programme>\n",
                i % 50, i
            );
            src.extend_from_slice(line.as_bytes());
        }
        // Граничные байты для проверки 100% биективности в MODE_CYRILLIC
        src.extend_from_slice(&[0xC0, 0xCF, 0xD0, 0xD1, 0xD2, 0xE9, 0xEA, 0xFD, 0xFE, 0xFF]);

        let enc = encode_ns_text(&src).expect("expected NS-Text CYRILLIC mode to trigger");
        assert_eq!(enc.dict_bytes[0], MODE_CYRILLIC);
        assert!(enc.data.len() + enc.dict_bytes.len() < src.len() * 60 / 100);

        let mut pos = 0usize;
        let dict = parse_ns_text_dict(&enc.dict_bytes, &mut pos).unwrap();
        assert_eq!(pos, enc.dict_bytes.len());
        let dec = decode_ns_text(&dict, &enc.data, src.len()).unwrap();
        assert_eq!(dec, src);
    }

    #[test]
    fn test_ns_text_roundtrip_win1250_polish() {
        // Имитация польского текста в однобайтной Windows-1250 (как Silesia `reymont`)
        let mut src = Vec::new();
        let line: &[u8] = b"Jeszcze nie by\xB3o wida\xE6, \xBFe si\xEA zbli\xBFa\xB3a wiosna, kt\xF3ra mia\xB3a przynie\x9C\xE6 rado\x9C\xE6 i spok\xF3j w ca\xB3ej wsi. Ludzie pracowali na polu od rana do wieczora, s\xB3uchaj\xB9c \x9Cpiewu ptak\xF3w.\n";
        for _ in 0..1500 {
            src.extend_from_slice(line);
        }
        src.extend_from_slice(&[0x8C, 0x8F, 0x9C, 0x9F, 0xB3, 0xEA, 0xFE, 0xFF]);
        assert!(is_single_byte_euro_text(&src));
        let enc = encode_ns_text(&src).expect("expected NS-Text to trigger on Windows-1250 Polish");
        assert_eq!(enc.dict_bytes[0], MODE_ASCII);
        assert!(enc.data.len() + enc.dict_bytes.len() < src.len() * 60 / 100);
        let mut pos = 0usize;
        let dict = parse_ns_text_dict(&enc.dict_bytes, &mut pos).unwrap();
        let dec = decode_ns_text(&dict, &enc.data, src.len()).unwrap();
        assert_eq!(dec, src);
    }

    #[test]
    fn test_ns_text_rejects_malformed_inputs() {
        let mut pos = 0usize;
        assert!(parse_ns_text_dict(&[0xFF, 0xFF, 0xFF], &mut pos).is_err());

        let dict = NsTextDict { mode: MODE_ASCII, tier1: vec![b"the".to_vec()], tier2: Vec::new(), tier3: Vec::new() };
        assert!(decode_ns_text(&dict, &[ESC_BYTE], 1).is_err());
        assert!(decode_ns_text(&dict, &[CAP_BYTE], 3).is_err());
        assert!(decode_ns_text(&dict, &[ASCII_T1_BASE + 5], 3).is_err());
        assert!(decode_ns_text(&dict, &[ASCII_T2_LEAD_BASE], 3).is_err());
    }

    #[test]
    fn test_ns_text_v2_roundtrip_and_malformed() {
        // Генерируем > 4 МБ текста с > 9000 уникальных частых слов, чтобы гарантированно
        // задействовать MODE_ASCII_V2 (Tier-1 + Tier-2 + Tier-3 + CAP_BYTE + ESC_BYTE).
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(9500);
        for i in 0..9500usize {
            let a = b'a' + ((i / 676) % 26) as u8;
            let b = b'a' + ((i / 26) % 26) as u8;
            let c = b'a' + (i % 26) as u8;
            vocab.push(vec![b'w', b'o', b'r', b'd', a, b, c, b'x']);
        }
        let mut src = Vec::with_capacity(4_800_000);
        // Повторяем словарь ~55 раз (> 4.5 МБ), добавляя TitleCase и граничные байты
        for rep in 0..55usize {
            for (idx, w) in vocab.iter().enumerate() {
                if rep == 0 && idx % 100 == 0 {
                    src.push(w[0].to_ascii_uppercase());
                    src.extend_from_slice(&w[1..]);
                } else {
                    src.extend_from_slice(w);
                }
                src.push(b' ');
            }
            src.push(b'\n');
        }
        src.extend_from_slice(&[0x80, 0xBF, 0xC0, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF]);

        let enc = encode_ns_text_with_order(&src, true).expect("expected NS-Text v2 to trigger");
        assert_eq!(enc.dict_bytes[0], MODE_ASCII_V2);

        let mut pos = 0usize;
        let dict = parse_ns_text_dict(&enc.dict_bytes, &mut pos).unwrap();
        assert_eq!(pos, enc.dict_bytes.len());
        assert_eq!(dict.mode, MODE_ASCII_V2);
        assert!(!dict.tier3.is_empty(), "expected non-empty Tier-3 in MODE_ASCII_V2");

        let dec = decode_ns_text(&dict, &enc.data, src.len()).unwrap();
        assert_eq!(dec, src);

        // Обрыв 3-байтного токена не должен паниковать
        assert!(decode_ns_text(&dict, &[ASCII_V2_T3_LEAD_BASE, TAIL_BASE], 8).is_err());
    }

    #[test]
    fn test_ns_text_cyrillic_v2_roundtrip_titlecase_and_malformed() {
        // Генерируем > 2.5 МБ русского UTF-8 текста с > 5200 уникальными словами,
        // чтобы задействовать MODE_CYRILLIC_V2 (Tier-1 + Tier-2 + Tier-3 + кириллический CAP_BYTE).
        let letters: [&str; 26] = [
            "а", "б", "в", "г", "д", "е", "ё", "ж", "з", "и", "к", "л", "м",
            "н", "о", "п", "р", "с", "т", "у", "ф", "х", "ц", "ч", "ш", "я",
        ];
        let mut vocab: Vec<String> = Vec::with_capacity(5500);
        for i in 0..5500usize {
            let a = letters[(i / 676) % 26];
            let b = letters[(i / 26) % 26];
            let c = letters[i % 26];
            vocab.push(format!("слово{}{}{}", a, b, c));
        }
        let mut src = Vec::with_capacity(3_000_000);
        for rep in 0..35usize {
            for (idx, w) in vocab.iter().enumerate() {
                if rep == 0 && idx % 50 == 0 {
                    // Заглавная первая буква (включая 'Ё' и 'Я')
                    let mut chars = w.chars();
                    if let Some(first) = chars.next() {
                        let up: String = first.to_uppercase().collect();
                        src.extend_from_slice(up.as_bytes());
                        src.extend_from_slice(chars.as_str().as_bytes());
                    }
                } else {
                    src.extend_from_slice(w.as_bytes());
                }
                src.push(b' ');
            }
            src.push(b'\n');
        }
        // Тест редкого заглавного слова, начинающегося с 'Ё' и 'Р' (для CAP_BYTE)
        let cap_sample = format!("Ёжик {} Россия {}\n", vocab[10], vocab[5000]);
        src.extend_from_slice(cap_sample.as_bytes());
        // Граничные байты для проверки 100% биективности
        src.extend_from_slice(&[0xC0, 0xCF, 0xD0, 0xD1, 0xD2, 0xD9, 0xDA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF]);

        let enc = encode_ns_text_with_order(&src, true).expect("expected NS-Text CYRILLIC_V2 to trigger");
        assert_eq!(enc.dict_bytes[0], MODE_CYRILLIC_V2);
        assert!(enc.data.len() + enc.dict_bytes.len() < src.len() * 40 / 100);

        let mut pos = 0usize;
        let dict = parse_ns_text_dict(&enc.dict_bytes, &mut pos).unwrap();
        assert_eq!(pos, enc.dict_bytes.len());
        assert_eq!(dict.mode, MODE_CYRILLIC_V2);
        assert!(!dict.tier3.is_empty(), "expected non-empty Tier-3 in MODE_CYRILLIC_V2");

        let dec = decode_ns_text(&dict, &enc.data, src.len()).unwrap();
        assert_eq!(dec, src);

        // Обрыв 3-байтного токена не должен паниковать
        assert!(decode_ns_text(&dict, &[CYR_V2_T3_LEAD_BASE, TAIL_BASE], 8).is_err());
    }
}
