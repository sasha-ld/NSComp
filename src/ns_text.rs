//! NS-Text: обратимый словарный префильтр для натурального текста/XML/HTML/кода перед BWT.
//!
//! Кодирует частые ASCII-слова `[A-Za-z]{2..=24}` (с поддержкой TitleCase-флага `0xFE`)
//! в 1-байтные (`0x80..=0xDF`, до 96 слов) и 2-байтные (`0xE0..=0xFD` × `0x80..=0xFD`, до 3780 слов)
//! токены. Исходные байты `>= 0x80` экранируются парой `0xFF <byte>`, что гарантирует
//! 100% биективность на любом потоке байтов.

use std::collections::HashMap;
use crate::entropy::{read_varint, write_varint};

const ESC_BYTE: u8 = 0xFF;
const CAP_BYTE: u8 = 0xFE;
const TIER1_BASE: u8 = 0x80;
const TIER1_MAX: usize = 96; // 0x80..=0xDF
const TIER2_LEAD_BASE: u8 = 0xE0;
const TIER2_LEADS: usize = 30; // 0xE0..=0xFD
const TIER2_TAIL_BASE: u8 = 0x80;
const TIER2_TAILS: usize = 126; // 0x80..=0xFD
const TIER2_MAX: usize = TIER2_LEADS * TIER2_TAILS; // 3780
const MAX_DICT_WORDS: usize = TIER1_MAX + TIER2_MAX;

const MIN_WORD_LEN: usize = 2;
const MAX_WORD_LEN: usize = 24;
const MIN_BLOCK_LEN: usize = 64 * 1024;

#[inline]
fn is_ascii_alpha(b: u8) -> bool {
    b.is_ascii_alphabetic()
}

#[inline]
fn is_title_case(word: &[u8]) -> bool {
    word.len() >= 2
        && word[0].is_ascii_uppercase()
        && word[1..].iter().all(|&b| b.is_ascii_lowercase())
}

/// Быстрая проверка, подходит ли блок для NS-Text (преимущественно ASCII-текст с достаточной долей букв).
pub(crate) fn is_text_dict_candidate(data: &[u8]) -> bool {
    let n = data.len();
    if n < MIN_BLOCK_LEN {
        return false;
    }
    let step = (n / 32_768).max(1);
    let mut checked = 0usize;
    let mut high_bytes = 0usize;
    let mut alpha_bytes = 0usize;
    let mut i = 0usize;
    while i < n {
        let b = data[i];
        checked += 1;
        if b >= 0x80 {
            high_bytes += 1;
        } else if b.is_ascii_alphabetic() {
            alpha_bytes += 1;
        }
        i += step;
    }
    if checked == 0 {
        return false;
    }
    // Высоких байтов (< 6%) и букв (>= 35%): отсекает бинарники, чистые числа и кириллицу/CJK.
    high_bytes * 100 < checked * 6 && alpha_bytes * 100 >= checked * 35
}

/// Результат кодирования NS-Text: сериализованный словарь и преобразованный поток.
pub(crate) struct NsTextEncoded {
    pub(crate) dict_bytes: Vec<u8>,
    pub(crate) data: Vec<u8>,
}

/// Кодирует блок с помощью динамического словаря частых слов.
/// Возвращает `None`, если словарь не даёт существенного выигрыша.
pub(crate) fn encode_ns_text(input: &[u8]) -> Option<NsTextEncoded> {
    if !is_text_dict_candidate(input) {
        return None;
    }
    let n = input.len();

    // 1. Подсчёт частот слов. TitleCase-слова складываем в счётчик их lowercase-формы
    //    (с пометкой, что на них экономия на 1 байт меньше из-за префикса CAP_BYTE).
    let mut counts: HashMap<Vec<u8>, (u32, u32)> = HashMap::with_capacity(16_384); // (exact_cnt, title_cnt)
    let mut tmp_lower = [0u8; MAX_WORD_LEN];
    let mut i = 0usize;
    while i < n {
        if is_ascii_alpha(input[i]) {
            let start = i;
            i += 1;
            while i < n && is_ascii_alpha(input[i]) {
                i += 1;
            }
            let len = i - start;
            if (MIN_WORD_LEN..=MAX_WORD_LEN).contains(&len) {
                let w = &input[start..i];
                if is_title_case(w) {
                    tmp_lower[0] = w[0].to_ascii_lowercase();
                    tmp_lower[1..len].copy_from_slice(&w[1..]);
                    let key = &tmp_lower[..len];
                    if let Some(entry) = counts.get_mut(key) {
                        entry.1 = entry.1.saturating_add(1);
                    } else {
                        counts.insert(key.to_vec(), (0, 1));
                    }
                } else {
                    if let Some(entry) = counts.get_mut(w) {
                        entry.0 = entry.0.saturating_add(1);
                    } else {
                        counts.insert(w.to_vec(), (1, 0));
                    }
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
    //    Для Tier-1 (1-байтный код): exact экономит (len - 1), title экономит (len - 2).
    //    Для Tier-2 (2-байтный код): exact экономит (len - 2), title экономит (len - 3).
    //    Сначала выбираем кандидатов с положительной экономией для Tier-1, потом фильтруем Tier-2.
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

    // Сортируем по убыванию экономии для Tier-1, берём топ-96
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let t1_count = cands.len().min(TIER1_MAX);
    let mut tier1: Vec<Vec<u8>> = cands[..t1_count].iter().map(|c| c.1.clone()).collect();

    // Для оставшихся пересчитываем чистую экономию на 2-байтном коде (с учётом стоимости записи слова в словарь ~len+2)
    let mut tier2_cands: Vec<(usize, Vec<u8>)> = Vec::with_capacity(cands.len().saturating_sub(t1_count));
    for (_, w, ex, ti) in cands.into_iter().skip(t1_count) {
        let len = w.len();
        if len < 3 {
            continue;
        }
        let gain2 = (ex as usize).saturating_mul(len.saturating_sub(2))
            + (ti as usize).saturating_mul(len.saturating_sub(3));
        // Требуем минимум ~48 байт сырой экономии, чтобы окупать словарь и контекст BWT
        if gain2 >= len.saturating_add(48) {
            tier2_cands.push((gain2, w));
        }
    }
    tier2_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    tier2_cands.truncate(TIER2_MAX);
    let mut tier2: Vec<Vec<u8>> = tier2_cands.into_iter().map(|(_, w)| w).collect();

    // Лексикографическая сортировка внутри каждого тира:
    // 1) front-coding сжимает сам словарь в ~2 раза;
    // 2) слова с общим префиксом получают соседние коды (лучше локальность для BWT).
    tier1.sort_unstable();
    tier2.sort_unstable();

    let total_words = tier1.len() + tier2.len();
    if total_words == 0 {
        return None;
    }

    // Строим таблицу поиска word -> code_idx (0..tier1.len() => Tier1, иначе Tier2)
    let mut word_to_id: HashMap<&[u8], u16> = HashMap::with_capacity(total_words * 2);
    for (idx, w) in tier1.iter().enumerate() {
        word_to_id.insert(w.as_slice(), idx as u16);
    }
    for (idx, w) in tier2.iter().enumerate() {
        word_to_id.insert(w.as_slice(), (TIER1_MAX + idx) as u16);
    }

    // 3. Кодируем поток
    let mut out = Vec::with_capacity(n * 3 / 4);
    let mut i = 0usize;
    while i < n {
        let b = input[i];
        if is_ascii_alpha(b) {
            let start = i;
            i += 1;
            while i < n && is_ascii_alpha(input[i]) {
                i += 1;
            }
            let w = &input[start..i];
            let len = w.len();
            if (MIN_WORD_LEN..=MAX_WORD_LEN).contains(&len) {
                if let Some(&id) = word_to_id.get(w) {
                    emit_code(&mut out, id);
                    continue;
                }
                if is_title_case(w) {
                    tmp_lower[0] = w[0].to_ascii_lowercase();
                    tmp_lower[1..len].copy_from_slice(&w[1..]);
                    if let Some(&id) = word_to_id.get(&tmp_lower[..len]) {
                        // Проверяем, что CAP + code короче слова (или равно, но сокращает алфавит/контекст)
                        let code_len = if (id as usize) < TIER1_MAX { 2 } else { 3 };
                        if code_len < len {
                            out.push(CAP_BYTE);
                            emit_code(&mut out, id);
                            continue;
                        }
                    }
                }
            }
            // Литеральное ASCII-слово (все байты < 0x80)
            out.extend_from_slice(w);
        } else {
            if b >= 0x80 {
                out.push(ESC_BYTE);
            }
            out.push(b);
            i += 1;
        }
    }

    // 4. Сериализуем словарь (front-coding отдельно для Tier-1 и Tier-2)
    let mut dict_bytes = Vec::with_capacity(total_words * 6 + 16);
    write_varint(&mut dict_bytes, tier1.len());
    write_varint(&mut dict_bytes, tier2.len());
    write_front_coded_list(&mut dict_bytes, &tier1);
    write_front_coded_list(&mut dict_bytes, &tier2);

    // Если суммарный сырой размер (out + dict) не уменьшился хотя бы на 8%, отказываемся
    if out.len().saturating_add(dict_bytes.len()) >= n.saturating_mul(92) / 100 {
        return None;
    }

    Some(NsTextEncoded { dict_bytes, data: out })
}

#[inline]
fn emit_code(out: &mut Vec<u8>, id: u16) {
    let idx = id as usize;
    if idx < TIER1_MAX {
        out.push(TIER1_BASE + idx as u8);
    } else {
        let t2 = idx - TIER1_MAX;
        out.push(TIER2_LEAD_BASE + (t2 / TIER2_TAILS) as u8);
        out.push(TIER2_TAIL_BASE + (t2 % TIER2_TAILS) as u8);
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
        if p > prev.len() || p + rem == 0 || p + rem > MAX_WORD_LEN || rem > data.len().saturating_sub(*pos) {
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
    tier1: Vec<Vec<u8>>,
    tier2: Vec<Vec<u8>>,
}

pub(crate) fn parse_ns_text_dict(data: &[u8], pos: &mut usize) -> Result<NsTextDict, String> {
    let t1_len = read_varint(data, pos)?;
    let t2_len = read_varint(data, pos)?;
    if t1_len > TIER1_MAX || t2_len > TIER2_MAX || t1_len + t2_len > MAX_DICT_WORDS {
        return Err("Повреждённый заголовок словаря NS-Text".into());
    }
    let tier1 = read_front_coded_list(data, pos, t1_len)?;
    let tier2 = read_front_coded_list(data, pos, t2_len)?;
    Ok(NsTextDict { tier1, tier2 })
}

pub(crate) fn decode_ns_text(dict: &NsTextDict, encoded: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len)
        .map_err(|_| "Недостаточно памяти для распаковки NS-Text".to_string())?;

    let mut i = 0usize;
    let m = encoded.len();
    while i < m {
        let b = encoded[i];
        i += 1;
        if b < 0x80 {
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
            out.push(word[0].to_ascii_uppercase());
            out.extend_from_slice(&word[1..]);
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
    if first < TIER2_LEAD_BASE {
        let idx = (first - TIER1_BASE) as usize;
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
        if second < TIER2_TAIL_BASE || second >= CAP_BYTE {
            return Err("Повреждённый поток NS-Text: некорректный второй байт токена".into());
        }
        let idx = (first - TIER2_LEAD_BASE) as usize * TIER2_TAILS + (second - TIER2_TAIL_BASE) as usize;
        dict.tier2
            .get(idx)
            .map(|w| w.as_slice())
            .ok_or_else(|| "Повреждённый поток NS-Text: индекс Tier-2 вне диапазона".to_string())
    } else {
        Err("Повреждённый поток NS-Text: неожиданный управляющий байт".into())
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
                "<page><title>Wikipedia Article {}</title><text>The quick brown fox jumps over the lazy dog and the Wikipedia community writes articles about science, history, and technology. Café naïve résumé — {}</text></page>\n",
                i, i % 97
            );
            src.extend_from_slice(line.as_bytes());
        }
        // Добавим пару сырых байтов 0xFE, 0xFF, 0x80 для проверки 100% биективности
        src.extend_from_slice(&[0x80, 0xDF, 0xE0, 0xFD, 0xFE, 0xFF, b'T', b'h', b'e', b' ']);

        let enc = encode_ns_text(&src).expect("expected NS-Text to trigger on Wikipedia-like text");
        assert!(enc.data.len() + enc.dict_bytes.len() < src.len() * 75 / 100);

        let mut pos = 0usize;
        let dict = parse_ns_text_dict(&enc.dict_bytes, &mut pos).unwrap();
        assert_eq!(pos, enc.dict_bytes.len());
        let dec = decode_ns_text(&dict, &enc.data, src.len()).unwrap();
        assert_eq!(dec, src);
    }

    #[test]
    fn test_ns_text_rejects_malformed_inputs() {
        let mut pos = 0usize;
        assert!(parse_ns_text_dict(&[0xFF, 0xFF, 0xFF], &mut pos).is_err());

        let dict = NsTextDict { tier1: vec![b"the".to_vec()], tier2: Vec::new() };
        assert!(decode_ns_text(&dict, &[ESC_BYTE], 1).is_err());
        assert!(decode_ns_text(&dict, &[CAP_BYTE], 3).is_err());
        assert!(decode_ns_text(&dict, &[TIER1_BASE + 5], 3).is_err());
        assert!(decode_ns_text(&dict, &[TIER2_LEAD_BASE], 3).is_err());
    }
}
