//! NS-CM (`mode = 15`): битовый Context-Mixing кодек уровня lpaq/zpaq на чистом Rust.
//!
//! Архитектура v3 (100% обратная совместимость с v1 из v0.35.0):
//! - 256-состояний битовая история `STATE_TABLE` + индивидуальные адаптивные `StateMap`
//! - 4-way кэш-выровненный (64 Б) полубайтовый `ContextMap` (2 поиска на байт, 15 состояний на слот)
//! - 24 ортогональные модели: Order-0..6, Order-8/Record-Delta, Order-10/Record-Row3,
//!   Sparse `(p1,p3)/(p2,p4)/(p1,p2,p4)/(p1,p4)`, UTF-8/код/NS-Text `Word-1/2/3/Skip` (или 2D Record),
//!   Case-Insensitive Order-4 / Record-NW, XML-tag / 32-bit phase, `Line-col/XML-tag` (или Record-Col),
//!   `ICM-2`, `ICM-3`, 4-way `MatchModelV3` (4/6/8/12+ Б) и `Match-Byte` контекст
//! - Опциональный биективный префильтр (`x86-64 BCJ` / `ARM64 BCJ`) внутри `mode = 15`
//! - 2-слойный Q20 логистический микшер (`4 × LogMix24 → LogMix4`) с адаптивным шагом и AVX2 + 3-ступенчатый SSE (APM)
//! - Детерминированный 2-полосный параллелизм на блоках `>= 8 МиБ`
//! - Единый 64-битный бранчлесс `RangeEncoder` / `RangeDecoder`

use crate::bwt_ns::{log_lut, LogLut, SseRow};
use crate::codec::{is_cancelled, CANCEL_CHECK_INTERVAL};
use crate::entropy::{RangeDecoder, RangeEncoder};
use crate::prefilters::{arm64_filter_pass, x64_filter_pass};

pub(crate) const CM_PREF_NONE: u8 = 0;
pub(crate) const CM_PREF_X64: u8 = 1;
pub(crate) const CM_PREF_ARM64: u8 = 2;
const CM_V2_FLAG: u8 = 0x80;
const CM_V3_FLAG: u8 = 0x40;
const CM_V2_STRIPED: u8 = 0x20;
const CM_STRIPE_MIN_LEN: usize = 8 * 1024 * 1024;

/// Компактная таблица переходов 256 состояний битовой истории `(n0, n1)` в стиле PAQ/LPAQ.
/// Каждое состояние кодирует число наблюдений 0 и 1 с экспоненциальным затуханием при смене бита.
const STATE_TABLE: [[u8; 2]; 256] = build_state_table();

const fn build_state_table() -> [[u8; 2]; 256] {
    // Прямая таблица пар (n0, n1) для 256 состояний:
    // Состояния 0..=255 строятся детерминированно по уровням суммарного счёта.
    let mut n0 = [0u16; 256];
    let mut n1 = [0u16; 256];
    let mut idx = 0usize;

    // 0: (0, 0)
    n0[0] = 0;
    n1[0] = 0;
    idx += 1;

    // Точные малые счётчики: n0 + n1 <= 15 (135 состояний -> итого 136)
    let mut sum = 1u16;
    while sum <= 15 {
        let mut a = 0u16;
        while a <= sum {
            n0[idx] = a;
            n1[idx] = sum - a;
            idx += 1;
            a += 1;
        }
        sum += 1;
    }

    // Длинные однородные серии: (k, 0) и (0, k) для k = 16..=47 (64 состояния -> итого 200)
    let mut k = 16u16;
    while k <= 47 {
        n0[idx] = k;
        n1[idx] = 0;
        idx += 1;
        n0[idx] = 0;
        n1[idx] = k;
        idx += 1;
        k += 1;
    }

    // Почти однородные: (k, 1) и (1, k) для k = 15..=30 (32 состояния -> итого 232)
    let mut k2 = 15u16;
    while k2 <= 30 {
        n0[idx] = k2;
        n1[idx] = 1;
        idx += 1;
        n0[idx] = 1;
        n1[idx] = k2;
        idx += 1;
        k2 += 1;
    }

    // Смешанные средние: (k, 2), (2, k) для k = 14..=25 (24 состояния -> итого 256)
    let mut k3 = 14u16;
    while k3 <= 25 {
        n0[idx] = k3;
        n1[idx] = 2;
        idx += 1;
        n0[idx] = 2;
        n1[idx] = k3;
        idx += 1;
        k3 += 1;
    }

    // Вычисляем ближайший индекс состояния для целевой пары (t0, t1)
    let mut next = [[0u8; 2]; 256];
    let mut s = 0usize;
    while s < 256 {
        let a0 = n0[s];
        let a1 = n1[s];
        // При наблюдении bit = 0: увеличиваем a0, дисконтируем a1 (если a1 > 1)
        let mut b0_n0 = if a0 < 47 { a0 + 1 } else { 47 };
        let mut b0_n1 = if a1 > 2 { (a1 + 1) / 2 } else { a1 };
        if b0_n0 > 15 && b0_n1 > 2 {
            b0_n0 = 15;
            b0_n1 = (b0_n1 + 1) / 2;
        }
        // При наблюдении bit = 1: увеличиваем a1, дисконтируем a0
        let mut b1_n1 = if a1 < 47 { a1 + 1 } else { 47 };
        let mut b1_n0 = if a0 > 2 { (a0 + 1) / 2 } else { a0 };
        if b1_n1 > 15 && b1_n0 > 2 {
            b1_n1 = 15;
            b1_n0 = (b1_n0 + 1) / 2;
        }

        // Поиск ближайшего состояния в таблице
        let mut best0 = 0usize;
        let mut dist0 = u32::MAX;
        let mut best1 = 0usize;
        let mut dist1 = u32::MAX;
        let mut j = 1usize;
        while j < 256 {
            let d0a = if n0[j] > b0_n0 { n0[j] - b0_n0 } else { b0_n0 - n0[j] } as u32;
            let d0b = if n1[j] > b0_n1 { n1[j] - b0_n1 } else { b0_n1 - n1[j] } as u32;
            let d0 = d0a * 3 + d0b * 4;
            if d0 < dist0 {
                dist0 = d0;
                best0 = j;
            }
            let d1a = if n0[j] > b1_n0 { n0[j] - b1_n0 } else { b1_n0 - n0[j] } as u32;
            let d1b = if n1[j] > b1_n1 { n1[j] - b1_n1 } else { b1_n1 - n1[j] } as u32;
            let d1 = d1a * 4 + d1b * 3;
            if d1 < dist1 {
                dist1 = d1;
                best1 = j;
            }
            j += 1;
        }
        next[s][0] = best0 as u8;
        next[s][1] = best1 as u8;
        s += 1;
    }
    next
}

const STATE_INIT_PROB: [u16; 256] = build_state_init_prob();

const fn build_state_init_prob() -> [u16; 256] {
    let mut n0 = [0u32; 256];
    let mut n1 = [0u32; 256];
    let mut idx = 1usize;
    let mut sum = 1u32;
    while sum <= 15 {
        let mut a = 0u32;
        while a <= sum {
            n0[idx] = a;
            n1[idx] = sum - a;
            idx += 1;
            a += 1;
        }
        sum += 1;
    }
    let mut k = 16u32;
    while k <= 47 {
        n0[idx] = k;
        n1[idx] = 0;
        idx += 1;
        n0[idx] = 0;
        n1[idx] = k;
        idx += 1;
        k += 1;
    }
    let mut k2 = 15u32;
    while k2 <= 30 {
        n0[idx] = k2;
        n1[idx] = 1;
        idx += 1;
        n0[idx] = 1;
        n1[idx] = k2;
        idx += 1;
        k2 += 1;
    }
    let mut k3 = 14u32;
    while k3 <= 25 {
        n0[idx] = k3;
        n1[idx] = 2;
        idx += 1;
        n0[idx] = 2;
        n1[idx] = k3;
        idx += 1;
        k3 += 1;
    }

    let mut p = [2048u16; 256];
    let mut i = 0usize;
    while i < 256 {
        // Оценка Лапласа (n1 + 0.5) / (n0 + n1 + 1) в шкале 1..=4095
        let num = (n1[i] * 2 + 1) * 4096;
        let den = (n0[i] + n1[i]) * 2 + 2;
        let mut v = (num / den) as u16;
        if v < 1 {
            v = 1;
        }
        if v > 4095 {
            v = 4095;
        }
        p[i] = v;
        i += 1;
    }
    p
}

const STATE_RATE_LUT: [i32; 512] = build_state_rate_lut();

const fn build_state_rate_lut() -> [i32; 512] {
    let mut lut = [0i32; 512];
    let mut c = 0usize;
    while c < 512 {
        lut[c] = (1024 / (c + 4)) as i32;
        c += 1;
    }
    lut
}

/// Адаптивная карта `state (0..255) -> prob (1..=4095)` с 22-битной точностью (как в PAQ8/LPAQ).
struct StateMap {
    /// Хранит `(prob_16bit << 10) | count_10bit`
    t: [u32; 256],
    last_state: usize,
}

impl StateMap {
    fn new() -> Self {
        let mut t = [0u32; 256];
        for i in 0..256 {
            let p16 = (STATE_INIT_PROB[i] as u32) << 4;
            t[i] = (p16 << 10) | 1;
        }
        Self { t, last_state: 0 }
    }

    #[inline(always)]
    fn predict(&mut self, state: u8) -> u16 {
        let s = state as usize;
        self.last_state = s;
        // Инвариант: p16 всегда в 16..=65520, поэтому (t[s] >> 14) строго в 1..=4095.
        unsafe { (*self.t.get_unchecked(s) >> 14) as u16 }
    }

    #[inline(always)]
    fn update(&mut self, bit: bool) {
        let s = self.last_state;
        let v = unsafe { *self.t.get_unchecked(s) };
        let cnt = v & 1023;
        let p = (v >> 10) as i32; // 16-bit [0..65535]
        let target = (0i32.wrapping_sub(bit as i32)) & 65535;
        let err = target - p;
        let rate = unsafe { *STATE_RATE_LUT.get_unchecked(cnt as usize) };
        let new_p = (p + ((err * rate) >> 10)).clamp(16, 65520) as u32;
        let new_cnt = cnt + ((cnt < 511) as u32);
        unsafe {
            *self.t.get_unchecked_mut(s) = (new_p << 10) | new_cnt;
        }
    }
}

/// 4-way кэш-выровненная (64 Б на бакет) полубайтовая хэш-таблица контекстов.
/// Каждый из 4 слотов в бакете занимает 16 байт:
/// `slot[0] = tag (1..=255, 0 = пусто)`, `slot[1..16] = 15 битовых состояний полубайта`.
/// Поиск выполняется всего 2 раза на байт (`bpos == 0` и `bpos == 4`).
struct NibbleContextMap {
    data: Vec<u8>,
    bucket_mask: usize,
    cur_slot_off: usize,
    cur_nibble_idx: usize,
    sm: StateMap,
}

impl NibbleContextMap {
    /// `num_buckets` должен быть степенью двойки (размер в байтах = `num_buckets * 64`).
    fn new(num_buckets: usize) -> Self {
        debug_assert!(num_buckets.is_power_of_two());
        Self {
            data: vec![0u8; num_buckets * 64],
            bucket_mask: num_buckets - 1,
            cur_slot_off: 0,
            cur_nibble_idx: 1,
            sm: StateMap::new(),
        }
    }

    /// Программная предвыборка 64-байтной кэш-линии бакета для скрытия задержек L3/RAM.
    #[inline(always)]
    fn prefetch(&self, h: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let base = ((h as usize) & self.bucket_mask) << 6;
            core::arch::x86_64::_mm_prefetch(
                self.data.as_ptr().add(base) as *const i8,
                core::arch::x86_64::_MM_HINT_T0,
            );
        }
        #[cfg(target_arch = "x86")]
        unsafe {
            let base = ((h as usize) & self.bucket_mask) << 6;
            core::arch::x86::_mm_prefetch(
                self.data.as_ptr().add(base) as *const i8,
                core::arch::x86::_MM_HINT_T0,
            );
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let _ = h;
    }

    /// Ищет или выделяет 16-байтный слот для хэша `h` (вызывается на `bpos == 0` и `bpos == 4`).
    #[inline(always)]
    fn select_nibble(&mut self, h: u64) {
        let bucket = (h as usize) & self.bucket_mask;
        let base = bucket << 6;
        let tag_raw = ((h >> 32) as u8) ^ ((h >> 48) as u8);
        let tag = tag_raw | ((tag_raw == 0) as u8);
        // Инвариант: data.len() == (bucket_mask + 1) * 64, поэтому base + 63 < data.len().
        unsafe {
            let ptr = self.data.as_mut_ptr().add(base);
            let t0 = *ptr;
            let t1 = *ptr.add(16);
            let t2 = *ptr.add(32);
            let t3 = *ptr.add(48);
            let hit_mask = ((t0 == tag) as u32)
                | (((t1 == tag) as u32) << 1)
                | (((t2 == tag) as u32) << 2)
                | (((t3 == tag) as u32) << 3);
            if hit_mask != 0 {
                self.cur_slot_off = base + ((hit_mask.trailing_zeros() as usize) << 4);
                return;
            }
            self.cur_slot_off = base + Self::evict_slot(ptr, t0, t1, t2, t3, tag);
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn evict_slot(ptr: *mut u8, t0: u8, t1: u8, t2: u8, t3: u8, tag: u8) -> usize {
        // Вытесняем пустой или наименее «зрелый» слот (по состоянию корневого бита slot[1])
        let ts = [t0, t1, t2, t3];
        let mut victim_rel = 0usize;
        let mut min_prio = u32::MAX;
        for k in 0..4usize {
            let rel = k << 4;
            if ts[k] == 0 {
                victim_rel = rel;
                break;
            }
            let pr = *ptr.add(rel + 1) as u32;
            if pr < min_prio {
                min_prio = pr;
                victim_rel = rel;
            }
        }
        let vp = ptr.add(victim_rel);
        core::ptr::write_unaligned(vp as *mut u64, 0);
        core::ptr::write_unaligned(vp.add(8) as *mut u64, 0);
        *vp = tag;
        victim_rel
    }

    /// Предсказывает текущий бит по индексу в полубайтовом дереве (`nibble_idx` в `1..=15`).
    #[inline(always)]
    fn predict(&mut self, nibble_idx: usize) -> u16 {
        self.cur_nibble_idx = nibble_idx;
        let st = unsafe { *self.data.get_unchecked(self.cur_slot_off + (nibble_idx & 15)) };
        self.sm.predict(st)
    }

    #[inline(always)]
    fn predict_fast(&mut self, nibble_idx: usize) -> u16 {
        debug_assert!(nibble_idx < 16);
        let st = unsafe { *self.data.get_unchecked(self.cur_slot_off + nibble_idx) };
        self.sm.predict(st)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool) {
        let pos = self.cur_slot_off + (self.cur_nibble_idx & 15);
        let st = self.sm.last_state;
        unsafe {
            *self.data.get_unchecked_mut(pos) =
                *STATE_TABLE.get_unchecked(st).get_unchecked(bit as usize);
        }
        self.sm.update(bit);
    }

    #[inline(always)]
    fn update_fast(&mut self, nibble_idx: usize, bit: bool) {
        debug_assert!(nibble_idx < 16);
        let pos = self.cur_slot_off + nibble_idx;
        let st = self.sm.last_state;
        unsafe {
            *self.data.get_unchecked_mut(pos) =
                *STATE_TABLE.get_unchecked(st).get_unchecked(bit as usize);
        }
        self.sm.update(bit);
    }
}

/// Прямая таблица контекстов (без хэш-коллизий) для Order-0 (`256`) и Order-1 (`65536`).
struct DirectContextMap {
    states: Vec<u8>,
    last_idx: usize,
    sm: StateMap,
}

impl DirectContextMap {
    fn new(size: usize) -> Self {
        Self {
            states: vec![0u8; size],
            last_idx: 0,
            sm: StateMap::new(),
        }
    }

    #[inline(always)]
    fn predict(&mut self, idx: usize) -> u16 {
        debug_assert!(idx < self.states.len());
        self.last_idx = idx;
        let st = unsafe { *self.states.get_unchecked(idx) };
        self.sm.predict(st)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool) {
        let st = self.sm.last_state;
        unsafe {
            *self.states.get_unchecked_mut(self.last_idx) =
                *STATE_TABLE.get_unchecked(st).get_unchecked(bit as usize);
        }
        self.sm.update(bit);
    }
}

/// LZ77 Match-Model (как в lpaq8): предсказывает биты по длинному точному совпадению в буфере.
struct MatchModel {
    head4: Vec<u32>,
    head6: Vec<u32>,
    head8: Vec<u32>,
    mask4: usize,
    mask6: usize,
    mask8: usize,
    match_pos: usize,
    match_len: usize,
    expected_byte: u8,
    /// Адаптивная вероятность подтверждения ожидаемого бита по `(len_idx(0..16) << 3) | bpos`
    prob_map: [u32; 128],
    last_pm_idx: usize,
}

impl MatchModel {
    fn new(bits4: u32, bits6: u32, bits8: u32) -> Self {
        let s4 = 1usize << bits4;
        let s6 = 1usize << bits6;
        let s8 = 1usize << bits8;
        let mut prob_map = [0u32; 128];
        for l in 0..16usize {
            let p12 = if l == 0 {
                2048u32
            } else {
                let d = (l as u32) * 3;
                (4096 - 4096 / (d * 2 + 4)).clamp(2400, 4084)
            };
            let p16 = p12 << 4;
            for bp in 0..8usize {
                prob_map[(l << 3) | bp] = (p16 << 10) | 4;
            }
        }
        Self {
            head4: vec![u32::MAX; s4],
            head6: vec![u32::MAX; s6],
            head8: vec![u32::MAX; s8],
            mask4: s4 - 1,
            mask6: s6 - 1,
            mask8: s8 - 1,
            match_pos: 0,
            match_len: 0,
            expected_byte: 0,
            prob_map,
            last_pm_idx: 0,
        }
    }

    /// Вызывается в начале каждого байта (после записи предыдущего байта в `buf[pos - 1]`).
    #[inline(always)]
    fn on_byte(&mut self, buf: &[u8], pos: usize) {
        if pos < 8 {
            self.match_len = 0;
            return;
        }
        let h4 = hash4_at(buf, pos) & self.mask4;
        let h6 = hash6_at(buf, pos) & self.mask6;
        let h8 = hash8_at(buf, pos) & self.mask8;

        if self.match_len > 0 {
            self.match_pos += 1;
            if self.match_pos < pos {
                self.expected_byte = buf[self.match_pos];
                if self.match_len < 255 {
                    self.match_len += 1;
                }
            } else {
                self.match_len = 0;
            }
        }

        if self.match_len == 0 {
            // Ищем 8-байтный -> 6-байтный -> 4-байтный матч
            let c8 = self.head8[h8] as usize;
            if c8 != u32::MAX as usize && c8 >= 8 && c8 < pos && buf[c8 - 8..c8] == buf[pos - 8..pos] {
                self.match_pos = c8;
                self.match_len = 8;
                self.expected_byte = buf[c8];
            } else {
                let c6 = self.head6[h6] as usize;
                if c6 != u32::MAX as usize && c6 >= 6 && c6 < pos && buf[c6 - 6..c6] == buf[pos - 6..pos] {
                    self.match_pos = c6;
                    self.match_len = 6;
                    self.expected_byte = buf[c6];
                } else {
                    let c4 = self.head4[h4] as usize;
                    if c4 != u32::MAX as usize && c4 >= 4 && c4 < pos && buf[c4 - 4..c4] == buf[pos - 4..pos] {
                        self.match_pos = c4;
                        self.match_len = 4;
                        self.expected_byte = buf[c4];
                    }
                }
            }
        }

        self.head4[h4] = pos as u32;
        self.head6[h6] = pos as u32;
        self.head8[h8] = pos as u32;
    }

    #[inline(always)]
    fn predict(&mut self, bpos: usize) -> u16 {
        let ml = self.match_len;
        if ml == 0 {
            return 2048;
        }
        let exp_bit = ((self.expected_byte >> (7 - bpos)) & 1) != 0;
        let l_idx = unsafe { *MATCH_LEN_IDX_V3.get_unchecked(ml.min(255)) as usize };
        let pm_idx = (l_idx << 3) | bpos;
        self.last_pm_idx = pm_idx;
        let p = ((unsafe { *self.prob_map.get_unchecked(pm_idx) } >> 14) as u16).clamp(2048, 4092);
        if exp_bit { p } else { 4096 - p }
    }

    #[inline(always)]
    fn update(&mut self, bpos: usize, bit: bool) {
        if self.match_len == 0 {
            return;
        }
        let exp_bit = ((self.expected_byte >> (7 - bpos)) & 1) != 0;
        let matched = bit == exp_bit;
        let idx = self.last_pm_idx;
        let v = self.prob_map[idx];
        let mut cnt = v & 1023;
        let p = v >> 10;
        let target = if matched { 65535u32 } else { 0u32 };
        let err = target as i32 - p as i32;
        let rate = STATE_RATE_LUT[(cnt as usize).min(511)];
        let new_p = (p as i32 + ((err * rate) >> 10)).clamp(32768, 65472) as u32;
        if cnt < 511 {
            cnt += 1;
        }
        self.prob_map[idx] = (new_p << 10) | cnt;
        if !matched {
            self.match_len = 0;
        }
    }

    #[inline(always)]
    fn len_bucket(&self) -> usize {
        if self.match_len == 0 {
            0
        } else if self.match_len < 8 {
            1
        } else if self.match_len < 24 {
            2
        } else {
            3
        }
    }
}

#[inline(always)]
fn hash4_at(buf: &[u8], pos: usize) -> usize {
    let v = u32::from_le_bytes([buf[pos - 4], buf[pos - 3], buf[pos - 2], buf[pos - 1]]);
    (v.wrapping_mul(0x9E37_79B1) >> 8) as usize
}

#[inline(always)]
fn hash6_at(buf: &[u8], pos: usize) -> usize {
    let v = (buf[pos - 6] as u64)
        | ((buf[pos - 5] as u64) << 8)
        | ((buf[pos - 4] as u64) << 16)
        | ((buf[pos - 3] as u64) << 24)
        | ((buf[pos - 2] as u64) << 32)
        | ((buf[pos - 1] as u64) << 40);
    (v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
}

#[inline(always)]
fn hash8_at(buf: &[u8], pos: usize) -> usize {
    let v = u64::from_le_bytes([
        buf[pos - 8], buf[pos - 7], buf[pos - 6], buf[pos - 5],
        buf[pos - 4], buf[pos - 3], buf[pos - 2], buf[pos - 1],
    ]);
    (v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize
}

#[inline(always)]
fn mix_hash64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const N_MODELS: usize = 14;

/// 14-входовой логистический миксер Q20 (с адаптивными весами в логит-пространстве).
#[derive(Clone, Copy)]
struct LogMix14 {
    w: [i32; N_MODELS],
}

impl LogMix14 {
    const fn new() -> Self {
        Self {
            w: [
                80 << 10,  // Order-0
                144 << 10, // Order-1
                144 << 10, // Order-2
                144 << 10, // Order-3
                128 << 10, // Order-4
                112 << 10, // Order-5
                112 << 10, // Order-6
                96 << 10,  // Sparse (p1, p3)
                80 << 10,  // Sparse (p2, p4)
                128 << 10, // Word-1
                128 << 10, // Word-2
                112 << 10, // ICM-2 (Order-2 -> last_byte)
                96 << 10,  // Col + Tag
                192 << 10, // Match
            ],
        }
    }

    #[inline(always)]
    fn predict(&self, lut: &LogLut, xs: &[i32; N_MODELS]) -> u16 {
        let mut acc = 0i64;
        for i in 0..N_MODELS {
            acc += (self.w[i] as i64) * (xs[i] as i64);
        }
        lut.squash((acc >> 20) as i32)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool, p_mix: u16, xs: &[i32; N_MODELS]) {
        let err = ((bit as i32) << 12) - (p_mix as i32);
        for i in 0..N_MODELS {
            self.w[i] = (self.w[i] + ((err * xs[i]) >> 9)).clamp(-512 << 10, 2048 << 10);
        }
    }
}

/// 3-входовой мета-миксер Q20 (2-й слой: объединяет 3 ортогональных миксера 1-го слоя).
#[derive(Clone, Copy)]
struct LogMix3 {
    w: [i32; 3],
}

impl LogMix3 {
    const fn new() -> Self {
        Self {
            w: [341 << 10, 341 << 10, 342 << 10],
        }
    }

    #[inline(always)]
    fn predict(&self, lut: &LogLut, ps: [u16; 3]) -> (u16, [i32; 3]) {
        let xs = [lut.stretch(ps[0]), lut.stretch(ps[1]), lut.stretch(ps[2])];
        let acc = (self.w[0] as i64) * (xs[0] as i64)
            + (self.w[1] as i64) * (xs[1] as i64)
            + (self.w[2] as i64) * (xs[2] as i64);
        (lut.squash((acc >> 20) as i32), xs)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool, p_mix: u16, xs: [i32; 3]) {
        let err = ((bit as i32) << 12) - (p_mix as i32);
        for i in 0..3 {
            self.w[i] = (self.w[i] + ((err * xs[i]) >> 10)).clamp(0, 2048 << 10);
        }
    }
}

/// Пакет промежуточного состояния бита между `predict_bit` и `update_bit`.
struct BitPredState {
    p_final: u16,
    ma_ctx: usize,
    mb_ctx: usize,
    mc_ctx: usize,
    meta_ctx: usize,
    pa: u16,
    pb: u16,
    pc: u16,
    p_meta: u16,
    xs: [i32; N_MODELS],
    mxs: [i32; 3],
    s1_ctx: usize,
    s2_ctx: usize,
    i1: usize,
    f1: u32,
    i2: usize,
    f2: u32,
}

/// Движок Context Mixing (`NS-CM`).
struct CmEngine {
    o0: DirectContextMap,
    o1: DirectContextMap,
    o2: NibbleContextMap,
    o3: NibbleContextMap,
    o4: NibbleContextMap,
    o5: NibbleContextMap,
    o6: NibbleContextMap,
    sp13: NibbleContextMap,
    sp24: NibbleContextMap,
    word1: NibbleContextMap,
    word2: NibbleContextMap,
    icm2_last: Vec<u8>,       // 65536 байт: последний байт после (prev2, prev1)
    icm2: DirectContextMap,   // 65536 состояний: (icm2_last, c0)
    col_tag: NibbleContextMap,
    matcher: MatchModel,

    // 2-слойный микшер
    mix_a: Vec<LogMix14>,   // 256: (mlb, pcls, bpos)
    mix_b: Vec<LogMix14>,   // 256: c0
    mix_c: Vec<LogMix14>,   // 256: (prev1 >> 3, bpos)
    mix_meta: Vec<LogMix3>, // 64: (mlb, pcls, bpos >> 1)

    // 2-ступенчатый SSE (APM)
    sse1: Vec<SseRow>, // 1024: (pcls, c0)
    sse2: Vec<SseRow>, // 4096: (prev1, nibble_idx)

    // Состояние контекстов
    h2: u64,
    h3: u64,
    h4: u64,
    h5: u64,
    h6: u64,
    h_sp13: u64,
    h_sp24: u64,
    h_w1: u64,
    h_w2: u64,
    h_col: u64,
    icm_byte: usize,
    w_cur: u64,
    w_prev: u64,
    w_prev2: u64,
    w_len: usize,
    line_col: usize,
    tag_state: u8, // 0 = текст, 1 = внутри <...>, 2 = внутри [[...]]
    record_len: usize,
    prev1: u8,
    prev2: u8,
    prev3: u8,
    prev4: u8,
    prev5: u8,
    prev6: u8,
}

impl CmEngine {
    /// `mem_level`:
    /// - 0 = компактный (~4 МБ, быстрая выборка и малые блоки < 1 МБ)
    /// - 1 = средний (~64 МБ, блоки 1..16 МБ)
    /// - 2 = полный (~128 МБ, блоки >= 16 МБ)
    fn new(mem_level: u8, record_len: u8) -> Self {
        let lut = log_lut();
        let (b2, b3, b4, b5, b6, bsp13, bsp24, bw1, bw2, bcol, m4, m6, m8) = match mem_level {
            0 => (
                1 << 11, 1 << 12, 1 << 12, 1 << 12, 1 << 12,
                1 << 11, 1 << 10, 1 << 12, 1 << 12, 1 << 11,
                16, 16, 16,
            ),
            1 => (
                1 << 15, 1 << 16, 1 << 17, 1 << 17, 1 << 17,
                1 << 16, 1 << 15, 1 << 17, 1 << 17, 1 << 15,
                19, 20, 20,
            ),
            _ => (
                // 64 Б/бакет: o2=4МБ, o3=8МБ, o4=16МБ, o5=16МБ, o6=16МБ, sp13=8МБ, sp24=4МБ,
                // w1=16МБ, w2=16МБ, col=4МБ + match(4+8+8 = 20МБ) ≈ 128 МБ
                1 << 16, 1 << 17, 1 << 18, 1 << 18, 1 << 18,
                1 << 17, 1 << 16, 1 << 18, 1 << 18, 1 << 16,
                20, 21, 21,
            ),
        };
        Self {
            o0: DirectContextMap::new(256),
            o1: DirectContextMap::new(65536),
            o2: NibbleContextMap::new(b2),
            o3: NibbleContextMap::new(b3),
            o4: NibbleContextMap::new(b4),
            o5: NibbleContextMap::new(b5),
            o6: NibbleContextMap::new(b6),
            sp13: NibbleContextMap::new(bsp13),
            sp24: NibbleContextMap::new(bsp24),
            word1: NibbleContextMap::new(bw1),
            word2: NibbleContextMap::new(bw2),
            icm2_last: vec![0u8; 65536],
            icm2: DirectContextMap::new(65536),
            col_tag: NibbleContextMap::new(bcol),
            matcher: MatchModel::new(m4, m6, m8),
            mix_a: vec![LogMix14::new(); 256],
            mix_b: vec![LogMix14::new(); 256],
            mix_c: vec![LogMix14::new(); 256],
            mix_meta: vec![LogMix3::new(); 64],
            sse1: vec![SseRow::new(lut); 1024],
            sse2: vec![SseRow::new(lut); 4096],
            h2: 0,
            h3: 0,
            h4: 0,
            h5: 0,
            h6: 0,
            h_sp13: 0,
            h_sp24: 0,
            h_w1: 0,
            h_w2: 0,
            h_col: 0,
            icm_byte: 0,
            w_cur: 0,
            w_prev: 0,
            w_prev2: 0,
            w_len: 0,
            line_col: 0,
            tag_state: 0,
            record_len: record_len as usize,
            prev1: 0,
            prev2: 0,
            prev3: 0,
            prev4: 0,
            prev5: 0,
            prev6: 0,
        }
    }

    #[inline(always)]
    fn on_byte_start(&mut self, buf: &[u8], pos: usize) {
        self.matcher.on_byte(buf, pos);

        let p1 = self.prev1 as u64;
        let p2 = self.prev2 as u64;
        let p3 = self.prev3 as u64;
        let p4 = self.prev4 as u64;
        let p5 = self.prev5 as u64;
        let p6 = self.prev6 as u64;

        self.h2 = mix_hash64((p2 << 8) | p1);
        self.h3 = mix_hash64((p3 << 16) | (p2 << 8) | p1);
        self.h4 = mix_hash64((p4 << 24) | (p3 << 16) | (p2 << 8) | p1);
        self.h5 = mix_hash64((p5 << 32) | (p4 << 24) | (p3 << 16) | (p2 << 8) | p1);
        self.h6 = mix_hash64((p6 << 40) | (p5 << 32) | (p4 << 24) | (p3 << 16) | (p2 << 8) | p1);
        self.h_sp13 = mix_hash64((p3 << 8) | p1 | 0xA500_0000);
        self.h_sp24 = mix_hash64((p4 << 8) | p2 | 0x5A00_0000);

        if self.w_len > 0 {
            self.h_w1 = mix_hash64(self.w_cur ^ ((self.w_len.min(31) as u64) << 48) ^ 0x1111_2222);
            self.h_w2 = mix_hash64(self.w_prev.rotate_left(17) ^ self.w_cur ^ 0x3333_4444);
        } else {
            // Вне слова: предсказываем межсловный переход по предыдущему слову и разделителю
            self.h_w1 = mix_hash64(self.w_prev ^ (p1 << 48) ^ 0x5555_6666);
            self.h_w2 = mix_hash64(self.w_prev2.rotate_left(17) ^ self.w_prev ^ (p1 << 48) ^ 0x7777_8888);
        }

        if self.record_len > 0 {
            let rl = self.record_len;
            let rec_prev = if pos >= rl { buf[pos - rl] as u64 } else { 0 };
            let rec_prev2 = if pos >= rl * 2 { buf[pos - rl * 2] as u64 } else { 0 };
            let rec_col = (pos % rl) as u64;
            self.h_col = mix_hash64((rec_prev2 << 24) | (rec_prev << 16) | (rec_col << 8) | p1 | 0xD400_0000);
        } else {
            let col_b = if self.line_col < 16 {
                self.line_col as u64
            } else {
                (16 + ((self.line_col - 16) >> 3)).min(31) as u64
            };
            self.h_col = mix_hash64(((self.tag_state as u64) << 16) | (col_b << 8) | p1 | 0xC300_0000);
        }

        let o2_idx = ((self.prev2 as usize) << 8) | (self.prev1 as usize);
        self.icm_byte = self.icm2_last[o2_idx] as usize;

        // Старший полубайт (bpos == 0): выбираем слоты 1 раз на 4 бита
        self.o2.select_nibble(self.h2);
        self.o3.select_nibble(self.h3);
        self.o4.select_nibble(self.h4);
        self.o5.select_nibble(self.h5);
        self.o6.select_nibble(self.h6);
        self.sp13.select_nibble(self.h_sp13);
        self.sp24.select_nibble(self.h_sp24);
        self.word1.select_nibble(self.h_w1);
        self.word2.select_nibble(self.h_w2);
        self.col_tag.select_nibble(self.h_col);
    }

    #[inline(always)]
    fn on_nibble_mid(&mut self, hi_nibble: u8) {
        let salt = ((hi_nibble as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.o2.select_nibble(self.h2 ^ salt);
        self.o3.select_nibble(self.h3 ^ salt);
        self.o4.select_nibble(self.h4 ^ salt);
        self.o5.select_nibble(self.h5 ^ salt);
        self.o6.select_nibble(self.h6 ^ salt);
        self.sp13.select_nibble(self.h_sp13 ^ salt);
        self.sp24.select_nibble(self.h_sp24 ^ salt);
        self.word1.select_nibble(self.h_w1 ^ salt);
        self.word2.select_nibble(self.h_w2 ^ salt);
        self.col_tag.select_nibble(self.h_col ^ salt);
    }

    #[inline(always)]
    fn on_byte_end(&mut self, b: u8) {
        // Обновляем ICM-2: запоминаем фактический байт после (prev2, prev1)
        let o2_idx = ((self.prev2 as usize) << 8) | (self.prev1 as usize);
        self.icm2_last[o2_idx] = b;

        self.prev6 = self.prev5;
        self.prev5 = self.prev4;
        self.prev4 = self.prev3;
        self.prev3 = self.prev2;
        self.prev2 = self.prev1;
        self.prev1 = b;

        if b.is_ascii_alphabetic() {
            let lc = b.to_ascii_lowercase() as u64;
            self.w_cur = self.w_cur.wrapping_mul(131).wrapping_add(lc);
            self.w_len += 1;
        } else if self.w_len > 0 {
            self.w_prev2 = self.w_prev;
            self.w_prev = self.w_cur;
            self.w_cur = 0;
            self.w_len = 0;
        }

        if b == b'\n' {
            self.line_col = 0;
        } else {
            self.line_col = self.line_col.saturating_add(1);
        }

        match b {
            b'<' => self.tag_state = 1,
            b'>' => {
                if self.tag_state == 1 {
                    self.tag_state = 0;
                }
            }
            b'[' => {
                if self.prev2 == b'[' {
                    self.tag_state = 2;
                }
            }
            b']' => {
                if self.tag_state == 2 {
                    self.tag_state = 0;
                }
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn predict_bit(
        &mut self,
        lut: &LogLut,
        bpos: usize,
        c0: usize,
        nibble_idx: usize,
    ) -> BitPredState {
        let ps = [
            self.o0.predict(c0),
            self.o1.predict(((self.prev1 as usize) << 8) | c0),
            self.o2.predict(nibble_idx),
            self.o3.predict(nibble_idx),
            self.o4.predict(nibble_idx),
            self.o5.predict(nibble_idx),
            self.o6.predict(nibble_idx),
            self.sp13.predict(nibble_idx),
            self.sp24.predict(nibble_idx),
            self.word1.predict(nibble_idx),
            self.word2.predict(nibble_idx),
            self.icm2.predict((self.icm_byte << 8) | c0),
            self.col_tag.predict(nibble_idx),
            self.matcher.predict(bpos),
        ];

        let mut xs = [0i32; N_MODELS];
        for i in 0..N_MODELS {
            xs[i] = lut.stretch(ps[i]);
        }

        let pcls = cm_ch_class(self.prev1);
        let mlb = self.matcher.len_bucket();
        let ma_ctx = ((mlb << 5) | (pcls << 3) | bpos) & 255;
        let mb_ctx = c0 & 255;
        let mc_ctx = ((((self.prev1 >> 3) as usize) << 3) | bpos) & 255;

        let pa = self.mix_a[ma_ctx].predict(lut, &xs);
        let pb = self.mix_b[mb_ctx].predict(lut, &xs);
        let pc = self.mix_c[mc_ctx].predict(lut, &xs);

        let meta_ctx = ((mlb << 4) | (pcls << 2) | (bpos >> 1)) & 63;
        let (p_meta, mxs) = self.mix_meta[meta_ctx].predict(lut, [pa, pb, pc]);

        let s1_ctx = ((pcls << 8) | (c0 & 255)) & 1023;
        let (p_s1, i1, f1) = self.sse1[s1_ctx].refine(lut, p_meta);
        let p1 = (((p_meta as u32) + (p_s1 as u32) * 3) >> 2).clamp(1, 4095) as u16;

        let s2_ctx = (((self.prev1 as usize) << 4) | (nibble_idx & 15)) & 4095;
        let (p_s2, i2, f2) = self.sse2[s2_ctx].refine(lut, p1);
        let p_final = (((p1 as u32) + (p_s2 as u32) * 3) >> 2).clamp(1, 4095) as u16;

        BitPredState {
            p_final,
            ma_ctx,
            mb_ctx,
            mc_ctx,
            meta_ctx,
            pa,
            pb,
            pc,
            p_meta,
            xs,
            mxs,
            s1_ctx,
            s2_ctx,
            i1,
            f1,
            i2,
            f2,
        }
    }

    #[inline(always)]
    fn update_bit(&mut self, bpos: usize, bit: bool, st: &BitPredState) {
        self.o0.update(bit);
        self.o1.update(bit);
        self.o2.update(bit);
        self.o3.update(bit);
        self.o4.update(bit);
        self.o5.update(bit);
        self.o6.update(bit);
        self.sp13.update(bit);
        self.sp24.update(bit);
        self.word1.update(bit);
        self.word2.update(bit);
        self.icm2.update(bit);
        self.col_tag.update(bit);
        self.matcher.update(bpos, bit);

        self.mix_a[st.ma_ctx].update(bit, st.pa, &st.xs);
        self.mix_b[st.mb_ctx].update(bit, st.pb, &st.xs);
        self.mix_c[st.mc_ctx].update(bit, st.pc, &st.xs);
        self.mix_meta[st.meta_ctx].update(bit, st.p_meta, st.mxs);

        self.sse1[st.s1_ctx].update(bit, st.i1, st.f1);
        self.sse2[st.s2_ctx].update(bit, st.i2, st.f2);
    }
}

#[inline(always)]
fn cm_ch_class(b: u8) -> usize {
    match b {
        b'a'..=b'z' => 0,
        b'A'..=b'Z' => 1,
        b' ' | b'\n' | b'\r' | b'\t' => 2,
        _ => 3,
    }
}

/// Быстрый автодетект фиксированной длины записи `L` (`4..=255` + `256/512/1024`) для бинарных таблиц.
/// Кодировка: `0` = текст (`col_tag`), `1` = 256, `2` = 512, `3` = 1024, `4..=255` = `L`.
/// Для текстов (ASCII и UTF-8 >= 80%) всегда возвращает `0`.
fn detect_record_len_v2(data: &[u8]) -> u8 {
    let n = data.len().min(49_152);
    if n < 2048 {
        return 0;
    }
    let mut text_bytes = 0usize;
    let mut i = 0usize;
    while i < n {
        let b = data[i];
        if (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\r' || b == b'\t' {
            text_bytes += 1;
            i += 1;
        } else if (b & 0xE0) == 0xC0 && i + 1 < n && (data[i + 1] & 0xC0) == 0x80 && b >= 0xC2 {
            text_bytes += 2;
            i += 2;
        } else if (b & 0xF0) == 0xE0
            && i + 2 < n
            && (data[i + 1] & 0xC0) == 0x80
            && (data[i + 2] & 0xC0) == 0x80
        {
            text_bytes += 3;
            i += 3;
        } else if (b & 0xF8) == 0xF0
            && i + 3 < n
            && b <= 0xF4
            && (data[i + 1] & 0xC0) == 0x80
            && (data[i + 2] & 0xC0) == 0x80
            && (data[i + 3] & 0xC0) == 0x80
        {
            text_bytes += 4;
            i += 4;
        } else {
            i += 1;
        }
    }
    if text_bytes * 100 >= n * 80 {
        return 0;
    }
    const WIDE_LENS: [usize; 3] = [256, 512, 1024];
    let mut scores = [0u32; 256];
    let mut wide_scores = [0u32; 3];
    let mut non_const = 0usize;
    let mut non_const_wide = 0usize;
    let start_i = 256usize.min(n);
    for i in start_i..n {
        let b = data[i];
        if b == 0 || b == data[i - 1] {
            continue;
        }
        non_const += 1;
        for l in 4..=128usize {
            if data[i - l] == b {
                scores[l] += 1;
            }
        }
        if (non_const & 1) == 0 {
            non_const_wide += 1;
            for l in 129..=255usize {
                if data[i - l] == b {
                    scores[l] += 2;
                }
            }
            for (wi, &wl) in WIDE_LENS.iter().enumerate() {
                if i >= wl && data[i - wl] == b {
                    wide_scores[wi] += 2;
                }
            }
        }
    }
    if non_const < 1024 {
        return 0;
    }
    let mut best_code = 0u8;
    let mut best_s = 0u32;
    let mut total_score = 0u64;
    let mut num_tested = 0u64;
    for l in 4..=255usize {
        let s = scores[l];
        total_score += s as u64;
        num_tested += 1;
        if s > best_s {
            best_s = s;
            best_code = l as u8;
        }
    }
    if non_const_wide >= 512 {
        for (wi, &wl) in WIDE_LENS.iter().enumerate() {
            if n >= wl * 4 {
                let s = wide_scores[wi];
                total_score += s as u64;
                num_tested += 1;
                if s > best_s {
                    best_s = s;
                    best_code = (wi + 1) as u8;
                }
            }
        }
    }
    let avg = (total_score / num_tested.max(1)).max(1);
    if (best_s as u64) * 10 >= avg * 24 && (best_s as usize) * 100 >= non_const * 12 {
        // Если пик пришёлся на кратную гармонику (напр. 8*28 = 224 или 4*256 = 1024),
        // сводим к наименьшему фундаментальному делителю >= 4 с близким пиком (>= 80%).
        let best_len = decode_record_len_v2(best_code);
        for d in 4..best_len.min(256) {
            if best_len % d == 0 && (scores[d] as u64) * 100 >= (best_s as u64) * 80 {
                return d as u8;
            }
        }
        for (wi, &wl) in WIDE_LENS.iter().enumerate() {
            if wl < best_len && best_len % wl == 0 && (wide_scores[wi] as u64) * 100 >= (best_s as u64) * 80 {
                return (wi + 1) as u8;
            }
        }
        best_code
    } else {
        0
    }
}

#[inline(always)]
fn decode_record_len_v2(code: u8) -> usize {
    match code {
        0 => 0,
        1 => 256,
        2 => 512,
        3 => 1024,
        v => v as usize,
    }
}

#[inline(always)]
fn apply_cm_prefilter(buf: &mut [u8], pref: u8, encode: bool) {
    match pref {
        CM_PREF_X64 => x64_filter_pass(buf, encode),
        CM_PREF_ARM64 => arm64_filter_pass(buf, encode),
        _ => {}
    }
}

#[derive(Clone, Copy)]
struct MatchBucket2 {
    pos: [u32; 2],
    tag: [u8; 2],
}

#[derive(Clone, Copy)]
struct MatchBucket4 {
    pos: [u32; 4],
    tag: [u8; 4],
}

impl MatchBucket2 {
    const EMPTY: Self = Self {
        pos: [u32::MAX; 2],
        tag: [0; 2],
    };
}

impl MatchBucket4 {
    const EMPTY: Self = Self {
        pos: [u32::MAX; 4],
        tag: [0; 4],
    };
}

#[inline(always)]
fn hash4_raw(buf: &[u8], pos: usize) -> u64 {
    let v = u32::from_le_bytes([buf[pos - 4], buf[pos - 3], buf[pos - 2], buf[pos - 1]]) as u64;
    v.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline(always)]
fn hash6_raw(buf: &[u8], pos: usize) -> u64 {
    let lo = u32::from_le_bytes([buf[pos - 6], buf[pos - 5], buf[pos - 4], buf[pos - 3]]) as u64;
    let hi = u16::from_le_bytes([buf[pos - 2], buf[pos - 1]]) as u64;
    (lo | (hi << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline(always)]
fn hash8_raw(buf: &[u8], pos: usize) -> u64 {
    let v = u64::from_le_bytes([
        buf[pos - 8], buf[pos - 7], buf[pos - 6], buf[pos - 5],
        buf[pos - 4], buf[pos - 3], buf[pos - 2], buf[pos - 1],
    ]);
    v.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline(always)]
fn hash12_raw(buf: &[u8], pos: usize) -> u64 {
    let lo = u64::from_le_bytes([
        buf[pos - 12], buf[pos - 11], buf[pos - 10], buf[pos - 9],
        buf[pos - 8], buf[pos - 7], buf[pos - 6], buf[pos - 5],
    ]);
    let hi = u32::from_le_bytes([buf[pos - 4], buf[pos - 3], buf[pos - 2], buf[pos - 1]]) as u64;
    let h = lo.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ hi.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 29)
}

/// 4-way ассоциативная LZ77 Match-Model (v3) с 8-битными тегами (отсекают 99.6% ложных чтений из `buf`):
/// 2-way `head4`, 4-way `head6`/`head8`, 2-way `head12`, обратное продление до 48 байт и апгрейд короткого матча.
struct MatchModelV3 {
    head4: Vec<MatchBucket2>,
    head6: Vec<MatchBucket4>,
    head8: Vec<MatchBucket4>,
    head12: Vec<MatchBucket2>,
    mask4: usize,
    mask6: usize,
    mask8: usize,
    mask12: usize,
    match_pos: usize,
    match_len: usize,
    expected_byte: u8,
    prob_map: [u32; 128],
    last_pm_idx: usize,
}

impl MatchModelV3 {
    fn new(bits4: u32, bits6: u32, bits8: u32, bits12: u32) -> Self {
        let s4 = 1usize << bits4;
        let s6 = 1usize << bits6;
        let s8 = 1usize << bits8;
        let s12 = 1usize << bits12;
        let mut prob_map = [0u32; 128];
        for l in 0..16usize {
            let p12 = if l == 0 {
                2048u32
            } else {
                let d = (l as u32) * 3;
                (4096 - 4096 / (d * 2 + 4)).clamp(2400, 4084)
            };
            let p16 = p12 << 4;
            for bp in 0..8usize {
                prob_map[(l << 3) | bp] = (p16 << 10) | 4;
            }
        }
        Self {
            head4: vec![MatchBucket2::EMPTY; s4],
            head6: vec![MatchBucket4::EMPTY; s6],
            head8: vec![MatchBucket4::EMPTY; s8],
            head12: vec![MatchBucket2::EMPTY; s12],
            mask4: s4 - 1,
            mask6: s6 - 1,
            mask8: s8 - 1,
            mask12: s12 - 1,
            match_pos: 0,
            match_len: 0,
            expected_byte: 0,
            prob_map,
            last_pm_idx: 0,
        }
    }

    #[inline(always)]
    fn back_match_len(buf: &[u8], cand: usize, pos: usize, min_len: usize) -> usize {
        if cand == u32::MAX as usize || cand < min_len || cand >= pos {
            return 0;
        }
        unsafe {
            let bp = buf.as_ptr();
            let ok = match min_len {
                4 => {
                    core::ptr::read_unaligned(bp.add(cand - 4) as *const u32)
                        == core::ptr::read_unaligned(bp.add(pos - 4) as *const u32)
                }
                6 => {
                    core::ptr::read_unaligned(bp.add(cand - 6) as *const u32)
                        == core::ptr::read_unaligned(bp.add(pos - 6) as *const u32)
                        && core::ptr::read_unaligned(bp.add(cand - 2) as *const u16)
                            == core::ptr::read_unaligned(bp.add(pos - 2) as *const u16)
                }
                8 => {
                    core::ptr::read_unaligned(bp.add(cand - 8) as *const u64)
                        == core::ptr::read_unaligned(bp.add(pos - 8) as *const u64)
                }
                _ => {
                    core::ptr::read_unaligned(bp.add(cand - 12) as *const u64)
                        == core::ptr::read_unaligned(bp.add(pos - 12) as *const u64)
                        && core::ptr::read_unaligned(bp.add(cand - 4) as *const u32)
                            == core::ptr::read_unaligned(bp.add(pos - 4) as *const u32)
                }
            };
            if !ok {
                return 0;
            }
            let max_ext = cand.min(48);
            let mut len = min_len;
            while len < max_ext && *bp.add(cand - len - 1) == *bp.add(pos - len - 1) {
                len += 1;
            }
            len
        }
    }

    #[inline(always)]
    fn prefetch_hashes(&self, buf: &[u8], pos: usize) -> (u64, u64, u64, u64) {
        if pos < 12 {
            return (0, 0, 0, 0);
        }
        let r4 = hash4_raw(buf, pos);
        let r6 = hash6_raw(buf, pos);
        let r8 = hash8_raw(buf, pos);
        let r12 = hash12_raw(buf, pos);
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let h4 = ((r4 >> 32) as usize) & self.mask4;
            let h6 = ((r6 >> 32) as usize) & self.mask6;
            let h8 = ((r8 >> 32) as usize) & self.mask8;
            let h12 = ((r12 >> 24) as usize) & self.mask12;
            core::arch::x86_64::_mm_prefetch(self.head4.as_ptr().add(h4) as *const i8, core::arch::x86_64::_MM_HINT_T0);
            core::arch::x86_64::_mm_prefetch(self.head6.as_ptr().add(h6) as *const i8, core::arch::x86_64::_MM_HINT_T0);
            core::arch::x86_64::_mm_prefetch(self.head8.as_ptr().add(h8) as *const i8, core::arch::x86_64::_MM_HINT_T0);
            core::arch::x86_64::_mm_prefetch(self.head12.as_ptr().add(h12) as *const i8, core::arch::x86_64::_MM_HINT_T0);
        }
        (r4, r6, r8, r12)
    }

    #[inline(always)]
    fn on_byte_with_hashes(&mut self, buf: &[u8], pos: usize, hashes: (u64, u64, u64, u64)) {
        if pos < 12 {
            self.match_len = 0;
            return;
        }
        let (r4, r6, r8, r12) = hashes;
        let h4 = ((r4 >> 32) as usize) & self.mask4;
        let h6 = ((r6 >> 32) as usize) & self.mask6;
        let h8 = ((r8 >> 32) as usize) & self.mask8;
        let h12 = ((r12 >> 24) as usize) & self.mask12;
        let t4 = ((r4 >> 56) as u8) | 1;
        let t6 = ((r6 >> 56) as u8) | 1;
        let t8 = ((r8 >> 56) as u8) | 1;
        let t12 = ((r12 >> 56) as u8) | 1;

        if self.match_len > 0 {
            self.match_pos += 1;
            if self.match_pos < pos {
                self.expected_byte = unsafe { *buf.get_unchecked(self.match_pos) };
                if self.match_len < 255 {
                    self.match_len += 1;
                }
            } else {
                self.match_len = 0;
            }
        }

        if self.match_len < 12 {
            let mut best_pos = self.match_pos;
            let mut best_len = self.match_len;
            let b12 = unsafe { *self.head12.get_unchecked(h12) };
            for k in 0..2 {
                if b12.tag[k] == t12 {
                    let l = Self::back_match_len(buf, b12.pos[k] as usize, pos, 12);
                    if l > best_len {
                        best_len = l;
                        best_pos = b12.pos[k] as usize;
                    }
                }
            }
            if best_len < 12 {
                let b8 = unsafe { *self.head8.get_unchecked(h8) };
                for k in 0..4 {
                    if b8.tag[k] == t8 {
                        let l = Self::back_match_len(buf, b8.pos[k] as usize, pos, 8);
                        if l > best_len {
                            best_len = l;
                            best_pos = b8.pos[k] as usize;
                        }
                    }
                }
            }
            if best_len == 0 {
                let b6 = unsafe { *self.head6.get_unchecked(h6) };
                for k in 0..4 {
                    if b6.tag[k] == t6 {
                        let l = Self::back_match_len(buf, b6.pos[k] as usize, pos, 6);
                        if l > best_len {
                            best_len = l;
                            best_pos = b6.pos[k] as usize;
                        }
                    }
                }
            }
            if best_len == 0 {
                let b4 = unsafe { *self.head4.get_unchecked(h4) };
                for k in 0..2 {
                    if b4.tag[k] == t4 {
                        let l = Self::back_match_len(buf, b4.pos[k] as usize, pos, 4);
                        if l > best_len {
                            best_len = l;
                            best_pos = b4.pos[k] as usize;
                        }
                    }
                }
            }
            if best_len > self.match_len {
                self.match_pos = best_pos;
                self.match_len = best_len;
                self.expected_byte = unsafe { *buf.get_unchecked(best_pos) };
            }
        }

        let p32 = pos as u32;
        unsafe {
            let s4 = self.head4.get_unchecked_mut(h4);
            s4.pos = [p32, s4.pos[0]];
            s4.tag = [t4, s4.tag[0]];

            let s6 = self.head6.get_unchecked_mut(h6);
            s6.pos = [p32, s6.pos[0], s6.pos[1], s6.pos[2]];
            s6.tag = [t6, s6.tag[0], s6.tag[1], s6.tag[2]];

            let s8 = self.head8.get_unchecked_mut(h8);
            s8.pos = [p32, s8.pos[0], s8.pos[1], s8.pos[2]];
            s8.tag = [t8, s8.tag[0], s8.tag[1], s8.tag[2]];

            let s12 = self.head12.get_unchecked_mut(h12);
            s12.pos = [p32, s12.pos[0]];
            s12.tag = [t12, s12.tag[0]];
        }
    }

    #[inline(always)]
    fn predict(&mut self, bpos: usize) -> u16 {
        let ml = self.match_len;
        if ml == 0 {
            return 2048;
        }
        let exp_bit = ((self.expected_byte >> (7 - bpos)) & 1) != 0;
        let l_idx = unsafe { *MATCH_LEN_IDX_V3.get_unchecked(ml.min(255)) as usize };
        let pm_idx = (l_idx << 3) | bpos;
        self.last_pm_idx = pm_idx;
        let p = ((unsafe { *self.prob_map.get_unchecked(pm_idx) } >> 14) as u16).clamp(2048, 4092);
        if exp_bit { p } else { 4096 - p }
    }

    #[inline(always)]
    fn update(&mut self, bpos: usize, bit: bool) {
        if self.match_len == 0 {
            return;
        }
        let exp_bit = ((self.expected_byte >> (7 - bpos)) & 1) != 0;
        let matched = bit == exp_bit;
        let idx = self.last_pm_idx;
        let v = self.prob_map[idx];
        let mut cnt = v & 1023;
        let p = v >> 10;
        let target = if matched { 65535u32 } else { 0u32 };
        let err = target as i32 - p as i32;
        let rate = STATE_RATE_LUT[(cnt as usize).min(511)];
        let new_p = (p as i32 + ((err * rate) >> 10)).clamp(32768, 65472) as u32;
        if cnt < 511 {
            cnt += 1;
        }
        self.prob_map[idx] = (new_p << 10) | cnt;
        if !matched {
            self.match_len = 0;
        }
    }

    #[inline(always)]
    fn len_bucket(&self) -> usize {
        if self.match_len == 0 {
            0
        } else if self.match_len < 8 {
            1
        } else if self.match_len < 24 {
            2
        } else {
            3
        }
    }
}

const MATCH_LEN_IDX_V3: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 1usize;
    while i < 256 {
        t[i] = if i <= 4 {
            1
        } else if i <= 6 {
            2
        } else if i <= 8 {
            3
        } else if i <= 11 {
            4
        } else if i <= 15 {
            5
        } else if i <= 20 {
            6
        } else if i <= 27 {
            7
        } else if i <= 36 {
            8
        } else if i <= 48 {
            9
        } else if i <= 64 {
            10
        } else if i <= 88 {
            11
        } else if i <= 120 {
            12
        } else if i <= 160 {
            13
        } else if i <= 210 {
            14
        } else {
            15
        };
        i += 1;
    }
    t
};

const N_MODELS_V3: usize = 24;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct LogMix24 {
    w: [i32; N_MODELS_V3],
    cnt: u16,
}

impl LogMix24 {
    const fn new() -> Self {
        Self {
            w: [
                64 << 10,  // 0: Order-0
                128 << 10, // 1: Order-1
                128 << 10, // 2: Order-2
                128 << 10, // 3: Order-3
                112 << 10, // 4: Order-4
                104 << 10, // 5: Order-5
                104 << 10, // 6: Order-6
                96 << 10,  // 7: Order-8 / Record-Delta
                80 << 10,  // 8: Order-10 / Record-Row3
                80 << 10,  // 9: Sparse (p1, p3)
                64 << 10,  // 10: Sparse (p2, p4)
                88 << 10,  // 11: Sparse (p1, p2, p4)
                72 << 10,  // 12: Sparse (p1, p4) + align
                112 << 10, // 13: Word-1
                112 << 10, // 14: Word-2
                88 << 10,  // 15: Word-3 / Record-Delta2
                80 << 10,  // 16: Word-Skip / Record-2D
                80 << 10,  // 17: Case-Insensitive Order-4 / Record-NW
                88 << 10,  // 18: XML-Tag / 32-bit Phase
                88 << 10,  // 19: Col + Tag / Record-Col
                96 << 10,  // 20: ICM-2
                88 << 10,  // 21: ICM-3
                192 << 10, // 22: MatchModelV3 (4-way + head12)
                80 << 10,  // 23: Match-Byte / Class-Bigram
            ],
            cnt: 0,
        }
    }

    #[inline(always)]
    fn shift_for_cnt(cnt: u16) -> u32 {
        7 + (cnt >= 16) as u32 + (cnt >= 64) as u32 + (cnt >= 512) as u32
    }

    #[inline(always)]
    fn predict(&self, lut: &LogLut, xs: &[i32; N_MODELS_V3]) -> u16 {
        let mut acc = 0i64;
        for i in 0..N_MODELS_V3 {
            acc += (self.w[i] as i64) * (xs[i] as i64);
        }
        lut.squash((acc >> 20) as i32)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool, p_mix: u16, xs: &[i32; N_MODELS_V3]) {
        let err = ((bit as i32) << 12) - (p_mix as i32);
        let sh = Self::shift_for_cnt(self.cnt);
        self.cnt = self.cnt.saturating_add(1);
        for i in 0..N_MODELS_V3 {
            self.w[i] = (self.w[i] + ((err * xs[i]) >> sh)).clamp(-512 << 10, 2048 << 10);
        }
    }

    /// Бит-точная 4-way AVX2-версия `LogMix24::predict`: загружает `xs` и его сдвиги один раз на все 4 миксера.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn predict4_avx2(
        ma: &Self,
        mb: &Self,
        mc: &Self,
        md: &Self,
        lut: &LogLut,
        xs: &[i32; N_MODELS_V3],
    ) -> (u16, u16, u16, u16) {
        use core::arch::x86_64::*;
        let xp = xs.as_ptr() as *const __m256i;
        let x0 = _mm256_loadu_si256(xp);
        let x1 = _mm256_loadu_si256(xp.add(1));
        let x2 = _mm256_loadu_si256(xp.add(2));
        let x0_hi = _mm256_srli_epi64::<32>(x0);
        let x1_hi = _mm256_srli_epi64::<32>(x1);
        let x2_hi = _mm256_srli_epi64::<32>(x2);

        macro_rules! dot_one {
            ($m:expr) => {{
                let wp = $m.w.as_ptr() as *const __m256i;
                let w0 = _mm256_load_si256(wp);
                let w1 = _mm256_load_si256(wp.add(1));
                let w2 = _mm256_load_si256(wp.add(2));
                let p0 = _mm256_add_epi64(
                    _mm256_mul_epi32(w0, x0),
                    _mm256_mul_epi32(_mm256_srli_epi64::<32>(w0), x0_hi),
                );
                let p1 = _mm256_add_epi64(
                    _mm256_mul_epi32(w1, x1),
                    _mm256_mul_epi32(_mm256_srli_epi64::<32>(w1), x1_hi),
                );
                let p2 = _mm256_add_epi64(
                    _mm256_mul_epi32(w2, x2),
                    _mm256_mul_epi32(_mm256_srli_epi64::<32>(w2), x2_hi),
                );
                let s = _mm256_add_epi64(_mm256_add_epi64(p0, p1), p2);
                let lo = _mm256_castsi256_si128(s);
                let hi = _mm256_extracti128_si256::<1>(s);
                let s2 = _mm_add_epi64(lo, hi);
                let acc = _mm_cvtsi128_si64(s2) + _mm_cvtsi128_si64(_mm_unpackhi_epi64(s2, s2));
                lut.squash((acc >> 20) as i32)
            }};
        }

        (dot_one!(ma), dot_one!(mb), dot_one!(mc), dot_one!(md))
    }

    /// Бит-точная 4-way AVX2-версия `LogMix24::update`: загружает `xs`, `min_v`, `max_v` один раз на все 4 миксера.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn update4_avx2(
        ma: &mut Self,
        mb: &mut Self,
        mc: &mut Self,
        md: &mut Self,
        bit: bool,
        pa: u16,
        pb: u16,
        pc: u16,
        pd: u16,
        xs: &[i32; N_MODELS_V3],
    ) {
        use core::arch::x86_64::*;
        let b12 = (bit as i32) << 12;
        let xp = xs.as_ptr() as *const __m256i;
        let x0 = _mm256_loadu_si256(xp);
        let x1 = _mm256_loadu_si256(xp.add(1));
        let x2 = _mm256_loadu_si256(xp.add(2));
        let min_v = _mm256_set1_epi32(-512 << 10);
        let max_v = _mm256_set1_epi32(2048 << 10);

        macro_rules! upd_one {
            ($m:expr, $p:expr) => {{
                let err_v = _mm256_set1_epi32(b12 - ($p as i32));
                let sh_v = _mm_cvtsi32_si128(Self::shift_for_cnt($m.cnt) as i32);
                $m.cnt = $m.cnt.saturating_add(1);
                let wp = $m.w.as_mut_ptr() as *mut __m256i;
                let d0 = _mm256_sra_epi32(_mm256_mullo_epi32(err_v, x0), sh_v);
                let d1 = _mm256_sra_epi32(_mm256_mullo_epi32(err_v, x1), sh_v);
                let d2 = _mm256_sra_epi32(_mm256_mullo_epi32(err_v, x2), sh_v);
                let w0 = _mm256_load_si256(wp);
                let w1 = _mm256_load_si256(wp.add(1));
                let w2 = _mm256_load_si256(wp.add(2));
                _mm256_store_si256(wp, _mm256_max_epi32(min_v, _mm256_min_epi32(max_v, _mm256_add_epi32(w0, d0))));
                _mm256_store_si256(wp.add(1), _mm256_max_epi32(min_v, _mm256_min_epi32(max_v, _mm256_add_epi32(w1, d1))));
                _mm256_store_si256(wp.add(2), _mm256_max_epi32(min_v, _mm256_min_epi32(max_v, _mm256_add_epi32(w2, d2))));
            }};
        }

        upd_one!(ma, pa);
        upd_one!(mb, pb);
        upd_one!(mc, pc);
        upd_one!(md, pd);
    }
}

/// 4-входовой мета-миксер Q20 с адаптивным шагом (2-й слой: объединяет `mix_a..mix_d`).
#[derive(Clone, Copy)]
struct LogMix4 {
    w: [i32; 4],
    cnt: u16,
}

impl LogMix4 {
    const fn new() -> Self {
        Self {
            w: [256 << 10, 256 << 10, 256 << 10, 256 << 10],
            cnt: 0,
        }
    }

    #[inline(always)]
    fn predict(&self, lut: &LogLut, ps: [u16; 4]) -> (u16, [i32; 4]) {
        let xs = [
            lut.stretch(ps[0]),
            lut.stretch(ps[1]),
            lut.stretch(ps[2]),
            lut.stretch(ps[3]),
        ];
        let acc = (self.w[0] as i64) * (xs[0] as i64)
            + (self.w[1] as i64) * (xs[1] as i64)
            + (self.w[2] as i64) * (xs[2] as i64)
            + (self.w[3] as i64) * (xs[3] as i64);
        (lut.squash((acc >> 20) as i32), xs)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool, p_mix: u16, xs: [i32; 4]) {
        let err = ((bit as i32) << 12) - (p_mix as i32);
        let sh = if self.cnt < 32 { 9 } else { 10 };
        self.cnt = self.cnt.saturating_add(1);
        for i in 0..4 {
            self.w[i] = (self.w[i] + ((err * xs[i]) >> sh)).clamp(0, 2048 << 10);
        }
    }
}

struct BitPredStateV3 {
    p_final: u16,
    ma_ctx: usize,
    mb_ctx: usize,
    mc_ctx: usize,
    md_ctx: usize,
    meta_ctx: usize,
    pa: u16,
    pb: u16,
    pc: u16,
    pd: u16,
    p_meta: u16,
    xs: [i32; N_MODELS_V3],
    mxs: [i32; 4],
    s1_ctx: usize,
    s2_ctx: usize,
    s3_ctx: usize,
    i1: usize,
    f1: u32,
    i2: usize,
    f2: u32,
    i3: usize,
    f3: u32,
}

#[inline(always)]
fn is_word_byte_v2(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || (b >= 0x80 && b < 0xFE)
}

#[inline(always)]
fn is_xml_tag_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b':'
}

/// Движок Context Mixing v3 (`NS-CM v3`, 24 ортогональные модели, 4×LogMix24 → LogMix4, 3-stage SSE).
struct CmEngineV3 {
    o0: DirectContextMap,
    o1: DirectContextMap,
    o2: NibbleContextMap,
    o3: NibbleContextMap,
    o4: NibbleContextMap,
    o5: NibbleContextMap,
    o6: NibbleContextMap,
    o8_rec_d: NibbleContextMap,
    o10_rec3: NibbleContextMap,
    sp13: NibbleContextMap,
    sp24: NibbleContextMap,
    sp124: NibbleContextMap,
    sp14: NibbleContextMap,
    word1: NibbleContextMap,
    word2: NibbleContextMap,
    word3: NibbleContextMap,
    wskip_rec2d: NibbleContextMap,
    ci_recnw: NibbleContextMap,
    xml_phase: NibbleContextMap,
    col_tag: NibbleContextMap,
    icm2_last: Vec<u8>,
    icm2: DirectContextMap,
    icm3_last: Vec<u8>,
    icm3: DirectContextMap,
    matcher: MatchModelV3,
    match_ctx: DirectContextMap,

    mix_a: Vec<LogMix24>,
    mix_b: Vec<LogMix24>,
    mix_c: Vec<LogMix24>,
    mix_d: Vec<LogMix24>,
    mix_meta: Vec<LogMix4>,

    sse1: Vec<SseRow>,
    sse2: Vec<SseRow>,
    sse3: Vec<SseRow>,

    h2: u64,
    h3: u64,
    h4: u64,
    h5: u64,
    h6: u64,
    h_o8d: u64,
    h_o10: u64,
    h_sp13: u64,
    h_sp24: u64,
    h_sp124: u64,
    h_sp14: u64,
    h_w1: u64,
    h_w2: u64,
    h_w3: u64,
    h_wsk: u64,
    h_ci: u64,
    h_xml: u64,
    h_col: u64,
    icm2_byte: usize,
    icm3_idx: usize,
    icm3_byte: usize,
    cur_rec_col: usize,
    w_cur: u64,
    w_prev: u64,
    w_prev2: u64,
    w_len: usize,
    line_col: usize,
    tag_state: u8,
    in_tag_name: u8, // 0 = нет, 1 = копим имя тега <name, 2 = </name
    cur_tag_h: u64,
    cur_tag_len: u8,
    last_tag_h: u64,
    seen_xml_tags: u16,
    record_len: usize,
    prev1: u8,
    prev2: u8,
    prev3: u8,
    prev4: u8,
    prev5: u8,
    prev6: u8,
    prev7: u8,
    prev8: u8,
    prev9: u8,
    prev10: u8,
}

impl CmEngineV3 {
    fn new(mem_level: u8, record_len: usize) -> Self {
        let lut = log_lut();
        let (
            b2, b3, b4, b5, b6, bo8, bo10,
            bsp13, bsp24, bsp124, bsp14,
            bw1, bw2, bw3, bwsk, bci, bxml, bcol,
            m4, m6, m8, m12,
        ) = match mem_level {
            0 => (
                1 << 11, 1 << 12, 1 << 12, 1 << 12, 1 << 12, 1 << 11, 1 << 11,
                1 << 11, 1 << 10, 1 << 11, 1 << 10,
                1 << 12, 1 << 12, 1 << 11, 1 << 11, 1 << 11, 1 << 11, 1 << 11,
                15, 14, 14, 14,
            ),
            1 => (
                1 << 15, 1 << 16, 1 << 17, 1 << 17, 1 << 17, 1 << 16, 1 << 15,
                1 << 16, 1 << 15, 1 << 15, 1 << 15,
                1 << 17, 1 << 17, 1 << 15, 1 << 16, 1 << 15, 1 << 15, 1 << 15,
                18, 18, 18, 18,
            ),
            _ => (
                1 << 16, 1 << 17, 1 << 18, 1 << 18, 1 << 18, 1 << 17, 1 << 16,
                1 << 17, 1 << 16, 1 << 16, 1 << 16,
                1 << 18, 1 << 18, 1 << 16, 1 << 17, 1 << 16, 1 << 16, 1 << 16,
                19, 19, 19, 19,
            ),
        };
        Self {
            o0: DirectContextMap::new(256),
            o1: DirectContextMap::new(65536),
            o2: NibbleContextMap::new(b2),
            o3: NibbleContextMap::new(b3),
            o4: NibbleContextMap::new(b4),
            o5: NibbleContextMap::new(b5),
            o6: NibbleContextMap::new(b6),
            o8_rec_d: NibbleContextMap::new(bo8),
            o10_rec3: NibbleContextMap::new(bo10),
            sp13: NibbleContextMap::new(bsp13),
            sp24: NibbleContextMap::new(bsp24),
            sp124: NibbleContextMap::new(bsp124),
            sp14: NibbleContextMap::new(bsp14),
            word1: NibbleContextMap::new(bw1),
            word2: NibbleContextMap::new(bw2),
            word3: NibbleContextMap::new(bw3),
            wskip_rec2d: NibbleContextMap::new(bwsk),
            ci_recnw: NibbleContextMap::new(bci),
            xml_phase: NibbleContextMap::new(bxml),
            col_tag: NibbleContextMap::new(bcol),
            icm2_last: vec![0u8; 65536],
            icm2: DirectContextMap::new(65536),
            icm3_last: vec![0u8; 262_144],
            icm3: DirectContextMap::new(65536),
            matcher: MatchModelV3::new(m4, m6, m8, m12),
            match_ctx: DirectContextMap::new(65536),
            mix_a: vec![LogMix24::new(); 256],
            mix_b: vec![LogMix24::new(); 256],
            mix_c: vec![LogMix24::new(); 256],
            mix_d: vec![LogMix24::new(); 256],
            mix_meta: vec![LogMix4::new(); 64],
            sse1: vec![SseRow::new(lut); 1024],
            sse2: vec![SseRow::new(lut); 4096],
            sse3: vec![SseRow::new(lut); 1024],
            h2: 0,
            h3: 0,
            h4: 0,
            h5: 0,
            h6: 0,
            h_o8d: 0,
            h_o10: 0,
            h_sp13: 0,
            h_sp24: 0,
            h_sp124: 0,
            h_sp14: 0,
            h_w1: 0,
            h_w2: 0,
            h_w3: 0,
            h_wsk: 0,
            h_ci: 0,
            h_xml: 0,
            h_col: 0,
            icm2_byte: 0,
            icm3_idx: 0,
            icm3_byte: 0,
            cur_rec_col: 0,
            w_cur: 0,
            w_prev: 0,
            w_prev2: 0,
            w_len: 0,
            line_col: 0,
            tag_state: 0,
            in_tag_name: 0,
            cur_tag_h: 0,
            cur_tag_len: 0,
            last_tag_h: 0,
            seen_xml_tags: 0,
            record_len,
            prev1: 0,
            prev2: 0,
            prev3: 0,
            prev4: 0,
            prev5: 0,
            prev6: 0,
            prev7: 0,
            prev8: 0,
            prev9: 0,
            prev10: 0,
        }
    }

    #[inline(always)]
    fn on_byte_start(&mut self, buf: &[u8], pos: usize) {
        let m_hashes = self.matcher.prefetch_hashes(buf, pos);

        let p1 = self.prev1 as u64;
        let p2 = self.prev2 as u64;
        let p3 = self.prev3 as u64;
        let p4 = self.prev4 as u64;
        let p5 = self.prev5 as u64;
        let p6 = self.prev6 as u64;
        let p7 = self.prev7 as u64;
        let p8 = self.prev8 as u64;
        let p9 = self.prev9 as u64;
        let p10 = self.prev10 as u64;

        self.h2 = mix_hash64((p2 << 8) | p1);
        self.h3 = mix_hash64((p3 << 16) | (p2 << 8) | p1);
        self.h4 = mix_hash64((p4 << 24) | (p3 << 16) | (p2 << 8) | p1);
        self.h5 = mix_hash64((p5 << 32) | (p4 << 24) | (p3 << 16) | (p2 << 8) | p1);
        self.h6 = mix_hash64((p6 << 40) | (p5 << 32) | (p4 << 24) | (p3 << 16) | (p2 << 8) | p1);
        self.h_sp13 = mix_hash64((p3 << 8) | p1 | 0xA500_0000);
        self.h_sp24 = mix_hash64((p4 << 8) | p2 | 0x5A00_0000);
        self.h_sp124 = mix_hash64((p4 << 16) | (p2 << 8) | p1 | 0x3C00_0000);
        let pos4 = (pos & 3) as u64;
        self.h_sp14 = mix_hash64((pos4 << 24) | (p4 << 8) | p1 | 0x6900_0000);

        if self.w_len > 0 {
            self.h_w1 = mix_hash64(self.w_cur ^ ((self.w_len.min(31) as u64) << 48) ^ 0x1111_2222);
            self.h_w2 = mix_hash64(self.w_prev.rotate_left(17) ^ self.w_cur ^ 0x3333_4444);
        } else {
            self.h_w1 = mix_hash64(self.w_prev ^ (p1 << 48) ^ 0x5555_6666);
            self.h_w2 = mix_hash64(self.w_prev2.rotate_left(17) ^ self.w_prev ^ (p1 << 48) ^ 0x7777_8888);
        }

        if self.record_len > 0 {
            let rl = self.record_len;
            let rec_col = pos % rl;
            self.cur_rec_col = rec_col;
            let rc64 = rec_col as u64;
            let rec_prev = if pos >= rl { buf[pos - rl] as u64 } else { 0 };
            let rec_prev2 = if pos >= rl * 2 { buf[pos - rl * 2] as u64 } else { 0 };
            let rec_prev3 = if pos >= rl * 3 { buf[pos - rl * 3] as u64 } else { 0 };
            let rec_p1_prev = if pos > rl { buf[pos - rl - 1] } else { 0 };
            let rec_prev_next = if pos >= rl { buf[pos - rl + 1] as u64 } else { 0 };
            let delta_col = self.prev1.wrapping_sub(rec_p1_prev) as u64;
            let delta_row = (rec_prev as u8).wrapping_sub(rec_prev2 as u8) as u64;

            self.h_col = mix_hash64((rec_prev2 << 24) | (rec_prev << 16) | (rc64 << 8) | p1 | 0xD400_0000);
            self.h_o8d = mix_hash64((rc64 << 24) | (delta_col << 16) | (rec_prev << 8) | p1 | 0xE200_0000);
            self.h_o10 = mix_hash64((rec_prev3 << 24) | (rec_prev2 << 16) | (rec_prev << 8) | rc64 | 0x2400_0000);
            self.h_wsk = mix_hash64((rc64 << 24) | (rec_prev_next << 16) | (rec_prev << 8) | p1 | 0xF300_0000);
            self.h_w3 = mix_hash64((rc64 << 24) | (delta_row << 16) | (delta_col << 8) | rec_prev | 0x4800_0000);
            self.h_ci = mix_hash64((rc64 << 24) | ((rec_p1_prev as u64) << 16) | (rec_prev << 8) | p1 | 0x5100_0000);
            self.h_xml = mix_hash64((rc64 << 24) | (p2 << 16) | (p1 << 8) | rec_prev2 | 0x6200_0000);
        } else {
            self.cur_rec_col = 0;
            let col_b = if self.line_col < 16 {
                self.line_col as u64
            } else {
                (16 + ((self.line_col - 16) >> 3)).min(31) as u64
            };
            self.h_col = mix_hash64(((self.tag_state as u64) << 16) | (col_b << 8) | p1 | 0xC300_0000);
            let o8_raw = (p8 << 56) | (p7 << 48) | (p6 << 40) | (p5 << 32) | (p4 << 24) | (p3 << 16) | (p2 << 8) | p1;
            self.h_o8d = mix_hash64(o8_raw ^ 0xE1E1_55AA_3C3C_6969);
            self.h_o10 = mix_hash64(o8_raw ^ ((p10 << 8) | p9).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            self.h_wsk = if self.w_len > 0 {
                mix_hash64(self.w_prev2.rotate_left(23) ^ self.w_cur ^ 0x9999_AAAA)
            } else {
                mix_hash64(self.w_prev2.rotate_left(23) ^ (p1 << 48) ^ 0xBBBB_CCCC)
            };
            self.h_w3 = if self.w_len > 0 {
                mix_hash64(self.w_prev2.rotate_left(31) ^ self.w_prev.rotate_left(13) ^ self.w_cur ^ 0x1357_2468)
            } else {
                mix_hash64(self.w_prev2.rotate_left(31) ^ self.w_prev.rotate_left(13) ^ (p1 << 48) ^ 0x2468_1357)
            };
            // Case-insensitive Order-4 (объединяет "The "/"the " в прозе/коде)
            let ci4 = ((p4 | 0x20) << 24) | ((p3 | 0x20) << 16) | ((p2 | 0x20) << 8) | (p1 | 0x20);
            self.h_ci = mix_hash64(ci4 ^ 0x7171_8282);
            // XML/SGML-тег (для xml, webster, enwik8) или 32-bit фазовый контекст (для бинарников mozilla/ooffice)
            self.h_xml = if self.seen_xml_tags >= 8 {
                mix_hash64(self.last_tag_h ^ ((self.tag_state as u64) << 40) ^ (p2 << 8) ^ p1)
            } else {
                mix_hash64((pos4 << 32) | (p4 << 16) | (p2 << 8) | p1 | 0x8383_0000)
            };
        }

        // Пакетная предвыборка всех 18 бакетов (MLP): кэш-промахи перекрываются с matcher.on_byte!
        self.o2.prefetch(self.h2);
        self.o3.prefetch(self.h3);
        self.o4.prefetch(self.h4);
        self.o5.prefetch(self.h5);
        self.o6.prefetch(self.h6);
        self.o8_rec_d.prefetch(self.h_o8d);
        self.o10_rec3.prefetch(self.h_o10);
        self.sp13.prefetch(self.h_sp13);
        self.sp24.prefetch(self.h_sp24);
        self.sp124.prefetch(self.h_sp124);
        self.sp14.prefetch(self.h_sp14);
        self.word1.prefetch(self.h_w1);
        self.word2.prefetch(self.h_w2);
        self.word3.prefetch(self.h_w3);
        self.wskip_rec2d.prefetch(self.h_wsk);
        self.ci_recnw.prefetch(self.h_ci);
        self.xml_phase.prefetch(self.h_xml);
        self.col_tag.prefetch(self.h_col);

        let o2_idx = ((self.prev2 as usize) << 8) | (self.prev1 as usize);
        let icm3_idx = (self.h3 as usize) & 262_143;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::x86_64::_mm_prefetch(
                self.icm2_last.as_ptr().add(o2_idx) as *const i8,
                core::arch::x86_64::_MM_HINT_T0,
            );
            core::arch::x86_64::_mm_prefetch(
                self.icm3_last.as_ptr().add(icm3_idx) as *const i8,
                core::arch::x86_64::_MM_HINT_T0,
            );
        }

        self.matcher.on_byte_with_hashes(buf, pos, m_hashes);

        self.icm2_byte = unsafe { *self.icm2_last.get_unchecked(o2_idx) as usize };
        self.icm3_idx = icm3_idx;
        self.icm3_byte = unsafe { *self.icm3_last.get_unchecked(icm3_idx) as usize };

        self.o2.select_nibble(self.h2);
        self.o3.select_nibble(self.h3);
        self.o4.select_nibble(self.h4);
        self.o5.select_nibble(self.h5);
        self.o6.select_nibble(self.h6);
        self.o8_rec_d.select_nibble(self.h_o8d);
        self.o10_rec3.select_nibble(self.h_o10);
        self.sp13.select_nibble(self.h_sp13);
        self.sp24.select_nibble(self.h_sp24);
        self.sp124.select_nibble(self.h_sp124);
        self.sp14.select_nibble(self.h_sp14);
        self.word1.select_nibble(self.h_w1);
        self.word2.select_nibble(self.h_w2);
        self.word3.select_nibble(self.h_w3);
        self.wskip_rec2d.select_nibble(self.h_wsk);
        self.ci_recnw.select_nibble(self.h_ci);
        self.xml_phase.select_nibble(self.h_xml);
        self.col_tag.select_nibble(self.h_col);
    }

    #[inline(always)]
    fn prefetch_nibble_mid(&self, hi_nibble: u8) {
        let salt = ((hi_nibble as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.o2.prefetch(self.h2 ^ salt);
        self.o3.prefetch(self.h3 ^ salt);
        self.o4.prefetch(self.h4 ^ salt);
        self.o5.prefetch(self.h5 ^ salt);
        self.o6.prefetch(self.h6 ^ salt);
        self.o8_rec_d.prefetch(self.h_o8d ^ salt);
        self.o10_rec3.prefetch(self.h_o10 ^ salt);
        self.sp13.prefetch(self.h_sp13 ^ salt);
        self.sp24.prefetch(self.h_sp24 ^ salt);
        self.sp124.prefetch(self.h_sp124 ^ salt);
        self.sp14.prefetch(self.h_sp14 ^ salt);
        self.word1.prefetch(self.h_w1 ^ salt);
        self.word2.prefetch(self.h_w2 ^ salt);
        self.word3.prefetch(self.h_w3 ^ salt);
        self.wskip_rec2d.prefetch(self.h_wsk ^ salt);
        self.ci_recnw.prefetch(self.h_ci ^ salt);
        self.xml_phase.prefetch(self.h_xml ^ salt);
        self.col_tag.prefetch(self.h_col ^ salt);
    }

    #[inline(always)]
    fn select_nibble_mid(&mut self, hi_nibble: u8) {
        let salt = ((hi_nibble as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.o2.select_nibble(self.h2 ^ salt);
        self.o3.select_nibble(self.h3 ^ salt);
        self.o4.select_nibble(self.h4 ^ salt);
        self.o5.select_nibble(self.h5 ^ salt);
        self.o6.select_nibble(self.h6 ^ salt);
        self.o8_rec_d.select_nibble(self.h_o8d ^ salt);
        self.o10_rec3.select_nibble(self.h_o10 ^ salt);
        self.sp13.select_nibble(self.h_sp13 ^ salt);
        self.sp24.select_nibble(self.h_sp24 ^ salt);
        self.sp124.select_nibble(self.h_sp124 ^ salt);
        self.sp14.select_nibble(self.h_sp14 ^ salt);
        self.word1.select_nibble(self.h_w1 ^ salt);
        self.word2.select_nibble(self.h_w2 ^ salt);
        self.word3.select_nibble(self.h_w3 ^ salt);
        self.wskip_rec2d.select_nibble(self.h_wsk ^ salt);
        self.ci_recnw.select_nibble(self.h_ci ^ salt);
        self.xml_phase.select_nibble(self.h_xml ^ salt);
        self.col_tag.select_nibble(self.h_col ^ salt);
    }

    #[inline(always)]
    fn on_byte_end(&mut self, b: u8) {
        let o2_idx = ((self.prev2 as usize) << 8) | (self.prev1 as usize);
        unsafe {
            *self.icm2_last.get_unchecked_mut(o2_idx) = b;
            *self.icm3_last.get_unchecked_mut(self.icm3_idx) = b;
        }

        self.prev10 = self.prev9;
        self.prev9 = self.prev8;
        self.prev8 = self.prev7;
        self.prev7 = self.prev6;
        self.prev6 = self.prev5;
        self.prev5 = self.prev4;
        self.prev4 = self.prev3;
        self.prev3 = self.prev2;
        self.prev2 = self.prev1;
        self.prev1 = b;

        if is_word_byte_v2(b) {
            let lc = if b.is_ascii_uppercase() { b + 32 } else { b } as u64;
            self.w_cur = self.w_cur.wrapping_mul(131).wrapping_add(lc);
            self.w_len += 1;
        } else if self.w_len > 0 {
            self.w_prev2 = self.w_prev;
            self.w_prev = self.w_cur;
            self.w_cur = 0;
            self.w_len = 0;
        }

        if b == b'\n' {
            self.line_col = 0;
        } else {
            self.line_col = self.line_col.saturating_add(1);
        }

        if self.in_tag_name != 0 {
            if b == b'/' && self.cur_tag_len == 0 && self.in_tag_name == 1 {
                self.in_tag_name = 2;
            } else if is_xml_tag_char(b) && self.cur_tag_len < 16 {
                let lc = if b.is_ascii_uppercase() { b + 32 } else { b } as u64;
                self.cur_tag_h = self.cur_tag_h.wrapping_mul(131).wrapping_add(lc);
                self.cur_tag_len += 1;
            } else {
                if self.cur_tag_len > 0 {
                    let close_salt = if self.in_tag_name == 2 { 0x8000_0000_0000_0000u64 } else { 0 };
                    self.last_tag_h = mix_hash64(self.cur_tag_h ^ close_salt);
                    self.seen_xml_tags = self.seen_xml_tags.saturating_add(1);
                }
                self.in_tag_name = 0;
                self.cur_tag_h = 0;
                self.cur_tag_len = 0;
            }
        }

        match b {
            b'<' => {
                self.tag_state = 1;
                self.in_tag_name = 1;
                self.cur_tag_h = 0;
                self.cur_tag_len = 0;
            }
            b'>' => {
                if self.tag_state == 1 {
                    self.tag_state = 0;
                }
            }
            b'[' => {
                if self.prev2 == b'[' {
                    self.tag_state = 2;
                }
            }
            b']' => {
                if self.tag_state == 2 {
                    self.tag_state = 0;
                }
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn match_ctx_idx(&self, c0: usize) -> usize {
        let hi = if self.matcher.match_len > 0 {
            self.matcher.expected_byte as usize
        } else {
            ((cm_ch_class(self.prev3) << 6) | (cm_ch_class(self.prev2) << 4) | ((self.prev1 >> 4) as usize)) & 255
        };
        (hi << 8) | (c0 & 255)
    }

    #[inline(always)]
    fn predict_bit_scalar(
        &mut self,
        lut: &LogLut,
        bpos: usize,
        c0: usize,
        nibble_idx: usize,
    ) -> BitPredStateV3 {
        let mctx_i = self.match_ctx_idx(c0);
        let xs = [
            lut.stretch(self.o0.predict(c0)),
            lut.stretch(self.o1.predict(((self.prev1 as usize) << 8) | c0)),
            lut.stretch(self.o2.predict_fast(nibble_idx)),
            lut.stretch(self.o3.predict_fast(nibble_idx)),
            lut.stretch(self.o4.predict_fast(nibble_idx)),
            lut.stretch(self.o5.predict_fast(nibble_idx)),
            lut.stretch(self.o6.predict_fast(nibble_idx)),
            lut.stretch(self.o8_rec_d.predict_fast(nibble_idx)),
            lut.stretch(self.o10_rec3.predict_fast(nibble_idx)),
            lut.stretch(self.sp13.predict_fast(nibble_idx)),
            lut.stretch(self.sp24.predict_fast(nibble_idx)),
            lut.stretch(self.sp124.predict_fast(nibble_idx)),
            lut.stretch(self.sp14.predict_fast(nibble_idx)),
            lut.stretch(self.word1.predict_fast(nibble_idx)),
            lut.stretch(self.word2.predict_fast(nibble_idx)),
            lut.stretch(self.word3.predict_fast(nibble_idx)),
            lut.stretch(self.wskip_rec2d.predict_fast(nibble_idx)),
            lut.stretch(self.ci_recnw.predict_fast(nibble_idx)),
            lut.stretch(self.xml_phase.predict_fast(nibble_idx)),
            lut.stretch(self.col_tag.predict_fast(nibble_idx)),
            lut.stretch(self.icm2.predict((self.icm2_byte << 8) | c0)),
            lut.stretch(self.icm3.predict((self.icm3_byte << 8) | c0)),
            lut.stretch(self.matcher.predict(bpos)),
            lut.stretch(self.match_ctx.predict(mctx_i)),
        ];

        let pcls = cm_ch_class(self.prev1);
        let mlb = self.matcher.len_bucket();
        let ma_ctx = ((mlb << 5) | (pcls << 3) | bpos) & 255;
        let mb_ctx = c0 & 255;
        let mc_ctx = ((((self.prev1 >> 3) as usize) << 3) | bpos) & 255;
        let md_ctx = if self.record_len > 0 {
            (((self.cur_rec_col & 31) << 3) | bpos) & 255
        } else {
            (((cm_ch_class(self.prev2) & 3) << 5) | (pcls << 3) | bpos) & 255
        };
        let meta_ctx = ((mlb << 4) | (pcls << 2) | (bpos >> 1)) & 63;

        let (pa, pb, pc, pd, p_meta, mxs, s1_ctx, s2_ctx, s3_ctx, p_final, i1, f1, i2, f2, i3, f3) = unsafe {
            let pa = self.mix_a.get_unchecked(ma_ctx).predict(lut, &xs);
            let pb = self.mix_b.get_unchecked(mb_ctx).predict(lut, &xs);
            let pc = self.mix_c.get_unchecked(mc_ctx).predict(lut, &xs);
            let pd = self.mix_d.get_unchecked(md_ctx).predict(lut, &xs);

            let (p_meta, mxs) = self.mix_meta.get_unchecked(meta_ctx).predict(lut, [pa, pb, pc, pd]);

            let s1_ctx = ((pcls << 8) | (c0 & 255)) & 1023;
            let (p_s1, i1, f1) = self.sse1.get_unchecked(s1_ctx).refine(lut, p_meta);
            let p1 = (((p_meta as u32) + (p_s1 as u32) * 3) >> 2).clamp(1, 4095) as u16;

            let s2_ctx = (((self.prev1 as usize) << 4) | (nibble_idx & 15)) & 4095;
            let (p_s2, i2, f2) = self.sse2.get_unchecked(s2_ctx).refine(lut, p1);
            let p2 = (((p1 as u32) + (p_s2 as u32) * 3) >> 2).clamp(1, 4095) as u16;

            let s3_ctx = ((mlb << 8) | (c0 & 255)) & 1023;
            let (p_s3, i3, f3) = self.sse3.get_unchecked(s3_ctx).refine(lut, p2);
            let p_final = (((p2 as u32) * 3 + (p_s3 as u32)) >> 2).clamp(1, 4095) as u16;

            (pa, pb, pc, pd, p_meta, mxs, s1_ctx, s2_ctx, s3_ctx, p_final, i1, f1, i2, f2, i3, f3)
        };

        BitPredStateV3 {
            p_final,
            ma_ctx,
            mb_ctx,
            mc_ctx,
            md_ctx,
            meta_ctx,
            pa,
            pb,
            pc,
            pd,
            p_meta,
            xs,
            mxs,
            s1_ctx,
            s2_ctx,
            s3_ctx,
            i1,
            f1,
            i2,
            f2,
            i3,
            f3,
        }
    }

    #[inline(always)]
    fn update_bit_scalar(&mut self, bpos: usize, nibble_idx: usize, bit: bool, st: &BitPredStateV3) {
        self.o0.update(bit);
        self.o1.update(bit);
        self.o2.update_fast(nibble_idx, bit);
        self.o3.update_fast(nibble_idx, bit);
        self.o4.update_fast(nibble_idx, bit);
        self.o5.update_fast(nibble_idx, bit);
        self.o6.update_fast(nibble_idx, bit);
        self.o8_rec_d.update_fast(nibble_idx, bit);
        self.o10_rec3.update_fast(nibble_idx, bit);
        self.sp13.update_fast(nibble_idx, bit);
        self.sp24.update_fast(nibble_idx, bit);
        self.sp124.update_fast(nibble_idx, bit);
        self.sp14.update_fast(nibble_idx, bit);
        self.word1.update_fast(nibble_idx, bit);
        self.word2.update_fast(nibble_idx, bit);
        self.word3.update_fast(nibble_idx, bit);
        self.wskip_rec2d.update_fast(nibble_idx, bit);
        self.ci_recnw.update_fast(nibble_idx, bit);
        self.xml_phase.update_fast(nibble_idx, bit);
        self.col_tag.update_fast(nibble_idx, bit);
        self.icm2.update(bit);
        self.icm3.update(bit);
        self.matcher.update(bpos, bit);
        self.match_ctx.update(bit);

        unsafe {
            self.mix_a.get_unchecked_mut(st.ma_ctx).update(bit, st.pa, &st.xs);
            self.mix_b.get_unchecked_mut(st.mb_ctx).update(bit, st.pb, &st.xs);
            self.mix_c.get_unchecked_mut(st.mc_ctx).update(bit, st.pc, &st.xs);
            self.mix_d.get_unchecked_mut(st.md_ctx).update(bit, st.pd, &st.xs);
            self.mix_meta.get_unchecked_mut(st.meta_ctx).update(bit, st.p_meta, st.mxs);

            self.sse1.get_unchecked_mut(st.s1_ctx).update(bit, st.i1, st.f1);
            self.sse2.get_unchecked_mut(st.s2_ctx).update(bit, st.i2, st.f2);
            self.sse3.get_unchecked_mut(st.s3_ctx).update(bit, st.i3, st.f3);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn predict_bit_avx2(
        &mut self,
        lut: &LogLut,
        bpos: usize,
        c0: usize,
        nibble_idx: usize,
    ) -> BitPredStateV3 {
        let pcls = cm_ch_class(self.prev1);
        let mlb = self.matcher.len_bucket();
        let ma_ctx = ((mlb << 5) | (pcls << 3) | bpos) & 255;
        let mb_ctx = c0 & 255;
        let mc_ctx = ((((self.prev1 >> 3) as usize) << 3) | bpos) & 255;
        let md_ctx = if self.record_len > 0 {
            (((self.cur_rec_col & 31) << 3) | bpos) & 255
        } else {
            (((cm_ch_class(self.prev2) & 3) << 5) | (pcls << 3) | bpos) & 255
        };
        let s1_ctx = ((pcls << 8) | (c0 & 255)) & 1023;
        let s2_ctx = (((self.prev1 as usize) << 4) | (nibble_idx & 15)) & 4095;
        let s3_ctx = ((mlb << 8) | (c0 & 255)) & 1023;

        // Предвыборка SSE-строк (особенно sse2 ~278 КБ) параллельно с опросом 24 моделей и 4 миксеров
        core::arch::x86_64::_mm_prefetch(
            self.sse1.as_ptr().add(s1_ctx) as *const i8,
            core::arch::x86_64::_MM_HINT_T0,
        );
        core::arch::x86_64::_mm_prefetch(
            self.sse2.as_ptr().add(s2_ctx) as *const i8,
            core::arch::x86_64::_MM_HINT_T0,
        );
        core::arch::x86_64::_mm_prefetch(
            self.sse3.as_ptr().add(s3_ctx) as *const i8,
            core::arch::x86_64::_MM_HINT_T0,
        );

        let mctx_i = self.match_ctx_idx(c0);
        let xs = [
            lut.stretch(self.o0.predict(c0)),
            lut.stretch(self.o1.predict(((self.prev1 as usize) << 8) | c0)),
            lut.stretch(self.o2.predict_fast(nibble_idx)),
            lut.stretch(self.o3.predict_fast(nibble_idx)),
            lut.stretch(self.o4.predict_fast(nibble_idx)),
            lut.stretch(self.o5.predict_fast(nibble_idx)),
            lut.stretch(self.o6.predict_fast(nibble_idx)),
            lut.stretch(self.o8_rec_d.predict_fast(nibble_idx)),
            lut.stretch(self.o10_rec3.predict_fast(nibble_idx)),
            lut.stretch(self.sp13.predict_fast(nibble_idx)),
            lut.stretch(self.sp24.predict_fast(nibble_idx)),
            lut.stretch(self.sp124.predict_fast(nibble_idx)),
            lut.stretch(self.sp14.predict_fast(nibble_idx)),
            lut.stretch(self.word1.predict_fast(nibble_idx)),
            lut.stretch(self.word2.predict_fast(nibble_idx)),
            lut.stretch(self.word3.predict_fast(nibble_idx)),
            lut.stretch(self.wskip_rec2d.predict_fast(nibble_idx)),
            lut.stretch(self.ci_recnw.predict_fast(nibble_idx)),
            lut.stretch(self.xml_phase.predict_fast(nibble_idx)),
            lut.stretch(self.col_tag.predict_fast(nibble_idx)),
            lut.stretch(self.icm2.predict((self.icm2_byte << 8) | c0)),
            lut.stretch(self.icm3.predict((self.icm3_byte << 8) | c0)),
            lut.stretch(self.matcher.predict(bpos)),
            lut.stretch(self.match_ctx.predict(mctx_i)),
        ];

        let (pa, pb, pc, pd) = LogMix24::predict4_avx2(
            self.mix_a.get_unchecked(ma_ctx),
            self.mix_b.get_unchecked(mb_ctx),
            self.mix_c.get_unchecked(mc_ctx),
            self.mix_d.get_unchecked(md_ctx),
            lut,
            &xs,
        );

        let meta_ctx = ((mlb << 4) | (pcls << 2) | (bpos >> 1)) & 63;
        let (p_meta, mxs) = self.mix_meta.get_unchecked(meta_ctx).predict(lut, [pa, pb, pc, pd]);

        let (p_s1, i1, f1) = self.sse1.get_unchecked(s1_ctx).refine(lut, p_meta);
        let p1 = (((p_meta as u32) + (p_s1 as u32) * 3) >> 2).clamp(1, 4095) as u16;

        let (p_s2, i2, f2) = self.sse2.get_unchecked(s2_ctx).refine(lut, p1);
        let p2 = (((p1 as u32) + (p_s2 as u32) * 3) >> 2).clamp(1, 4095) as u16;

        let (p_s3, i3, f3) = self.sse3.get_unchecked(s3_ctx).refine(lut, p2);
        let p_final = (((p2 as u32) * 3 + (p_s3 as u32)) >> 2).clamp(1, 4095) as u16;

        BitPredStateV3 {
            p_final,
            ma_ctx,
            mb_ctx,
            mc_ctx,
            md_ctx,
            meta_ctx,
            pa,
            pb,
            pc,
            pd,
            p_meta,
            xs,
            mxs,
            s1_ctx,
            s2_ctx,
            s3_ctx,
            i1,
            f1,
            i2,
            f2,
            i3,
            f3,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn update_bit_avx2(&mut self, bpos: usize, nibble_idx: usize, bit: bool, st: &BitPredStateV3) {
        self.o0.update(bit);
        self.o1.update(bit);
        self.o2.update_fast(nibble_idx, bit);
        self.o3.update_fast(nibble_idx, bit);
        self.o4.update_fast(nibble_idx, bit);
        self.o5.update_fast(nibble_idx, bit);
        self.o6.update_fast(nibble_idx, bit);
        self.o8_rec_d.update_fast(nibble_idx, bit);
        self.o10_rec3.update_fast(nibble_idx, bit);
        self.sp13.update_fast(nibble_idx, bit);
        self.sp24.update_fast(nibble_idx, bit);
        self.sp124.update_fast(nibble_idx, bit);
        self.sp14.update_fast(nibble_idx, bit);
        self.word1.update_fast(nibble_idx, bit);
        self.word2.update_fast(nibble_idx, bit);
        self.word3.update_fast(nibble_idx, bit);
        self.wskip_rec2d.update_fast(nibble_idx, bit);
        self.ci_recnw.update_fast(nibble_idx, bit);
        self.xml_phase.update_fast(nibble_idx, bit);
        self.col_tag.update_fast(nibble_idx, bit);
        self.icm2.update(bit);
        self.icm3.update(bit);
        self.matcher.update(bpos, bit);
        self.match_ctx.update(bit);

        LogMix24::update4_avx2(
            self.mix_a.get_unchecked_mut(st.ma_ctx),
            self.mix_b.get_unchecked_mut(st.mb_ctx),
            self.mix_c.get_unchecked_mut(st.mc_ctx),
            self.mix_d.get_unchecked_mut(st.md_ctx),
            bit,
            st.pa,
            st.pb,
            st.pc,
            st.pd,
            &st.xs,
        );
        self.mix_meta.get_unchecked_mut(st.meta_ctx).update(bit, st.p_meta, st.mxs);

        self.sse1.get_unchecked_mut(st.s1_ctx).update(bit, st.i1, st.f1);
        self.sse2.get_unchecked_mut(st.s2_ctx).update(bit, st.i2, st.f2);
        self.sse3.get_unchecked_mut(st.s3_ctx).update(bit, st.i3, st.f3);
    }
}

/// Быстрая оценка размера `NS-CM v2` на выборке (до 256 КиБ) с компактным `mem_level = 0` (~4 МБ в L3)
/// и опциональным префильтром (`CM_PREF_NONE` / `CM_PREF_X64` / `CM_PREF_ARM64`).
pub(crate) fn cm_sample_size_pref(sample: &[u8], pref: u8, allow_record: bool) -> Option<usize> {
    if pref == CM_PREF_NONE {
        let rec_code = if allow_record { detect_record_len_v2(sample) } else { 0 };
        encode_cm_payload_v2_with(sample, 0, pref, rec_code).map(|v| v.len())
    } else {
        let mut filtered = sample.to_vec();
        apply_cm_prefilter(&mut filtered, pref, true);
        let rec_code = if allow_record { detect_record_len_v2(&filtered) } else { 0 };
        encode_cm_payload_v2_with(&filtered, 0, pref, rec_code).map(|v| v.len())
    }
}

#[allow(dead_code)]
pub(crate) fn cm_sample_size(sample: &[u8]) -> Option<usize> {
    cm_sample_size_pref(sample, CM_PREF_NONE, true)
}

/// Детерминированно вычисляет границы полос (stripes) длиной `orig_n`, выровненные по `record_len`.
fn compute_cm_stripes(orig_n: usize, num_stripes: usize, record_len: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(num_stripes);
    let align = if record_len > 0 { record_len } else { 1 };
    let mut start = 0usize;
    for s in 0..num_stripes {
        let end = if s + 1 == num_stripes {
            orig_n
        } else {
            let raw = (orig_n * (s + 1)) / num_stripes;
            let aligned = (raw / align) * align;
            aligned.clamp(start, orig_n)
        };
        ranges.push((start, end));
        start = end;
    }
    ranges
}

fn encode_cm_payload_v2_striped(
    data: &[u8],
    mem_level: u8,
    pref: u8,
    rec_code: u8,
    num_stripes: usize,
    parallel: bool,
) -> Option<Vec<u8>> {
    let record_len = decode_record_len_v2(rec_code);
    let ranges = compute_cm_stripes(data.len(), num_stripes, record_len);
    let stripes: Vec<Option<Vec<u8>>> = if parallel && num_stripes > 1 {
        std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(num_stripes);
            for &(a, b) in &ranges {
                let slice = &data[a..b];
                handles.push(sc.spawn(move || encode_cm_v2_raw_stream(slice, mem_level, record_len)));
            }
            handles
                .into_iter()
                .map(|h| h.join().ok().flatten())
                .collect()
        })
    } else {
        ranges
            .iter()
            .map(|&(a, b)| encode_cm_v2_raw_stream(&data[a..b], mem_level, record_len))
            .collect()
    };

    let mut total_rc = 0usize;
    for s in &stripes {
        let bytes = s.as_ref()?;
        total_rc += 4 + bytes.len();
    }
    let mut payload = Vec::with_capacity(3 + total_rc);
    payload.push(CM_V2_FLAG | CM_V3_FLAG | CM_V2_STRIPED | ((pref & 7) << 2) | (mem_level & 3));
    payload.push(rec_code);
    payload.push(num_stripes as u8);
    for s in stripes {
        let bytes = s?;
        payload.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        payload.extend_from_slice(&bytes);
    }
    Some(payload)
}

/// Сжимает блок данных с помощью `NS-CM v2` и заданного префильтра.
/// На блоках >= 8 МиБ детерминированно делит на 2 полосы (идентичный байтовый вывод на 1/2/4/8+ ядрах),
/// распараллеливая кодирование и декодирование при `parallel = true`.
pub(crate) fn encode_cm_payload_pref_par(
    data: &[u8],
    pref: u8,
    allow_record: bool,
    parallel: bool,
) -> Option<Vec<u8>> {
    let n = data.len();
    let num_stripes = if n >= 24 * 1024 * 1024 {
        4usize
    } else if n >= CM_STRIPE_MIN_LEN {
        2usize
    } else {
        1usize
    };
    let stripe_len = n / num_stripes;
    let mem_level: u8 = if stripe_len < 1024 * 1024 {
        0
    } else if stripe_len < 8 * 1024 * 1024 {
        1
    } else {
        2
    };
    let encode_buf = |buf: &[u8]| -> Option<Vec<u8>> {
        let rec_code = if allow_record { detect_record_len_v2(buf) } else { 0 };
        if num_stripes > 1 {
            encode_cm_payload_v2_striped(buf, mem_level, pref, rec_code, num_stripes, parallel)
        } else {
            encode_cm_payload_v2_with(buf, mem_level, pref, rec_code)
        }
    };
    if pref == CM_PREF_NONE {
        encode_buf(data)
    } else {
        let mut filtered = data.to_vec();
        apply_cm_prefilter(&mut filtered, pref, true);
        encode_buf(&filtered)
    }
}

pub(crate) fn encode_cm_payload_pref(data: &[u8], pref: u8, allow_record: bool) -> Option<Vec<u8>> {
    encode_cm_payload_pref_par(data, pref, allow_record, true)
}

#[allow(dead_code)]
pub(crate) fn encode_cm_payload(data: &[u8]) -> Option<Vec<u8>> {
    encode_cm_payload_pref(data, CM_PREF_NONE, true)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_cm_v2_avx2(
    data: &[u8],
    eng: &mut CmEngineV3,
    rc: &mut RangeEncoder,
    lut: &LogLut,
) -> bool {
    let n = data.len();
    for pos in 0..n {
        if (pos & (CANCEL_CHECK_INTERVAL - 1)) == 0 && is_cancelled() {
            return false;
        }
        eng.on_byte_start(data, pos);
        let b = *data.get_unchecked(pos);
        let hi_nib = b >> 4;
        let mut c0 = 1usize;
        let mut nib = 1usize;
        for bpos in 0..4usize {
            let bit = ((b >> (7 - bpos)) & 1) != 0;
            let st = eng.predict_bit_avx2(lut, bpos, c0, nib);
            rc.encode_bit(bit, st.p_final);
            // На bpos == 2 (за 2 бита до 2-го полубайта) заранее подгружаем все 18 бакетов L3/RAM!
            if bpos == 2 {
                eng.prefetch_nibble_mid(hi_nib);
            }
            eng.update_bit_avx2(bpos, nib, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        eng.select_nibble_mid(hi_nib);
        nib = 1;
        for bpos in 4..8usize {
            let bit = ((b >> (7 - bpos)) & 1) != 0;
            let st = eng.predict_bit_avx2(lut, bpos, c0, nib);
            rc.encode_bit(bit, st.p_final);
            eng.update_bit_avx2(bpos, nib, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        eng.on_byte_end(b);
    }
    true
}

fn encode_cm_v2_scalar(
    data: &[u8],
    eng: &mut CmEngineV3,
    rc: &mut RangeEncoder,
    lut: &LogLut,
) -> bool {
    let n = data.len();
    for pos in 0..n {
        if (pos & (CANCEL_CHECK_INTERVAL - 1)) == 0 && is_cancelled() {
            return false;
        }
        eng.on_byte_start(data, pos);
        let b = data[pos];
        let hi_nib = b >> 4;
        let mut c0 = 1usize;
        let mut nib = 1usize;
        for bpos in 0..4usize {
            let bit = ((b >> (7 - bpos)) & 1) != 0;
            let st = eng.predict_bit_scalar(lut, bpos, c0, nib);
            rc.encode_bit(bit, st.p_final);
            if bpos == 2 {
                eng.prefetch_nibble_mid(hi_nib);
            }
            eng.update_bit_scalar(bpos, nib, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        eng.select_nibble_mid(hi_nib);
        nib = 1;
        for bpos in 4..8usize {
            let bit = ((b >> (7 - bpos)) & 1) != 0;
            let st = eng.predict_bit_scalar(lut, bpos, c0, nib);
            rc.encode_bit(bit, st.p_final);
            eng.update_bit_scalar(bpos, nib, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        eng.on_byte_end(b);
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_cm_v2_avx2(
    orig_n: usize,
    eng: &mut CmEngineV3,
    rc: &mut RangeDecoder,
    lut: &LogLut,
    out: &mut Vec<u8>,
) -> u8 {
    let rc_limit = rc.data.len().saturating_add(8);
    for cur_pos in 0..orig_n {
        if (cur_pos & 255) == 0 {
            if rc.ptr > rc_limit {
                return 2;
            }
            if (cur_pos & (CANCEL_CHECK_INTERVAL - 1)) == 0 && is_cancelled() {
                return 1;
            }
        }
        eng.on_byte_start(out, cur_pos);
        let mut c0 = 1usize;
        let mut nib = 1usize;
        for bpos in 0..4usize {
            let st = eng.predict_bit_avx2(lut, bpos, c0, nib);
            let bit = rc.decode_bit(st.p_final);
            // Сразу после декодирования 3-го бита знаем hi_nibble: запускаем 18 prefetch ДО update_bit(3)!
            if bpos == 3 {
                eng.prefetch_nibble_mid((((c0 << 1) | (bit as usize)) & 15) as u8);
            }
            eng.update_bit_avx2(bpos, nib, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        eng.select_nibble_mid((c0 & 15) as u8);
        nib = 1;
        for bpos in 4..8usize {
            let st = eng.predict_bit_avx2(lut, bpos, c0, nib);
            let bit = rc.decode_bit(st.p_final);
            eng.update_bit_avx2(bpos, nib, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        let b = (c0 & 0xFF) as u8;
        out.push(b);
        eng.on_byte_end(b);
    }
    if rc.ptr > rc_limit { 2 } else { 0 }
}

fn decode_cm_v2_scalar(
    orig_n: usize,
    eng: &mut CmEngineV3,
    rc: &mut RangeDecoder,
    lut: &LogLut,
    out: &mut Vec<u8>,
) -> u8 {
    let rc_limit = rc.data.len().saturating_add(8);
    for cur_pos in 0..orig_n {
        if (cur_pos & 255) == 0 {
            if rc.ptr > rc_limit {
                return 2;
            }
            if (cur_pos & (CANCEL_CHECK_INTERVAL - 1)) == 0 && is_cancelled() {
                return 1;
            }
        }
        eng.on_byte_start(out, cur_pos);
        let mut c0 = 1usize;
        let mut nib = 1usize;
        for bpos in 0..4usize {
            let st = eng.predict_bit_scalar(lut, bpos, c0, nib);
            let bit = rc.decode_bit(st.p_final);
            if bpos == 3 {
                eng.prefetch_nibble_mid((((c0 << 1) | (bit as usize)) & 15) as u8);
            }
            eng.update_bit_scalar(bpos, nib, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        eng.select_nibble_mid((c0 & 15) as u8);
        nib = 1;
        for bpos in 4..8usize {
            let st = eng.predict_bit_scalar(lut, bpos, c0, nib);
            let bit = rc.decode_bit(st.p_final);
            eng.update_bit_scalar(bpos, nib, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        let b = (c0 & 0xFF) as u8;
        out.push(b);
        eng.on_byte_end(b);
    }
    if rc.ptr > rc_limit { 2 } else { 0 }
}

fn encode_cm_v2_raw_stream(data: &[u8], mem_level: u8, record_len: usize) -> Option<Vec<u8>> {
    let n = data.len();
    let lut = log_lut();
    let mut eng = CmEngineV3::new(mem_level, record_len);
    let mut rc = RangeEncoder::with_capacity(n / 3 + 64);

    let ok = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                unsafe { encode_cm_v2_avx2(data, &mut eng, &mut rc, lut) }
            } else {
                encode_cm_v2_scalar(data, &mut eng, &mut rc, lut)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            encode_cm_v2_scalar(data, &mut eng, &mut rc, lut)
        }
    };
    if !ok {
        return None;
    }
    Some(rc.finish())
}

fn decode_cm_v2_raw_stream(rc_bytes: &[u8], orig_n: usize, mem_level: u8, record_len: usize) -> Result<Vec<u8>, String> {
    let mut rc = RangeDecoder::new(rc_bytes)?;
    let lut = log_lut();
    let mut eng = CmEngineV3::new(mem_level, record_len);
    let mut out = Vec::new();
    out.try_reserve_exact(orig_n)
        .map_err(|_| "Недостаточно памяти для распаковки NS-CM".to_string())?;

    let status = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                unsafe { decode_cm_v2_avx2(orig_n, &mut eng, &mut rc, lut, &mut out) }
            } else {
                decode_cm_v2_scalar(orig_n, &mut eng, &mut rc, lut, &mut out)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            decode_cm_v2_scalar(orig_n, &mut eng, &mut rc, lut, &mut out)
        }
    };
    match status {
        0 => Ok(out),
        1 => Err("Операция отменена пользователем".into()),
        _ => Err("Обрезанный или повреждённый поток NS-CM".into()),
    }
}

fn encode_cm_payload_v2_with(data: &[u8], mem_level: u8, pref: u8, rec_code: u8) -> Option<Vec<u8>> {
    let record_len = decode_record_len_v2(rec_code);
    let rc_bytes = encode_cm_v2_raw_stream(data, mem_level, record_len)?;
    let mut payload = Vec::with_capacity(2 + rc_bytes.len());
    payload.push(CM_V2_FLAG | CM_V3_FLAG | ((pref & 7) << 2) | (mem_level & 3));
    payload.push(rec_code);
    payload.extend_from_slice(&rc_bytes);
    Some(payload)
}

#[cfg(test)]
fn encode_cm_payload_v1_legacy(data: &[u8]) -> Option<Vec<u8>> {
    let n = data.len();
    let mem_level: u8 = if n < 1024 * 1024 {
        0
    } else if n < 16 * 1024 * 1024 {
        1
    } else {
        2
    };
    let record_len = detect_record_len_v1(data);
    let lut = log_lut();
    let mut eng = CmEngine::new(mem_level, record_len);
    let mut rc = RangeEncoder::with_capacity(n / 3 + 64);

    for pos in 0..n {
        if (pos & (CANCEL_CHECK_INTERVAL - 1)) == 0 && is_cancelled() {
            return None;
        }
        eng.on_byte_start(data, pos);
        let b = data[pos];
        let mut c0 = 1usize;
        let mut nib = 1usize;
        for bpos in 0..8usize {
            if bpos == 4 {
                eng.on_nibble_mid((c0 & 15) as u8);
                nib = 1;
            }
            let bit = ((b >> (7 - bpos)) & 1) != 0;
            let st = eng.predict_bit(lut, bpos, c0, nib);
            rc.encode_bit(bit, st.p_final);
            eng.update_bit(bpos, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        eng.on_byte_end(b);
    }

    let rc_bytes = rc.finish();
    let mut payload = Vec::with_capacity(2 + rc_bytes.len());
    payload.push(mem_level);
    payload.push(record_len);
    payload.extend_from_slice(&rc_bytes);
    Some(payload)
}

#[cfg(test)]
fn detect_record_len_v1(data: &[u8]) -> u8 {
    let n = data.len().min(65536);
    if n < 2048 {
        return 0;
    }
    let mut printable = 0usize;
    for &b in &data[..n] {
        if (0x20..=0x7E).contains(&b) || b == b'\n' || b == b'\r' || b == b'\t' {
            printable += 1;
        }
    }
    if printable * 100 >= n * 85 {
        return 0;
    }
    let mut scores = [0u32; 129];
    let mut total_score = 0u64;
    let mut non_const = 0usize;
    for i in 128..n {
        let b = data[i];
        if b == 0 || b == data[i - 1] {
            continue;
        }
        non_const += 1;
        for l in 4..=128usize {
            if data[i - l] == b {
                scores[l] += 1;
            }
        }
    }
    if non_const < 1024 {
        return 0;
    }
    let mut best_l = 0usize;
    let mut best_s = 0u32;
    for l in 4..=128usize {
        let s = scores[l];
        total_score += s as u64;
        if s > best_s {
            best_s = s;
            best_l = l;
        }
    }
    let avg = (total_score / 125).max(1);
    if (best_s as u64) * 10 >= avg * 24 && (best_s as usize) * 100 >= non_const * 12 {
        best_l as u8
    } else {
        0
    }
}

/// Распаковывает блок `NS-CM` (`mode = 15`, поддерживает и v1 из v0.35.0, и v2).
pub(crate) fn decode_cm_payload(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    if *pos + 2 > data.len() {
        return Err("Неожиданный конец заголовка NS-CM".into());
    }
    let b0 = data[*pos];
    let b1 = data[*pos + 1];
    *pos += 2;

    if (b0 & CM_V2_FLAG) != 0 {
        if (b0 & CM_V3_FLAG) == 0 {
            return Err(format!("Неподдерживаемая версия заголовка NS-CM: 0x{:02X}", b0));
        }
        let is_striped = (b0 & CM_V2_STRIPED) != 0;
        let mem_level = b0 & 0x03;
        let pref = (b0 >> 2) & 0x07;
        if mem_level > 2 {
            return Err(format!("Неизвестный mem_level NS-CM v2: {}", mem_level));
        }
        if pref > CM_PREF_ARM64 {
            return Err(format!("Неизвестный префильтр NS-CM v2: {}", pref));
        }
        let record_len = decode_record_len_v2(b1);
        let mut out = if is_striped {
            if *pos >= data.len() {
                return Err("Неожиданный конец заголовка полос NS-CM v2".into());
            }
            let num_stripes = data[*pos] as usize;
            *pos += 1;
            if !(2..=8).contains(&num_stripes) {
                return Err(format!("Некорректное число полос NS-CM v2: {}", num_stripes));
            }
            let ranges = compute_cm_stripes(orig_n, num_stripes, record_len);
            let mut stripe_slices: Vec<(&[u8], usize)> = Vec::with_capacity(num_stripes);
            for &(a, b) in &ranges {
                if *pos + 4 > data.len() {
                    return Err("Повреждённая таблица длин полос NS-CM v2".into());
                }
                let clen = u32::from_le_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]) as usize;
                *pos += 4;
                if clen > data.len().saturating_sub(*pos) {
                    return Err("Неожиданный конец полосы NS-CM v2".into());
                }
                stripe_slices.push((&data[*pos..*pos + clen], b - a));
                *pos += clen;
            }
            let num_cpus = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
            let decoded_parts: Vec<Result<Vec<u8>, String>> = if num_cpus >= 2 {
                std::thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(num_stripes);
                    for &(rc_part, slen) in &stripe_slices {
                        handles.push(sc.spawn(move || decode_cm_v2_raw_stream(rc_part, slen, mem_level, record_len)));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|_| Err("Ошибка потока декодирования NS-CM".into())))
                        .collect()
                })
            } else {
                stripe_slices
                    .iter()
                    .map(|&(rc_part, slen)| decode_cm_v2_raw_stream(rc_part, slen, mem_level, record_len))
                    .collect()
            };
            let mut joined = Vec::new();
            joined
                .try_reserve_exact(orig_n)
                .map_err(|_| "Недостаточно памяти для распаковки NS-CM".to_string())?;
            for part in decoded_parts {
                joined.extend_from_slice(&part?);
            }
            joined
        } else {
            let rc_bytes = &data[*pos..];
            *pos = data.len();
            decode_cm_v2_raw_stream(rc_bytes, orig_n, mem_level, record_len)?
        };
        apply_cm_prefilter(&mut out, pref, false);
        return Ok(out);
    }

    // Legacy v1 (v0.35.0): 100% обратная совместимость
    let mem_level = b0;
    let record_len = b1;
    if mem_level > 2 {
        return Err(format!("Неизвестный mem_level NS-CM: {}", mem_level));
    }
    if record_len != 0 && !(4..=128).contains(&record_len) {
        return Err(format!("Некорректный record_len NS-CM: {}", record_len));
    }
    let mut rc = RangeDecoder::new(&data[*pos..])?;
    *pos = data.len();

    let lut = log_lut();
    let mut eng = CmEngine::new(mem_level, record_len);
    let mut out = Vec::new();
    out.try_reserve_exact(orig_n)
        .map_err(|_| "Недостаточно памяти для распаковки NS-CM".to_string())?;

    let rc_limit = rc.data.len().saturating_add(8);
    for cur_pos in 0..orig_n {
        if (cur_pos & 255) == 0 {
            if rc.ptr > rc_limit {
                return Err("Обрезанный или повреждённый поток NS-CM".into());
            }
            if (cur_pos & (CANCEL_CHECK_INTERVAL - 1)) == 0 && is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
        }
        eng.on_byte_start(&out, cur_pos);
        let mut c0 = 1usize;
        let mut nib = 1usize;
        for bpos in 0..8usize {
            if bpos == 4 {
                eng.on_nibble_mid((c0 & 15) as u8);
                nib = 1;
            }
            let st = eng.predict_bit(lut, bpos, c0, nib);
            let bit = rc.decode_bit(st.p_final);
            eng.update_bit(bpos, bit, &st);
            c0 = (c0 << 1) | (bit as usize);
            nib = (nib << 1) | (bit as usize);
        }
        let b = (c0 & 0xFF) as u8;
        out.push(b);
        eng.on_byte_end(b);
    }
    if rc.ptr > rc_limit {
        return Err("Обрезанный или повреждённый поток NS-CM".into());
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cm_roundtrip_text_and_binary() {
        let mut src = Vec::new();
        for i in 0..1500usize {
            let line = format!(
                "<page><title>Article {}</title><text>The quick brown fox jumps over the lazy dog and Wikipedia articles discuss science, history, and technology ({}).</text></page>\n",
                i, i % 53
            );
            src.extend_from_slice(line.as_bytes());
        }
        for i in 0..4096usize {
            src.push(((i * 37) ^ (i >> 3)) as u8);
        }

        let payload = encode_cm_payload(&src).expect("cm encode failed");
        assert!(payload.len() < src.len() / 4, "expected strong CM compression, got {} / {}", payload.len(), src.len());

        let mut pos = 0usize;
        let dec = decode_cm_payload(&payload, &mut pos, src.len()).expect("cm decode failed");
        assert_eq!(pos, payload.len());
        assert_eq!(dec, src);
    }

    #[test]
    fn test_cm_record_stride_and_malformed_guards() {
        // Синтетический бинарный файл с фиксированной длиной записи L = 28 (как sao)
        let mut recs = Vec::with_capacity(28 * 1000);
        for i in 0..1000u32 {
            recs.extend_from_slice(&i.to_le_bytes()); // 4 байта ID
            recs.extend_from_slice(&[0x40, 0x52, 0x19, 0xA3, 0x01, 0xFF, 0x22, 0x80]); // 8 байт фикс. паттерн
            recs.extend_from_slice(&((i * 17) as u64).to_le_bytes()); // 8 байт координата
            recs.extend_from_slice(&[0x3F, 0x80, (i & 7) as u8, 0x11, 0x22, 0x33, 0x44, 0x55]); // 8 байт атрибуты
        }
        assert_eq!(detect_record_len_v2(&recs), 28);
        let payload = encode_cm_payload(&recs).expect("cm encode records failed");
        assert_eq!(payload[0] & CM_V2_FLAG, CM_V2_FLAG);
        assert_eq!(payload[1], 28);
        let mut pos = 0usize;
        let dec = decode_cm_payload(&payload, &mut pos, recs.len()).expect("cm decode records failed");
        assert_eq!(dec, recs);

        // Проверка 100% обратной совместимости с v1 (v0.35.0)
        let v1_payload = encode_cm_payload_v1_legacy(&recs).expect("v1 encode failed");
        assert_eq!(v1_payload[0] & CM_V2_FLAG, 0);
        let mut pos_v1 = 0usize;
        let dec_v1 = decode_cm_payload(&v1_payload, &mut pos_v1, recs.len()).expect("v1 decode failed");
        assert_eq!(dec_v1, recs);
        assert!(
            payload.len() <= v1_payload.len(),
            "expected v2 <= v1 on structured records: v2={} vs v1={}",
            payload.len(),
            v1_payload.len()
        );

        // Проверка широких записей L = 256 (код 1)
        let mut wide = Vec::with_capacity(256 * 128);
        for r in 0..128u32 {
            for c in 0..256usize {
                let b = if c < 4 {
                    (r >> ((c & 3) * 8)) as u8
                } else if (c & 7) == 0 {
                    ((c.wrapping_mul(37) ^ ((r as usize) & 3)) & 0xFF) as u8
                } else {
                    (c.wrapping_mul(37).wrapping_add(13) & 0xFF) as u8
                };
                wide.push(b);
            }
        }
        assert_eq!(detect_record_len_v2(&wide), 1);
        let wp = encode_cm_payload(&wide).expect("wide record encode failed");
        assert_eq!(wp[1], 1);
        let mut wpos = 0usize;
        assert_eq!(decode_cm_payload(&wp, &mut wpos, wide.len()).unwrap(), wide);

        // Русский UTF-8 текст с фиксированной длиной строки НЕ должен определяться как бинарная таблица
        let ru_lines = "словоабв словогде ".repeat(400);
        assert_eq!(detect_record_len_v2(ru_lines.as_bytes()), 0);

        // Проверка префильтров x86-64 BCJ и ARM64 BCJ внутри mode = 15
        let mut x64_buf = vec![0x90u8; 8192];
        for k in 0..400usize {
            let off = k * 20;
            x64_buf[off] = 0xE8;
            let rel = (128i32).wrapping_sub(off as i32);
            x64_buf[off + 1..off + 5].copy_from_slice(&rel.to_le_bytes());
        }
        let px64 = encode_cm_payload_pref(&x64_buf, CM_PREF_X64, true).unwrap();
        let mut pos_x64 = 0usize;
        assert_eq!(decode_cm_payload(&px64, &mut pos_x64, x64_buf.len()).unwrap(), x64_buf);

        let mut arm_buf = Vec::with_capacity(8192);
        for idx in 0..2048u32 {
            let imm26 = 64u32.wrapping_sub(idx) & 0x03FF_FFFF;
            let w = if idx % 4 == 0 { 0x9400_0000 | imm26 } else { 0xAA00_03E0 };
            arm_buf.extend_from_slice(&w.to_le_bytes());
        }
        arm_buf.extend_from_slice(&[0xAB, 0xCD]); // невыровненный хвост
        let parm = encode_cm_payload_pref(&arm_buf, CM_PREF_ARM64, true).unwrap();
        let mut pos_arm = 0usize;
        assert_eq!(decode_cm_payload(&parm, &mut pos_arm, arm_buf.len()).unwrap(), arm_buf);

        // Защита от битых заголовков (v1 и v3)
        let mut p0 = 0usize;
        assert!(decode_cm_payload(&[], &mut p0, 10).is_err());
        let mut p1 = 0usize;
        assert!(decode_cm_payload(&[9, 0, 0, 0, 0, 0], &mut p1, 10).is_err());
        let mut p2 = 0usize;
        assert!(decode_cm_payload(&[0, 2, 0, 0, 0, 0], &mut p2, 10).is_err());
        let mut p3 = 0usize;
        assert!(decode_cm_payload(&[0x80, 0, 0, 0, 0, 0], &mut p3, 10).is_err()); // v2 без CM_V3_FLAG
        let mut p3b = 0usize;
        assert!(decode_cm_payload(&[CM_V2_FLAG | CM_V3_FLAG | CM_V2_STRIPED, 0, 1, 0, 0, 0, 0], &mut p3b, 10).is_err()); // invalid num_stripes=1
        let mut p4 = 0usize;
        assert!(decode_cm_payload(&[CM_V2_FLAG | CM_V3_FLAG | (5 << 2), 0, 0, 0, 0, 0], &mut p4, 10).is_err()); // invalid pref
        let mut p5 = 0usize;
        assert!(decode_cm_payload(&[CM_V2_FLAG | CM_V3_FLAG | 3, 0, 0, 0, 0, 0], &mut p5, 10).is_err()); // invalid mem_level
    }

    #[test]
    fn test_cm_avx2_and_striped_determinism() {
        let mut src = Vec::new();
        for i in 0..300usize {
            let line = format!(
                "<entry id=\"{}\">Context mixing AVX2 vs scalar bit-exactness check: кириллица и код fn_name_{}.</entry>\n",
                i, i % 19
            );
            src.extend_from_slice(line.as_bytes());
        }
        // 1. AVX2 и scalar обязаны давать побайтово идентичный сжатый поток!
        let lut = log_lut();
        let mut eng_sc = CmEngineV3::new(0, 0);
        let mut rc_sc = RangeEncoder::with_capacity(src.len() / 2);
        assert!(encode_cm_v2_scalar(&src, &mut eng_sc, &mut rc_sc, lut));
        let sc_bytes = rc_sc.finish();

        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let mut eng_av = CmEngineV3::new(0, 0);
            let mut rc_av = RangeEncoder::with_capacity(src.len() / 2);
            assert!(unsafe { encode_cm_v2_avx2(&src, &mut eng_av, &mut rc_av, lut) });
            let av_bytes = rc_av.finish();
            assert_eq!(av_bytes, sc_bytes, "AVX2 and scalar NS-CM v3 must be 100% bit-identical!");
        }

        // 2. 2-полосный режим обязан давать побайтово идентичный поток при parallel=false и parallel=true!
        let st_seq = encode_cm_payload_v2_striped(&src, 0, CM_PREF_NONE, 0, 2, false).unwrap();
        let st_par = encode_cm_payload_v2_striped(&src, 0, CM_PREF_NONE, 0, 2, true).unwrap();
        assert_eq!(st_seq, st_par, "Striped NS-CM must be 100% deterministic across thread counts!");
        let mut pos = 0usize;
        let dec = decode_cm_payload(&st_par, &mut pos, src.len()).unwrap();
        assert_eq!(pos, st_par.len());
        assert_eq!(dec, src);
    }

    #[test]
    #[ignore]
    fn bench_cm_enwik8_slice() {
        use std::time::Instant;
        let path = std::env::var("NSCOMP_BENCH_ENWIK8")
            .expect("Задайте путь к enwik8 через переменную окружения NSCOMP_BENCH_ENWIK8");
        let full = std::fs::read(&path).expect("enwik8 not found");
        for &mb in &[10usize, 32] {
            let slice = &full[..mb * 1024 * 1024];
            let t0 = Instant::now();
            let enc = encode_cm_payload(slice).unwrap();
            let dt_enc = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let mut pos = 0usize;
            let dec = decode_cm_payload(&enc, &mut pos, slice.len()).unwrap();
            let dt_dec = t1.elapsed().as_secs_f64();
            assert_eq!(dec, slice, "NS-CM roundtrip mismatch on {} MB enwik8!", mb);
            println!(
                "NS-CM enwik8 {} MB: {} B ({:.2}%, {:.3} bpb) | enc={:.2}s ({:.2} MB/s) | dec={:.2}s ({:.2} MB/s)",
                mb,
                enc.len(),
                enc.len() as f64 / slice.len() as f64 * 100.0,
                enc.len() as f64 * 8.0 / slice.len() as f64,
                dt_enc,
                mb as f64 / dt_enc,
                dt_dec,
                mb as f64 / dt_dec,
            );
        }
    }
}
