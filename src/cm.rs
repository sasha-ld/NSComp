//! NS-CM (`mode = 15`): битовый Context-Mixing кодек уровня lpaq/zpaq на чистом Rust.
//!
//! Архитектура:
//! - 256-состояний битовая история `STATE_TABLE` + индивидуальные адаптивные `StateMap`
//! - 4-way кэш-выровненный (64 Б) полубайтовый `ContextMap` (2 поиска на байт, 15 состояний на слот)
//! - 10 ортогональных моделей: Order-0, Order-1, Order-2, Order-3, Order-4, Order-6,
//!   Sparse `(prev2, prev1^prev3)`, Word-1 (`w_cur`), Word-2 (`w_prev, w_cur`), MatchModel (LZ77)
//! - Контекстный Q20 логистический миксер `LogMix` + 2-этапный 17-точечный SSE (APM)
//! - Единый 64-битный бранчлесс `RangeEncoder` / `RangeDecoder`

use crate::bwt_ns::{log_lut, LogLut, SseRow};
use crate::codec::{is_cancelled, CANCEL_CHECK_INTERVAL};
use crate::entropy::{RangeDecoder, RangeEncoder};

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
        ((self.t[s] >> 14) as u16).clamp(1, 4095)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool) {
        let s = self.last_state;
        let v = self.t[s];
        let mut cnt = v & 1023;
        let p = v >> 10; // 16-bit [0..65535]
        let target = if bit { 65535u32 } else { 0u32 };
        let err = target as i32 - p as i32;
        let rate = STATE_RATE_LUT[(cnt as usize).min(511)];
        let new_p = (p as i32 + ((err * rate) >> 10)).clamp(16, 65520) as u32;
        if cnt < 511 {
            cnt += 1;
        }
        self.t[s] = (new_p << 10) | cnt;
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

    /// Ищет или выделяет 16-байтный слот для хэша `h` (вызывается на `bpos == 0` и `bpos == 4`).
    #[inline(always)]
    fn select_nibble(&mut self, h: u64) {
        let bucket = (h as usize) & self.bucket_mask;
        let base = bucket << 6;
        let mut tag = ((h >> 32) as u8) ^ ((h >> 48) as u8);
        if tag == 0 {
            tag = 1;
        }
        let d = &mut self.data;
        // Проверяем 4 слота в одной 64-байтной кэш-линии
        if d[base] == tag {
            self.cur_slot_off = base;
            return;
        }
        if d[base + 16] == tag {
            self.cur_slot_off = base + 16;
            return;
        }
        if d[base + 32] == tag {
            self.cur_slot_off = base + 32;
            return;
        }
        if d[base + 48] == tag {
            self.cur_slot_off = base + 48;
            return;
        }
        // Вытесняем пустой или наименее «зрелый» слот (по состоянию корневого бита slot[1])
        let mut victim = base;
        let mut min_prio = u32::MAX;
        for k in 0..4usize {
            let off = base + (k << 4);
            if d[off] == 0 {
                victim = off;
                break;
            }
            let pr = d[off + 1] as u32;
            if pr < min_prio {
                min_prio = pr;
                victim = off;
            }
        }
        d[victim] = tag;
        // Обнуляем 15 состояний нового слота
        d[victim + 1..victim + 16].fill(0);
        self.cur_slot_off = victim;
    }

    /// Предсказывает текущий бит по индексу в полубайтовом дереве (`nibble_idx` в `1..=15`).
    #[inline(always)]
    fn predict(&mut self, nibble_idx: usize) -> u16 {
        self.cur_nibble_idx = nibble_idx;
        let st = self.data[self.cur_slot_off + nibble_idx];
        self.sm.predict(st)
    }

    #[inline(always)]
    fn update(&mut self, bit: bool) {
        let pos = self.cur_slot_off + self.cur_nibble_idx;
        let st = self.data[pos] as usize;
        self.data[pos] = STATE_TABLE[st][bit as usize];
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
        self.last_idx = idx;
        self.sm.predict(self.states[idx])
    }

    #[inline(always)]
    fn update(&mut self, bit: bool) {
        let st = self.states[self.last_idx] as usize;
        self.states[self.last_idx] = STATE_TABLE[st][bit as usize];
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
        if self.match_len == 0 {
            return 2048;
        }
        let exp_bit = ((self.expected_byte >> (7 - bpos)) & 1) != 0;
        let l_idx = match self.match_len {
            1..=4 => 1,
            5..=6 => 2,
            7..=8 => 3,
            9..=11 => 4,
            12..=15 => 5,
            16..=20 => 6,
            21..=27 => 7,
            28..=36 => 8,
            37..=48 => 9,
            49..=64 => 10,
            65..=88 => 11,
            89..=120 => 12,
            121..=160 => 13,
            161..=210 => 14,
            _ => 15,
        };
        let pm_idx = (l_idx << 3) | bpos;
        self.last_pm_idx = pm_idx;
        let p = ((self.prob_map[pm_idx] >> 14) as u16).clamp(2048, 4092);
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

/// Быстрый автодетект фиксированной длины записи `L` (`4..=128`) для бинарных таблиц (напр. `sao`, `L=28`).
/// Для текстов (доля печатных ASCII >= 85%) всегда возвращает `0` (активен текстовый `col_tag`).
fn detect_record_len(data: &[u8]) -> u8 {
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
    // Автокорреляция по ненулевым неповторяющимся байтам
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

/// Быстрая оценка размера `NS-CM` на выборке (до 256 КиБ) с компактным `mem_level = 0` (~4 МБ в L3).
pub(crate) fn cm_sample_size(sample: &[u8]) -> Option<usize> {
    let record_len = detect_record_len(sample);
    encode_cm_payload_with(sample, 0, record_len).map(|v| v.len())
}

/// Сжимает блок данных с помощью `NS-CM`.
/// Формат payload: `[mem_level: u8] [record_len: u8] [rc_bytes...]`.
pub(crate) fn encode_cm_payload(data: &[u8]) -> Option<Vec<u8>> {
    let n = data.len();
    let mem_level: u8 = if n < 1024 * 1024 {
        0
    } else if n < 16 * 1024 * 1024 {
        1
    } else {
        2
    };
    let record_len = detect_record_len(data);
    encode_cm_payload_with(data, mem_level, record_len)
}

fn encode_cm_payload_with(data: &[u8], mem_level: u8, record_len: u8) -> Option<Vec<u8>> {
    let n = data.len();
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

/// Распаковывает блок `NS-CM` (`mode = 15`).
pub(crate) fn decode_cm_payload(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    if *pos + 2 > data.len() {
        return Err("Неожиданный конец заголовка NS-CM".into());
    }
    let mem_level = data[*pos];
    let record_len = data[*pos + 1];
    *pos += 2;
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

    for cur_pos in 0..orig_n {
        if (cur_pos & (CANCEL_CHECK_INTERVAL - 1)) == 0 && is_cancelled() {
            return Err("Операция отменена пользователем".into());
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
        assert_eq!(detect_record_len(&recs), 28);
        let payload = encode_cm_payload(&recs).expect("cm encode records failed");
        assert_eq!(payload[1], 28);
        let mut pos = 0usize;
        let dec = decode_cm_payload(&payload, &mut pos, recs.len()).expect("cm decode records failed");
        assert_eq!(dec, recs);

        // Защита от битых заголовков
        let mut p0 = 0usize;
        assert!(decode_cm_payload(&[], &mut p0, 10).is_err());
        let mut p1 = 0usize;
        assert!(decode_cm_payload(&[9, 0, 0, 0, 0, 0], &mut p1, 10).is_err());
        let mut p2 = 0usize;
        assert!(decode_cm_payload(&[0, 2, 0, 0, 0, 0], &mut p2, 10).is_err());
    }

    #[test]
    #[ignore]
    fn bench_cm_enwik8_slice() {
        use std::time::Instant;
        let path = r"C:\Users\Alexander\.gemini\antigravity\brain\5881673d-0559-4400-83a0-1577d6f329c8\scratch\bench_tools\enwik8";
        let full = std::fs::read(path).expect("enwik8 not found");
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
