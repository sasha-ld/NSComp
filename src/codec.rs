use crate::bwt::*;
use crate::entropy::{AdapProb, DualProb16 as DualProb, RangeDecoder, RangeEncoder, read_varint, write_varint};
use crate::lrm::*;
pub(crate) use crate::lz_dp::{decompress_block_lz_dp, encode_lz_dp_payload_fast};
use crate::lz_dp::*;
use crate::precomp::*;
pub(crate) use crate::prefilters::is_binary_block;
use crate::prefilters::*;
use crate::rans::*;
use std::convert::TryInto;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

static CANCEL_REQUESTED: AtomicBool = AtomicBool::new(false);

pub fn request_cancel() {
    CANCEL_REQUESTED.store(true, Ordering::Relaxed);
}

pub fn reset_cancel() {
    CANCEL_REQUESTED.store(false, Ordering::Relaxed);
}

#[inline]
pub fn is_cancelled() -> bool {
    CANCEL_REQUESTED.load(Ordering::Relaxed)
}

#[cfg(windows)]
pub fn total_system_ram_bytes() -> u64 {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 && st.ull_total_phys > 0 {
        st.ull_total_phys
    } else {
        16 * 1024 * 1024 * 1024
    }
}

#[cfg(not(windows))]
pub fn total_system_ram_bytes() -> u64 {
    16 * 1024 * 1024 * 1024
}

pub const MAGIC_V11: &[u8; 4] = b"NS11";
pub const MAGIC: &[u8; 4] = b"NS12";
pub const NUM_CAP: usize = 3;
const NUM_CAP_V2: usize = 5;
pub(crate) const CANCEL_CHECK_INTERVAL: usize = 64 * 1024;
const OP_CONTEXTS: usize = 5;
const OP_STATE_CONTEXTS: usize = 9;
const SYM_CONTEXTS: usize = 6;
const SYM_ALPHABET: usize = 16;
#[allow(dead_code)]
const SEG_SIZE_O0: usize = 65_536;
const SEG_SIZE_O1: usize = 131_072;

const TOK_RUNA: u16 = 0;
const TOK_RUNB: u16 = 1;
const TOK_SYM: u16 = 2;
const TOK_END: u16 = 3;
const TOK_NUM_BASE: u16 = 4;
const OP_ALPHABET: usize = TOK_NUM_BASE as usize + NUM_CAP + 1; // 4 + 4 = 8 (n_idx 0..=3)

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CompressMode {
    Fast,
    Auto,
    Ultra,
    BwtNs,
    Lzp,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct BlockStats {
    pub raw: usize,
    pub bwt_ns: usize,
    pub lzp: usize,
    pub lz: usize,
    pub precomp: usize,
}

#[inline]
fn op_context(prev: u16) -> usize {
    match prev {
        TOK_RUNA | TOK_RUNB => 0,
        TOK_SYM => 1,
        TOK_END => 4,
        TOK_NUM_BASE => 2,
        _ => 3,
    }
}

#[inline]
fn op_state_context(prev: u16, from_sym: bool) -> u8 {
    match prev {
        TOK_RUNA | TOK_RUNB => 0,
        TOK_SYM => if from_sym { 1 } else { 2 },
        TOK_NUM_BASE => if from_sym { 3 } else { 4 },
        TOK_END => if from_sym { 5 } else { 6 },
        _ => if from_sym { 7 } else { 8 },
    }
}

#[inline]
fn sym_len_context(eligible_len: usize) -> u8 {
    match eligible_len {
        0..=2 => 0,
        3..=4 => 1,
        5..=8 => 2,
        9..=16 => 3,
        17..=32 => 4,
        _ => 5,
    }
}

// 16-символьное кодирование ранга 0..=255 + доп. биты (минимальная таблица rANS)
#[allow(dead_code)]
#[inline]
fn encode_sym_rank(rank: usize) -> (u16, u32, u8) {
    match rank {
        0..=7 => (rank as u16, 0, 0),
        8..=9 => (8, (rank - 8) as u32, 1),
        10..=11 => (9, (rank - 10) as u32, 1),
        12..=15 => (10, (rank - 12) as u32, 2),
        16..=23 => (11, (rank - 16) as u32, 3),
        24..=39 => (12, (rank - 24) as u32, 4),
        40..=71 => (13, (rank - 40) as u32, 5),
        72..=135 => (14, (rank - 72) as u32, 6),
        _ => (15, (rank - 136) as u32, 7),
    }
}

#[inline]
fn sym_rank_base_bits(sym: u16) -> (usize, u8) {
    match sym {
        0..=7 => (sym as usize, 0),
        8 => (8, 1),
        9 => (10, 1),
        10 => (12, 2),
        11 => (16, 3),
        12 => (24, 4),
        13 => (40, 5),
        14 => (72, 6),
        _ => (136, 7),
    }
}

#[allow(dead_code)]
struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self { bytes: Vec::new(), cur: 0, bits: 0 }
    }
    #[inline]
    fn push(&mut self, val: u32, nbits: u8) {
        for i in 0..nbits {
            if ((val >> i) & 1) != 0 {
                self.cur |= 1 << self.bits;
            }
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, byte_pos: 0, bit_pos: 0 }
    }
    #[inline]
    fn read(&mut self, nbits: u8) -> Result<usize, String> {
        let mut val = 0usize;
        for i in 0..nbits {
            if self.byte_pos >= self.bytes.len() {
                return Err("Неожиданный конец битового потока sym_extra".into());
            }
            let bit = (self.bytes[self.byte_pos] >> self.bit_pos) & 1;
            val |= (bit as usize) << i;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
        }
        Ok(val)
    }
}

fn slice_entropies(s: &[u8]) -> (f64, f64) {
    let n = s.len();
    if n < 2 {
        return (0.0, 0.0);
    }
    let mut cnt0 = [0u32; 256];
    let mut cnt_d = [0u32; 256];
    cnt0[s[0] as usize] += 1;
    for i in 1..n {
        let b = s[i];
        cnt0[b as usize] += 1;
        cnt_d[b.wrapping_sub(s[i - 1]) as usize] += 1;
    }
    let t0 = n as f64;
    let td = (n - 1) as f64;
    let mut h0 = 0.0f64;
    let mut hd = 0.0f64;
    for i in 0..256 {
        if cnt0[i] > 0 {
            let p = (cnt0[i] as f64) / t0;
            h0 -= p * p.log2();
        }
        if cnt_d[i] > 0 {
            let p = (cnt_d[i] as f64) / td;
            hd -= p * p.log2();
        }
    }
    (h0, hd)
}

// Сверхбыстрый фазонезависимый пробник дальних 8-байтных повторов (content-defined anchor: b & 0x0F == 0)
// SWAR 8 байт за итерацию: ловит повторы с ЛЮБЫМ периодом на скорости ~15 ГБ/с!
fn has_long_repeats(data: &[u8]) -> bool {
    let n = data.len();
    if n < 64 {
        return false;
    }
    let mut table = vec![u32::MAX; 65_536];
    let mut hits = 0usize;
    let limit = n - 8;
    let mut i = 4usize;
    while i <= limit {
        // SWAR-пропуск 8 байт за раз, если ни у одного байта в [i-4..i+4) не выполняется (b & 0x0F) == 0
        if i + 4 <= n {
            let w = u64::from_le_bytes(data[i - 4..i + 4].try_into().unwrap());
            let m = w & 0x0F0F_0F0F_0F0F_0F0F;
            let z = m.wrapping_sub(0x0101_0101_0101_0101) & !m & 0x8080_8080_8080_8080;
            if z == 0 {
                i += 8;
                continue;
            }
            i += (z.trailing_zeros() >> 3) as usize;
            if i > limit {
                break;
            }
        }
        let v = u32::from_le_bytes([data[i - 4], data[i - 3], data[i - 2], data[i - 1]]);
        if (v & 0x0F) != 0 {
            i += 1;
            continue;
        }
        let h = (v.wrapping_mul(0x9E37_79B1) >> 16) as usize;
        let prev = table[h];
        table[h] = i as u32;
        if prev != u32::MAX {
            let p = prev as usize;
            if data[p..p + 8] == data[i..i + 8] {
                hits += 1;
                if hits >= 4 {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

enum NoiseClass {
    Normal,
    MixedTailNoise, // Начало сжимаемо (напр. MZ-загрузчик), середина и конец — криптошум -> только LZP vs RAW
    PureNoise,      // Весь блок криптошум без повторов -> сразу RAW
}

fn classify_noise(data: &[u8]) -> NoiseClass {
    let n = data.len();
    if n < 65_536 {
        return NoiseClass::Normal;
    }
    // 8 равномерных срезов по 4 КБ: не срывается в тяжёлый BWT из-за случайных 200Б заголовков в PDF!
    // Смещение Шеннона на 4 КБ равномерного шума ~ -0.045 бит -> шум даёт ~7.955 бит/байт
    const WINDOWS: usize = 8;
    const SL: usize = 4_096;
    let step = (n - SL) / (WINDOWS - 1);
    let mut noisy_cnt = 0usize;
    for w in 0..WINDOWS {
        let off = w * step;
        let (h0, hd) = slice_entropies(&data[off..off + SL]);
        if h0 > 7.925 && hd > 7.915 {
            noisy_cnt += 1;
        }
    }
    if noisy_cnt == WINDOWS {
        if has_long_repeats(data) {
            NoiseClass::MixedTailNoise
        } else {
            NoiseClass::PureNoise
        }
    } else if noisy_cnt >= 6 {
        NoiseClass::MixedTailNoise
    } else {
        NoiseClass::Normal
    }
}



fn wrap_block(n: usize, mode: u8, payload: &[u8]) -> Vec<u8> {
    let mut block = Vec::with_capacity(9 + payload.len());
    block.extend_from_slice(&(n as u32).to_le_bytes());
    block.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    block.push(mode);
    block.extend_from_slice(payload);
    block
}

// --- Режим 1: BWT + RLE-серии + твоя схема numbers/symbols (32-байтная маска + 16-символьный sym_tokens + barrier + LIFO) + rANS ---
#[allow(dead_code)]
fn encode_bwt_ns_payload(bwt: &[u8], primary: u32) -> Vec<u8> {
    let n = bwt.len();
    let mut mask = [0u8; 32];
    let mut run_chars: Vec<u8> = Vec::with_capacity(n / 2 + 1);
    let mut run_extra: Vec<usize> = Vec::with_capacity(n / 2 + 1);

    let mut idx = 0usize;
    while idx < n {
        let ch = bwt[idx];
        mask[(ch >> 3) as usize] |= 1 << (ch & 7);
        let start = idx;
        idx += 1;
        while idx < n && bwt[idx] == ch {
            idx += 1;
        }
        run_chars.push(ch);
        run_extra.push(idx - start - 1);
    }

    let m = run_chars.len();
    let mut next_occ = vec![usize::MAX; m];
    let mut last_seen = [usize::MAX; 256];
    for i in (0..m).rev() {
        let b = run_chars[i] as usize;
        next_occ[i] = last_seen[b];
        last_seen[b] = i;
    }

    let mut symbols: Vec<(u8, i32)> = Vec::with_capacity(256);
    for b in 0..256usize {
        if (mask[b >> 3] & (1 << (b & 7))) != 0 {
            symbols.push((b as u8, -1));
        }
    }

    let mut fixed = vec![-1i16; m];
    let mut numbers: Vec<usize> = Vec::with_capacity(NUM_CAP + 3);
    let mut free_ptr = 0usize;
    let mut prev_pos = [-1i32; 256];
    let mut ewma_gap = [64i32; 256];
    let mut keys = [0u64; 256];

    let mut sym_tokens: Vec<u16> = Vec::new();
    let mut sym_ctxs: Vec<u8> = Vec::new();
    let mut sym_extra = BitWriter::new();
    let mut op_tokens: Vec<u16> = Vec::with_capacity(m + m / 4);
    let mut op_ctxs: Vec<u8> = Vec::with_capacity(m + m / 4);
    let mut prev_op = TOK_END;

    for pos in 0..m {
        let ch = run_chars[pos];
        let next_pos = next_occ[pos];

        while numbers.len() <= NUM_CAP + 1 && free_ptr < m {
            numbers.push(free_ptr);
            free_ptr += 1;
        }

        let from_sym = fixed[pos] < 0;
        let pos_i32 = pos as i32;
        if from_sym {
            debug_assert_eq!(numbers[0], pos);
            numbers.remove(0);

            // O(k) поиск ранга без сортировки в упакованных u64: ((sc << 8) | lifo_order)
            let mut el_len = 0usize;
            let mut target_sym_idx = 0usize;
            let mut target_key = 0u64;
            for i in (0..symbols.len()).rev() {
                let (c, bar) = symbols[i];
                if bar < pos_i32 {
                    let sc = if bar < 0 {
                        1_000_000_000u64
                    } else {
                        ((pos_i32 - bar) as u64) + (ewma_gap[c as usize] as u64)
                    };
                    let k = (sc << 8) | (el_len as u64);
                    keys[el_len] = k;
                    if c == ch {
                        target_sym_idx = i;
                        target_key = k;
                    }
                    el_len += 1;
                }
            }

            if el_len > 1 {
                let mut rank = 0usize;
                for j in 0..el_len {
                    if keys[j] < target_key {
                        rank += 1;
                    }
                }
                let (sym_tok, ex_val, ex_bits) = encode_sym_rank(rank);
                sym_tokens.push(sym_tok);
                sym_ctxs.push(sym_len_context(el_len));
                if ex_bits > 0 {
                    sym_extra.push(ex_val, ex_bits);
                }
            }
            symbols.remove(target_sym_idx);
            fixed[pos] = ch as i16;

            while numbers.len() <= NUM_CAP + 1 && free_ptr < m {
                numbers.push(free_ptr);
                free_ptr += 1;
            }
        }

        if prev_pos[ch as usize] >= 0 {
            let g = pos_i32 - prev_pos[ch as usize];
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) >> 2;
        }
        prev_pos[ch as usize] = pos_i32;

        let mut extra = run_extra[pos];
        if extra > 0 {
            let mut first = true;
            while extra > 0 {
                let rtok = if extra % 2 == 1 {
                    extra = (extra - 1) / 2;
                    TOK_RUNA
                } else {
                    extra = (extra - 2) / 2;
                    TOK_RUNB
                };
                op_ctxs.push(op_state_context(prev_op, if first { from_sym } else { false }));
                op_tokens.push(rtok);
                prev_op = rtok;
                first = false;
            }
        }

        let next_tok = if next_pos == usize::MAX {
            TOK_END
        } else {
            let mut found = None;
            let mut valid_idx = 0usize;
            for (raw_i, &slot) in numbers.iter().enumerate() {
                if slot == pos + 1 {
                    continue;
                }
                if valid_idx > NUM_CAP {
                    break;
                }
                if slot == next_pos {
                    found = Some((raw_i, valid_idx));
                    break;
                }
                valid_idx += 1;
            }
            if let Some((raw_i, v_idx)) = found {
                numbers.remove(raw_i);
                fixed[next_pos] = ch as i16;
                TOK_NUM_BASE + (v_idx as u16)
            } else {
                // Последний проверенный валидный слот — точный барьер для next_pos
                let mut barrier = pos as i32;
                let mut v = 0usize;
                for &slot in &numbers {
                    if slot == pos + 1 {
                        continue;
                    }
                    if v > NUM_CAP {
                        break;
                    }
                    barrier = slot as i32;
                    v += 1;
                }
                symbols.push((ch, barrier));
                TOK_SYM
            }
        };
        op_ctxs.push(op_state_context(prev_op, from_sym));
        op_tokens.push(next_tok);
        prev_op = next_tok;
    }

    let sym_extra_bytes = sym_extra.finish();
    let sym_rans0 = rans_encode_seg0(&sym_tokens, SYM_ALPHABET, SEG_SIZE_O0);
    let (sym_mode, sym_rans) = if sym_tokens.len() >= 256 {
        let sym_rans1 = rans_encode_ctx_seg(&sym_tokens, &sym_ctxs, SYM_ALPHABET, SYM_CONTEXTS, SEG_SIZE_O1);
        if sym_rans1.len() < sym_rans0.len() {
            (1u8, sym_rans1)
        } else {
            (0u8, sym_rans0)
        }
    } else {
        (0u8, sym_rans0)
    };

    let op_rans0 = rans_encode_seg0(&op_tokens, OP_ALPHABET, SEG_SIZE_O0);
    let mut op_mode = 0u8;
    let mut op_rans = op_rans0;
    if op_tokens.len() >= 1024 {
        let op_rans1 = rans_encode_seg_order1(
            &op_tokens,
            OP_ALPHABET,
            OP_CONTEXTS,
            SEG_SIZE_O1,
            op_context,
            TOK_END,
        );
        if op_rans1.len() < op_rans.len() {
            op_mode = 1;
            op_rans = op_rans1;
        }
        let op_rans2 = rans_encode_ctx_seg(
            &op_tokens,
            &op_ctxs,
            OP_ALPHABET,
            OP_STATE_CONTEXTS,
            SEG_SIZE_O1,
        );
        if op_rans2.len() < op_rans.len() {
            op_mode = 2;
            op_rans = op_rans2;
        }
    }

    let mut payload = Vec::with_capacity(48 + sym_rans.len() + sym_extra_bytes.len() + op_rans.len());
    payload.extend_from_slice(&primary.to_le_bytes());
    write_varint(&mut payload, m);
    payload.extend_from_slice(&mask);
    payload.push(sym_mode);
    payload.extend_from_slice(&sym_rans);
    write_varint(&mut payload, sym_extra_bytes.len());
    payload.extend_from_slice(&sym_extra_bytes);
    payload.push(op_mode);
    payload.extend_from_slice(&op_rans);
    payload
}

// --- NS12: Адаптивный бинарный Range Coder (DualProb из crate::entropy) + BWT-NS v2 (NUM_CAP=5 + last_after) ---
#[inline]
fn rank_octave(rem: usize) -> usize {
    (32 - ((rem + 2) as u32).leading_zeros() - 2) as usize
}

#[inline(always)]
fn gap_bucket(g: i32) -> usize {
    let v = (g.max(0) as u32) | 3;
    (30u32.saturating_sub(v.leading_zeros()) as usize).min(5)
}

#[inline(always)]
fn run_bucket(r: i32) -> usize {
    (r > 4) as usize + (r > 16) as usize + (r > 48) as usize
}

pub(crate) struct BwtNsModel {
    rank0: [DualProb; 24],    // el_b (0..6) * 4 + r0_hist (0..4)
    rank1: [DualProb; 6],     // el_b
    rank2: [DualProb; 6],     // el_b
    rank3: [DualProb; 6],     // el_b
    rank_oct: [DualProb; 7],  // octave 0..7
    rank_msb: [DualProb; 7],  // MSB of octave offset
    has_run: [DualProb; 16],  // from_sym(2) * run_b(4) * prev_had_run(2)
    run_digit: [DualProb; 16],// depth 0..16
    run_cont: [DualProb; 16], // depth 0..16
    is_num: [DualProb; 48],   // from_sym(2) * had_run(2) * prev_was_num(2) * gap_b(6)
    num_idx: [DualProb; 30],  // k(0..5) * gap_b(6)
    is_end: [DualProb; 2],    // from_sym(2)
}

impl BwtNsModel {
    fn new() -> Self {
        Self {
            rank0: [DualProb::new(2048); 24],
            rank1: [DualProb::new(1536); 6],
            rank2: [DualProb::new(1280); 6],
            rank3: [DualProb::new(1024); 6],
            rank_oct: [DualProb::new(2048); 7],
            rank_msb: [DualProb::new(2048); 7],
            has_run: [DualProb::new(1024); 16],
            run_digit: [DualProb::new(2048); 16],
            run_cont: [DualProb::new(1024); 16],
            is_num: [DualProb::new(2048); 48],
            num_idx: [DualProb::new(1536); 30],
            is_end: [DualProb::new(32); 2],
        }
    }

    #[inline]
    pub(crate) fn enc_bit(rc: &mut RangeEncoder, dp: &mut DualProb, bit: bool) {
        rc.encode_bit(bit, dp.prob());
        dp.update(bit);
    }

    #[inline]
    pub(crate) fn dec_bit(rc: &mut RangeDecoder, dp: &mut DualProb) -> bool {
        let bit = rc.decode_bit(dp.prob());
        dp.update(bit);
        bit
    }

    #[allow(dead_code)]
    fn encode_rank(&mut self, rc: &mut RangeEncoder, rank: usize, el_len: usize, r0_hist: &mut usize) {
        let el_b = sym_len_context(el_len) as usize;
        let is_r0 = rank == 0;
        Self::enc_bit(rc, &mut self.rank0[el_b * 4 + *r0_hist], is_r0);
        *r0_hist = ((*r0_hist << 1) | (is_r0 as usize)) & 3;
        if is_r0 || el_len == 2 {
            return;
        }
        let is_r1 = rank == 1;
        Self::enc_bit(rc, &mut self.rank1[el_b], is_r1);
        if is_r1 || el_len == 3 {
            return;
        }
        let is_r2 = rank == 2;
        Self::enc_bit(rc, &mut self.rank2[el_b], is_r2);
        if is_r2 || el_len == 4 {
            return;
        }
        let is_r3 = rank == 3;
        Self::enc_bit(rc, &mut self.rank3[el_b], is_r3);
        if is_r3 || el_len == 5 {
            return;
        }
        let rem = rank - 4;
        let max_rem = el_len - 5;
        let oct = rank_octave(rem);
        let max_oct = rank_octave(max_rem);
        for o in 0..max_oct {
            let eq = oct == o;
            Self::enc_bit(rc, &mut self.rank_oct[o], eq);
            if eq {
                break;
            }
        }
        let base = (2usize << oct) - 2;
        let bits = oct + 1;
        let half = 1usize << (bits - 1);
        let off = rem - base;
        let max_off = (max_rem - base).min((1usize << bits) - 1);
        if max_off >= half {
            let msb = off >= half;
            Self::enc_bit(rc, &mut self.rank_msb[oct], msb);
            if bits > 1 {
                rc.encode_direct(off & (half - 1), bits - 1);
            }
        } else if bits > 1 {
            rc.encode_direct(off, bits - 1);
        }
    }

    fn decode_rank(&mut self, rc: &mut RangeDecoder, el_len: usize, r0_hist: &mut usize) -> usize {
        let el_b = sym_len_context(el_len) as usize;
        let is_r0 = Self::dec_bit(rc, &mut self.rank0[el_b * 4 + *r0_hist]);
        *r0_hist = ((*r0_hist << 1) | (is_r0 as usize)) & 3;
        if is_r0 {
            return 0;
        }
        if el_len == 2 {
            return 1;
        }
        if Self::dec_bit(rc, &mut self.rank1[el_b]) {
            return 1;
        }
        if el_len == 3 {
            return 2;
        }
        if Self::dec_bit(rc, &mut self.rank2[el_b]) {
            return 2;
        }
        if el_len == 4 {
            return 3;
        }
        if Self::dec_bit(rc, &mut self.rank3[el_b]) {
            return 3;
        }
        if el_len == 5 {
            return 4;
        }
        let max_rem = el_len - 5;
        let max_oct = rank_octave(max_rem);
        let mut oct = max_oct;
        for o in 0..max_oct {
            if Self::dec_bit(rc, &mut self.rank_oct[o]) {
                oct = o;
                break;
            }
        }
        let base = (2usize << oct) - 2;
        let bits = oct + 1;
        let half = 1usize << (bits - 1);
        let max_off = (max_rem - base).min((1usize << bits) - 1);
        let off = if max_off >= half {
            let msb = Self::dec_bit(rc, &mut self.rank_msb[oct]);
            let low = if bits > 1 { rc.decode_direct(bits - 1) } else { 0 };
            if msb { half | low } else { low }
        } else if bits > 1 {
            rc.decode_direct(bits - 1)
        } else {
            0
        };
        4 + base + off
    }
}

#[allow(dead_code)]
fn encode_bwt_ns_v2_payload(bwt: &[u8], primary: u32) -> Vec<u8> {
    let n = bwt.len();
    let mut mask = [0u8; 32];
    let mut run_chars: Vec<u8> = Vec::with_capacity(n / 2 + 1);
    let mut run_extra: Vec<usize> = Vec::with_capacity(n / 2 + 1);

    let mut idx = 0usize;
    while idx < n {
        let ch = bwt[idx];
        mask[(ch >> 3) as usize] |= 1 << (ch & 7);
        let start = idx;
        idx += 1;
        while idx < n && bwt[idx] == ch {
            idx += 1;
        }
        run_chars.push(ch);
        run_extra.push(idx - start - 1);
    }

    let m = run_chars.len();
    let mut next_occ = vec![usize::MAX; m];
    let mut last_seen = [usize::MAX; 256];
    for i in (0..m).rev() {
        let b = run_chars[i] as usize;
        next_occ[i] = last_seen[b];
        last_seen[b] = i;
    }

    let mut symbols: Vec<(u8, i32)> = Vec::with_capacity(256);
    for b in 0..256usize {
        if (mask[b >> 3] & (1 << (b & 7))) != 0 {
            symbols.push((b as u8, -1));
        }
    }

    let mut fixed = vec![-1i16; m];
    let mut numbers: Vec<usize> = Vec::with_capacity(NUM_CAP_V2 + 3);
    let mut free_ptr = 0usize;
    let mut prev_pos = [-1i32; 256];
    let mut ewma_gap = [64i32; 256];
    let mut ewma_run = [0i32; 256];
    let mut last_after = [[0u8; 2]; 256];
    let mut keys = [0u64; 256];

    let mut model = BwtNsModel::new();
    let mut rc = RangeEncoder::with_capacity(n / 3 + 64);
    let mut r0_hist = 0usize;
    let mut prev_ch = 0u8;
    let mut prev_had_run = false;
    let mut prev_was_num = false;

    for pos in 0..m {
        let ch = run_chars[pos];
        let next_pos = next_occ[pos];

        while numbers.len() <= NUM_CAP_V2 + 1 && free_ptr < m {
            numbers.push(free_ptr);
            free_ptr += 1;
        }

        let from_sym = fixed[pos] < 0;
        let pos_i32 = pos as i32;
        if from_sym {
            debug_assert_eq!(numbers[0], pos);
            numbers.remove(0);

            let la = last_after[prev_ch as usize];
            let mut el_len = 0usize;
            let mut target_sym_idx = 0usize;
            let mut target_key = 0u64;
            for i in (0..symbols.len()).rev() {
                let (c, bar) = symbols[i];
                if bar < pos_i32 {
                    let mut sc = if bar < 0 {
                        1_000_000_000u64
                    } else {
                        ((pos_i32 - bar) as u64) + (ewma_gap[c as usize] as u64)
                    };
                    if bar >= 0 && pos > 0 {
                        if c == la[0] {
                            sc >>= 2;
                        } else if c == la[1] {
                            sc = (sc * 2) / 3;
                        }
                    }
                    let k = (sc << 8) | (el_len as u64);
                    keys[el_len] = k;
                    if c == ch {
                        target_sym_idx = i;
                        target_key = k;
                    }
                    el_len += 1;
                }
            }

            if el_len > 1 {
                let mut rank = 0usize;
                for j in 0..el_len {
                    if keys[j] < target_key {
                        rank += 1;
                    }
                }
                model.encode_rank(&mut rc, rank, el_len, &mut r0_hist);
            }
            symbols.remove(target_sym_idx);
            fixed[pos] = ch as i16;

            while numbers.len() <= NUM_CAP_V2 + 1 && free_ptr < m {
                numbers.push(free_ptr);
                free_ptr += 1;
            }
        }

        if pos > 0 {
            let p = prev_ch as usize;
            if last_after[p][0] != ch {
                last_after[p][1] = last_after[p][0];
                last_after[p][0] = ch;
            }
        }
        prev_ch = ch;

        if prev_pos[ch as usize] >= 0 {
            let g = pos_i32 - prev_pos[ch as usize];
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) >> 2;
        }
        prev_pos[ch as usize] = pos_i32;

        // 1. Кодирование длины серии extra
        let raw_extra = run_extra[pos];
        let had_run = raw_extra > 0;
        let run_ctx = (from_sym as usize) * 8 + run_bucket(ewma_run[ch as usize]) * 2 + (prev_had_run as usize);
        BwtNsModel::enc_bit(&mut rc, &mut model.has_run[run_ctx], had_run);
        if had_run {
            let mut extra = raw_extra;
            let mut depth = 0usize;
            loop {
                let d_bit = if extra % 2 == 1 {
                    extra = (extra - 1) / 2;
                    false
                } else {
                    extra = (extra - 2) / 2;
                    true
                };
                let d_idx = depth.min(15);
                BwtNsModel::enc_bit(&mut rc, &mut model.run_digit[d_idx], d_bit);
                let cont = extra > 0;
                BwtNsModel::enc_bit(&mut rc, &mut model.run_cont[d_idx], cont);
                if !cont {
                    break;
                }
                depth += 1;
            }
        }
        ewma_run[ch as usize] = (ewma_run[ch as usize] * 3 + (raw_extra.min(64) as i32) * 16) >> 2;
        prev_had_run = had_run;

        // 2. Кодирование следующего вхождения next_pos
        let mut avail_slots = 0usize;
        let mut found = None;
        let mut barrier = pos_i32;
        for (raw_i, &slot) in numbers.as_slice().iter().enumerate() {
            if slot == pos + 1 {
                continue;
            }
            if avail_slots > NUM_CAP_V2 {
                break;
            }
            if slot == next_pos {
                found = Some((raw_i, avail_slots));
            }
            barrier = slot as i32;
            avail_slots += 1;
        }

        let gap_b = gap_bucket(ewma_gap[ch as usize]);
        let num_ctx = (((from_sym as usize) * 2 + (had_run as usize)) * 2 + (prev_was_num as usize)) * 6 + gap_b;

        if avail_slots > 0 {
            let is_num = found.is_some();
            BwtNsModel::enc_bit(&mut rc, &mut model.is_num[num_ctx], is_num);
            if let Some((raw_i, v_idx)) = found {
                for k in 0..avail_slots - 1 {
                    let eq = v_idx == k;
                    BwtNsModel::enc_bit(&mut rc, &mut model.num_idx[k * 6 + gap_b], eq);
                    if eq {
                        break;
                    }
                }
                numbers.remove(raw_i);
                fixed[next_pos] = ch as i16;
                prev_was_num = true;
            } else {
                let is_end = next_pos == usize::MAX;
                BwtNsModel::enc_bit(&mut rc, &mut model.is_end[from_sym as usize], is_end);
                if !is_end {
                    symbols.push((ch, barrier));
                }
                prev_was_num = false;
            }
        } else {
            // Если доступных слотов нет, next_pos гарантированно usize::MAX (0 бит!)
            prev_was_num = false;
        }
    }

    let rc_bytes = rc.finish();
    let mut payload = Vec::with_capacity(48 + rc_bytes.len());
    payload.extend_from_slice(&primary.to_le_bytes());
    write_varint(&mut payload, m);
    payload.extend_from_slice(&mask);
    write_varint(&mut payload, rc_bytes.len());
    payload.extend_from_slice(&rc_bytes);
    payload
}

fn select_eligible_sym_idx(
    items: &mut [u64; 256],
    el_len: usize,
    rank: usize,
    ctx: &str,
) -> Result<usize, String> {
    if rank >= el_len {
        return Err(format!("Повреждённый поток {}: ранг вне диапазона", ctx));
    }
    let chosen_item = match rank {
        0 => {
            let mut m0 = items[0];
            for &v in &items[1..el_len] {
                if v < m0 {
                    m0 = v;
                }
            }
            m0
        }
        1 => {
            let mut m0 = u64::MAX;
            let mut m1 = u64::MAX;
            for &v in &items[..el_len] {
                if v < m0 {
                    m1 = m0;
                    m0 = v;
                } else if v < m1 {
                    m1 = v;
                }
            }
            m1
        }
        2 => {
            let mut m0 = u64::MAX;
            let mut m1 = u64::MAX;
            let mut m2 = u64::MAX;
            for &v in &items[..el_len] {
                if v < m0 {
                    m2 = m1;
                    m1 = m0;
                    m0 = v;
                } else if v < m1 {
                    m2 = m1;
                    m1 = v;
                } else if v < m2 {
                    m2 = v;
                }
            }
            m2
        }
        3 => {
            let mut m0 = u64::MAX;
            let mut m1 = u64::MAX;
            let mut m2 = u64::MAX;
            let mut m3 = u64::MAX;
            for &v in &items[..el_len] {
                if v < m0 {
                    m3 = m2;
                    m2 = m1;
                    m1 = m0;
                    m0 = v;
                } else if v < m1 {
                    m3 = m2;
                    m2 = m1;
                    m1 = v;
                } else if v < m2 {
                    m3 = m2;
                    m2 = v;
                } else if v < m3 {
                    m3 = v;
                }
            }
            m3
        }
        _ => {
            let (_, nth, _) = items[..el_len].select_nth_unstable(rank);
            *nth
        }
    };
    Ok((chosen_item & 0xFF) as usize)
}

fn find_num_slot_raw_idx(numbers: &[usize], cur_pos: usize, target_v: usize) -> Option<usize> {
    let mut v = 0usize;
    for (i, &slot) in numbers.iter().enumerate() {
        if slot == cur_pos + 1 {
            continue;
        }
        if v == target_v {
            return Some(i);
        }
        v += 1;
    }
    None
}

fn decompress_block_bwt_ns_v2(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, false, false, false)
}

fn decompress_block_bwt_ns_v31(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, true, false, false)
}

fn decompress_block_bwt_ns_v32(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, true, true, false)
}

fn decompress_block_bwt_ns_v4(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, true, true, true)
}

fn decompress_block_bwt_ns_inner(
    data: &[u8],
    pos: &mut usize,
    orig_n: usize,
    use_q20_sse: bool,
    use_v32: bool,
    use_v4: bool,
) -> Result<Vec<u8>, String> {
    if *pos >= data.len() {
        return Err("Неожиданный конец заголовка префильтров NS12".into());
    }
    let flags = data[*pos];
    *pos += 1;
    let (esc, bwt_n) = if (flags & 2) != 0 {
        if *pos >= data.len() {
            return Err("Неожиданный конец escape Pre-LZP".into());
        }
        let e = data[*pos];
        *pos += 1;
        let flen = read_varint(data, pos)?;
        (e, flen)
    } else {
        (0u8, orig_n)
    };

    let n = bwt_n;
    if *pos + 4 > data.len() {
        return Err("Повреждённый сжатый блок NS12".into());
    }
    let primary = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    let mut anchors: Vec<u32> = Vec::new();
    if use_v32 {
        if *pos >= data.len() {
            return Err("Неожиданный конец заголовка якорей BWT-NS v3.2".into());
        }
        let num_anchors = data[*pos] as usize;
        *pos += 1;
        if num_anchors > 31 || *pos + num_anchors * 4 > data.len() {
            return Err("Повреждённая таблица якорей BWT-NS v3.2".into());
        }
        if num_anchors > 0 {
            anchors.reserve_exact(num_anchors);
            for _ in 0..num_anchors {
                let a = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
                *pos += 4;
                if a == 0 || (a as usize) > n || a == primary {
                    return Err("Некорректный индекс якоря BWT-NS v3.2".into());
                }
                anchors.push(a);
            }
        }
    }
    let m = read_varint(data, pos)?;
    if n > orig_n.saturating_mul(2).saturating_add(64)
        || m > n
        || (n > 1 && (primary == 0 || (primary as usize) > n))
    {
        return Err("Повреждённый заголовок BWT блока NS12".into());
    }
    if *pos + 32 > data.len() {
        return Err("Неожиданный конец маски алфавита NS12".into());
    }
    let mask = &data[*pos..*pos + 32];
    *pos += 32;

    let rc_len = read_varint(data, pos)?;
    if rc_len > data.len().saturating_sub(*pos) {
        return Err("Повреждённый поток RangeCoder NS12".into());
    }
    let mut rc = RangeDecoder::new(&data[*pos..*pos + rc_len])?;
    *pos += rc_len;

    // BWT-NS v3 (v0.24.0–v0.25.0):
    // flags & 0x40 == v3;
    // если shuf_code == 6 (без byte_shuffle): flags & 0x80 ? num_cap=0 : num_cap=2 (v0.25.0)
    // иначе (shuf_code 0..=5):                flags & 0x80 ? num_cap=3 : num_cap=5 (v0.24.0)
    if (flags & 0x40) != 0 {
        let shuf = (flags >> 3) & 7;
        let (num_cap, clean_flags) = if shuf == 6 {
            let cap = if (flags & 0x80) != 0 { 0usize } else { 2usize };
            (cap, flags & 0x07)
        } else {
            let cap = if (flags & 0x80) != 0 { 3usize } else { 5usize };
            (cap, flags & 0x3F)
        };
        let bwt = if use_v4 {
            decode_bwt_ns_v3_stream_impl::<AdapProb, true, true, true>(&mut rc, m, mask, n, num_cap)?
        } else if use_v32 {
            decode_bwt_ns_v3_stream_impl::<AdapProb, true, true, false>(&mut rc, m, mask, n, num_cap)?
        } else if use_q20_sse {
            decode_bwt_ns_v3_stream_impl::<DualProb, true, false, false>(&mut rc, m, mask, n, num_cap)?
        } else {
            decode_bwt_ns_v3_stream_impl::<DualProb, false, false, false>(&mut rc, m, mask, n, num_cap)?
        };
        let work = if anchors.is_empty() {
            bwt_decode(&bwt, primary)
        } else {
            bwt_decode_anchors(&bwt, primary, &anchors)
        };
        return undo_bwt_prefilters(work, clean_flags, esc, orig_n);
    }

    let mut symbols: Vec<(u8, i32)> = Vec::with_capacity(256);
    for b in 0..256usize {
        if (mask[b >> 3] & (1 << (b & 7))) != 0 {
            symbols.push((b as u8, -1));
        }
    }

    let mut fixed = Vec::new();
    fixed
        .try_reserve_exact(m)
        .map_err(|_| "Недостаточно памяти для распаковки BWT-NS v2".to_string())?;
    fixed.resize(m, -1i16);
    let mut numbers: Vec<usize> = Vec::with_capacity(NUM_CAP_V2 + 3);
    let mut free_ptr = 0usize;
    let mut prev_pos = [-1i32; 256];
    let mut ewma_gap = [64i32; 256];
    let mut ewma_run = [0i32; 256];
    let mut last_after = [[0u8; 2]; 256];
    let mut items = [0u64; 256];

    let mut model = BwtNsModel::new();
    let mut r0_hist = 0usize;
    let mut prev_ch = 0u8;
    let mut prev_had_run = false;
    let mut prev_was_num = false;
    let mut bwt = Vec::new();
    bwt.try_reserve_exact(n)
        .map_err(|_| "Недостаточно памяти для распаковки BWT-NS v2".to_string())?;

    for cur_pos in 0..m {
        while numbers.len() <= NUM_CAP_V2 + 1 && free_ptr < m {
            numbers.push(free_ptr);
            free_ptr += 1;
        }

        let from_sym = fixed[cur_pos] < 0;
        let pos_i32 = cur_pos as i32;
        let ch: u8 = if !from_sym {
            fixed[cur_pos] as u8
        } else {
            if numbers.is_empty() {
                return Err("Повреждённый поток BWT-NS v2: пустая очередь numbers".into());
            }
            numbers.remove(0);

            let la = last_after[prev_ch as usize];
            let mut el_len = 0usize;
            for i in (0..symbols.len()).rev() {
                let (c, bar) = symbols[i];
                if bar < pos_i32 {
                    let mut sc = if bar < 0 {
                        1_000_000_000u64
                    } else {
                        ((pos_i32 - bar) as u64) + (ewma_gap[c as usize] as u64)
                    };
                    if bar >= 0 && cur_pos > 0 {
                        if c == la[0] {
                            sc >>= 2;
                        } else if c == la[1] {
                            sc = (sc * 2) / 3;
                        }
                    }
                    items[el_len] = (sc << 16) | ((el_len as u64) << 8) | (i as u64);
                    el_len += 1;
                }
            }

            if el_len == 0 {
                return Err("Повреждённый поток BWT-NS v2: пустой список кандидатов".into());
            }

            let chosen_sym_idx = if el_len == 1 {
                (items[0] & 0xFF) as usize
            } else {
                let rank = model.decode_rank(&mut rc, el_len, &mut r0_hist);
                select_eligible_sym_idx(&mut items, el_len, rank, "BWT-NS v2")?
            };
            let (c, _) = symbols.remove(chosen_sym_idx);
            fixed[cur_pos] = c as i16;

            while numbers.len() <= NUM_CAP_V2 + 1 && free_ptr < m {
                numbers.push(free_ptr);
                free_ptr += 1;
            }
            c
        };

        if cur_pos > 0 {
            let p = prev_ch as usize;
            if last_after[p][0] != ch {
                last_after[p][1] = last_after[p][0];
                last_after[p][0] = ch;
            }
        }
        prev_ch = ch;

        if prev_pos[ch as usize] >= 0 {
            let g = pos_i32 - prev_pos[ch as usize];
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) >> 2;
        }
        prev_pos[ch as usize] = pos_i32;

        // 1. Декодирование серии extra
        let run_ctx = (from_sym as usize) * 8 + run_bucket(ewma_run[ch as usize]) * 2 + (prev_had_run as usize);
        let had_run = BwtNsModel::dec_bit(&mut rc, &mut model.has_run[run_ctx]);
        let mut extra = 0usize;
        if had_run {
            let mut weight = 1usize;
            let mut depth = 0usize;
            loop {
                let d_idx = depth.min(15);
                let d_bit = BwtNsModel::dec_bit(&mut rc, &mut model.run_digit[d_idx]);
                let digit = if d_bit { 2usize } else { 1usize };
                extra = extra.saturating_add(digit.saturating_mul(weight));
                if bwt.len().saturating_add(extra) >= n && bwt.len().saturating_add(extra) > n {
                    return Err("Повреждённый поток BWT-NS v2: длина серии превышает размер блока".into());
                }
                weight = weight.saturating_mul(2);
                let cont = BwtNsModel::dec_bit(&mut rc, &mut model.run_cont[d_idx]);
                if !cont {
                    break;
                }
                depth += 1;
            }
        }
        ewma_run[ch as usize] = (ewma_run[ch as usize] * 3 + (extra.min(64) as i32) * 16) >> 2;
        prev_had_run = had_run;

        if bwt.len().saturating_add(extra).saturating_add(1) > n {
            return Err("Повреждённый поток BWT-NS v2: переполнение буфера BWT".into());
        }
        for _ in 0..=extra {
            bwt.push(ch);
        }

        // 2. Декодирование следующего вхождения
        let mut avail_slots = 0usize;
        let mut barrier = pos_i32;
        for &slot in numbers.as_slice() {
            if slot == cur_pos + 1 {
                continue;
            }
            if avail_slots > NUM_CAP_V2 {
                break;
            }
            barrier = slot as i32;
            avail_slots += 1;
        }

        let gap_b = gap_bucket(ewma_gap[ch as usize]);
        let num_ctx = (((from_sym as usize) * 2 + (had_run as usize)) * 2 + (prev_was_num as usize)) * 6 + gap_b;

        if avail_slots > 0 {
            let is_num = BwtNsModel::dec_bit(&mut rc, &mut model.is_num[num_ctx]);
            if is_num {
                let mut target_v = avail_slots - 1;
                for k in 0..avail_slots - 1 {
                    if BwtNsModel::dec_bit(&mut rc, &mut model.num_idx[k * 6 + gap_b]) {
                        target_v = k;
                        break;
                    }
                }
                let raw_i = find_num_slot_raw_idx(&numbers, cur_pos, target_v)
                    .ok_or_else(|| "Повреждённый поток BWT-NS v2: некорректный индекс NUM".to_string())?;
                let target = numbers.remove(raw_i);
                fixed[target] = ch as i16;
                prev_was_num = true;
            } else {
                let is_end = BwtNsModel::dec_bit(&mut rc, &mut model.is_end[from_sym as usize]);
                if !is_end {
                    symbols.push((ch, barrier));
                }
                prev_was_num = false;
            }
        } else {
            prev_was_num = false;
        }
    }

    if bwt.len() != n {
        return Err(format!("Ошибка длины BWT-NS v2 блока: {} != {}", bwt.len(), n));
    }
    let work = bwt_decode(&bwt, primary);
    undo_bwt_prefilters(work, flags & 0x3F, esc, orig_n)
}

// --- Q20 Logistic Mixers + 17-point SSE (v0.28.0, общие для BWT-NS v3.1 и LZ-DualProb) ---
pub(crate) struct LogLut {
    stretch: [i16; 4096],
    squash: [u16; 4096],
}

impl LogLut {
    fn new() -> Self {
        let mut stretch = [0i16; 4096];
        let mut squash = [2048u16; 4096];
        for p in 1..4096usize {
            let pf = (p as f64) / 4096.0;
            let s = (256.0 * (pf / (1.0 - pf)).ln()).round() as i32;
            stretch[p] = s.clamp(-2047, 2047) as i16;
        }
        stretch[0] = stretch[1];
        for i in 0..4096usize {
            let x = (i as i32 - 2048) as f64 / 256.0;
            let q = (4096.0 / (1.0 + (-x).exp())).round() as i32;
            squash[i] = q.clamp(1, 4095) as u16;
        }
        Self { stretch, squash }
    }

    #[inline(always)]
    fn stretch(&self, p: u16) -> i32 {
        self.stretch[(p as usize) & 4095] as i32
    }

    #[inline(always)]
    fn squash(&self, x: i32) -> u16 {
        self.squash[(x + 2048).clamp(0, 4095) as usize]
    }
}

#[inline]
pub(crate) fn log_lut() -> &'static LogLut {
    static LUT: std::sync::OnceLock<LogLut> = std::sync::OnceLock::new();
    LUT.get_or_init(LogLut::new)
}

#[derive(Clone, Copy)]
pub(crate) struct LogMix2 {
    w: [i32; 2],
}
impl LogMix2 {
    pub(crate) const fn new(w0: i32, w1: i32) -> Self {
        Self { w: [w0 << 10, w1 << 10] }
    }
    #[inline(always)]
    pub(crate) fn predict(&self, lut: &LogLut, p0: u16, p1: u16) -> (u16, i32, i32) {
        let x0 = lut.stretch(p0);
        let x1 = lut.stretch(p1);
        let s = (((self.w[0] as i64) * (x0 as i64) + (self.w[1] as i64) * (x1 as i64)) >> 20) as i32;
        (lut.squash(s), x0, x1)
    }
    #[inline(always)]
    pub(crate) fn update(&mut self, bit: bool, p_mix: u16, x0: i32, x1: i32) {
        let err = ((bit as i32) << 12) - (p_mix as i32);
        self.w[0] = (self.w[0] + (err * x0) / 512).clamp(0, 2048 << 10);
        self.w[1] = (self.w[1] + (err * x1) / 512).clamp(0, 2048 << 10);
    }
}

#[derive(Clone, Copy)]
struct LogMix3 {
    w: [i32; 3],
}
impl LogMix3 {
    const fn new(w0: i32, w1: i32, w2: i32) -> Self {
        Self { w: [w0 << 10, w1 << 10, w2 << 10] }
    }
    #[inline(always)]
    fn predict(&self, lut: &LogLut, p0: u16, p1: u16, p2: u16) -> (u16, [i32; 3]) {
        let x0 = lut.stretch(p0);
        let x1 = lut.stretch(p1);
        let x2 = lut.stretch(p2);
        let s = (((self.w[0] as i64) * (x0 as i64)
            + (self.w[1] as i64) * (x1 as i64)
            + (self.w[2] as i64) * (x2 as i64))
            >> 20) as i32;
        (lut.squash(s), [x0, x1, x2])
    }
    #[inline(always)]
    fn update(&mut self, bit: bool, p_mix: u16, x: [i32; 3]) {
        let err = ((bit as i32) << 12) - (p_mix as i32);
        self.w[0] = (self.w[0] + (err * x[0]) / 512).clamp(0, 2048 << 10);
        self.w[1] = (self.w[1] + (err * x[1]) / 512).clamp(0, 2048 << 10);
        self.w[2] = (self.w[2] + (err * x[2]) / 512).clamp(0, 2048 << 10);
    }
}

#[derive(Clone, Copy)]
struct LogMix4 {
    w: [i32; 4],
}
impl LogMix4 {
    const fn new() -> Self {
        Self { w: [768 << 10, 128 << 10, 128 << 10, 64 << 10] }
    }
    const fn with_weights(w0: i32, w1: i32, w2: i32, w3: i32) -> Self {
        Self { w: [w0 << 10, w1 << 10, w2 << 10, w3 << 10] }
    }
    #[inline(always)]
    fn predict(&self, lut: &LogLut, p0: u16, p1: u16, p2: u16, p3: u16) -> (u16, [i32; 4]) {
        let x0 = lut.stretch(p0);
        let x1 = lut.stretch(p1);
        let x2 = lut.stretch(p2);
        let x3 = lut.stretch(p3);
        let s = (((self.w[0] as i64) * (x0 as i64)
            + (self.w[1] as i64) * (x1 as i64)
            + (self.w[2] as i64) * (x2 as i64)
            + (self.w[3] as i64) * (x3 as i64))
            >> 20) as i32;
        (lut.squash(s), [x0, x1, x2, x3])
    }
    #[inline(always)]
    fn update(&mut self, bit: bool, p_mix: u16, x: [i32; 4]) {
        let err = ((bit as i32) << 12) - (p_mix as i32);
        self.w[0] = (self.w[0] + (err * x[0]) / 512).clamp(0, 2048 << 10);
        self.w[1] = (self.w[1] + (err * x[1]) / 512).clamp(0, 2048 << 10);
        self.w[2] = (self.w[2] + (err * x[2]) / 512).clamp(0, 2048 << 10);
        self.w[3] = (self.w[3] + (err * x[3]) / 512).clamp(0, 2048 << 10);
    }
}

#[derive(Clone, Copy)]
struct LogMix6 {
    w: [i32; 6],
}
impl LogMix6 {
    const fn new() -> Self {
        Self {
            w: [512 << 10, 128 << 10, 128 << 10, 128 << 10, 64 << 10, 64 << 10],
        }
    }
    #[inline(always)]
    fn predict(&self, lut: &LogLut, p0: u16, p1: u16, p2: u16, p3: u16, p4: u16, p5: u16) -> (u16, [i32; 6]) {
        let x0 = lut.stretch(p0);
        let x1 = lut.stretch(p1);
        let x2 = lut.stretch(p2);
        let x3 = lut.stretch(p3);
        let x4 = lut.stretch(p4);
        let x5 = lut.stretch(p5);
        let s = (((self.w[0] as i64) * (x0 as i64)
            + (self.w[1] as i64) * (x1 as i64)
            + (self.w[2] as i64) * (x2 as i64)
            + (self.w[3] as i64) * (x3 as i64)
            + (self.w[4] as i64) * (x4 as i64)
            + (self.w[5] as i64) * (x5 as i64))
            >> 20) as i32;
        (lut.squash(s), [x0, x1, x2, x3, x4, x5])
    }
    #[inline(always)]
    fn update(&mut self, bit: bool, p_mix: u16, x: [i32; 6]) {
        let err = ((bit as i32) << 12) - (p_mix as i32);
        self.w[0] = (self.w[0] + (err * x[0]) / 512).clamp(0, 2048 << 10);
        self.w[1] = (self.w[1] + (err * x[1]) / 512).clamp(0, 2048 << 10);
        self.w[2] = (self.w[2] + (err * x[2]) / 512).clamp(0, 2048 << 10);
        self.w[3] = (self.w[3] + (err * x[3]) / 512).clamp(0, 2048 << 10);
        self.w[4] = (self.w[4] + (err * x[4]) / 512).clamp(0, 2048 << 10);
        self.w[5] = (self.w[5] + (err * x[5]) / 512).clamp(0, 2048 << 10);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SseRow {
    p: [u16; 17],
}
impl SseRow {
    pub(crate) fn new(lut: &LogLut) -> Self {
        let mut p = [0u16; 17];
        for i in 0..17 {
            let x = (i as i32 - 8) * 256;
            p[i] = lut.squash(x) << 4;
        }
        Self { p }
    }
    #[inline(always)]
    pub(crate) fn refine(&self, lut: &LogLut, prob: u16) -> (u16, usize, u32) {
        let st = (lut.stretch(prob) + 2048) as u32;
        let idx = ((st >> 8) as usize) & 15;
        let frac = st & 255;
        let p0 = self.p[idx] as u32;
        let p1 = self.p[idx + 1] as u32;
        let interp = ((p0 * (256 - frac) + p1 * frac) >> 12).max(1);
        let out = ((interp * 3 + prob as u32) >> 2) as u16;
        (out, idx, frac)
    }
    #[inline(always)]
    pub(crate) fn update(&mut self, bit: bool, idx: usize, frac: u32) {
        let slot = idx + ((frac >> 7) as usize);
        let v = self.p[slot] as u32;
        let dv = (if bit { 65535 - v } else { v }) >> 6;
        self.p[slot] = (if bit { v + dv } else { v - dv }) as u16;
    }
}

#[inline(always)]
fn bwt_ns_v31_o2_hash(prev2: u8, prev: u8, top_src: usize) -> usize {
    ((prev2 as usize).wrapping_mul(131) ^ ((prev as usize) << 2) ^ (top_src * 257)) & 1023
}

#[inline(always)]
fn bwt_ns_v4_o2_hash(prev2: u8, prev: u8, top_src: usize) -> usize {
    ((prev2 as usize).wrapping_mul(131) ^ ((prev as usize) << 6) ^ (top_src * 4099)) & 16383
}

#[inline(always)]
fn bwt_ns_v4_o3_hash(prev3: u8, prev2: u8, prev: u8, top_src: usize) -> usize {
    ((prev3 as usize).wrapping_mul(1009)
        ^ (prev2 as usize).wrapping_mul(131)
        ^ ((prev as usize) << 6)
        ^ (top_src * 4099))
        & 16383
}

#[inline(always)]
fn bwt_ns_v4_tp_hash(prev: u8, top: u8, top_src: usize) -> usize {
    ((prev as usize).wrapping_mul(257) ^ ((top as usize) << 5) ^ (top_src * 2053)) & 8191
}

#[inline(always)]
fn bwt_ns_v4_is_num_o2_hash(prev: u8, ch: u8, from_sym: bool) -> usize {
    ((prev as usize).wrapping_mul(131) ^ ((ch as usize) << 4) ^ ((from_sym as usize) * 2053)) & 4095
}

#[inline(always)]
fn bwt_ns_v4_prev_run_bucket(extra: usize) -> usize {
    (extra > 0) as usize + (extra > 1) as usize + (extra > 4) as usize
}

// --- BWT-NS v3 / v3.1 (v0.24.0–v0.28.0): Order-2 last_after2 + адаптивное дерево rank_bits + Q20 LogMix + 17-pt SSE ---
const BWT_NS_V3_CH_CLASS_LUT: [u8; 256] = {
    let mut t = [7u8; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = match i as u8 {
            0 => 0,
            b'\n' | b'\r' | b'\t' | b' ' => 1,
            b'0'..=b'9' => 2,
            b'a'..=b'z' => 3,
            b'A'..=b'Z' => 4,
            b'"' | b',' | b':' | b'{' | b'}' | b'[' | b']' | b'<' | b'>' | b'/' => 5,
            33..=126 => 6,
            _ => 7,
        };
        i += 1;
    }
    t
};

#[inline(always)]
fn bwt_ns_v3_ch_class(c: u8) -> usize {
    BWT_NS_V3_CH_CLASS_LUT[c as usize] as usize
}

pub(crate) trait ProbCell: Copy {
    fn new(init12: u16) -> Self;
    fn prob(&self) -> u16;
    fn update(&mut self, bit: bool);
}

impl ProbCell for DualProb {
    #[inline(always)]
    fn new(init12: u16) -> Self {
        DualProb::new(init12)
    }
    #[inline(always)]
    fn prob(&self) -> u16 {
        DualProb::prob(self)
    }
    #[inline(always)]
    fn update(&mut self, bit: bool) {
        DualProb::update(self, bit);
    }
}

impl ProbCell for AdapProb {
    #[inline(always)]
    fn new(init12: u16) -> Self {
        AdapProb::new(init12)
    }
    #[inline(always)]
    fn prob(&self) -> u16 {
        AdapProb::prob(self)
    }
    #[inline(always)]
    fn update(&mut self, bit: bool) {
        AdapProb::update(self, bit);
    }
}

pub(crate) struct BwtNsV3Model<P: ProbCell> {
    rank0: Vec<P>,         // 6 * 8 * 4 = 192
    rank1: Vec<P>,         // 6 * 4 * 4 = 96
    rank2: Vec<P>,         // 6 * 4 = 24
    rank3: Vec<P>,         // 6 * 4 = 24
    rank_oct: Vec<[P; 7]>, // 6 * 4 = 24
    rank_bits: [[P; 128]; 7],
    has_run_g: Vec<P>,     // 2 * 4 * 8 = 64
    has_run_ch: Vec<P>,    // 256 * 8 = 2048
    run_digit: Vec<P>,     // 16 * 8 * 4 = 512
    run_cont: Vec<P>,      // 16 * 2 * 4 * 2 = 256
    is_num_g: Vec<P>,      // 2 * 2 * 8 * 6 = 192
    is_num_ch: Vec<P>,     // 256 * 4 = 1024
    num_idx_u: Vec<P>,     // 8 * 6 * 8 = 384
    is_end_dp: [P; 2],

    // v3.1 Q20 LogMix + 17-pt SSE (аллоцируются только при Q20_SSE = true)
    rank0_prev: Vec<P>,
    rank0_top: Vec<P>,
    rank0_o2: Vec<P>,
    rank1_prev: Vec<P>,
    has_run_prev: Vec<P>,
    is_num_gap: Vec<P>,
    mix_rank0: Vec<LogMix4>,
    mix_rank1: Vec<LogMix2>,
    mix_has_run3: Vec<LogMix3>,
    mix_is_num3: Vec<LogMix3>,
    sse_rank0: Vec<SseRow>,
    sse_rank1: Vec<SseRow>,
    sse_has_run: Vec<SseRow>,
    sse_is_num: Vec<SseRow>,
    sse_run_digit: Vec<SseRow>,
    sse_run_cont: Vec<SseRow>,
    sse_num_idx: Vec<SseRow>,

    // v3.2: контекстный rank2+/rank_bits, короткие серии extra==1/2 по ch, num_idx по ch
    rank2_prev: Vec<P>,
    rank3_prev: Vec<P>,
    mix_rank2: Vec<LogMix2>,
    mix_rank3: Vec<LogMix2>,
    sse_rank2: Vec<SseRow>,
    sse_rank3: Vec<SseRow>,
    sse_rank_oct: Vec<SseRow>,
    rank_bits_v32: Vec<P>, // 4 * 7 * 128 = 3584
    sse_rank_bits: Vec<SseRow>,
    run_eq1_g: Vec<P>,     // 8 * 4 * 2 = 64
    run_eq1_ch: Vec<P>,    // 256 * 2 = 512
    mix_run_eq1: Vec<LogMix2>,    // 16
    sse_run_eq1: Vec<SseRow>,     // 16
    run_eq2_g: Vec<P>,     // 8 * 4 * 2 = 64
    run_eq2_ch: Vec<P>,    // 256 * 2 = 512
    mix_run_eq2: Vec<LogMix2>,    // 16
    sse_run_eq2: Vec<SseRow>,     // 16
    num_idx_ch: Vec<P>,    // 256 * 4 = 1024

    // v4 (mode = 13/14): Order-3/expanded Order-2/(prev,top) для rank0,
    // контекстный rank_oct_prev, prev_run_b + per-char run_digit/run_cont, Order-2 is_num
    rank0_o2_v4: Vec<P>,       // 16384
    rank0_o3_v4: Vec<P>,       // 16384
    rank0_tp_v4: Vec<P>,       // 8192
    mix_rank0_v4: Vec<LogMix6>,// 24
    sse_rank0_v4: Vec<SseRow>, // 64
    rank_oct_prev: Vec<[P; 7]>,// 256
    mix_rank_oct: Vec<LogMix2>,// 7
    has_run_prun: Vec<P>,      // 256 * 4 = 1024
    mix_has_run4: Vec<LogMix4>,// 16
    run_digit_ch: Vec<P>,      // 256 * 4 = 1024
    mix_run_digit: Vec<LogMix2>, // 8
    run_cont_ch: Vec<P>,       // 256 * 4 = 1024
    mix_run_cont: Vec<LogMix2>,// 8
    is_num_o2: Vec<P>,         // 4096
    mix_is_num4: Vec<LogMix4>, // 16
    rank1_top: Vec<P>,         // 256 * 2 = 512
    mix_rank1_v4: Vec<LogMix3>,// 12
    rank_bits_cls: Vec<P>,     // 8 * 7 * 128 = 7168
    mix_rank_bits: Vec<LogMix2>, // 7
    run_eq1_prun: Vec<P>,      // 256 * 4 = 1024
    mix_run_eq1_v4: Vec<LogMix3>, // 16
    run_eq2_prun: Vec<P>,      // 256 * 4 = 1024
    mix_run_eq2_v4: Vec<LogMix3>, // 16
}

impl<P: ProbCell> BwtNsV3Model<P> {
    fn new(use_q20_sse: bool, use_v32: bool, use_v4: bool) -> Self {
        let lut = log_lut();
        Self {
            rank0: vec![P::new(2048); 192],
            rank1: vec![P::new(1536); 96],
            rank2: vec![P::new(1280); 24],
            rank3: vec![P::new(1024); 24],
            rank_oct: vec![[P::new(2048); 7]; 24],
            rank_bits: [[P::new(2048); 128]; 7],
            has_run_g: vec![P::new(1024); 64],
            has_run_ch: vec![P::new(1024); 2048],
            run_digit: vec![P::new(2048); 512],
            run_cont: vec![P::new(1024); 256],
            is_num_g: vec![P::new(2048); 192],
            is_num_ch: vec![P::new(2048); 1024],
            num_idx_u: vec![P::new(1536); 384],
            is_end_dp: [P::new(32); 2],

            rank0_prev: if use_q20_sse { vec![P::new(2048); 1024] } else { Vec::new() },
            rank0_top: if use_q20_sse { vec![P::new(2048); 512] } else { Vec::new() },
            rank0_o2: if use_q20_sse { vec![P::new(2048); 1024] } else { Vec::new() },
            rank1_prev: if use_q20_sse { vec![P::new(1536); 512] } else { Vec::new() },
            has_run_prev: if use_q20_sse { vec![P::new(1024); 512] } else { Vec::new() },
            is_num_gap: if use_q20_sse { vec![P::new(2048); 1536] } else { Vec::new() },
            mix_rank0: if use_q20_sse { vec![LogMix4::new(); 24] } else { Vec::new() },
            mix_rank1: if use_q20_sse { vec![LogMix2::new(832, 192); 12] } else { Vec::new() },
            mix_has_run3: if use_q20_sse { vec![LogMix3::new(480, 480, 128); 16] } else { Vec::new() },
            mix_is_num3: if use_q20_sse { vec![LogMix3::new(480, 480, 128); 16] } else { Vec::new() },
            sse_rank0: if use_q20_sse { vec![SseRow::new(lut); 24] } else { Vec::new() },
            sse_rank1: if use_q20_sse { vec![SseRow::new(lut); 12] } else { Vec::new() },
            sse_has_run: if use_q20_sse { vec![SseRow::new(lut); 16] } else { Vec::new() },
            sse_is_num: if use_q20_sse { vec![SseRow::new(lut); 16] } else { Vec::new() },
            sse_run_digit: if use_q20_sse { vec![SseRow::new(lut); 8] } else { Vec::new() },
            sse_run_cont: if use_q20_sse { vec![SseRow::new(lut); 8] } else { Vec::new() },
            sse_num_idx: if use_q20_sse { vec![SseRow::new(lut); 8] } else { Vec::new() },

            rank2_prev: if use_v32 { vec![P::new(1280); 512] } else { Vec::new() },
            rank3_prev: if use_v32 { vec![P::new(1024); 512] } else { Vec::new() },
            mix_rank2: if use_v32 { vec![LogMix2::new(832, 192); 12] } else { Vec::new() },
            mix_rank3: if use_v32 { vec![LogMix2::new(832, 192); 12] } else { Vec::new() },
            sse_rank2: if use_v32 { vec![SseRow::new(lut); 12] } else { Vec::new() },
            sse_rank3: if use_v32 { vec![SseRow::new(lut); 12] } else { Vec::new() },
            sse_rank_oct: if use_v32 { vec![SseRow::new(lut); 7] } else { Vec::new() },
            rank_bits_v32: if use_v32 { vec![P::new(2048); 4 * 7 * 128] } else { Vec::new() },
            sse_rank_bits: if use_v32 { vec![SseRow::new(lut); 7] } else { Vec::new() },
            run_eq1_g: if use_v32 { vec![P::new(2048); 64] } else { Vec::new() },
            run_eq1_ch: if use_v32 { vec![P::new(2048); 512] } else { Vec::new() },
            mix_run_eq1: if use_v32 { vec![LogMix2::new(512, 512); 16] } else { Vec::new() },
            sse_run_eq1: if use_v32 { vec![SseRow::new(lut); 16] } else { Vec::new() },
            run_eq2_g: if use_v32 { vec![P::new(1536); 64] } else { Vec::new() },
            run_eq2_ch: if use_v32 { vec![P::new(1536); 512] } else { Vec::new() },
            mix_run_eq2: if use_v32 { vec![LogMix2::new(512, 512); 16] } else { Vec::new() },
            sse_run_eq2: if use_v32 { vec![SseRow::new(lut); 16] } else { Vec::new() },
            num_idx_ch: if use_v32 { vec![P::new(1536); 1024] } else { Vec::new() },

            rank0_o2_v4: if use_v4 { vec![P::new(2048); 16384] } else { Vec::new() },
            rank0_o3_v4: if use_v4 { vec![P::new(2048); 16384] } else { Vec::new() },
            rank0_tp_v4: if use_v4 { vec![P::new(2048); 8192] } else { Vec::new() },
            mix_rank0_v4: if use_v4 { vec![LogMix6::new(); 24] } else { Vec::new() },
            sse_rank0_v4: if use_v4 { vec![SseRow::new(lut); 64] } else { Vec::new() },
            rank_oct_prev: if use_v4 { vec![[P::new(2048); 7]; 256] } else { Vec::new() },
            mix_rank_oct: if use_v4 { vec![LogMix2::new(640, 384); 7] } else { Vec::new() },
            has_run_prun: if use_v4 { vec![P::new(1024); 1024] } else { Vec::new() },
            mix_has_run4: if use_v4 { vec![LogMix4::with_weights(448, 384, 128, 64); 16] } else { Vec::new() },
            run_digit_ch: if use_v4 { vec![P::new(2048); 1024] } else { Vec::new() },
            mix_run_digit: if use_v4 { vec![LogMix2::new(640, 384); 8] } else { Vec::new() },
            run_cont_ch: if use_v4 { vec![P::new(1024); 1024] } else { Vec::new() },
            mix_run_cont: if use_v4 { vec![LogMix2::new(640, 384); 8] } else { Vec::new() },
            is_num_o2: if use_v4 { vec![P::new(2048); 4096] } else { Vec::new() },
            mix_is_num4: if use_v4 { vec![LogMix4::with_weights(448, 384, 128, 64); 16] } else { Vec::new() },
            rank1_top: if use_v4 { vec![P::new(1536); 512] } else { Vec::new() },
            mix_rank1_v4: if use_v4 { vec![LogMix3::new(640, 256, 128); 12] } else { Vec::new() },
            rank_bits_cls: if use_v4 { vec![P::new(2048); 8 * 7 * 128] } else { Vec::new() },
            mix_rank_bits: if use_v4 { vec![LogMix2::new(640, 384); 7] } else { Vec::new() },
            run_eq1_prun: if use_v4 { vec![P::new(2048); 1024] } else { Vec::new() },
            mix_run_eq1_v4: if use_v4 { vec![LogMix3::new(448, 448, 128); 16] } else { Vec::new() },
            run_eq2_prun: if use_v4 { vec![P::new(1536); 1024] } else { Vec::new() },
            mix_run_eq2_v4: if use_v4 { vec![LogMix3::new(448, 448, 128); 16] } else { Vec::new() },
        }
    }

    #[inline(always)]
    fn enc_dp(rc: &mut RangeEncoder, dp: &mut P, bit: bool) {
        rc.encode_bit(bit, dp.prob());
        dp.update(bit);
    }

    #[inline(always)]
    fn dec_dp(rc: &mut RangeDecoder, dp: &mut P) -> bool {
        let bit = rc.decode_bit(dp.prob());
        dp.update(bit);
        bit
    }

    #[inline(always)]
    pub(crate) fn enc_dp_sse(rc: &mut RangeEncoder, lut: &LogLut, sse: &mut SseRow, dp: &mut P, bit: bool) {
        let (ps, idx, frac) = sse.refine(lut, dp.prob());
        rc.encode_bit(bit, ps);
        sse.update(bit, idx, frac);
        dp.update(bit);
    }

    #[inline(always)]
    pub(crate) fn dec_dp_sse(rc: &mut RangeDecoder, lut: &LogLut, sse: &mut SseRow, dp: &mut P) -> bool {
        let (ps, idx, frac) = sse.refine(lut, dp.prob());
        let bit = rc.decode_bit(ps);
        sse.update(bit, idx, frac);
        dp.update(bit);
        bit
    }

    #[inline(always)]
    fn enc_mix2(rc: &mut RangeEncoder, a: &mut P, b: &mut P, bit: bool) {
        let p = ((a.prob() as u32 + b.prob() as u32) >> 1).clamp(1, 4095) as u16;
        rc.encode_bit(bit, p);
        a.update(bit);
        b.update(bit);
    }

    #[inline(always)]
    fn dec_mix2(rc: &mut RangeDecoder, a: &mut P, b: &mut P) -> bool {
        let p = ((a.prob() as u32 + b.prob() as u32) >> 1).clamp(1, 4095) as u16;
        let bit = rc.decode_bit(p);
        a.update(bit);
        b.update(bit);
        bit
    }

    #[inline(always)]
    pub(crate) fn enc_lmix2_sse(rc: &mut RangeEncoder, lut: &LogLut, m: &mut LogMix2, sse: &mut SseRow, a: &mut P, b: &mut P, bit: bool) {
        let (pm, x0, x1) = m.predict(lut, a.prob(), b.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        rc.encode_bit(bit, ps);
        m.update(bit, pm, x0, x1);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
    }

    #[inline(always)]
    pub(crate) fn dec_lmix2_sse(rc: &mut RangeDecoder, lut: &LogLut, m: &mut LogMix2, sse: &mut SseRow, a: &mut P, b: &mut P) -> bool {
        let (pm, x0, x1) = m.predict(lut, a.prob(), b.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        let bit = rc.decode_bit(ps);
        m.update(bit, pm, x0, x1);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
        bit
    }

    #[inline(always)]
    fn enc_lmix3_sse(rc: &mut RangeEncoder, lut: &LogLut, m: &mut LogMix3, sse: &mut SseRow, a: &mut P, b: &mut P, c: &mut P, bit: bool) {
        let (pm, xs) = m.predict(lut, a.prob(), b.prob(), c.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        rc.encode_bit(bit, ps);
        m.update(bit, pm, xs);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
        c.update(bit);
    }

    #[inline(always)]
    fn dec_lmix3_sse(rc: &mut RangeDecoder, lut: &LogLut, m: &mut LogMix3, sse: &mut SseRow, a: &mut P, b: &mut P, c: &mut P) -> bool {
        let (pm, xs) = m.predict(lut, a.prob(), b.prob(), c.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        let bit = rc.decode_bit(ps);
        m.update(bit, pm, xs);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
        c.update(bit);
        bit
    }

    #[inline(always)]
    fn enc_lmix4_sse(rc: &mut RangeEncoder, lut: &LogLut, m: &mut LogMix4, sse: &mut SseRow, a: &mut P, b: &mut P, c: &mut P, d: &mut P, bit: bool) {
        let (pm, xs) = m.predict(lut, a.prob(), b.prob(), c.prob(), d.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        rc.encode_bit(bit, ps);
        m.update(bit, pm, xs);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
        c.update(bit);
        d.update(bit);
    }

    #[inline(always)]
    fn dec_lmix4_sse(rc: &mut RangeDecoder, lut: &LogLut, m: &mut LogMix4, sse: &mut SseRow, a: &mut P, b: &mut P, c: &mut P, d: &mut P) -> bool {
        let (pm, xs) = m.predict(lut, a.prob(), b.prob(), c.prob(), d.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        let bit = rc.decode_bit(ps);
        m.update(bit, pm, xs);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
        c.update(bit);
        d.update(bit);
        bit
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn enc_lmix6_sse(
        rc: &mut RangeEncoder,
        lut: &LogLut,
        m: &mut LogMix6,
        sse: &mut SseRow,
        a: &mut P,
        b: &mut P,
        c: &mut P,
        d: &mut P,
        e: &mut P,
        f: &mut P,
        bit: bool,
    ) {
        let (pm, xs) = m.predict(lut, a.prob(), b.prob(), c.prob(), d.prob(), e.prob(), f.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        rc.encode_bit(bit, ps);
        m.update(bit, pm, xs);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
        c.update(bit);
        d.update(bit);
        e.update(bit);
        f.update(bit);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn dec_lmix6_sse(
        rc: &mut RangeDecoder,
        lut: &LogLut,
        m: &mut LogMix6,
        sse: &mut SseRow,
        a: &mut P,
        b: &mut P,
        c: &mut P,
        d: &mut P,
        e: &mut P,
        f: &mut P,
    ) -> bool {
        let (pm, xs) = m.predict(lut, a.prob(), b.prob(), c.prob(), d.prob(), e.prob(), f.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        let bit = rc.decode_bit(ps);
        m.update(bit, pm, xs);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
        c.update(bit);
        d.update(bit);
        e.update(bit);
        f.update(bit);
        bit
    }
}

#[allow(dead_code)]
#[derive(Default, Debug, Clone, Copy)]
struct BwtNsBitProfile {
    rank0_bytes: usize,
    rank1_bytes: usize,
    rank2p_bytes: usize,
    has_run_bytes: usize,
    run_len_bytes: usize,
    is_num_bytes: usize,
    num_idx_bytes: usize,
    is_end_bytes: usize,
    total_bytes: usize,
    m_runs: usize,
    sym_events: usize,
    rank0_hits: usize,
    next_fixed_known: usize,
}

struct SmallNumbers {
    buf: [usize; 8],
    len: usize,
}

impl SmallNumbers {
    #[inline]
    fn new() -> Self {
        Self { buf: [0; 8], len: 0 }
    }
    #[inline]
    fn len(&self) -> usize {
        self.len
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    fn push(&mut self, v: usize) {
        self.buf[self.len] = v;
        self.len += 1;
    }
    #[inline]
    fn remove(&mut self, idx: usize) -> usize {
        let v = self.buf[idx];
        let last = self.len - 1;
        let mut i = idx;
        while i < last {
            self.buf[i] = self.buf[i + 1];
            i += 1;
        }
        self.len = last;
        v
    }
    #[inline]
    fn as_slice(&self) -> &[usize] {
        &self.buf[..self.len]
    }
}

/// SOA-таблица активных символов BWT-NS на стеке (0 аллокаций, 2.25 КиБ в L1-кэше).
/// Инвариант: префикс `0..unseen` содержит только символы с `bar == -1`,
/// суффикс `unseen..len` — только символы с `bar >= 0`.
struct SymTable {
    c: [u8; 256],
    bar: [i32; 256],
    base: [i32; 256],
    len: usize,
    unseen: usize,
}

impl SymTable {
    #[inline]
    fn from_mask(mask: &[u8]) -> Self {
        let mut t = Self {
            c: [0u8; 256],
            bar: [-1i32; 256],
            base: [0i32; 256],
            len: 0,
            unseen: 0,
        };
        for b in 0..256usize {
            if (mask[b >> 3] & (1 << (b & 7))) != 0 {
                t.c[t.len] = b as u8;
                t.len += 1;
            }
        }
        t.unseen = t.len;
        t
    }

    #[inline(always)]
    fn push(&mut self, c: u8, bar: i32, base: i32) {
        let idx = self.len;
        self.c[idx] = c;
        self.bar[idx] = bar;
        self.base[idx] = base;
        self.len = idx + 1;
    }

    #[inline(always)]
    fn remove(&mut self, idx: usize) -> u8 {
        let ch = self.c[idx];
        let n = self.len;
        if idx + 1 < n {
            self.c.copy_within(idx + 1..n, idx);
            self.bar.copy_within(idx + 1..n, idx);
            self.base.copy_within(idx + 1..n, idx);
        }
        self.len = n - 1;
        if idx < self.unseen {
            self.unseen -= 1;
        }
        ch
    }
}

#[cold]
#[inline(never)]
fn apply_smask_boost<const V32: bool>(
    c: u8,
    mut sc: u64,
    has_pos2: bool,
    la: [u8; 2],
    la2: [u8; 2],
    lb_opt: Option<[u8; 2]>,
) -> (u64, u64) {
    let mut src = 0u64;
    if has_pos2 && c == la2[0] {
        sc >>= 3;
        src = if c == la[0] { 3 } else { 2 };
    } else if c == la[0] {
        sc >>= 2;
        src = 1;
    } else if has_pos2 && c == la2[1] {
        sc = (sc * 2) / 5;
        src = 1;
    } else if c == la[1] {
        sc = (sc * 2) / 3;
    }
    if V32 {
        if let Some(lb) = lb_opt {
            if c == lb[0] {
                sc = (sc * 3) / 5;
                if src == 0 {
                    src = 1;
                }
            } else if c == lb[1] {
                sc = (sc * 4) / 5;
            }
        }
    }
    (sc, src)
}

#[cfg(test)]
fn encode_bwt_ns_v3_payload(bwt: &[u8], primary: u32, num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<DualProb, false, false, false>(bwt, primary, &[], num_cap)
}

fn encode_bwt_ns_v31_payload(bwt: &[u8], primary: u32, num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<DualProb, true, false, false>(bwt, primary, &[], num_cap)
}

fn encode_bwt_ns_v32_payload(bwt: &[u8], primary: u32, anchors: &[u32], num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<AdapProb, true, true, false>(bwt, primary, anchors, num_cap)
}

fn encode_bwt_ns_v4_payload(bwt: &[u8], primary: u32, anchors: &[u32], num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<AdapProb, true, true, true>(bwt, primary, anchors, num_cap)
}

fn encode_bwt_ns_v3_payload_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool, const V4: bool>(
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_cap: usize,
) -> Vec<u8> {
    let (m, mask, rc_bytes) = encode_bwt_ns_v3_stream_impl::<P, Q20_SSE, V32, V4, false>(bwt, num_cap, None, None);
    let anchor_bytes = if V32 { 1 + anchors.len() * 4 } else { 0 };
    let mut payload = Vec::with_capacity(4 + anchor_bytes + 5 + 32 + 5 + rc_bytes.len());
    payload.extend_from_slice(&primary.to_le_bytes());
    if V32 {
        payload.push(anchors.len() as u8);
        for &a in anchors {
            payload.extend_from_slice(&a.to_le_bytes());
        }
    }
    write_varint(&mut payload, m);
    payload.extend_from_slice(&mask);
    write_varint(&mut payload, rc_bytes.len());
    payload.extend_from_slice(&rc_bytes);
    payload
}

fn encode_bwt_ns_v3_stream_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool, const V4: bool, const PROFILE: bool>(
    bwt: &[u8],
    num_cap: usize,
    forced_mask: Option<&[u8; 32]>,
    #[allow(unused_variables, unused_mut)] mut prof: Option<&mut BwtNsBitProfile>,
) -> (usize, [u8; 32], Vec<u8>) {
    let n = bwt.len();
    let mut mask = forced_mask.copied().unwrap_or([0u8; 32]);
    let mut run_chars = Vec::with_capacity(n / 2 + 1);
    let mut run_extra = Vec::with_capacity(n / 2 + 1);
    let mut idx = 0usize;
    while idx < n {
        let ch = bwt[idx];
        if forced_mask.is_none() {
            mask[(ch >> 3) as usize] |= 1 << (ch & 7);
        }
        let start = idx;
        idx += 1;
        while idx < n && bwt[idx] == ch {
            idx += 1;
        }
        run_chars.push(ch);
        run_extra.push(idx - start - 1);
    }

    let m = run_chars.len();
    let mut next_occ = vec![usize::MAX; m];
    let mut last_seen = [usize::MAX; 256];
    for i in (0..m).rev() {
        let b = run_chars[i] as usize;
        next_occ[i] = last_seen[b];
        last_seen[b] = i;
    }

    let mut symbols = SymTable::from_mask(&mask);

    let mut fixed = vec![-1i16; m];
    let mut numbers = SmallNumbers::new();
    let mut free_ptr = 0usize;
    let mut prev_pos = [-1i32; 256];
    let mut ewma_gap = [64i32; 256];
    let mut ewma_run = [0i32; 256];
    let mut last_after = [[0u8; 2]; 256];
    let mut last_after2 = vec![[0u8; 2]; 65536];
    let mut last_before = [[0u8; 2]; 256];
    let mut keys = [0u64; 256];

    let lut = log_lut();
    let mut mdl = BwtNsV3Model::<P>::new(Q20_SSE, V32, V4);
    let mut rc = RangeEncoder::with_capacity(n / 3 + 64);
    let mut r0_hist = 0usize;
    let mut run_hist = 0usize;
    let mut num_hist = 0usize;
    let mut prev_run_b = 0usize;
    let mut prev_ch = 0u8;
    let mut prev2_ch = 0u8;
    let mut prev3_ch = 0u8;

    for pos in 0..m {
        let ch = run_chars[pos];
        let next_pos = next_occ[pos];

        while numbers.len() <= num_cap + 1 && free_ptr < m {
            numbers.push(free_ptr);
            free_ptr += 1;
        }

        let from_sym = fixed[pos] < 0;
        let pos_i32 = pos as i32;

        if from_sym {
            numbers.remove(0);

            let la = last_after[prev_ch as usize];
            let la2 = last_after2[((prev2_ch as usize) << 8) | (prev_ch as usize)];
            let lb_opt = if V32 && pos + 1 < m && fixed[pos + 1] >= 0 {
                Some(last_before[fixed[pos + 1] as usize])
            } else {
                None
            };
            let mut smask = [0u64; 4];
            if pos > 0 {
                smask[(la[0] >> 6) as usize] |= 1u64 << (la[0] & 63);
                smask[(la[1] >> 6) as usize] |= 1u64 << (la[1] & 63);
                if pos > 1 {
                    smask[(la2[0] >> 6) as usize] |= 1u64 << (la2[0] & 63);
                    smask[(la2[1] >> 6) as usize] |= 1u64 << (la2[1] & 63);
                }
                if V32 {
                    if let Some(lb) = lb_opt {
                        smask[(lb[0] >> 6) as usize] |= 1u64 << (lb[0] & 63);
                        smask[(lb[1] >> 6) as usize] |= 1u64 << (lb[1] & 63);
                    }
                }
            }
            let mut el_len = 0usize;
            let mut target_sym_idx = 0usize;
            let mut target_key = 0u64;
            let mut found_target = false;
            let mut min_key = u64::MAX;
            let mut top_ch = 0u8;

            let sym_len = symbols.len;
            let unseen = symbols.unseen;
            let has_pos2 = pos > 1;
            let bars = &symbols.bar[..sym_len];
            let cs = &symbols.c[..sym_len];
            let bases = &symbols.base[..sym_len];
            let mut i = sym_len;
            while i > unseen {
                i -= 1;
                if bars[i] < pos_i32 {
                    let c = cs[i];
                    let base_sc = bases[i];
                    let sc0 = (pos_i32 + base_sc) as u64;
                    let (sc, src) = if (smask[(c >> 6) as usize] & (1u64 << (c & 63))) != 0 {
                        apply_smask_boost::<V32>(c, sc0, has_pos2, la, la2, lb_opt)
                    } else {
                        (sc0, 0u64)
                    };
                    let k = (sc << 10) | ((3 - src) << 8) | (el_len as u64);
                    keys[el_len & 255] = k;
                    if k < min_key {
                        min_key = k;
                        top_ch = c;
                    }
                    if c == ch {
                        target_sym_idx = i;
                        target_key = k;
                        found_target = true;
                    }
                    el_len += 1;
                }
            }
            let seen_el_len = el_len;
            el_len = seen_el_len + unseen;
            if seen_el_len == 0 && unseen > 0 {
                min_key = (1_000_000_000u64 << 10) | (3u64 << 8);
                top_ch = symbols.c[unseen - 1];
            }
            let mut unseen_rank = 0usize;
            if !found_target {
                let mut ui = unseen;
                while ui > 0 {
                    ui -= 1;
                    if symbols.c[ui] == ch {
                        target_sym_idx = ui;
                        unseen_rank = seen_el_len + (unseen - 1 - ui);
                        break;
                    }
                }
            }

            if el_len > 1 {
                let rank = if !found_target {
                    unseen_rank
                } else if target_key == min_key {
                    0
                } else {
                    let mut r = 0usize;
                    for j in 0..seen_el_len {
                        if keys[j] < target_key {
                            r += 1;
                        }
                    }
                    r
                };
                let el_b = sym_len_context(el_len) as usize;
                let top_src = (3 - ((min_key >> 8) & 3)) as usize;
                let rh = r0_hist & 7;
                let rh2 = r0_hist & 3;

                let is_r0 = rank == 0;
                #[cfg(test)]
                let b_r0 = if PROFILE { rc.approx_bytes() } else { 0 };
                let r0_idx = (el_b * 8 + rh) * 4 + top_src;
                if V4 {
                    let m0_idx = el_b * 4 + top_src;
                    let s0_idx = (el_b.min(3) * 4 + top_src) * 4 + rh2;
                    let p_idx = (prev_ch as usize) * 4 + top_src;
                    let t_idx = (top_ch as usize) * 2 + ((el_b > 0) as usize);
                    let o2_idx = bwt_ns_v4_o2_hash(prev2_ch, prev_ch, top_src);
                    let o3_idx = bwt_ns_v4_o3_hash(prev3_ch, prev2_ch, prev_ch, top_src);
                    let tp_idx = bwt_ns_v4_tp_hash(prev_ch, top_ch, top_src);
                    BwtNsV3Model::enc_lmix6_sse(
                        &mut rc,
                        lut,
                        &mut mdl.mix_rank0_v4[m0_idx],
                        &mut mdl.sse_rank0_v4[s0_idx],
                        &mut mdl.rank0[r0_idx],
                        &mut mdl.rank0_prev[p_idx],
                        &mut mdl.rank0_top[t_idx],
                        &mut mdl.rank0_o2_v4[o2_idx],
                        &mut mdl.rank0_o3_v4[o3_idx],
                        &mut mdl.rank0_tp_v4[tp_idx],
                        is_r0,
                    );
                } else if Q20_SSE {
                    let m0_idx = el_b * 4 + top_src;
                    let p_idx = (prev_ch as usize) * 4 + top_src;
                    let t_idx = (top_ch as usize) * 2 + ((el_b > 0) as usize);
                    let o2_idx = bwt_ns_v31_o2_hash(prev2_ch, prev_ch, top_src);
                    BwtNsV3Model::enc_lmix4_sse(
                        &mut rc,
                        lut,
                        &mut mdl.mix_rank0[m0_idx],
                        &mut mdl.sse_rank0[m0_idx],
                        &mut mdl.rank0[r0_idx],
                        &mut mdl.rank0_prev[p_idx],
                        &mut mdl.rank0_top[t_idx],
                        &mut mdl.rank0_o2[o2_idx],
                        is_r0,
                    );
                } else {
                    BwtNsV3Model::enc_dp(&mut rc, &mut mdl.rank0[r0_idx], is_r0);
                }
                #[cfg(test)]
                if PROFILE {
                    if let Some(ref mut pf) = prof {
                        pf.sym_events += 1;
                        if is_r0 {
                            pf.rank0_hits += 1;
                        }
                        if pos + 1 < m && fixed[pos + 1] >= 0 {
                            pf.next_fixed_known += 1;
                        }
                        pf.rank0_bytes += rc.approx_bytes().saturating_sub(b_r0);
                    }
                }
                r0_hist = ((r0_hist << 1) | (is_r0 as usize)) & 7;
                if !is_r0 && el_len > 2 {
                    let is_r1 = rank == 1;
                    #[cfg(test)]
                    let b_r1 = if PROFILE { rc.approx_bytes() } else { 0 };
                    let r1_idx = (el_b * 4 + top_src) * 4 + rh2;
                    if V4 {
                        let m1_idx = el_b * 2 + ((top_src > 0) as usize);
                        let p1_idx = (prev_ch as usize) * 2 + ((top_src > 0) as usize);
                        let t1_idx = (top_ch as usize) * 2 + ((el_b > 1) as usize);
                        BwtNsV3Model::enc_lmix3_sse(
                            &mut rc,
                            lut,
                            &mut mdl.mix_rank1_v4[m1_idx],
                            &mut mdl.sse_rank1[m1_idx],
                            &mut mdl.rank1[r1_idx],
                            &mut mdl.rank1_prev[p1_idx],
                            &mut mdl.rank1_top[t1_idx],
                            is_r1,
                        );
                    } else if Q20_SSE {
                        let m1_idx = el_b * 2 + ((top_src > 0) as usize);
                        let p1_idx = (prev_ch as usize) * 2 + ((top_src > 0) as usize);
                        BwtNsV3Model::enc_lmix2_sse(
                            &mut rc,
                            lut,
                            &mut mdl.mix_rank1[m1_idx],
                            &mut mdl.sse_rank1[m1_idx],
                            &mut mdl.rank1[r1_idx],
                            &mut mdl.rank1_prev[p1_idx],
                            is_r1,
                        );
                    } else {
                        BwtNsV3Model::enc_dp(&mut rc, &mut mdl.rank1[r1_idx], is_r1);
                    }
                    #[cfg(test)]
                    if PROFILE {
                        if let Some(ref mut pf) = prof {
                            pf.rank1_bytes += rc.approx_bytes().saturating_sub(b_r1);
                        }
                    }
                    if !is_r1 && el_len > 3 {
                        #[cfg(test)]
                        let b_r2p = if PROFILE { rc.approx_bytes() } else { 0 };
                        let is_r2 = rank == 2;
                        if V32 {
                            let m2_idx = el_b * 2 + ((top_src > 0) as usize);
                            let p2_idx = (prev_ch as usize) * 2 + ((top_src > 0) as usize);
                            BwtNsV3Model::enc_lmix2_sse(
                                &mut rc,
                                lut,
                                &mut mdl.mix_rank2[m2_idx],
                                &mut mdl.sse_rank2[m2_idx],
                                &mut mdl.rank2[el_b * 4 + top_src],
                                &mut mdl.rank2_prev[p2_idx],
                                is_r2,
                            );
                        } else {
                            BwtNsV3Model::enc_dp(&mut rc, &mut mdl.rank2[el_b * 4 + top_src], is_r2);
                        }
                        if !is_r2 && el_len > 4 {
                            let is_r3 = rank == 3;
                            if V32 {
                                let m3_idx = el_b * 2 + ((top_src > 0) as usize);
                                let p3_idx = (prev_ch as usize) * 2 + ((top_src > 0) as usize);
                                BwtNsV3Model::enc_lmix2_sse(
                                    &mut rc,
                                    lut,
                                    &mut mdl.mix_rank3[m3_idx],
                                    &mut mdl.sse_rank3[m3_idx],
                                    &mut mdl.rank3[el_b * 4 + top_src],
                                    &mut mdl.rank3_prev[p3_idx],
                                    is_r3,
                                );
                            } else {
                                BwtNsV3Model::enc_dp(&mut rc, &mut mdl.rank3[el_b * 4 + top_src], is_r3);
                            }
                            if !is_r3 && el_len > 5 {
                                let rem = rank - 4;
                                let max_rem = el_len - 5;
                                let oct = rank_octave(rem);
                                let max_oct = rank_octave(max_rem);
                                let o_ctx = el_b * 4 + rh2;
                                for o in 0..max_oct {
                                    let eq = oct == o;
                                    if V4 {
                                        BwtNsV3Model::enc_lmix2_sse(
                                            &mut rc,
                                            lut,
                                            &mut mdl.mix_rank_oct[o],
                                            &mut mdl.sse_rank_oct[o],
                                            &mut mdl.rank_oct[o_ctx][o],
                                            &mut mdl.rank_oct_prev[prev_ch as usize][o],
                                            eq,
                                        );
                                    } else if V32 {
                                        BwtNsV3Model::enc_dp_sse(&mut rc, lut, &mut mdl.sse_rank_oct[o], &mut mdl.rank_oct[o_ctx][o], eq);
                                    } else {
                                        BwtNsV3Model::enc_dp(&mut rc, &mut mdl.rank_oct[o_ctx][o], eq);
                                    }
                                    if eq {
                                        break;
                                    }
                                }
                                let base = (2usize << oct) - 2;
                                let bits = oct + 1;
                                let off = rem - base;
                                let max_off = (max_rem - base).min((1usize << bits) - 1);
                                let mut node = 1usize;
                                let mut lo = 0usize;
                                let mut hi = (1usize << bits) - 1;
                                let rb_ctx = el_b.min(3);
                                let rb_pcls = if V4 { bwt_ns_v3_ch_class(prev_ch) } else { 0 };
                                for b in (0..bits).rev() {
                                    let mid = (lo + hi) >> 1;
                                    let bit = ((off >> b) & 1) != 0;
                                    if max_off > mid {
                                        if V4 {
                                            let n_idx = node.min(127);
                                            let rbi = (rb_ctx * 7 + oct) * 128 + n_idx;
                                            let rbi_c = (rb_pcls * 7 + oct) * 128 + n_idx;
                                            BwtNsV3Model::enc_lmix2_sse(
                                                &mut rc,
                                                lut,
                                                &mut mdl.mix_rank_bits[oct],
                                                &mut mdl.sse_rank_bits[oct],
                                                &mut mdl.rank_bits_v32[rbi],
                                                &mut mdl.rank_bits_cls[rbi_c],
                                                bit,
                                            );
                                        } else if V32 {
                                            let rbi = (rb_ctx * 7 + oct) * 128 + node.min(127);
                                            BwtNsV3Model::enc_dp_sse(&mut rc, lut, &mut mdl.sse_rank_bits[oct], &mut mdl.rank_bits_v32[rbi], bit);
                                        } else {
                                            BwtNsV3Model::enc_dp(&mut rc, &mut mdl.rank_bits[oct][node.min(127)], bit);
                                        }
                                    }
                                    node = (node << 1) | (bit as usize);
                                    if bit { lo = mid + 1; } else { hi = mid; }
                                }
                            }
                        }
                        #[cfg(test)]
                        if PROFILE {
                            if let Some(ref mut pf) = prof {
                                pf.rank2p_bytes += rc.approx_bytes().saturating_sub(b_r2p);
                            }
                        }
                    }
                }
            }
            symbols.remove(target_sym_idx);
            fixed[pos] = ch as i16;

            while numbers.len() <= num_cap + 1 && free_ptr < m {
                numbers.push(free_ptr);
                free_ptr += 1;
            }
        }

        let prev_for_run = prev_ch;
        if pos > 1 {
            let idx2 = ((prev2_ch as usize) << 8) | (prev_ch as usize);
            if last_after2[idx2][0] != ch {
                last_after2[idx2][1] = last_after2[idx2][0];
                last_after2[idx2][0] = ch;
            }
        }
        if pos > 0 {
            let p = prev_ch as usize;
            if last_after[p][0] != ch {
                last_after[p][1] = last_after[p][0];
                last_after[p][0] = ch;
            }
            if V32 {
                let c = ch as usize;
                if last_before[c][0] != prev_ch {
                    last_before[c][1] = last_before[c][0];
                    last_before[c][0] = prev_ch;
                }
            }
        }
        prev3_ch = prev2_ch;
        prev2_ch = prev_ch;
        prev_ch = ch;

        if prev_pos[ch as usize] >= 0 {
            let g = pos_i32 - prev_pos[ch as usize];
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) >> 2;
        }
        prev_pos[ch as usize] = pos_i32;

        // 1. Кодирование длины серии extra (v3: mix2, v3.1: Q20 LogMix3 + SSE)
        let raw_extra = run_extra[pos];
        let had_run = raw_extra > 0;
        let cls = bwt_ns_v3_ch_class(ch);
        let rb = run_bucket(ewma_run[ch as usize]);
        let run_ctx = ((from_sym as usize) * 4 + rb) * 8 + (run_hist & 7);
        let ch_ctx = (ch as usize) * 8 + (from_sym as usize) * 4 + (run_hist & 3);
        let mc = cls * 2 + (from_sym as usize);
        #[cfg(test)]
        let b_hr = if PROFILE { rc.approx_bytes() } else { 0 };
        if V4 {
            let hr_p = (prev_for_run as usize) * 2 + (from_sym as usize);
            let hr_pr = (ch as usize) * 4 + prev_run_b;
            BwtNsV3Model::enc_lmix4_sse(
                &mut rc,
                lut,
                &mut mdl.mix_has_run4[mc],
                &mut mdl.sse_has_run[mc],
                &mut mdl.has_run_g[run_ctx],
                &mut mdl.has_run_ch[ch_ctx],
                &mut mdl.has_run_prev[hr_p],
                &mut mdl.has_run_prun[hr_pr],
                had_run,
            );
        } else if Q20_SSE {
            let hr_p = (prev_for_run as usize) * 2 + (from_sym as usize);
            BwtNsV3Model::enc_lmix3_sse(
                &mut rc,
                lut,
                &mut mdl.mix_has_run3[mc],
                &mut mdl.sse_has_run[mc],
                &mut mdl.has_run_g[run_ctx],
                &mut mdl.has_run_ch[ch_ctx],
                &mut mdl.has_run_prev[hr_p],
                had_run,
            );
        } else {
            BwtNsV3Model::enc_mix2(&mut rc, &mut mdl.has_run_g[run_ctx], &mut mdl.has_run_ch[ch_ctx], had_run);
        }
        #[cfg(test)]
        if PROFILE {
            if let Some(ref mut pf) = prof {
                pf.has_run_bytes += rc.approx_bytes().saturating_sub(b_hr);
            }
        }
        if had_run {
            #[cfg(test)]
            let b_rl = if PROFILE { rc.approx_bytes() } else { 0 };
            let mut extra = if V32 {
                let eq_g = (cls * 4 + rb) * 2 + (from_sym as usize);
                let eq_ch = (ch as usize) * 2 + (from_sym as usize);
                let eq_pr = (ch as usize) * 4 + prev_run_b;
                let is_eq1 = raw_extra == 1;
                if V4 {
                    BwtNsV3Model::enc_lmix3_sse(
                        &mut rc,
                        lut,
                        &mut mdl.mix_run_eq1_v4[mc],
                        &mut mdl.sse_run_eq1[mc],
                        &mut mdl.run_eq1_g[eq_g],
                        &mut mdl.run_eq1_ch[eq_ch],
                        &mut mdl.run_eq1_prun[eq_pr],
                        is_eq1,
                    );
                } else {
                    BwtNsV3Model::enc_lmix2_sse(
                        &mut rc,
                        lut,
                        &mut mdl.mix_run_eq1[mc],
                        &mut mdl.sse_run_eq1[mc],
                        &mut mdl.run_eq1_g[eq_g],
                        &mut mdl.run_eq1_ch[eq_ch],
                        is_eq1,
                    );
                }
                if is_eq1 {
                    0
                } else {
                    let is_eq2 = raw_extra == 2;
                    if V4 {
                        BwtNsV3Model::enc_lmix3_sse(
                            &mut rc,
                            lut,
                            &mut mdl.mix_run_eq2_v4[mc],
                            &mut mdl.sse_run_eq2[mc],
                            &mut mdl.run_eq2_g[eq_g],
                            &mut mdl.run_eq2_ch[eq_ch],
                            &mut mdl.run_eq2_prun[eq_pr],
                            is_eq2,
                        );
                    } else {
                        BwtNsV3Model::enc_lmix2_sse(
                            &mut rc,
                            lut,
                            &mut mdl.mix_run_eq2[mc],
                            &mut mdl.sse_run_eq2[mc],
                            &mut mdl.run_eq2_g[eq_g],
                            &mut mdl.run_eq2_ch[eq_ch],
                            is_eq2,
                        );
                    }
                    if is_eq2 { 0 } else { raw_extra - 2 }
                }
            } else {
                raw_extra
            };
            if extra > 0 {
                let mut depth = 0usize;
                loop {
                    let d_bit = if extra % 2 == 1 {
                        extra = (extra - 1) / 2;
                        false
                    } else {
                        extra = (extra - 2) / 2;
                        true
                    };
                    let d_idx = depth.min(15);
                    if V4 {
                        let d_ch = (ch as usize) * 4 + depth.min(3);
                        BwtNsV3Model::enc_lmix2_sse(
                            &mut rc,
                            lut,
                            &mut mdl.mix_run_digit[cls],
                            &mut mdl.sse_run_digit[cls],
                            &mut mdl.run_digit[(d_idx * 8 + cls) * 4 + rb],
                            &mut mdl.run_digit_ch[d_ch],
                            d_bit,
                        );
                    } else if Q20_SSE {
                        BwtNsV3Model::enc_dp_sse(&mut rc, lut, &mut mdl.sse_run_digit[cls], &mut mdl.run_digit[(d_idx * 8 + cls) * 4 + rb], d_bit);
                    } else {
                        BwtNsV3Model::enc_dp(&mut rc, &mut mdl.run_digit[(d_idx * 8 + cls) * 4 + rb], d_bit);
                    }
                    let cont = extra > 0;
                    let cont_idx = ((d_idx * 2 + (d_bit as usize)) * 4 + rb) * 2 + (from_sym as usize);
                    if V4 {
                        let c_sse = rb * 2 + (from_sym as usize);
                        let c_ch = (ch as usize) * 4 + depth.min(3);
                        BwtNsV3Model::enc_lmix2_sse(
                            &mut rc,
                            lut,
                            &mut mdl.mix_run_cont[c_sse],
                            &mut mdl.sse_run_cont[c_sse],
                            &mut mdl.run_cont[cont_idx],
                            &mut mdl.run_cont_ch[c_ch],
                            cont,
                        );
                    } else if Q20_SSE {
                        BwtNsV3Model::enc_dp_sse(&mut rc, lut, &mut mdl.sse_run_cont[rb * 2 + (from_sym as usize)], &mut mdl.run_cont[cont_idx], cont);
                    } else {
                        BwtNsV3Model::enc_dp(&mut rc, &mut mdl.run_cont[cont_idx], cont);
                    }
                    if !cont {
                        break;
                    }
                    depth += 1;
                }
            }
            #[cfg(test)]
            if PROFILE {
                if let Some(ref mut pf) = prof {
                    pf.run_len_bytes += rc.approx_bytes().saturating_sub(b_rl);
                }
            }
        }
        ewma_run[ch as usize] = (ewma_run[ch as usize] * 3 + (raw_extra.min(64) as i32) * 16) >> 2;
        run_hist = ((run_hist << 1) | (had_run as usize)) & 7;
        prev_run_b = bwt_ns_v4_prev_run_bucket(raw_extra);

        // 2. Кодирование следующего вхождения (numbers vs symbols + barrier)
        let mut avail_slots = 0usize;
        let mut found = None;
        let mut barrier = pos_i32;
        for (raw_i, &slot) in numbers.as_slice().iter().enumerate() {
            if slot == pos + 1 {
                continue;
            }
            if avail_slots > num_cap {
                break;
            }
            if slot == next_pos {
                found = Some((raw_i, avail_slots));
            }
            barrier = slot as i32;
            avail_slots += 1;
        }

        let gap_b = gap_bucket(ewma_gap[ch as usize]);
        let num_ctx = (((from_sym as usize) * 2 + (had_run as usize)) * 8 + (num_hist & 7)) * 6 + gap_b;

        if avail_slots > 0 {
            let is_num = found.is_some();
            #[cfg(test)]
            let b_in = if PROFILE { rc.approx_bytes() } else { 0 };
            let n_ch_ctx = (ch as usize) * 4 + (from_sym as usize) * 2 + (had_run as usize);
            if V4 {
                let n_gap_ctx = (ch as usize) * 6 + gap_b;
                let n_o2_ctx = bwt_ns_v4_is_num_o2_hash(prev_for_run, ch, from_sym);
                BwtNsV3Model::enc_lmix4_sse(
                    &mut rc,
                    lut,
                    &mut mdl.mix_is_num4[mc],
                    &mut mdl.sse_is_num[mc],
                    &mut mdl.is_num_g[num_ctx],
                    &mut mdl.is_num_ch[n_ch_ctx],
                    &mut mdl.is_num_gap[n_gap_ctx],
                    &mut mdl.is_num_o2[n_o2_ctx],
                    is_num,
                );
            } else if Q20_SSE {
                let n_gap_ctx = (ch as usize) * 6 + gap_b;
                BwtNsV3Model::enc_lmix3_sse(
                    &mut rc,
                    lut,
                    &mut mdl.mix_is_num3[mc],
                    &mut mdl.sse_is_num[mc],
                    &mut mdl.is_num_g[num_ctx],
                    &mut mdl.is_num_ch[n_ch_ctx],
                    &mut mdl.is_num_gap[n_gap_ctx],
                    is_num,
                );
            } else {
                BwtNsV3Model::enc_mix2(&mut rc, &mut mdl.is_num_g[num_ctx], &mut mdl.is_num_ch[n_ch_ctx], is_num);
            }
            #[cfg(test)]
            if PROFILE {
                if let Some(ref mut pf) = prof {
                    pf.is_num_bytes += rc.approx_bytes().saturating_sub(b_in);
                }
            }
            if let Some((raw_i, v_idx)) = found {
                #[cfg(test)]
                let b_ni = if PROFILE { rc.approx_bytes() } else { 0 };
                let sub_ctx = (from_sym as usize) * 4 + (had_run as usize) * 2 + (num_hist & 1);
                for k in 0..avail_slots - 1 {
                    let eq = v_idx == k;
                    if V32 {
                        let ch_k = (ch as usize) * 4 + k.min(3);
                        BwtNsV3Model::enc_mix2(&mut rc, &mut mdl.num_idx_u[(k.min(7) * 6 + gap_b) * 8 + sub_ctx], &mut mdl.num_idx_ch[ch_k], eq);
                    } else if Q20_SSE {
                        BwtNsV3Model::enc_dp_sse(&mut rc, lut, &mut mdl.sse_num_idx[sub_ctx], &mut mdl.num_idx_u[(k.min(7) * 6 + gap_b) * 8 + sub_ctx], eq);
                    } else {
                        BwtNsV3Model::enc_dp(&mut rc, &mut mdl.num_idx_u[(k.min(7) * 6 + gap_b) * 8 + sub_ctx], eq);
                    }
                    if eq {
                        break;
                    }
                }
                #[cfg(test)]
                if PROFILE {
                    if let Some(ref mut pf) = prof {
                        pf.num_idx_bytes += rc.approx_bytes().saturating_sub(b_ni);
                    }
                }
                numbers.remove(raw_i);
                fixed[next_pos] = ch as i16;
                num_hist = ((num_hist << 1) | 1) & 7;
            } else {
                #[cfg(test)]
                let b_end = if PROFILE { rc.approx_bytes() } else { 0 };
                let is_end = next_pos == usize::MAX;
                BwtNsV3Model::enc_dp(&mut rc, &mut mdl.is_end_dp[from_sym as usize], is_end);
                #[cfg(test)]
                if PROFILE {
                    if let Some(ref mut pf) = prof {
                        pf.is_end_bytes += rc.approx_bytes().saturating_sub(b_end);
                    }
                }
                if !is_end {
                    symbols.push(ch, barrier, ewma_gap[ch as usize] - barrier);
                }
                num_hist = (num_hist << 1) & 7;
            }
        } else {
            num_hist = (num_hist << 1) & 7;
        }
    }

    let rc_bytes = rc.finish();
    (m, mask, rc_bytes)
}

// --- BWT-NS v3.1 Multi-Ray (mode = 8, v0.29.0): 2 или 4 параллельных луча с одной общей маской ---
fn find_run_aligned_cut(bwt: &[u8], target: usize, lo: usize, hi: usize) -> Option<usize> {
    let n = bwt.len();
    let lo = lo.max(1);
    let hi = hi.min(n.saturating_sub(1));
    if lo > hi {
        return None;
    }
    let t = target.clamp(lo, hi);
    if bwt[t] != bwt[t - 1] {
        return Some(t);
    }
    for d in 1..=4096usize {
        if t + d <= hi && bwt[t + d] != bwt[t + d - 1] {
            return Some(t + d);
        }
        if t >= lo + d && bwt[t - d] != bwt[t - d - 1] {
            return Some(t - d);
        }
    }
    None
}

#[cfg(test)]
fn encode_bwt_ns_v31_multiray_payload(
    bwt: &[u8],
    primary: u32,
    num_cap: usize,
    num_rays: usize,
) -> Option<Vec<u8>> {
    encode_bwt_ns_v3_multiray_payload_impl::<DualProb, true, false, false>(bwt, primary, &[], num_cap, num_rays)
}

#[allow(dead_code)]
fn encode_bwt_ns_v32_multiray_payload(
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_cap: usize,
    num_rays: usize,
) -> Option<Vec<u8>> {
    encode_bwt_ns_v3_multiray_payload_impl::<AdapProb, true, true, false>(bwt, primary, anchors, num_cap, num_rays)
}

fn encode_bwt_ns_v4_multiray_payload(
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_cap: usize,
    num_rays: usize,
) -> Option<Vec<u8>> {
    encode_bwt_ns_v3_multiray_payload_impl::<AdapProb, true, true, true>(bwt, primary, anchors, num_cap, num_rays)
}

fn encode_bwt_ns_v3_multiray_payload_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool, const V4: bool>(
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_cap: usize,
    num_rays: usize,
) -> Option<Vec<u8>> {
    let n = bwt.len();
    if (num_rays != 2 && num_rays != 4) || n < num_rays * 65_536 {
        return None;
    }
    let mut bounds = Vec::with_capacity(num_rays + 1);
    bounds.push(0usize);
    let min_seg = 32_768usize;
    for r in 1..num_rays {
        let prev = *bounds.last().unwrap();
        let target = (n * r) / num_rays;
        let max_hi = n.saturating_sub((num_rays - r) * min_seg);
        let cut = find_run_aligned_cut(bwt, target, prev + min_seg, max_hi)?;
        bounds.push(cut);
    }
    bounds.push(n);

    let mut mask = [0u8; 32];
    for &ch in bwt {
        mask[(ch >> 3) as usize] |= 1 << (ch & 7);
    }

    let mut ray_results: Vec<(usize, usize, Vec<u8>)> = vec![(0, 0, Vec::new()); num_rays];
    let mask_ref = &mask;
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_rays);
        for r in 0..num_rays {
            let slice = &bwt[bounds[r]..bounds[r + 1]];
            let rev = (r & 1) != 0;
            handles.push(s.spawn(move || {
                let (m, _, rc_bytes) = if rev {
                    let rev_buf: Vec<u8> = slice.iter().rev().copied().collect();
                    encode_bwt_ns_v3_stream_impl::<P, Q20_SSE, V32, V4, false>(&rev_buf, num_cap, Some(mask_ref), None)
                } else {
                    encode_bwt_ns_v3_stream_impl::<P, Q20_SSE, V32, V4, false>(slice, num_cap, Some(mask_ref), None)
                };
                (slice.len(), m, rc_bytes)
            }));
        }
        for (r, h) in handles.into_iter().enumerate() {
            ray_results[r] = h.join().unwrap();
        }
    });

    let total_rc: usize = ray_results.iter().map(|x| x.2.len()).sum();
    let anchor_bytes = if V32 { 1 + anchors.len() * 4 } else { 0 };
    let mut payload = Vec::with_capacity(4 + anchor_bytes + 1 + 32 + num_rays * 15 + total_rc);
    payload.extend_from_slice(&primary.to_le_bytes());
    if V32 {
        payload.push(anchors.len() as u8);
        for &a in anchors {
            payload.extend_from_slice(&a.to_le_bytes());
        }
    }
    payload.push(num_rays as u8);
    payload.extend_from_slice(&mask);
    for (rn, rm, rc_bytes) in ray_results {
        write_varint(&mut payload, rn);
        write_varint(&mut payload, rm);
        write_varint(&mut payload, rc_bytes.len());
        payload.extend_from_slice(&rc_bytes);
    }
    Some(payload)
}

fn decompress_block_bwt_ns_v31_multiray(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_v3_multiray_impl::<DualProb, true, false, false>(data, pos, orig_n)
}

fn decompress_block_bwt_ns_v32_multiray(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_v3_multiray_impl::<AdapProb, true, true, false>(data, pos, orig_n)
}

fn decompress_block_bwt_ns_v4_multiray(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_v3_multiray_impl::<AdapProb, true, true, true>(data, pos, orig_n)
}

fn decompress_block_bwt_ns_v3_multiray_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool, const V4: bool>(
    data: &[u8],
    pos: &mut usize,
    orig_n: usize,
) -> Result<Vec<u8>, String> {
    if *pos >= data.len() {
        return Err("Неожиданный конец заголовка BWT-NS Multi-Ray".into());
    }
    let flags = data[*pos];
    *pos += 1;
    let (esc, bwt_n) = if (flags & 2) != 0 {
        if *pos >= data.len() {
            return Err("Неожиданный конец escape Pre-LZP Multi-Ray".into());
        }
        let e = data[*pos];
        *pos += 1;
        let flen = read_varint(data, pos)?;
        (e, flen)
    } else {
        (0u8, orig_n)
    };

    let n = bwt_n;
    if *pos + 4 > data.len() {
        return Err("Повреждённый заголовок BWT-NS Multi-Ray".into());
    }
    let primary = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    let mut anchors: Vec<u32> = Vec::new();
    if V32 {
        if *pos >= data.len() {
            return Err("Неожиданный конец якорей BWT-NS Multi-Ray".into());
        }
        let num_anchors = data[*pos] as usize;
        *pos += 1;
        if num_anchors > 31 || *pos + num_anchors * 4 > data.len() {
            return Err("Повреждённая таблица якорей BWT-NS Multi-Ray".into());
        }
        if num_anchors > 0 {
            anchors.reserve_exact(num_anchors);
            for _ in 0..num_anchors {
                let a = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
                *pos += 4;
                if a == 0 || (a as usize) > n || a == primary {
                    return Err("Некорректный индекс якоря BWT-NS Multi-Ray".into());
                }
                anchors.push(a);
            }
        }
    }
    if *pos + 1 + 32 > data.len() {
        return Err("Повреждённый заголовок BWT-NS Multi-Ray".into());
    }
    let num_rays = data[*pos] as usize;
    *pos += 1;
    if (num_rays != 2 && num_rays != 4)
        || n > orig_n.saturating_mul(2).saturating_add(64)
        || (n > 1 && (primary == 0 || (primary as usize) > n))
    {
        return Err("Некорректные параметры заголовка BWT-NS Multi-Ray".into());
    }
    let mask = &data[*pos..*pos + 32];
    *pos += 32;

    let shuf = (flags >> 3) & 7;
    let (num_cap, clean_flags) = if shuf == 6 {
        let cap = if (flags & 0x80) != 0 { 0usize } else { 2usize };
        (cap, flags & 0x07)
    } else {
        let cap = if (flags & 0x80) != 0 { 3usize } else { 5usize };
        (cap, flags & 0x3F)
    };

    let mut rays_meta: Vec<(usize, usize, &[u8])> = Vec::with_capacity(num_rays);
    let mut sum_n = 0usize;
    for _ in 0..num_rays {
        let rn = read_varint(data, pos)?;
        let rm = read_varint(data, pos)?;
        let rc_len = read_varint(data, pos)?;
        if rn == 0 || rm > rn || rc_len > data.len().saturating_sub(*pos) {
            return Err("Повреждённый луч BWT-NS Multi-Ray".into());
        }
        sum_n = sum_n.checked_add(rn).ok_or("Переполнение длины лучей Multi-Ray")?;
        rays_meta.push((rn, rm, &data[*pos..*pos + rc_len]));
        *pos += rc_len;
    }
    if sum_n != n {
        return Err("Сумма длин лучей Multi-Ray не совпадает с длиной блока".into());
    }

    let mut decoded_rays: Vec<Result<Vec<u8>, String>> = (0..num_rays).map(|_| Ok(Vec::new())).collect();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_rays);
        for (r, &(rn, rm, rc_slice)) in rays_meta.iter().enumerate() {
            let rev = (r & 1) != 0;
            handles.push(s.spawn(move || {
                let mut rc = RangeDecoder::new(rc_slice)?;
                let mut part = decode_bwt_ns_v3_stream_impl::<P, Q20_SSE, V32, V4>(&mut rc, rm, mask, rn, num_cap)?;
                if rev {
                    part.reverse();
                }
                Ok(part)
            }));
        }
        for (r, h) in handles.into_iter().enumerate() {
            decoded_rays[r] = h.join().unwrap_or_else(|_| Err("Паника в потоке декодирования Multi-Ray".into()));
        }
    });

    let mut bwt = Vec::with_capacity(n);
    for res in decoded_rays {
        bwt.extend_from_slice(&res?);
    }
    if bwt.len() != n {
        return Err("Ошибка сборки BWT из лучей Multi-Ray".into());
    }
    let work = if anchors.is_empty() {
        bwt_decode(&bwt, primary)
    } else {
        bwt_decode_anchors(&bwt, primary, &anchors)
    };
    undo_bwt_prefilters(work, clean_flags, esc, orig_n)
}

fn decode_bwt_ns_v3_stream_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool, const V4: bool>(
    rc: &mut RangeDecoder,
    m: usize,
    mask: &[u8],
    n: usize,
    num_cap: usize,
) -> Result<Vec<u8>, String> {
    let mut symbols = SymTable::from_mask(&mask);

    let mut fixed = vec![-1i16; m];
    let mut numbers = SmallNumbers::new();
    let mut free_ptr = 0usize;
    let mut prev_pos = [-1i32; 256];
    let mut ewma_gap = [64i32; 256];
    let mut ewma_run = [0i32; 256];
    let mut last_after = [[0u8; 2]; 256];
    let mut last_after2 = vec![[0u8; 2]; 65536];
    let mut last_before = [[0u8; 2]; 256];
    let mut items = [0u64; 256];

    let lut = log_lut();
    let mut mdl = BwtNsV3Model::<P>::new(Q20_SSE, V32, V4);
    let mut r0_hist = 0usize;
    let mut run_hist = 0usize;
    let mut num_hist = 0usize;
    let mut prev_run_b = 0usize;
    let mut prev_ch = 0u8;
    let mut prev2_ch = 0u8;
    let mut prev3_ch = 0u8;
    let mut bwt = Vec::with_capacity(n);

    for cur_pos in 0..m {
        while numbers.len() <= num_cap + 1 && free_ptr < m {
            numbers.push(free_ptr);
            free_ptr += 1;
        }

        let from_sym = fixed[cur_pos] < 0;
        let pos_i32 = cur_pos as i32;
        let ch: u8 = if !from_sym {
            fixed[cur_pos] as u8
        } else {
            if numbers.is_empty() {
                return Err("Повреждённый поток BWT-NS v3: пустая очередь numbers".into());
            }
            numbers.remove(0);

            let la = last_after[prev_ch as usize];
            let la2 = last_after2[((prev2_ch as usize) << 8) | (prev_ch as usize)];
            let lb_opt = if V32 && cur_pos + 1 < m && fixed[cur_pos + 1] >= 0 {
                Some(last_before[fixed[cur_pos + 1] as usize])
            } else {
                None
            };
            let mut smask = [0u64; 4];
            if cur_pos > 0 {
                smask[(la[0] >> 6) as usize] |= 1u64 << (la[0] & 63);
                smask[(la[1] >> 6) as usize] |= 1u64 << (la[1] & 63);
                if cur_pos > 1 {
                    smask[(la2[0] >> 6) as usize] |= 1u64 << (la2[0] & 63);
                    smask[(la2[1] >> 6) as usize] |= 1u64 << (la2[1] & 63);
                }
                if V32 {
                    if let Some(lb) = lb_opt {
                        smask[(lb[0] >> 6) as usize] |= 1u64 << (lb[0] & 63);
                        smask[(lb[1] >> 6) as usize] |= 1u64 << (lb[1] & 63);
                    }
                }
            }
            let mut el_len = 0usize;
            let mut min_item = u64::MAX;
            let mut min_item1 = u64::MAX;

            let sym_len = symbols.len;
            let unseen = symbols.unseen;
            let has_pos2 = cur_pos > 1;
            let bars = &symbols.bar[..sym_len];
            let cs = &symbols.c[..sym_len];
            let bases = &symbols.base[..sym_len];
            let mut i = sym_len;
            while i > unseen {
                i -= 1;
                if bars[i] < pos_i32 {
                    let c = cs[i];
                    let base_sc = bases[i];
                    let sc0 = (pos_i32 + base_sc) as u64;
                    let (sc, src) = if (smask[(c >> 6) as usize] & (1u64 << (c & 63))) != 0 {
                        apply_smask_boost::<V32>(c, sc0, has_pos2, la, la2, lb_opt)
                    } else {
                        (sc0, 0u64)
                    };
                    let it = (sc << 18) | ((3 - src) << 16) | ((el_len as u64) << 8) | (i as u64);
                    items[el_len & 255] = it;
                    if it < min_item1 {
                        if it < min_item {
                            min_item1 = min_item;
                            min_item = it;
                        } else {
                            min_item1 = it;
                        }
                    }
                    el_len += 1;
                }
            }
            let seen_el_len = el_len;
            el_len = seen_el_len + unseen;
            if unseen > 0 && seen_el_len < 2 {
                if seen_el_len == 0 {
                    min_item = (1_000_000_000u64 << 18) | (3u64 << 16) | ((unseen - 1) as u64);
                    if unseen >= 2 {
                        min_item1 = (1_000_000_000u64 << 18) | (3u64 << 16) | (1u64 << 8) | ((unseen - 2) as u64);
                    }
                } else {
                    min_item1 = (1_000_000_000u64 << 18) | (3u64 << 16) | (1u64 << 8) | ((unseen - 1) as u64);
                }
            }

            if el_len == 0 {
                return Err("Повреждённый поток BWT-NS v3: пустой список кандидатов".into());
            }

            let chosen_sym_idx = if el_len == 1 {
                if seen_el_len == 1 {
                    (items[0] & 0xFF) as usize
                } else {
                    unseen - 1
                }
            } else {
                let el_b = sym_len_context(el_len) as usize;
                let top_src = (3 - ((min_item >> 16) & 3)) as usize;
                let top_ch = if Q20_SSE { symbols.c[(min_item & 0xFF) as usize] } else { 0 };
                let rh = r0_hist & 7;
                let rh2 = r0_hist & 3;

                let r0_idx = (el_b * 8 + rh) * 4 + top_src;
                let is_r0 = if V4 {
                    let m0_idx = el_b * 4 + top_src;
                    let s0_idx = (el_b.min(3) * 4 + top_src) * 4 + rh2;
                    let p_idx = (prev_ch as usize) * 4 + top_src;
                    let t_idx = (top_ch as usize) * 2 + ((el_b > 0) as usize);
                    let o2_idx = bwt_ns_v4_o2_hash(prev2_ch, prev_ch, top_src);
                    let o3_idx = bwt_ns_v4_o3_hash(prev3_ch, prev2_ch, prev_ch, top_src);
                    let tp_idx = bwt_ns_v4_tp_hash(prev_ch, top_ch, top_src);
                    BwtNsV3Model::dec_lmix6_sse(
                        rc,
                        lut,
                        &mut mdl.mix_rank0_v4[m0_idx],
                        &mut mdl.sse_rank0_v4[s0_idx],
                        &mut mdl.rank0[r0_idx],
                        &mut mdl.rank0_prev[p_idx],
                        &mut mdl.rank0_top[t_idx],
                        &mut mdl.rank0_o2_v4[o2_idx],
                        &mut mdl.rank0_o3_v4[o3_idx],
                        &mut mdl.rank0_tp_v4[tp_idx],
                    )
                } else if Q20_SSE {
                    let m0_idx = el_b * 4 + top_src;
                    let p_idx = (prev_ch as usize) * 4 + top_src;
                    let t_idx = (top_ch as usize) * 2 + ((el_b > 0) as usize);
                    let o2_idx = bwt_ns_v31_o2_hash(prev2_ch, prev_ch, top_src);
                    BwtNsV3Model::dec_lmix4_sse(
                        rc,
                        lut,
                        &mut mdl.mix_rank0[m0_idx],
                        &mut mdl.sse_rank0[m0_idx],
                        &mut mdl.rank0[r0_idx],
                        &mut mdl.rank0_prev[p_idx],
                        &mut mdl.rank0_top[t_idx],
                        &mut mdl.rank0_o2[o2_idx],
                    )
                } else {
                    BwtNsV3Model::dec_dp(rc, &mut mdl.rank0[r0_idx])
                };
                r0_hist = ((r0_hist << 1) | (is_r0 as usize)) & 7;
                let rank = if is_r0 {
                    0
                } else if el_len == 2
                    || if V4 {
                        let m1_idx = el_b * 2 + ((top_src > 0) as usize);
                        let p1_idx = (prev_ch as usize) * 2 + ((top_src > 0) as usize);
                        let t1_idx = (top_ch as usize) * 2 + ((el_b > 1) as usize);
                        BwtNsV3Model::dec_lmix3_sse(
                            rc,
                            lut,
                            &mut mdl.mix_rank1_v4[m1_idx],
                            &mut mdl.sse_rank1[m1_idx],
                            &mut mdl.rank1[(el_b * 4 + top_src) * 4 + rh2],
                            &mut mdl.rank1_prev[p1_idx],
                            &mut mdl.rank1_top[t1_idx],
                        )
                    } else if Q20_SSE {
                        let m1_idx = el_b * 2 + ((top_src > 0) as usize);
                        let p1_idx = (prev_ch as usize) * 2 + ((top_src > 0) as usize);
                        BwtNsV3Model::dec_lmix2_sse(
                            rc,
                            lut,
                            &mut mdl.mix_rank1[m1_idx],
                            &mut mdl.sse_rank1[m1_idx],
                            &mut mdl.rank1[(el_b * 4 + top_src) * 4 + rh2],
                            &mut mdl.rank1_prev[p1_idx],
                        )
                    } else {
                        BwtNsV3Model::dec_dp(rc, &mut mdl.rank1[(el_b * 4 + top_src) * 4 + rh2])
                    }
                {
                    1
                } else if el_len == 3
                    || if V32 {
                        let m2_idx = el_b * 2 + ((top_src > 0) as usize);
                        let p2_idx = (prev_ch as usize) * 2 + ((top_src > 0) as usize);
                        BwtNsV3Model::dec_lmix2_sse(
                            rc,
                            lut,
                            &mut mdl.mix_rank2[m2_idx],
                            &mut mdl.sse_rank2[m2_idx],
                            &mut mdl.rank2[el_b * 4 + top_src],
                            &mut mdl.rank2_prev[p2_idx],
                        )
                    } else {
                        BwtNsV3Model::dec_dp(rc, &mut mdl.rank2[el_b * 4 + top_src])
                    }
                {
                    2
                } else if el_len == 4
                    || if V32 {
                        let m3_idx = el_b * 2 + ((top_src > 0) as usize);
                        let p3_idx = (prev_ch as usize) * 2 + ((top_src > 0) as usize);
                        BwtNsV3Model::dec_lmix2_sse(
                            rc,
                            lut,
                            &mut mdl.mix_rank3[m3_idx],
                            &mut mdl.sse_rank3[m3_idx],
                            &mut mdl.rank3[el_b * 4 + top_src],
                            &mut mdl.rank3_prev[p3_idx],
                        )
                    } else {
                        BwtNsV3Model::dec_dp(rc, &mut mdl.rank3[el_b * 4 + top_src])
                    }
                {
                    3
                } else if el_len == 5 {
                    4
                } else {
                    let max_rem = el_len - 5;
                    let max_oct = rank_octave(max_rem);
                    let o_ctx = el_b * 4 + rh2;
                    let mut oct = max_oct;
                    for o in 0..max_oct {
                        let eq = if V4 {
                            BwtNsV3Model::dec_lmix2_sse(
                                rc,
                                lut,
                                &mut mdl.mix_rank_oct[o],
                                &mut mdl.sse_rank_oct[o],
                                &mut mdl.rank_oct[o_ctx][o],
                                &mut mdl.rank_oct_prev[prev_ch as usize][o],
                            )
                        } else if V32 {
                            BwtNsV3Model::dec_dp_sse(rc, lut, &mut mdl.sse_rank_oct[o], &mut mdl.rank_oct[o_ctx][o])
                        } else {
                            BwtNsV3Model::dec_dp(rc, &mut mdl.rank_oct[o_ctx][o])
                        };
                        if eq {
                            oct = o;
                            break;
                        }
                    }
                    let base = (2usize << oct) - 2;
                    let bits = oct + 1;
                    let max_off = (max_rem - base).min((1usize << bits) - 1);
                    let mut node = 1usize;
                    let mut lo = 0usize;
                    let mut hi = (1usize << bits) - 1;
                    let mut off = 0usize;
                    let rb_ctx = el_b.min(3);
                    let rb_pcls = if V4 { bwt_ns_v3_ch_class(prev_ch) } else { 0 };
                    for b in (0..bits).rev() {
                        let mid = (lo + hi) >> 1;
                        let bit = if max_off > mid {
                            if V4 {
                                let n_idx = node.min(127);
                                let rbi = (rb_ctx * 7 + oct) * 128 + n_idx;
                                let rbi_c = (rb_pcls * 7 + oct) * 128 + n_idx;
                                BwtNsV3Model::dec_lmix2_sse(
                                    rc,
                                    lut,
                                    &mut mdl.mix_rank_bits[oct],
                                    &mut mdl.sse_rank_bits[oct],
                                    &mut mdl.rank_bits_v32[rbi],
                                    &mut mdl.rank_bits_cls[rbi_c],
                                )
                            } else if V32 {
                                let rbi = (rb_ctx * 7 + oct) * 128 + node.min(127);
                                BwtNsV3Model::dec_dp_sse(rc, lut, &mut mdl.sse_rank_bits[oct], &mut mdl.rank_bits_v32[rbi])
                            } else {
                                BwtNsV3Model::dec_dp(rc, &mut mdl.rank_bits[oct][node.min(127)])
                            }
                        } else {
                            false
                        };
                        if bit {
                            off |= 1usize << b;
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                        node = (node << 1) | (bit as usize);
                    }
                    4 + base + off
                };

                if rank >= el_len {
                    return Err("Повреждённый поток BWT-NS v3: ранг вне диапазона".into());
                }

                if rank >= seen_el_len {
                    unseen - 1 - (rank - seen_el_len)
                } else {
                    let chosen_item = match rank {
                        0 => min_item,
                        1 => min_item1,
                        2 => {
                            let mut m0 = u64::MAX;
                            let mut m1 = u64::MAX;
                            let mut m2 = u64::MAX;
                            for j in 0..seen_el_len {
                                let v = items[j];
                                if v < m0 { m2 = m1; m1 = m0; m0 = v; }
                                else if v < m1 { m2 = m1; m1 = v; }
                                else if v < m2 { m2 = v; }
                            }
                            m2
                        }
                        _ => {
                            let (_, nth, _) = items[..seen_el_len].select_nth_unstable(rank);
                            *nth
                        }
                    };
                    (chosen_item & 0xFF) as usize
                }
            };
            let c = symbols.remove(chosen_sym_idx);
            fixed[cur_pos] = c as i16;

            while numbers.len() <= num_cap + 1 && free_ptr < m {
                numbers.push(free_ptr);
                free_ptr += 1;
            }
            c
        };

        let prev_for_run = prev_ch;
        if cur_pos > 1 {
            let idx2 = ((prev2_ch as usize) << 8) | (prev_ch as usize);
            if last_after2[idx2][0] != ch {
                last_after2[idx2][1] = last_after2[idx2][0];
                last_after2[idx2][0] = ch;
            }
        }
        if cur_pos > 0 {
            let p = prev_ch as usize;
            if last_after[p][0] != ch {
                last_after[p][1] = last_after[p][0];
                last_after[p][0] = ch;
            }
            if V32 {
                let c = ch as usize;
                if last_before[c][0] != prev_ch {
                    last_before[c][1] = last_before[c][0];
                    last_before[c][0] = prev_ch;
                }
            }
        }
        prev3_ch = prev2_ch;
        prev2_ch = prev_ch;
        prev_ch = ch;

        if prev_pos[ch as usize] >= 0 {
            let g = pos_i32 - prev_pos[ch as usize];
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) >> 2;
        }
        prev_pos[ch as usize] = pos_i32;

        // 1. Декодирование серии extra
        let cls = bwt_ns_v3_ch_class(ch);
        let rb = run_bucket(ewma_run[ch as usize]);
        let run_ctx = ((from_sym as usize) * 4 + rb) * 8 + (run_hist & 7);
        let ch_ctx = (ch as usize) * 8 + (from_sym as usize) * 4 + (run_hist & 3);
        let mc = cls * 2 + (from_sym as usize);
        let had_run = if V4 {
            let hr_p = (prev_for_run as usize) * 2 + (from_sym as usize);
            let hr_pr = (ch as usize) * 4 + prev_run_b;
            BwtNsV3Model::dec_lmix4_sse(
                rc,
                lut,
                &mut mdl.mix_has_run4[mc],
                &mut mdl.sse_has_run[mc],
                &mut mdl.has_run_g[run_ctx],
                &mut mdl.has_run_ch[ch_ctx],
                &mut mdl.has_run_prev[hr_p],
                &mut mdl.has_run_prun[hr_pr],
            )
        } else if Q20_SSE {
            let hr_p = (prev_for_run as usize) * 2 + (from_sym as usize);
            BwtNsV3Model::dec_lmix3_sse(
                rc,
                lut,
                &mut mdl.mix_has_run3[mc],
                &mut mdl.sse_has_run[mc],
                &mut mdl.has_run_g[run_ctx],
                &mut mdl.has_run_ch[ch_ctx],
                &mut mdl.has_run_prev[hr_p],
            )
        } else {
            BwtNsV3Model::dec_mix2(rc, &mut mdl.has_run_g[run_ctx], &mut mdl.has_run_ch[ch_ctx])
        };
        let mut extra = 0usize;
        if had_run {
            let decode_tail = if V32 {
                let eq_g = (cls * 4 + rb) * 2 + (from_sym as usize);
                let eq_ch = (ch as usize) * 2 + (from_sym as usize);
                let eq_pr = (ch as usize) * 4 + prev_run_b;
                let is_eq1 = if V4 {
                    BwtNsV3Model::dec_lmix3_sse(
                        rc,
                        lut,
                        &mut mdl.mix_run_eq1_v4[mc],
                        &mut mdl.sse_run_eq1[mc],
                        &mut mdl.run_eq1_g[eq_g],
                        &mut mdl.run_eq1_ch[eq_ch],
                        &mut mdl.run_eq1_prun[eq_pr],
                    )
                } else {
                    BwtNsV3Model::dec_lmix2_sse(
                        rc,
                        lut,
                        &mut mdl.mix_run_eq1[mc],
                        &mut mdl.sse_run_eq1[mc],
                        &mut mdl.run_eq1_g[eq_g],
                        &mut mdl.run_eq1_ch[eq_ch],
                    )
                };
                if is_eq1 {
                    extra = 1;
                    false
                } else {
                    let is_eq2 = if V4 {
                        BwtNsV3Model::dec_lmix3_sse(
                            rc,
                            lut,
                            &mut mdl.mix_run_eq2_v4[mc],
                            &mut mdl.sse_run_eq2[mc],
                            &mut mdl.run_eq2_g[eq_g],
                            &mut mdl.run_eq2_ch[eq_ch],
                            &mut mdl.run_eq2_prun[eq_pr],
                        )
                    } else {
                        BwtNsV3Model::dec_lmix2_sse(
                            rc,
                            lut,
                            &mut mdl.mix_run_eq2[mc],
                            &mut mdl.sse_run_eq2[mc],
                            &mut mdl.run_eq2_g[eq_g],
                            &mut mdl.run_eq2_ch[eq_ch],
                        )
                    };
                    if is_eq2 {
                        extra = 2;
                        false
                    } else {
                        extra = 2;
                        true
                    }
                }
            } else {
                true
            };
            if decode_tail {
                let mut weight = 1usize;
                let mut depth = 0usize;
                loop {
                    let d_idx = depth.min(15);
                    let d_bit = if V4 {
                        let d_ch = (ch as usize) * 4 + depth.min(3);
                        BwtNsV3Model::dec_lmix2_sse(
                            rc,
                            lut,
                            &mut mdl.mix_run_digit[cls],
                            &mut mdl.sse_run_digit[cls],
                            &mut mdl.run_digit[(d_idx * 8 + cls) * 4 + rb],
                            &mut mdl.run_digit_ch[d_ch],
                        )
                    } else if Q20_SSE {
                        BwtNsV3Model::dec_dp_sse(rc, lut, &mut mdl.sse_run_digit[cls], &mut mdl.run_digit[(d_idx * 8 + cls) * 4 + rb])
                    } else {
                        BwtNsV3Model::dec_dp(rc, &mut mdl.run_digit[(d_idx * 8 + cls) * 4 + rb])
                    };
                    let digit = if d_bit { 2usize } else { 1usize };
                    extra = extra.saturating_add(digit.saturating_mul(weight));
                    if bwt.len().saturating_add(extra) >= n {
                        // Защита от переполнения на битом потоке
                        if bwt.len().saturating_add(extra) > n {
                            return Err("Повреждённый поток BWT-NS v3: длина серии превышает размер блока".into());
                        }
                    }
                    weight = weight.saturating_mul(2);
                    let cont_idx = ((d_idx * 2 + (d_bit as usize)) * 4 + rb) * 2 + (from_sym as usize);
                    let cont = if V4 {
                        let c_sse = rb * 2 + (from_sym as usize);
                        let c_ch = (ch as usize) * 4 + depth.min(3);
                        BwtNsV3Model::dec_lmix2_sse(
                            rc,
                            lut,
                            &mut mdl.mix_run_cont[c_sse],
                            &mut mdl.sse_run_cont[c_sse],
                            &mut mdl.run_cont[cont_idx],
                            &mut mdl.run_cont_ch[c_ch],
                        )
                    } else if Q20_SSE {
                        BwtNsV3Model::dec_dp_sse(rc, lut, &mut mdl.sse_run_cont[rb * 2 + (from_sym as usize)], &mut mdl.run_cont[cont_idx])
                    } else {
                        BwtNsV3Model::dec_dp(rc, &mut mdl.run_cont[cont_idx])
                    };
                    if !cont {
                        break;
                    }
                    depth += 1;
                }
            }
        }
        ewma_run[ch as usize] = (ewma_run[ch as usize] * 3 + (extra.min(64) as i32) * 16) >> 2;
        run_hist = ((run_hist << 1) | (had_run as usize)) & 7;
        prev_run_b = bwt_ns_v4_prev_run_bucket(extra);

        if bwt.len().saturating_add(extra + 1) > n {
            return Err("Повреждённый поток BWT-NS v3: переполнение буфера BWT".into());
        }
        for _ in 0..=extra {
            bwt.push(ch);
        }

        // 2. Декодирование следующего вхождения
        let mut avail_slots = 0usize;
        let mut barrier = pos_i32;
        for &slot in numbers.as_slice() {
            if slot == cur_pos + 1 {
                continue;
            }
            if avail_slots > num_cap {
                break;
            }
            barrier = slot as i32;
            avail_slots += 1;
        }

        let gap_b = gap_bucket(ewma_gap[ch as usize]);
        let num_ctx = (((from_sym as usize) * 2 + (had_run as usize)) * 8 + (num_hist & 7)) * 6 + gap_b;

        if avail_slots > 0 {
            let n_ch_ctx = (ch as usize) * 4 + (from_sym as usize) * 2 + (had_run as usize);
            let is_num = if V4 {
                let n_gap_ctx = (ch as usize) * 6 + gap_b;
                let n_o2_ctx = bwt_ns_v4_is_num_o2_hash(prev_for_run, ch, from_sym);
                BwtNsV3Model::dec_lmix4_sse(
                    rc,
                    lut,
                    &mut mdl.mix_is_num4[mc],
                    &mut mdl.sse_is_num[mc],
                    &mut mdl.is_num_g[num_ctx],
                    &mut mdl.is_num_ch[n_ch_ctx],
                    &mut mdl.is_num_gap[n_gap_ctx],
                    &mut mdl.is_num_o2[n_o2_ctx],
                )
            } else if Q20_SSE {
                let n_gap_ctx = (ch as usize) * 6 + gap_b;
                BwtNsV3Model::dec_lmix3_sse(
                    rc,
                    lut,
                    &mut mdl.mix_is_num3[mc],
                    &mut mdl.sse_is_num[mc],
                    &mut mdl.is_num_g[num_ctx],
                    &mut mdl.is_num_ch[n_ch_ctx],
                    &mut mdl.is_num_gap[n_gap_ctx],
                )
            } else {
                BwtNsV3Model::dec_mix2(rc, &mut mdl.is_num_g[num_ctx], &mut mdl.is_num_ch[n_ch_ctx])
            };
            if is_num {
                let sub_ctx = (from_sym as usize) * 4 + (had_run as usize) * 2 + (num_hist & 1);
                let mut target_v = avail_slots - 1;
                for k in 0..avail_slots - 1 {
                    let hit = if V32 {
                        let ch_k = (ch as usize) * 4 + k.min(3);
                        BwtNsV3Model::dec_mix2(rc, &mut mdl.num_idx_u[(k.min(7) * 6 + gap_b) * 8 + sub_ctx], &mut mdl.num_idx_ch[ch_k])
                    } else if Q20_SSE {
                        BwtNsV3Model::dec_dp_sse(rc, lut, &mut mdl.sse_num_idx[sub_ctx], &mut mdl.num_idx_u[(k.min(7) * 6 + gap_b) * 8 + sub_ctx])
                    } else {
                        BwtNsV3Model::dec_dp(rc, &mut mdl.num_idx_u[(k.min(7) * 6 + gap_b) * 8 + sub_ctx])
                    };
                    if hit {
                        target_v = k;
                        break;
                    }
                }
                let mut v = 0usize;
                let mut raw_i = 0usize;
                for (i, &slot) in numbers.as_slice().iter().enumerate() {
                    if slot == cur_pos + 1 {
                        continue;
                    }
                    if v == target_v {
                        raw_i = i;
                        break;
                    }
                    v += 1;
                }
                let target = numbers.remove(raw_i);
                fixed[target] = ch as i16;
                num_hist = ((num_hist << 1) | 1) & 7;
            } else {
                let is_end = BwtNsV3Model::dec_dp(rc, &mut mdl.is_end_dp[from_sym as usize]);
                if !is_end {
                    symbols.push(ch, barrier, ewma_gap[ch as usize] - barrier);
                }
                num_hist = (num_hist << 1) & 7;
            }
        } else {
            num_hist = (num_hist << 1) & 7;
        }
    }

    if bwt.len() != n {
        return Err(format!("Ошибка длины BWT-NS v3 блока: {} != {}", bwt.len(), n));
    }
    Ok(bwt)
}

// --- Режим 5 (NS12 v0.17): BCJ-Planar + 100% BWT-NS v2 (бьёт 7-Zip -mx=9 на x86-64 коде!) ---
fn bcj_planar_encode(data: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let len = data.len();
    let mut main_stm = Vec::with_capacity(len);
    let mut calls: Vec<u32> = Vec::with_capacity(len / 32);
    let mut jumps: Vec<u32> = Vec::with_capacity(len / 32);
    let mut datas: Vec<u32> = Vec::with_capacity(len / 32);

    let mut i = 0usize;
    while i < len {
        let b0 = data[i];
        if b0 == 0xE8 && i + 5 <= len {
            let v = u32::from_le_bytes(data[i + 1..i + 5].try_into().unwrap());
            main_stm.push(b0);
            calls.push(v.wrapping_add(i as u32));
            i += 5;
        } else if b0 == 0xE9 && i + 5 <= len {
            let v = u32::from_le_bytes(data[i + 1..i + 5].try_into().unwrap());
            main_stm.push(b0);
            jumps.push(v.wrapping_add(i as u32));
            i += 5;
        } else if b0 == 0x0F && i + 6 <= len && (0x80..=0x8F).contains(&data[i + 1]) {
            let v = u32::from_le_bytes(data[i + 2..i + 6].try_into().unwrap());
            main_stm.push(b0);
            main_stm.push(data[i + 1]);
            jumps.push(v.wrapping_add(i as u32));
            i += 6;
        } else if (b0 == 0x48 || b0 == 0x4C)
            && i + 7 <= len
            && data[i + 1] == 0x8D
            && (data[i + 2] & 0xC7) == 0x05
        {
            let v = u32::from_le_bytes(data[i + 3..i + 7].try_into().unwrap());
            main_stm.push(b0);
            main_stm.push(0x8D);
            main_stm.push(data[i + 2]);
            datas.push(v.wrapping_add(i as u32));
            i += 7;
        } else if b0 == 0xFF && i + 6 <= len && (data[i + 1] == 0x15 || data[i + 1] == 0x25) {
            let v = u32::from_le_bytes(data[i + 2..i + 6].try_into().unwrap());
            main_stm.push(b0);
            main_stm.push(data[i + 1]);
            datas.push(v.wrapping_add(i as u32));
            i += 6;
        } else {
            main_stm.push(b0);
            i += 1;
        }
    }

    let to_planar_be = |arr: &[u32]| -> Vec<u8> {
        let k = arr.len();
        let mut out = Vec::with_capacity(k * 4);
        for &v in arr { out.push((v >> 24) as u8); }
        for &v in arr { out.push((v >> 16) as u8); }
        for &v in arr { out.push((v >> 8) as u8); }
        for &v in arr { out.push(v as u8); }
        out
    };

    (main_stm, to_planar_be(&calls), to_planar_be(&jumps), to_planar_be(&datas))
}

fn bcj_planar_decode(
    main_stm: &[u8],
    call_p: &[u8],
    jump_p: &[u8],
    data_p: &[u8],
    orig_n: usize,
) -> Result<Vec<u8>, String> {
    if call_p.len() % 4 != 0 || jump_p.len() % 4 != 0 || data_p.len() % 4 != 0 {
        return Err("Некорректная длина planar-потока BCJ".into());
    }
    let from_planar_be = |p: &[u8]| -> Vec<u32> {
        let k = p.len() / 4;
        let mut arr = Vec::with_capacity(k);
        for idx in 0..k {
            let v = ((p[idx] as u32) << 24)
                | ((p[k + idx] as u32) << 16)
                | ((p[2 * k + idx] as u32) << 8)
                | (p[3 * k + idx] as u32);
            arr.push(v);
        }
        arr
    };

    let calls = from_planar_be(call_p);
    let jumps = from_planar_be(jump_p);
    let datas = from_planar_be(data_p);

    let mut out = Vec::with_capacity(orig_n);
    let mut mp = 0usize;
    let mut cp = 0usize;
    let mut jp = 0usize;
    let mut dp = 0usize;

    while mp < main_stm.len() {
        let i = out.len();
        let b0 = main_stm[mp];
        if b0 == 0xE8 && i + 5 <= orig_n {
            if cp >= calls.len() {
                return Err("Нехватка call_targets в BCJ-Planar".into());
            }
            let rel = calls[cp].wrapping_sub(i as u32);
            cp += 1;
            out.push(b0);
            out.extend_from_slice(&rel.to_le_bytes());
            mp += 1;
        } else if b0 == 0xE9 && i + 5 <= orig_n {
            if jp >= jumps.len() {
                return Err("Нехватка jump_targets в BCJ-Planar".into());
            }
            let rel = jumps[jp].wrapping_sub(i as u32);
            jp += 1;
            out.push(b0);
            out.extend_from_slice(&rel.to_le_bytes());
            mp += 1;
        } else if b0 == 0x0F
            && i + 6 <= orig_n
            && mp + 1 < main_stm.len()
            && (0x80..=0x8F).contains(&main_stm[mp + 1])
        {
            if jp >= jumps.len() {
                return Err("Нехватка jump_targets (Jcc) в BCJ-Planar".into());
            }
            let rel = jumps[jp].wrapping_sub(i as u32);
            jp += 1;
            out.push(b0);
            out.push(main_stm[mp + 1]);
            out.extend_from_slice(&rel.to_le_bytes());
            mp += 2;
        } else if (b0 == 0x48 || b0 == 0x4C)
            && i + 7 <= orig_n
            && mp + 2 < main_stm.len()
            && main_stm[mp + 1] == 0x8D
            && (main_stm[mp + 2] & 0xC7) == 0x05
        {
            if dp >= datas.len() {
                return Err("Нехватка data_targets (LEA) в BCJ-Planar".into());
            }
            let rel = datas[dp].wrapping_sub(i as u32);
            dp += 1;
            out.push(b0);
            out.push(0x8D);
            out.push(main_stm[mp + 2]);
            out.extend_from_slice(&rel.to_le_bytes());
            mp += 3;
        } else if b0 == 0xFF
            && i + 6 <= orig_n
            && mp + 1 < main_stm.len()
            && (main_stm[mp + 1] == 0x15 || main_stm[mp + 1] == 0x25)
        {
            if dp >= datas.len() {
                return Err("Нехватка data_targets (FF) в BCJ-Planar".into());
            }
            let rel = datas[dp].wrapping_sub(i as u32);
            dp += 1;
            out.push(b0);
            out.push(main_stm[mp + 1]);
            out.extend_from_slice(&rel.to_le_bytes());
            mp += 2;
        } else {
            out.push(b0);
            mp += 1;
        }
    }

    if out.len() != orig_n || cp != calls.len() || jp != jumps.len() || dp != datas.len() {
        return Err(format!("Ошибка целостности BCJ-Planar: {} != {}", out.len(), orig_n));
    }
    Ok(out)
}

fn encode_substream_bwt_ns(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut out = Vec::new();
    write_varint(&mut out, n);
    if n == 0 {
        return out;
    }
    if n < 256 {
        out.push(0u8); // RAW
        out.extend_from_slice(data);
        return out;
    }
    let (work, flags, esc) = if let Some((lzp_buf, e)) = pre_lzp_encode(data) {
        (lzp_buf, 2u8, e)
    } else {
        (data.to_vec(), 0u8, 0u8)
    };
    let (bwt, primary) = bwt_encode(&work);
    // BWT-NS v3.1 (Q20 LogMix + 17-pt SSE) с num_cap=5 (sub_mode = 2)
    let inner = wrap_filtered_payload(flags | 0x40, esc, work.len(), &encode_bwt_ns_v31_payload(&bwt, primary, 5));
    if inner.len() < n {
        out.push(2u8); // BWT-NS v3.1 (Q20+SSE)
        write_varint(&mut out, inner.len());
        out.extend_from_slice(&inner);
    } else {
        out.push(0u8); // RAW
        out.extend_from_slice(data);
    }
    out
}

fn decode_substream_bwt_ns(data: &[u8], pos: &mut usize, max_n: usize) -> Result<Vec<u8>, String> {
    let n = read_varint(data, pos)?;
    if n > max_n {
        return Err("Некорректный размер подпотока BCJ-Planar".into());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if *pos >= data.len() {
        return Err("Неожиданный конец подпотока BCJ-Planar".into());
    }
    let sub_mode = data[*pos];
    *pos += 1;
    if sub_mode == 0 {
        if n > data.len().saturating_sub(*pos) {
            return Err("Неожиданный конец RAW-подпотока BCJ-Planar".into());
        }
        let out = data[*pos..*pos + n].to_vec();
        *pos += n;
        Ok(out)
    } else if sub_mode == 1 || sub_mode == 2 {
        let comp_len = read_varint(data, pos)?;
        if comp_len > data.len().saturating_sub(*pos) {
            return Err("Повреждённый BWT-NS подпоток BCJ-Planar".into());
        }
        let sub_slice = &data[*pos..*pos + comp_len];
        *pos += comp_len;
        let mut p = 0usize;
        let out = if sub_mode == 2 {
            decompress_block_bwt_ns_v31(sub_slice, &mut p, n)?
        } else {
            decompress_block_bwt_ns_v2(sub_slice, &mut p, n)?
        };
        if p != comp_len {
            return Err("Повреждённый BWT-NS подпоток BCJ-Planar: несовпадение длины".into());
        }
        Ok(out)
    } else {
        Err(format!("Неизвестный режим подпотока BCJ-Planar: {}", sub_mode))
    }
}

fn encode_bcj_planar_bwt_ns_payload(data: &[u8]) -> Vec<u8> {
    let (main_stm, call_p, jump_p, data_p) = bcj_planar_encode(data);
    let c0 = encode_substream_bwt_ns(&main_stm);
    let c1 = encode_substream_bwt_ns(&call_p);
    let c2 = encode_substream_bwt_ns(&jump_p);
    let c3 = encode_substream_bwt_ns(&data_p);
    let mut payload = Vec::with_capacity(c0.len() + c1.len() + c2.len() + c3.len());
    payload.extend_from_slice(&c0);
    payload.extend_from_slice(&c1);
    payload.extend_from_slice(&c2);
    payload.extend_from_slice(&c3);
    payload
}

fn decompress_block_bcj_planar(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    let main_stm = decode_substream_bwt_ns(data, pos, orig_n)?;
    let call_p = decode_substream_bwt_ns(data, pos, orig_n)?;
    let jump_p = decode_substream_bwt_ns(data, pos, orig_n)?;
    let data_p = decode_substream_bwt_ns(data, pos, orig_n)?;
    bcj_planar_decode(&main_stm, &call_p, &jump_p, &data_p, orig_n)
}

// --- Режим 6 (NS12 v0.19): ARM64 (AArch64) BCJ-Planar (BL + B + ADRP -> 4 плоскости -> BWT-NS v2) ---
fn arm64_should_apply(data: &[u8]) -> bool {
    let n = data.len();
    if n < 16_384 || e8e9_should_apply(data) {
        return false;
    }
    let sl = n.min(65_536) & !3;
    let off = ((n - sl) / 2) & !3;
    let sample = &data[off..off + sl];
    let count = sl / 4;
    let mut ret_cnt = 0usize;
    let mut stp_cnt = 0usize;
    let mut bl_adrp_cnt = 0usize;
    for i in 0..count {
        let w = u32::from_le_bytes(sample[i * 4..i * 4 + 4].try_into().unwrap());
        if w == 0xD65F_03C0 {
            ret_cnt += 1;
        } else if (w & 0xFFC0_7FFF) == 0xA980_7BFD || (w & 0x7FC0_7FFF) == 0x2900_7BFD {
            stp_cnt += 1;
        }
        if (w & 0xFC00_0000) == 0x9400_0000 || (w & 0x9F00_0000) == 0x9000_0000 {
            bl_adrp_cnt += 1;
        }
    }
    (ret_cnt >= 3 || stp_cnt >= 4) && bl_adrp_cnt >= 24
}

fn arm64_bcj_planar_encode(data: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = data.len();
    let k = n / 4;
    let tail = n & 3;
    let mut p3 = Vec::with_capacity(k);
    let mut p2 = Vec::with_capacity(k);
    let mut p1 = Vec::with_capacity(k);
    let mut p0 = Vec::with_capacity(k + tail);

    for idx in 0..k {
        let mut w = u32::from_le_bytes(data[idx * 4..idx * 4 + 4].try_into().unwrap());
        let top6 = w & 0xFC00_0000;
        if top6 == 0x9400_0000 || top6 == 0x1400_0000 {
            // BL / B (26-bit PC-relative word offset)
            let imm26 = w & 0x03FF_FFFF;
            let abs26 = imm26.wrapping_add(idx as u32) & 0x03FF_FFFF;
            w = top6 | abs26;
        } else if (w & 0x9F00_0000) == 0x9000_0000 {
            // ADRP Xd, imm21 (21-bit PC-relative 4KB page offset)
            let immlo = (w >> 29) & 3;
            let immhi = (w >> 5) & 0x0007_FFFF;
            let imm21 = (immhi << 2) | immlo;
            let pc_page = (idx as u32) >> 10;
            let abs21 = imm21.wrapping_add(pc_page) & 0x001F_FFFF;
            w = (w & 0x9F00_001F) | ((abs21 & 3) << 29) | (((abs21 >> 2) & 0x0007_FFFF) << 5);
        }
        p3.push((w >> 24) as u8);
        p2.push((w >> 16) as u8);
        p1.push((w >> 8) as u8);
        p0.push(w as u8);
    }
    if tail > 0 {
        p0.extend_from_slice(&data[k * 4..]);
    }
    (p3, p2, p1, p0)
}

fn arm64_bcj_planar_decode(
    p3: &[u8],
    p2: &[u8],
    p1: &[u8],
    p0: &[u8],
    orig_n: usize,
) -> Result<Vec<u8>, String> {
    let k = orig_n / 4;
    let tail = orig_n & 3;
    if p3.len() != k || p2.len() != k || p1.len() != k || p0.len() != k + tail {
        return Err("Некорректные длины плоскостей ARM64 BCJ-Planar".into());
    }
    let mut out = Vec::with_capacity(orig_n);
    for idx in 0..k {
        let mut w = ((p3[idx] as u32) << 24)
            | ((p2[idx] as u32) << 16)
            | ((p1[idx] as u32) << 8)
            | (p0[idx] as u32);
        let top6 = w & 0xFC00_0000;
        if top6 == 0x9400_0000 || top6 == 0x1400_0000 {
            let abs26 = w & 0x03FF_FFFF;
            let imm26 = abs26.wrapping_sub(idx as u32) & 0x03FF_FFFF;
            w = top6 | imm26;
        } else if (w & 0x9F00_0000) == 0x9000_0000 {
            let immlo = (w >> 29) & 3;
            let immhi = (w >> 5) & 0x0007_FFFF;
            let abs21 = (immhi << 2) | immlo;
            let pc_page = (idx as u32) >> 10;
            let imm21 = abs21.wrapping_sub(pc_page) & 0x001F_FFFF;
            w = (w & 0x9F00_001F) | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x0007_FFFF) << 5);
        }
        out.extend_from_slice(&w.to_le_bytes());
    }
    if tail > 0 {
        out.extend_from_slice(&p0[k..]);
    }
    Ok(out)
}

fn encode_arm64_bcj_planar_payload(data: &[u8]) -> Vec<u8> {
    let (p3, p2, p1, p0) = arm64_bcj_planar_encode(data);
    let c3 = encode_substream_bwt_ns(&p3);
    let c2 = encode_substream_bwt_ns(&p2);
    let c1 = encode_substream_bwt_ns(&p1);
    let c0 = encode_substream_bwt_ns(&p0);
    let mut payload = Vec::with_capacity(c3.len() + c2.len() + c1.len() + c0.len());
    payload.extend_from_slice(&c3);
    payload.extend_from_slice(&c2);
    payload.extend_from_slice(&c1);
    payload.extend_from_slice(&c0);
    payload
}

fn decompress_block_arm64_bcj_planar(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    let p3 = decode_substream_bwt_ns(data, pos, orig_n)?;
    let p2 = decode_substream_bwt_ns(data, pos, orig_n)?;
    let p1 = decode_substream_bwt_ns(data, pos, orig_n)?;
    let p0 = decode_substream_bwt_ns(data, pos, orig_n)?;
    arm64_bcj_planar_decode(&p3, &p2, &p1, &p0, orig_n)
}

// --- Режим 2: быстрый LZP (4-байтный мультипликативный хеш на u32) + rANS ---
#[inline]
pub(crate) fn lzp_hash4(data: &[u8], i: usize) -> usize {
    let v = u32::from_ne_bytes([data[i - 4], data[i - 3], data[i - 2], data[i - 1]]);
    (v.wrapping_mul(0x9E37_79B1) >> 14) as usize // 262 144 ячеек (1 МБ в u32)
}

fn encode_lzp_payload(data: &[u8]) -> Vec<u8> {
    let n = data.len();
    let mut table = vec![u32::MAX; 262_144];
    let mut fl_tokens: Vec<u16> = Vec::with_capacity(n / 2);
    let mut literals: Vec<u16> = Vec::with_capacity(n / 2);
    let mut extra_lens: Vec<usize> = Vec::new();

    let init = n.min(4);
    for &b in &data[..init] {
        literals.push(b as u16);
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

        if mlen >= 1 {
            if mlen < 255 {
                fl_tokens.push(mlen as u16);
            } else {
                fl_tokens.push(255);
                extra_lens.push(mlen - 255);
            }
            i += mlen;
        } else {
            fl_tokens.push(0);
            literals.push(data[i] as u16);
            i += 1;
        }
    }

    let fl_rans = rans_encode_seg0(&fl_tokens, 256, SEG_SIZE_O1);
    let lit_rans = rans_encode_seg0(&literals, 256, SEG_SIZE_O1);

    let mut payload = Vec::with_capacity(16 + fl_rans.len() + lit_rans.len() + extra_lens.len() * 2);
    payload.extend_from_slice(&fl_rans);
    payload.extend_from_slice(&lit_rans);
    write_varint(&mut payload, extra_lens.len());
    for &ex in &extra_lens {
        write_varint(&mut payload, ex);
    }
    payload
}

fn decompress_block_lzp(data: &[u8], pos: &mut usize, n: usize) -> Result<Vec<u8>, String> {
    let fl_tokens = rans_decode_seg0(data, pos, 256)?;
    let literals = rans_decode_seg0(data, pos, 256)?;
    let ex_count = read_varint(data, pos)?;
    if ex_count > data.len().saturating_sub(*pos) {
        return Err("Повреждённый LZP-блок (слишком много extra_lens)".into());
    }
    let mut extra_lens = Vec::new();
    extra_lens
        .try_reserve_exact(ex_count)
        .map_err(|_| "Недостаточно памяти для распаковки LZP-блока".to_string())?;
    for _ in 0..ex_count {
        extra_lens.push(read_varint(data, pos)?);
    }

    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| "Недостаточно памяти для распаковки LZP-блока".to_string())?;
    let mut lit_ptr = 0usize;
    let mut fl_ptr = 0usize;
    let mut ex_ptr = 0usize;

    let init = n.min(4);
    if literals.len() < init {
        return Err("Повреждённый LZP-блок".into());
    }
    for &lit in &literals[..init] {
        out.push(lit as u8);
    }
    lit_ptr += init;

    let mut table = vec![u32::MAX; 262_144];
    while out.len() < n {
        let i = out.len();
        let h = lzp_hash4(&out, i);
        let pred = table[h];
        table[h] = i as u32;

        let &tok = fl_tokens
            .get(fl_ptr)
            .ok_or_else(|| "Повреждённый LZP-блок (нехватка fl_tokens)".to_string())?;
        fl_ptr += 1;

        if tok == 0 {
            let &lit = literals
                .get(lit_ptr)
                .ok_or_else(|| "Повреждённый LZP-блок (нехватка literals)".to_string())?;
            out.push(lit as u8);
            lit_ptr += 1;
        } else {
            if pred == u32::MAX || (pred as usize) >= i {
                return Err("Повреждённый LZP-блок (некорректная ссылка)".into());
            }
            let p = pred as usize;
            let mlen = if tok < 255 {
                tok as usize
            } else {
                let &ex = extra_lens
                    .get(ex_ptr)
                    .ok_or_else(|| "Повреждённый LZP-блок (нехватка extra_lens)".to_string())?;
                ex_ptr += 1;
                255usize
                    .checked_add(ex)
                    .ok_or_else(|| "Переполнение длины совпадения LZP".to_string())?
            };
            if out.len().checked_add(mlen).map_or(true, |end| end > n) {
                return Err("Повреждённый LZP-блок (переполнение буфера)".into());
            }
            if i - p >= mlen {
                out.extend_from_within(p..p + mlen);
            } else {
                for k in 0..mlen {
                    let b = out[p + k];
                    out.push(b);
                }
            }
        }
    }

    if fl_ptr != fl_tokens.len() || lit_ptr != literals.len() || ex_ptr != extra_lens.len() {
        return Err("Повреждённый LZP-блок (лишние токены в хвосте)".into());
    }

    Ok(out)
}

#[inline]
fn encode_bwt_ns_v3_wrapped(
    flags: u8,
    esc: u8,
    filtered_len: usize,
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_rays: usize,
) -> (u8, Vec<u8>) {
    // BWT-NS v4 + AdapProb: mode = 13 (1-Way) или mode = 14 (Multi-Ray 2T/4T)
    let (full_flags, num_cap) = if (flags & 0x38) == 0 {
        if (flags & 2) != 0 {
            ((flags & 0x07) | (6 << 3) | 0xC0, 0usize)
        } else {
            ((flags & 0x07) | (6 << 3) | 0x40, 2usize)
        }
    } else {
        (flags | 0xC0, 3usize)
    };
    if num_rays > 1 {
        if let Some(mr) = encode_bwt_ns_v4_multiray_payload(bwt, primary, anchors, num_cap, num_rays) {
            return (14u8, wrap_filtered_payload(full_flags, esc, filtered_len, &mr));
        }
    }
    (13u8, wrap_filtered_payload(full_flags, esc, filtered_len, &encode_bwt_ns_v4_payload(bwt, primary, anchors, num_cap)))
}

/// Дешёвый отсев кандидата `BCJ-Planar` на бинарных x86-64 / ARM64 блоках в режиме `Auto`.
/// На смешанных PE/ELF бинарниках (например `mozilla`, `nscomp.exe`) `BCJ-Planar` часто проигрывает
/// `LZ-DualProb` на 15%+, тратя заметное время. Сначала сравниваем оба кодека на выборке 2 × 256 КиБ.
const BCJ_SAMPLE_MARGIN_AUTO_PCT: usize = 112;
const BCJ_SAMPLE_MARGIN_ULTRA_PCT: usize = 118;

fn bcj_planar_candidate_promising(data: &[u8], is_arm64: bool, lz_level: u8, margin_pct: usize) -> bool {
    let n = data.len();
    if n < LZ_SAMPLE_MIN_BLOCK {
        return true;
    }
    if is_cancelled() {
        return false;
    }
    let mut sample = Vec::with_capacity(2 * LZ_SAMPLE_PART);
    for k in [1usize, 2] {
        let start = (((n / 3) * k) - LZ_SAMPLE_PART / 2) & !3;
        sample.extend_from_slice(&data[start..start + LZ_SAMPLE_PART]);
    }
    let lz_len = encode_lz_dp_payload_level(&sample, lz_level).len();
    if is_cancelled() {
        return false;
    }
    let bcj_len = if is_arm64 {
        encode_arm64_bcj_planar_payload(&sample).len()
    } else {
        encode_bcj_planar_bwt_ns_payload(&sample).len()
    };
    if is_cancelled() {
        return false;
    }
    bcj_len.saturating_mul(100) <= lz_len.saturating_mul(margin_pct)
}

/// Дешёвый отсев кандидата `LZ-DualProb GetOptimum` на текстовых блоках.
/// Полный оптимальный парсер стоит ~2.3 с/МиБ и на обычных текстах проигрывает `BWT-NS` на 30%+,
/// поэтому сначала сравниваем оба кодека на выборке (2 × 256 КиБ из середины блока) и запускаем
/// полный проход, только если LZ на выборке не хуже `BWT-NS` более чем на `LZ_SAMPLE_MARGIN_PCT`%.
/// Выбор режима хранится в блоке, поэтому формат и декодер не меняются.
/// Быстрая проверка на выборке 2×256 КиБ, выигрывает ли чистый BWT-NS v3.2 без Pre-LZP
/// на крупных блоках (> 20 МиБ, напр. Silesia `nci` 33.5 МБ), где Pre-LZP может ухудшать BWT на 20%+.
fn no_pre_lzp_promising(data: &[u8]) -> bool {
    let n = data.len();
    if n < LZ_SAMPLE_MIN_BLOCK || is_cancelled() {
        return true;
    }
    let mut sample = Vec::with_capacity(2 * LZ_SAMPLE_PART);
    for k in [1usize, 2] {
        let start = (n / 3) * k - LZ_SAMPLE_PART / 2;
        sample.extend_from_slice(&data[start..start + LZ_SAMPLE_PART]);
    }
    let (filtered, flags, _) = apply_bwt_prefilters(&sample);
    if (flags & 2) == 0 || (flags & 0x38) != 0 || is_cancelled() {
        return true;
    }
    let (bwt_lzp, prim_lzp) = bwt_encode(&filtered);
    if is_cancelled() {
        return false;
    }
    let lzp_len = encode_bwt_ns_v32_payload(&bwt_lzp, prim_lzp, &[], 0).len();
    let (bwt_raw, prim_raw) = bwt_encode(&sample);
    if is_cancelled() {
        return false;
    }
    let raw_len = encode_bwt_ns_v32_payload(&bwt_raw, prim_raw, &[], 2).len();
    raw_len.saturating_mul(100) <= lzp_len.saturating_mul(102)
}

const LZ_SAMPLE_MIN_BLOCK: usize = 2 * 1024 * 1024;
const LZ_SAMPLE_PART: usize = 256 * 1024;
const LZ_SAMPLE_MARGIN_AUTO_PCT: usize = 107;
const LZ_SAMPLE_MARGIN_ULTRA_PCT: usize = 112;
const LZ_SAMPLE_MARGIN_ULTRA_NSTEXT_PCT: usize = 108;

fn lz_dp_candidate_promising(data: &[u8], lz_level: u8, margin_pct: usize, check_ns_text: bool) -> bool {
    let n = data.len();
    if n < LZ_SAMPLE_MIN_BLOCK {
        return true;
    }
    if is_cancelled() {
        return false;
    }
    let mut sample = Vec::with_capacity(2 * LZ_SAMPLE_PART);
    for k in [1usize, 2] {
        let start = (n / 3) * k - LZ_SAMPLE_PART / 2;
        sample.extend_from_slice(&data[start..start + LZ_SAMPLE_PART]);
    }
    let (filtered, flags, _) = apply_bwt_prefilters(&sample);
    if is_cancelled() {
        return false;
    }
    let (bwt, primary) = bwt_encode(&filtered);
    if is_cancelled() {
        return false;
    }
    let num_cap = if (flags & 0x38) == 0 {
        if (flags & 2) != 0 { 0usize } else { 2usize }
    } else {
        3usize
    };
    let mut ns_len = encode_bwt_ns_v32_payload(&bwt, primary, &[], num_cap).len();
    if (flags & 2) != 0 && (flags & 0x38) == 0 {
        let (bwt0, prim0) = bwt_encode(&sample);
        if is_cancelled() {
            return false;
        }
        let ns0 = encode_bwt_ns_v32_payload(&bwt0, prim0, &[], 2).len();
        if ns0 < ns_len {
            ns_len = ns0;
        }
    }
    if check_ns_text {
        if let Some(enc) = crate::ns_text::encode_ns_text(&sample) {
            if is_cancelled() {
                return false;
            }
            let (ft, flt, _) = apply_bwt_prefilters(&enc.data);
            let (bt, pt) = bwt_encode(&ft);
            let ct = if (flt & 0x38) == 0 { if (flt & 2) != 0 { 0 } else { 2 } } else { 3 };
            let nst = encode_bwt_ns_v32_payload(&bt, pt, &[], ct).len() + enc.dict_bytes.len() / 4;
            if nst < ns_len {
                ns_len = nst;
            }
        }
    }
    if is_cancelled() {
        return false;
    }
    let lz_len = encode_lz_dp_payload_level(&sample, lz_level).len();
    if is_cancelled() {
        return false;
    }
    lz_len.saturating_mul(100) <= ns_len.saturating_mul(margin_pct)
}

/// Результат быстрой оценки NS-Text на выборке 2 × 256 КиБ:
/// - `Skip`: не запускать NS-Text
/// - `TryBoth`: запустить и NS-Text, и обычный BWT-NS, взять минимум
/// - `PreferOnly`: NS-Text уверенно выигрывает на выборке — запускаем только его (в 2–3× быстрее!)
#[derive(Copy, Clone, PartialEq, Eq)]
enum NsTextDecision {
    Skip,
    TryBoth,
    PreferOnly,
}

#[derive(Copy, Clone)]
struct NsTextPlan {
    decision: NsTextDecision,
    try_pre_lzp: bool,
    try_no_pre_lzp: bool,
    suffix_sort: bool,
}

fn ns_text_sample_decision(data: &[u8], is_ultra: bool) -> NsTextPlan {
    let skip = NsTextPlan {
        decision: NsTextDecision::Skip,
        try_pre_lzp: true,
        try_no_pre_lzp: true,
        suffix_sort: false,
    };
    if !crate::ns_text::is_text_dict_candidate(data) {
        return skip;
    }
    let n = data.len();
    if n < LZ_SAMPLE_MIN_BLOCK {
        return NsTextPlan {
            decision: NsTextDecision::TryBoth,
            try_pre_lzp: true,
            try_no_pre_lzp: true,
            suffix_sort: false,
        };
    }
    if is_cancelled() {
        return skip;
    }
    let mut sample = Vec::with_capacity(2 * LZ_SAMPLE_PART);
    for k in [1usize, 2] {
        let start = (n / 3) * k - LZ_SAMPLE_PART / 2;
        sample.extend_from_slice(&data[start..start + LZ_SAMPLE_PART]);
    }
    let enc_alpha = match crate::ns_text::encode_ns_text_with_order(&sample, false) {
        Some(e) => e,
        None => return skip,
    };
    if is_cancelled() {
        return skip;
    }
    // Выбираем порядок Tier-2 (префиксный vs суффиксный) на выборке 512 КиБ:
    // суффиксный выигрывает на прозе (enwik8/dickens/webster), префиксный — на XML/БД/коде (osdb/xml/samba).
    // Для сравнения двух порядков смотрим на чистый BWT-NS поток без dict_est (словарь фиксирован и не масштабируется с размером блока).
    let eval_enc = |enc: &crate::ns_text::NsTextEncoded| -> (usize, usize, bool, bool) {
        let dict_est = enc.dict_bytes.len() / 6;
        let (filt_t, flags_t, _) = apply_bwt_prefilters(&enc.data);
        let (bwt_t, prim_t) = bwt_encode(&filt_t);
        let cap_t = if (flags_t & 0x38) == 0 { if (flags_t & 2) != 0 { 0 } else { 2 } } else { 3 };
        let bwt_lzp = encode_bwt_ns_v32_payload(&bwt_t, prim_t, &[], cap_t).len();
        if (flags_t & 2) != 0 && (flags_t & 0x38) == 0 {
            let (bwt_t0, prim_t0) = bwt_encode(&enc.data);
            let bwt_raw = encode_bwt_ns_v32_payload(&bwt_t0, prim_t0, &[], 2).len();
            if is_ultra {
                let best_bwt = bwt_lzp.min(bwt_raw);
                let close = bwt_lzp.abs_diff(bwt_raw).saturating_mul(100) <= best_bwt.saturating_mul(2);
                (best_bwt + dict_est, best_bwt, close || bwt_lzp <= bwt_raw, close || bwt_raw < bwt_lzp)
            } else if bwt_raw <= bwt_lzp {
                (bwt_raw + dict_est, bwt_raw, false, true)
            } else {
                (bwt_lzp + dict_est, bwt_lzp, true, false)
            }
        } else {
            (bwt_lzp + dict_est, bwt_lzp, true, false)
        }
    };

    let (alpha_total, alpha_bwt, alpha_lzp, alpha_nolzp) = eval_enc(&enc_alpha);
    if is_cancelled() {
        return skip;
    }
    let (text_best, try_pre_lzp, try_no_pre_lzp, suffix_sort) =
        if let Some(enc_suf) = crate::ns_text::encode_ns_text_with_order(&sample, true) {
            let (suf_total, suf_bwt, suf_lzp, suf_nolzp) = eval_enc(&enc_suf);
            if suf_bwt < alpha_bwt {
                (suf_total, suf_lzp, suf_nolzp, true)
            } else {
                (alpha_total, alpha_lzp, alpha_nolzp, false)
            }
        } else {
            (alpha_total, alpha_lzp, alpha_nolzp, false)
        };

    let (filt_r, flags_r, _) = apply_bwt_prefilters(&sample);
    let (bwt_r, prim_r) = bwt_encode(&filt_r);
    let cap_r = if (flags_r & 0x38) == 0 { if (flags_r & 2) != 0 { 0 } else { 2 } } else { 3 };
    let mut raw_len = encode_bwt_ns_v32_payload(&bwt_r, prim_r, &[], cap_r).len();
    if (flags_r & 2) != 0 && (flags_r & 0x38) == 0 {
        let (bwt0, prim0) = bwt_encode(&sample);
        let r0 = encode_bwt_ns_v32_payload(&bwt0, prim0, &[], 2).len();
        if r0 < raw_len {
            raw_len = r0;
        }
    }
    let decision = if is_ultra {
        if text_best.saturating_mul(100) <= raw_len.saturating_mul(99) {
            NsTextDecision::PreferOnly
        } else if text_best.saturating_mul(100) <= raw_len.saturating_mul(102) {
            NsTextDecision::TryBoth
        } else {
            NsTextDecision::Skip
        }
    } else if text_best <= raw_len {
        NsTextDecision::PreferOnly
    } else if text_best.saturating_mul(100) <= raw_len.saturating_mul(102) {
        NsTextDecision::TryBoth
    } else {
        NsTextDecision::Skip
    };
    NsTextPlan { decision, try_pre_lzp, try_no_pre_lzp, suffix_sort }
}

fn encode_ns_text_bwt_payload(data: &[u8], num_rays: usize, plan: NsTextPlan) -> Option<Vec<u8>> {
    let enc = crate::ns_text::encode_ns_text_with_order(data, plan.suffix_sort)?;
    if is_cancelled() {
        return None;
    }
    let (mut inner_mode, mut inner_p) = if plan.try_pre_lzp {
        let (filtered, flags, esc) = apply_bwt_prefilters(&enc.data);
        let (bwt, primary, anchors) = bwt_encode_anchors(&filtered);
        let (mut m, mut p) =
            encode_bwt_ns_v3_wrapped(flags, esc, filtered.len(), &bwt, primary, &anchors, num_rays);
        if plan.try_no_pre_lzp && (flags & 2) != 0 && (flags & 0x38) == 0 && filtered.len() * 100 >= enc.data.len() * 20 {
            let (bwt0, prim0, anc0) = bwt_encode_anchors(&enc.data);
            let (m0, p0) = encode_bwt_ns_v3_wrapped(0, 0, enc.data.len(), &bwt0, prim0, &anc0, num_rays);
            if p0.len() < p.len() {
                m = m0;
                p = p0;
            }
        }
        (m, p)
    } else {
        let (bwt0, prim0, anc0) = bwt_encode_anchors(&enc.data);
        encode_bwt_ns_v3_wrapped(0, 0, enc.data.len(), &bwt0, prim0, &anc0, num_rays)
    };
    let _ = (&mut inner_mode, &mut inner_p);
    let inner_block = wrap_block(enc.data.len(), inner_mode, &inner_p);
    // Сжимаем сам словарь (15–20 КБ -> ~6–7 КБ, экономит ~35–40 КБ на enwik8 за <3 мс)
    let dict_block = {
        let (dbwt, dprim) = bwt_encode(&enc.dict_bytes);
        let dp = wrap_filtered_payload((6 << 3) | 0x40, 0, enc.dict_bytes.len(), &encode_bwt_ns_v32_payload(&dbwt, dprim, &[], 2));
        if dp.len() < enc.dict_bytes.len() {
            wrap_block(enc.dict_bytes.len(), 10, &dp)
        } else {
            wrap_block(enc.dict_bytes.len(), 0, &enc.dict_bytes)
        }
    };
    let mut payload = Vec::with_capacity(dict_block.len() + inner_block.len());
    payload.extend_from_slice(&dict_block);
    payload.extend_from_slice(&inner_block);
    Some(payload)
}

fn decompress_block_ns_text(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    if *pos + 9 > data.len() {
        return Err("Повреждённый заголовок словаря NS-Text".into());
    }
    if data[*pos + 8] == 12 {
        return Err("Некорректная вложенность словаря NS-Text".into());
    }
    let dict_raw = decompress_block(data, pos)?;
    let mut dpos = 0usize;
    let dict = crate::ns_text::parse_ns_text_dict(&dict_raw, &mut dpos)?;
    if dpos != dict_raw.len() {
        return Err("Повреждённый блок NS-Text: лишние байты в словаре".into());
    }

    // Читаем внутренний блок (запрещаем вложенный mode = 12 во избежание рекурсии)
    if *pos + 9 > data.len() {
        return Err("Повреждённый внутренний заголовок NS-Text".into());
    }
    let inner_mode = data[*pos + 8];
    if inner_mode == 12 {
        return Err("Некорректная вложенность NS-Text блока".into());
    }
    let transformed = decompress_block(data, pos)?;
    crate::ns_text::decode_ns_text(&dict, &transformed, orig_n)
}

fn compress_block_mode(data: &[u8], mode: CompressMode, has_precomp: bool, num_rays: usize) -> Vec<u8> {
    let n = data.len();
    match mode {
        CompressMode::Lzp => {
            let p = encode_lzp_payload(data);
            if p.len() < n { wrap_block(n, 2, &p) } else { wrap_block(n, 0, data) }
        }
        CompressMode::Fast => {
            // Быстрый режим: NS-GGUF (быстрее и плотнее Fast LZ на Q4_K/Q6_K) + жадный LZ-DualProb + LZP-4
            if let Some((gguf_kind, gguf_phase)) = crate::ns_gguf::detect_gguf_block(data) {
                if let Some(p_gguf) = crate::ns_gguf::encode_gguf_block(data, gguf_kind, gguf_phase) {
                    if p_gguf.len() < n * 99 / 100 {
                        return wrap_block(n, 9, &p_gguf);
                    }
                }
            }
            match classify_noise(data) {
                NoiseClass::PureNoise => return wrap_block(n, 0, data),
                NoiseClass::MixedTailNoise => {
                    let p_lzp = encode_lzp_payload(data);
                    return if p_lzp.len() < n { wrap_block(n, 2, &p_lzp) } else { wrap_block(n, 0, data) };
                }
                NoiseClass::Normal => {}
            }
            let p_lz = encode_lz_dp_payload_level(data, 0);
            if p_lz.len() < n {
                wrap_block(n, 4, &p_lz)
            } else {
                wrap_block(n, 0, data)
            }
        }
        CompressMode::BwtNs => {
            // Максимальный режим: проверяем NS-GGUF, BWT-NS v3 (cap 0/2/3) и LZ-DualProb GetOptimum и берём минимум!
            let gguf_cand = crate::ns_gguf::detect_gguf_block(data)
                .and_then(|(gguf_kind, gguf_phase)| {
                    crate::ns_gguf::encode_gguf_block(data, gguf_kind, gguf_phase)
                })
                .filter(|p| p.len() < n * 99 / 100);
            if let Some(ref p_gguf) = gguf_cand {
                if !matches!(classify_noise(data), NoiseClass::Normal) {
                    return wrap_block(n, 9, p_gguf);
                }
            }
            let (filtered, flags, esc) = apply_bwt_prefilters(data);
            let (bwt, primary, anchors) = bwt_encode_anchors(&filtered);
            let (mut best_ns_mode, mut best_p) = encode_bwt_ns_v3_wrapped(flags, esc, filtered.len(), &bwt, primary, &anchors, num_rays);
            if (flags & 2) != 0
                && (n <= 262_144 || ((flags & 0x38) == 0 && n <= 20 * 1024 * 1024 && filtered.len() * 100 >= n * 15))
            {
                let raw_flags = flags & 5;
                let base_buf = if (raw_flags & 4) != 0 {
                    let mut b = data.to_vec();
                    x64_filter_pass(&mut b, true);
                    b
                } else if (raw_flags & 1) != 0 {
                    let mut b = data.to_vec();
                    e8e9_encode(&mut b);
                    b
                } else {
                    data.to_vec()
                };
                let (bwt0, prim0, anc0) = bwt_encode_anchors(&base_buf);
                let (m0, p0) = encode_bwt_ns_v3_wrapped(raw_flags, 0, base_buf.len(), &bwt0, prim0, &anc0, num_rays);
                if p0.len() < best_p.len() {
                    best_ns_mode = m0;
                    best_p = p0;
                }
            }
            let p_lz = encode_lz_dp_payload(data);
            let mut best_mode = if best_p.len() < n { best_ns_mode } else { 0u8 };
            let mut best_len = if best_mode == best_ns_mode { best_p.len() } else { n };
            let mut best_buf: Option<Vec<u8>> = if best_mode == best_ns_mode { Some(best_p) } else { None };
            if let Some(p_gguf) = gguf_cand {
                if p_gguf.len() < best_len {
                    best_mode = 9;
                    best_len = p_gguf.len();
                    best_buf = Some(p_gguf);
                }
            }
            if p_lz.len() < best_len {
                best_mode = 4;
                best_len = p_lz.len();
                best_buf = Some(p_lz);
            }
            if e8e9_should_apply(data) {
                let p_bcj = encode_bcj_planar_bwt_ns_payload(data);
                if p_bcj.len() < best_len {
                    best_mode = 5;
                    best_buf = Some(p_bcj);
                }
            } else if arm64_should_apply(data) {
                let p_arm = encode_arm64_bcj_planar_payload(data);
                if p_arm.len() < best_len {
                    best_mode = 6;
                    best_buf = Some(p_arm);
                }
            }
            match best_buf {
                Some(ref buf) => wrap_block(n, best_mode, buf),
                None => wrap_block(n, 0, data),
            }
        }
        CompressMode::Auto | CompressMode::Ultra => {
            let lz_level = if mode == CompressMode::Ultra { 2u8 } else { 1u8 };
            // v0.30.0: Самодетектирующийся многопоточный NS-GGUF (mode = 9) для Q4_K (144 Б) и Q6_K (210 Б).
            // На высокоэнтропийных блоках (PureNoise/MixedTailNoise) сразу берём NS-GGUF, а на обычных
            // сжимаемых блоках (NoiseClass::Normal) сравниваем с LZ-DualProb / BWT-NS, чтобы ложное
            // срабатывание детектора на DLL/EXE никогда не ухудшало сжатие.
            let gguf_cand = crate::ns_gguf::detect_gguf_block(data)
                .and_then(|(gguf_kind, gguf_phase)| {
                    crate::ns_gguf::encode_gguf_block(data, gguf_kind, gguf_phase)
                })
                .filter(|p| p.len() < n * 99 / 100);
            match classify_noise(data) {
                NoiseClass::PureNoise => {
                    if let Some(p_gguf) = gguf_cand {
                        return wrap_block(n, 9, &p_gguf);
                    }
                    return wrap_block(n, 0, data);
                }
                NoiseClass::MixedTailNoise => {
                    let p_lzp = encode_lzp_payload(data);
                    if let Some(p_gguf) = gguf_cand {
                        if p_gguf.len() < p_lzp.len() {
                            return wrap_block(n, 9, &p_gguf);
                        }
                    }
                    return if p_lzp.len() < n { wrap_block(n, 2, &p_lzp) } else { wrap_block(n, 0, data) };
                }
                NoiseClass::Normal => {}
            }

            let is_bin = is_binary_block(data);
            let is_x64 = is_bin && e8e9_should_apply(data);
            let is_arm64 = is_bin && !is_x64 && arm64_should_apply(data);

            // На бинарных блоках (exe/dll/pdb/таблицы) запускаем LZ-DualProb (Normal: cl=48; Ultra: cl=96 + head8 + Rep0-мостики)
            let p_lz_dp = if is_bin {
                Some(encode_lz_dp_payload_level(data, lz_level))
            } else {
                None
            };

            // На x86-64 / ARM64 коде дополнительно запускаем BCJ-Planar после дешёвого отсева по выборке
            let bcj_margin = if mode == CompressMode::Ultra {
                BCJ_SAMPLE_MARGIN_ULTRA_PCT
            } else {
                BCJ_SAMPLE_MARGIN_AUTO_PCT
            };
            let p_bcj_ns = if is_x64 && bcj_planar_candidate_promising(data, false, lz_level, bcj_margin) {
                Some((5u8, encode_bcj_planar_bwt_ns_payload(data)))
            } else if is_arm64 && bcj_planar_candidate_promising(data, true, lz_level, bcj_margin) {
                Some((6u8, encode_arm64_bcj_planar_payload(data)))
            } else {
                None
            };

            // На обычных бинарных блоках (> 512 КБ) без x64/ARM64/Precomp/PDF/Float32/Byte-Shuffle сразу берём LZ-DualProb без траты времени на BWT!
            let is_arch = is_x64 || is_arm64;
            let is_pdf = n >= 8 && data[..n.min(64)].windows(5).any(|w| w == b"%PDF-");
            let run_bwt = !is_bin
                || (n <= 524_288 && !is_arch)
                || (has_precomp && !is_arch)
                || (is_pdf && !is_arch)
                || (!is_arch
                    && (is_float32_block(data)
                        || is_delta16_block(data)
                        || ((mode == CompressMode::Ultra || n <= 2 * 1024 * 1024)
                            && choose_byte_shuffle_stride(data) > 1)));

            let (mut best_mode, mut best_len, mut best_owned) = if let Some(p_gguf) = gguf_cand {
                let l = p_gguf.len();
                (9u8, l, Some(p_gguf))
            } else {
                (0u8, n, None)
            };

            if is_cancelled() {
                return Vec::new();
            }

            if let Some(p_lz) = p_lz_dp {
                if p_lz.len() < best_len {
                    best_mode = 4;
                    best_len = p_lz.len();
                    best_owned = Some(p_lz);
                }
            }
            if let Some((bcj_mode, p_bcj)) = p_bcj_ns {
                if p_bcj.len() < best_len {
                    best_mode = bcj_mode;
                    best_len = p_bcj.len();
                    best_owned = Some(p_bcj);
                }
            }

            if run_bwt && best_mode != 9 {
                let p_lzp = encode_lzp_payload(data);
                if p_lzp.len() < best_len {
                    best_mode = 2;
                    best_len = p_lzp.len();
                    best_owned = Some(p_lzp);
                }

                // NS-Text (mode = 12): обратимый словарный префильтр для натурального текста/XML перед BWT
                let ns_text_plan = if !is_bin {
                    ns_text_sample_decision(data, mode == CompressMode::Ultra)
                } else {
                    NsTextPlan { decision: NsTextDecision::Skip, try_pre_lzp: true, try_no_pre_lzp: true, suffix_sort: false }
                };
                if ns_text_plan.decision != NsTextDecision::Skip {
                    if let Some(p_txt) = encode_ns_text_bwt_payload(data, num_rays, ns_text_plan) {
                        if p_txt.len() < best_len {
                            best_mode = 12;
                            best_len = p_txt.len();
                            best_owned = Some(p_txt);
                        }
                    }
                }

                // Префильтры (x86-64 / Byte-Shuffle + Pre-LZP(12)) + SA-IS BWT + BWT-NS v3.2 (AdapProb + Anchors)
                if ns_text_plan.decision != NsTextDecision::PreferOnly || best_mode != 12 {
                    let (filtered, flags, esc) = apply_bwt_prefilters(data);
                    let (bwt, primary, anchors) = bwt_encode_anchors(&filtered);
                    let (mut ns_mode, mut p_ns) = encode_bwt_ns_v3_wrapped(flags, esc, filtered.len(), &bwt, primary, &anchors, num_rays);

                    // На текстах/JSON/XML с Pre-LZP также проверяем чистый BWT-NS v3 без Pre-LZP
                    // (в Ultra — всегда, в Auto для блоков > 20 МиБ — после быстрой проверки по выборке 2×256 КиБ,
                    // чтобы файлы вроде `nci` 33.5 МБ не теряли 25% сжатия из-за неудачного Pre-LZP).
                    if (flags & 2) != 0
                        && (flags & 0x38) == 0
                        && (n <= 262_144
                            || ((mode == CompressMode::Ultra || n <= 20 * 1024 * 1024)
                                && filtered.len() * 100 >= n * 15)
                            || (n > 20 * 1024 * 1024
                                && filtered.len() * 100 >= n * 15
                                && no_pre_lzp_promising(data)))
                    {
                        let raw_flags = flags & 5;
                        let base_buf = if (raw_flags & 4) != 0 {
                            let mut b = data.to_vec();
                            x64_filter_pass(&mut b, true);
                            b
                        } else if (raw_flags & 1) != 0 {
                            let mut b = data.to_vec();
                            e8e9_encode(&mut b);
                            b
                        } else {
                            data.to_vec()
                        };
                        let (bwt0, prim0, anc0) = bwt_encode_anchors(&base_buf);
                        let (m_ns0, p_ns0) = encode_bwt_ns_v3_wrapped(raw_flags, 0, base_buf.len(), &bwt0, prim0, &anc0, num_rays);
                        if p_ns0.len() < p_ns.len() {
                            ns_mode = m_ns0;
                            p_ns = p_ns0;
                        }
                    }

                    if p_ns.len() < best_len {
                        best_mode = ns_mode;
                        best_len = p_ns.len();
                        best_owned = Some(p_ns);
                    }
                }

                // На числовых/табличных текстах (где BWT-NS >= 7% размера, напр. 12.json, ruleset_3.json)
                // проверяем LZ-DualProb GetOptimum после быстрого отсева по выборке 2×256 КиБ.
                let lz_margin = if mode == CompressMode::Ultra {
                    if best_mode == 12 {
                        LZ_SAMPLE_MARGIN_ULTRA_NSTEXT_PCT
                    } else {
                        LZ_SAMPLE_MARGIN_ULTRA_PCT
                    }
                } else {
                    LZ_SAMPLE_MARGIN_AUTO_PCT
                };
                if !is_bin
                    && (mode == CompressMode::Ultra || n <= 32 * 1024 * 1024)
                    && best_len * 100 >= n * 7
                    && lz_dp_candidate_promising(data, lz_level, lz_margin, best_mode == 12)
                {
                    let p_lz = encode_lz_dp_payload_level(data, lz_level);
                    if p_lz.len() < best_len {
                        best_mode = 4;
                        best_owned = Some(p_lz);
                    }
                }
            }

            match best_owned {
                Some(ref buf) => wrap_block(n, best_mode, buf),
                None => wrap_block(n, 0, data),
            }
        }
    }
}

fn undo_bwt_prefilters(mut buf: Vec<u8>, flags: u8, esc: u8, orig_n: usize) -> Result<Vec<u8>, String> {
    if (flags & 2) != 0 {
        buf = pre_lzp_decode(&buf, esc, orig_n)?;
    }
    let shuf_code = (flags >> 3) & 7;
    if shuf_code == 5 {
        buf = float32_planar_decode(&buf);
    } else if shuf_code == 7 {
        buf = delta16_planar_decode(&buf);
    } else if shuf_code != 0 {
        let stride = match shuf_code {
            1 => 2,
            2 => 4,
            3 => 8,
            _ => 16,
        };
        buf = byte_shuffle_decode(&buf, stride);
    }
    if (flags & 4) != 0 {
        x64_filter_pass(&mut buf, false);
    } else if (flags & 1) != 0 {
        e8e9_decode(&mut buf);
    }
    Ok(buf)
}

fn decompress_block(data: &[u8], pos: &mut usize) -> Result<Vec<u8>, String> {
    if *pos + 9 > data.len() {
        return Err("Повреждённый заголовок блока".into());
    }
    let n = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    let comp_len = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    let mode = data[*pos];
    *pos += 1;

    if comp_len > data.len().saturating_sub(*pos) {
        return Err("Неожиданный конец сжатого блока".into());
    }
    let payload = &data[*pos..*pos + comp_len];
    *pos += comp_len;

    if mode == 0 {
        if n != comp_len {
            return Err("Некорректный размер raw-блока".into());
        }
        return Ok(payload.to_vec());
    }
    if mode == 9 {
        return crate::ns_gguf::decode_gguf_block(payload, n);
    }

    let mut inner_pos = 0usize;
    let out = match mode {
        2 => decompress_block_lzp(payload, &mut inner_pos, n)?,
        3 => decompress_block_bwt_ns_v2(payload, &mut inner_pos, n)?,
        4 => decompress_block_lz_dp(payload, &mut inner_pos, n)?,
        5 => decompress_block_bcj_planar(payload, &mut inner_pos, n)?,
        6 => decompress_block_arm64_bcj_planar(payload, &mut inner_pos, n)?,
        7 => decompress_block_bwt_ns_v31(payload, &mut inner_pos, n)?,
        8 => decompress_block_bwt_ns_v31_multiray(payload, &mut inner_pos, n)?,
        10 => decompress_block_bwt_ns_v32(payload, &mut inner_pos, n)?,
        11 => decompress_block_bwt_ns_v32_multiray(payload, &mut inner_pos, n)?,
        12 => decompress_block_ns_text(payload, &mut inner_pos, n)?,
        13 => decompress_block_bwt_ns_v4(payload, &mut inner_pos, n)?,
        14 => decompress_block_bwt_ns_v4_multiray(payload, &mut inner_pos, n)?,
        1 => decompress_block_bwt_ns_v1(payload, &mut inner_pos, n)?,
        _ => return Err(format!("Неизвестный режим блока: {}", mode)),
    };
    if inner_pos != payload.len() {
        return Err(format!("Лишние байты в хвосте блока (mode={})", mode));
    }
    Ok(out)
}

fn decompress_block_bwt_ns_v1(data: &[u8], pos: &mut usize, n: usize) -> Result<Vec<u8>, String> {
    if *pos >= data.len() {
        return Err("Неожиданный конец заголовка префильтров".into());
    }
    let flags = data[*pos];
    *pos += 1;
    let (esc, bwt_n) = if (flags & 2) != 0 {
        if *pos >= data.len() {
            return Err("Неожиданный конец escape Pre-LZP".into());
        }
        let e = data[*pos];
        *pos += 1;
        let flen = read_varint(data, pos)?;
        (e, flen)
    } else {
        (0u8, n)
    };

    let orig_n = n;
    let n = bwt_n;

    if *pos + 4 > data.len() {
        return Err("Повреждённый сжатый блок".into());
    }
    let primary = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    let m = read_varint(data, pos)?;
    if n > orig_n.saturating_mul(2).saturating_add(64)
        || m > n
        || (n > 1 && (primary == 0 || (primary as usize) > n))
    {
        return Err("Повреждённый заголовок BWT блока NS12".into());
    }
    if *pos + 32 > data.len() {
        return Err("Неожиданный конец маски алфавита".into());
    }
    let mask = &data[*pos..*pos + 32];
    *pos += 32;

    let mut symbols: Vec<(u8, i32)> = Vec::with_capacity(256);
    for b in 0..256usize {
        if (mask[b >> 3] & (1 << (b & 7))) != 0 {
            symbols.push((b as u8, -1));
        }
    }

    if *pos >= data.len() {
        return Err("Неожиданный конец блока (sym_mode)".into());
    }
    let sym_mode = data[*pos];
    *pos += 1;

    let mut sym_tokens_vec: Vec<u16> = Vec::new();
    let mut sym_ctx_dec: Option<RansCtxSegDecoder> = None;
    if sym_mode == 1 {
        sym_ctx_dec = Some(RansCtxSegDecoder::parse(data, pos, SYM_ALPHABET, SYM_CONTEXTS)?);
    } else {
        sym_tokens_vec = rans_decode_seg0(data, pos, SYM_ALPHABET)?;
    }

    let sym_extra_len = read_varint(data, pos)?;
    if sym_extra_len > data.len().saturating_sub(*pos) {
        return Err("Повреждённый блок sym_extra".into());
    }
    let mut sym_extra = BitReader::new(&data[*pos..*pos + sym_extra_len]);
    *pos += sym_extra_len;

    if *pos >= data.len() {
        return Err("Неожиданный конец блока (op_mode)".into());
    }
    let op_mode = data[*pos];
    *pos += 1;

    let mut op_tokens_vec: Vec<u16> = Vec::new();
    let mut op_ctx_dec: Option<RansCtxSegDecoder> = None;
    if op_mode == 2 {
        op_ctx_dec = Some(RansCtxSegDecoder::parse(data, pos, OP_ALPHABET, OP_STATE_CONTEXTS)?);
    } else if op_mode == 1 {
        op_tokens_vec = rans_decode_seg_order1(data, pos, OP_ALPHABET, OP_CONTEXTS, op_context, TOK_END)?;
    } else {
        op_tokens_vec = rans_decode_seg0(data, pos, OP_ALPHABET)?;
    }

    let mut fixed = Vec::new();
    fixed
        .try_reserve_exact(m)
        .map_err(|_| "Недостаточно памяти для распаковки BWT-NS блока".to_string())?;
    fixed.resize(m, -1i16);
    let mut numbers: Vec<usize> = Vec::with_capacity(NUM_CAP + 3);
    let mut free_ptr = 0usize;
    let mut prev_pos = [-1i32; 256];
    let mut ewma_gap = [64i32; 256];
    let mut items = [0u64; 256]; // ((sc << 16) | (lifo_order << 8) | sym_idx)

    let mut sym_ptr = 0usize;
    let mut op_ptr = 0usize;
    let mut prev_op = TOK_END;
    let mut bwt = Vec::new();
    bwt.try_reserve_exact(n)
        .map_err(|_| "Недостаточно памяти для распаковки BWT-NS блока".to_string())?;

    for cur_pos in 0..m {
        while numbers.len() <= NUM_CAP + 1 && free_ptr < m {
            numbers.push(free_ptr);
            free_ptr += 1;
        }

        let from_sym = fixed[cur_pos] < 0;
        let pos_i32 = cur_pos as i32;
        let ch: u8 = if !from_sym {
            fixed[cur_pos] as u8
        } else {
            if numbers.is_empty() {
                return Err("Повреждённый поток BWT-NS: пустая очередь numbers".into());
            }
            numbers.remove(0);

            let mut el_len = 0usize;
            for i in (0..symbols.len()).rev() {
                let (c, bar) = symbols[i];
                if bar < pos_i32 {
                    let sc = if bar < 0 {
                        1_000_000_000u64
                    } else {
                        ((pos_i32 - bar) as u64) + (ewma_gap[c as usize] as u64)
                    };
                    items[el_len] = (sc << 16) | ((el_len as u64) << 8) | (i as u64);
                    el_len += 1;
                }
            }

            if el_len == 0 {
                return Err("Повреждённый поток BWT-NS: пустой список кандидатов".into());
            }

            let chosen_sym_idx = if el_len == 1 {
                (items[0] & 0xFF) as usize
            } else {
                let sym_tok = if let Some(ref mut dec) = sym_ctx_dec {
                    dec.next_sym(sym_len_context(el_len) as usize)?
                } else {
                    let &v = sym_tokens_vec
                        .get(sym_ptr)
                        .ok_or_else(|| "Повреждённый поток BWT-NS: нехватка sym_tokens".to_string())?;
                    sym_ptr += 1;
                    v
                };
                let (base, nbits) = sym_rank_base_bits(sym_tok);
                let rank = if nbits > 0 {
                    base.saturating_add(sym_extra.read(nbits)?)
                } else {
                    base
                };
                select_eligible_sym_idx(&mut items, el_len, rank, "BWT-NS")?
            };
            let (c, _) = symbols.remove(chosen_sym_idx);
            fixed[cur_pos] = c as i16;

            while numbers.len() <= NUM_CAP + 1 && free_ptr < m {
                numbers.push(free_ptr);
                free_ptr += 1;
            }
            c
        };

        if prev_pos[ch as usize] >= 0 {
            let g = pos_i32 - prev_pos[ch as usize];
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) >> 2;
        }
        prev_pos[ch as usize] = pos_i32;

        let mut tok = if let Some(ref mut dec) = op_ctx_dec {
            let t = dec.next_sym(op_state_context(prev_op, from_sym) as usize)?;
            prev_op = t;
            t
        } else {
            let &t = op_tokens_vec
                .get(op_ptr)
                .ok_or_else(|| "Повреждённый поток BWT-NS: нехватка op_tokens".to_string())?;
            op_ptr += 1;
            t
        };

        let mut extra = 0usize;
        if tok == TOK_RUNA || tok == TOK_RUNB {
            let mut weight = 1usize;
            loop {
                let digit = if tok == TOK_RUNA { 1usize } else { 2usize };
                extra = extra.saturating_add(digit.saturating_mul(weight));
                if bwt.len().saturating_add(extra) >= n && bwt.len().saturating_add(extra) > n {
                    return Err("Повреждённый поток BWT-NS: длина серии превышает размер блока".into());
                }
                weight = weight.saturating_mul(2);

                tok = if let Some(ref mut dec) = op_ctx_dec {
                    let t = dec.next_sym(0)?;
                    prev_op = t;
                    t
                } else {
                    let &t = op_tokens_vec
                        .get(op_ptr)
                        .ok_or_else(|| "Повреждённый поток BWT-NS: нехватка op_tokens".to_string())?;
                    op_ptr += 1;
                    t
                };
                if tok != TOK_RUNA && tok != TOK_RUNB {
                    break;
                }
            }
        }

        if bwt.len().saturating_add(extra).saturating_add(1) > n {
            return Err("Повреждённый поток BWT-NS: переполнение буфера BWT".into());
        }
        for _ in 0..=extra {
            bwt.push(ch);
        }

        if tok == TOK_END {
            // конец цепочки
        } else if tok == TOK_SYM {
            let mut barrier = cur_pos as i32;
            let mut v = 0usize;
            for &slot in &numbers {
                if slot == cur_pos + 1 {
                    continue;
                }
                if v > NUM_CAP {
                    break;
                }
                barrier = slot as i32;
                v += 1;
            }
            symbols.push((ch, barrier));
        } else if tok >= TOK_NUM_BASE {
            let target_v = (tok - TOK_NUM_BASE) as usize;
            let raw_i = find_num_slot_raw_idx(&numbers, cur_pos, target_v)
                .ok_or_else(|| "Повреждённый поток BWT-NS: некорректный индекс NUM".to_string())?;
            let target = numbers.remove(raw_i);
            fixed[target] = ch as i16;
        } else {
            return Err(format!("Повреждённый поток BWT-NS: неизвестный op-токен {}", tok));
        }
    }

    if bwt.len() != n {
        return Err(format!("Ошибка длины BWT-NS блока: {} != {}", bwt.len(), n));
    }
    let work = bwt_decode(&bwt, primary);
    undo_bwt_prefilters(work, flags, esc, orig_n)
}


// --- Content-Aware / Section Chunking (v0.29.0, 0 изменений формата NS12) ---
// Разрезает поток на блоки переменной длины (min_block..=max_block) по границам резкой смены
// распределения байт (PE-секции .text/.rdata/.rsrc, потоки Precomp в DOCX/XLSX/PDF, разные файлы в solid-архиве).
fn content_aware_chunks<'a>(data: &'a [u8], max_block: usize, min_block: usize) -> Vec<(usize, &'a [u8])> {
    let n = data.len();
    if n == 0 {
        return Vec::new();
    }
    const W: usize = 64 * 1024;
    if n <= min_block.saturating_mul(2) || max_block <= min_block || n < W * 4 {
        return data
            .chunks(max_block)
            .enumerate()
            .map(|(i, c)| (i * max_block, c))
            .collect();
    }

    #[derive(Clone)]
    struct WinStat {
        hist: [u32; 64],
        len: u32,
        ascii_ratio: f32,
    }

    #[inline]
    fn calc_stat(slice: &[u8]) -> WinStat {
        let mut hist = [0u32; 64];
        let mut ascii = 0u32;
        for &b in slice {
            hist[(b >> 2) as usize] += 1;
            if (b >= 0x20 && b <= 0x7E) || b == b'\n' || b == b'\r' || b == b'\t' {
                ascii += 1;
            }
        }
        let len = slice.len() as u32;
        let inv = 1.0f32 / (len.max(1) as f32);
        WinStat {
            hist,
            len,
            ascii_ratio: (ascii as f32) * inv,
        }
    }

    #[inline]
    fn tv64(a: &[u32; 64], len_a: u64, b: &[u32; 64], len_b: u64) -> f32 {
        if len_a == 0 || len_b == 0 {
            return 0.0;
        }
        let inv_a = 1.0f32 / (len_a as f32);
        let inv_b = 1.0f32 / (len_b as f32);
        let mut s = 0.0f32;
        for i in 0..64 {
            s += ((a[i] as f32) * inv_a - (b[i] as f32) * inv_b).abs();
        }
        0.5 * s
    }

    #[inline]
    fn add_hist(dst: &mut [u32; 64], src: &[u32; 64]) {
        for i in 0..64 {
            dst[i] += src[i];
        }
    }

    let num_wins = n / W;
    let mut wins: Vec<WinStat> = Vec::with_capacity(num_wins);
    for wi in 0..num_wins {
        wins.push(calc_stat(&data[wi * W..(wi + 1) * W]));
    }

    let mut chunks: Vec<(usize, &'a [u8])> = Vec::new();
    let mut blk_start = 0usize;
    let mut cur_hist = [0u32; 64];
    let mut cur_len = 0u64;
    let mut cur_ascii_sum = 0.0f32;
    let mut cur_wins = 0u32;

    let mut wi = 0usize;
    while wi < num_wins {
        let pos = wi * W;
        let blk_len = pos - blk_start;

        if blk_len >= max_block {
            chunks.push((blk_start, &data[blk_start..pos]));
            blk_start = pos;
            cur_hist = [0u32; 64];
            cur_len = 0;
            cur_ascii_sum = 0.0;
            cur_wins = 0;
        } else if blk_len >= min_block && wi + 1 < num_wins && wi >= 2 && (n - pos) >= min_block {
            // Собираем 2 окна позади и 2 окна впереди (по 128 КБ)
            let mut prev2 = wins[wi - 1].hist;
            add_hist(&mut prev2, &wins[wi - 2].hist);
            let prev2_len = (wins[wi - 1].len + wins[wi - 2].len) as u64;

            let mut next2 = wins[wi].hist;
            add_hist(&mut next2, &wins[wi + 1].hist);
            let next2_len = (wins[wi].len + wins[wi + 1].len) as u64;

            let tv_blk = tv64(&cur_hist, cur_len, &next2, next2_len);
            let tv_loc = tv64(&prev2, prev2_len, &next2, next2_len);
            let tv_ahead = tv64(&wins[wi].hist, wins[wi].len as u64, &wins[wi + 1].hist, wins[wi + 1].len as u64);

            let cur_ascii = cur_ascii_sum / (cur_wins.max(1) as f32);
            let prev_ascii = 0.5 * (wins[wi - 1].ascii_ratio + wins[wi - 2].ascii_ratio);
            let next_ascii = 0.5 * (wins[wi].ascii_ratio + wins[wi + 1].ascii_ratio);

            // Не режем между двумя бинарными окнами (чтобы не дробить словарь LZ-DualProb в .pdb/.rlib/.dll!)
            let either_text = cur_ascii >= 0.65 || next_ascii >= 0.65;
            let strong_hist_shift = either_text && tv_blk >= 0.44 && tv_loc >= 0.40 && tv_ahead <= 0.34;
            let text_bin_shift = (cur_ascii - next_ascii).abs() >= 0.35 && (prev_ascii - next_ascii).abs() >= 0.35 && tv_ahead <= 0.35;

            if strong_hist_shift || text_bin_shift {
                // Уточняем границу с шагом 4 КБ вокруг pos (выравнивание по PE-секциям / границам Precomp)
                const SUB: usize = 4096;
                let scan_lo = (pos.saturating_sub(W)).max(blk_start + min_block);
                let scan_hi = (pos + W).min(n.saturating_sub(min_block));
                let mut best_cut = pos;
                if scan_lo + SUB * 2 <= scan_hi {
                    let mut best_score = -1.0f32;
                    let mut p = scan_lo;
                    while p + SUB <= scan_hi {
                        let ls = calc_stat(&data[p - SUB..p]);
                        let rs = calc_stat(&data[p..p + SUB]);
                        let sc = tv64(&ls.hist, ls.len as u64, &rs.hist, rs.len as u64);
                        if sc > best_score {
                            best_score = sc;
                            best_cut = p;
                        }
                        p += SUB;
                    }
                }
                chunks.push((blk_start, &data[blk_start..best_cut]));
                blk_start = best_cut;
                cur_hist = [0u32; 64];
                cur_len = 0;
                cur_ascii_sum = 0.0;
                cur_wins = 0;
                wi = (best_cut + W - 1) / W;
                continue;
            }
        }

        add_hist(&mut cur_hist, &wins[wi].hist);
        cur_len += wins[wi].len as u64;
        cur_ascii_sum += wins[wi].ascii_ratio;
        cur_wins += 1;
        wi += 1;
    }

    while blk_start < n {
        let end = (blk_start + max_block).min(n);
        chunks.push((blk_start, &data[blk_start..end]));
        blk_start = end;
    }
    chunks
}

/// Быстрая упаковка заведомо несжимаемого чанка (mp4/mkv/7z/zst/flac) напрямую в валидный NS12 RAW-поток
/// на скорости SSD без прогона Precomp и LRM.
pub fn wrap_raw_stream(input: &[u8], block_size: usize) -> Vec<u8> {
    let bs = block_size.max(65_536);
    let mut out = Vec::with_capacity(13 + input.len() + (input.len() / bs + 1) * 9);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(input.len() as u64).to_le_bytes());
    out.push(0u8); // stream_flags = 0 (no LRM, no Precomp)
    for c in input.chunks(bs) {
        out.extend_from_slice(&wrap_block(c.len(), 0, c));
    }
    out
}

fn report_completed_block(
    completed: &Mutex<(usize, usize)>,
    block_bytes: usize,
    totals: (usize, usize),
    on_progress: &(dyn Fn(usize, usize, usize, usize) + Sync),
) {
    // Keep block and byte counts together and deliver callbacks in the same order.
    let mut completed = completed.lock().unwrap();
    completed.0 += 1;
    completed.1 += block_bytes;
    on_progress(completed.0, totals.0, completed.1, totals.1);
}

pub fn compress_bytes_with_progress<F>(
    input: &[u8],
    mode: CompressMode,
    block_size: usize,
    on_progress: F,
) -> (Vec<u8>, BlockStats)
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    compress_stream(input, mode, block_size, true, on_progress)
}

fn compress_stream<F>(
    input: &[u8],
    mode: CompressMode,
    block_size: usize,
    allow_xor: bool,
    on_progress: F,
) -> (Vec<u8>, BlockStats)
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    if is_cancelled() {
        return (Vec::new(), BlockStats::default());
    }

    // 1. Прозрачный exact-repack префильтр Deflate/GZIP/Zlib/PNG/JPEG/WAV/BMP (в Fast и Lzp пропускаем ради макс. скорости)
    let precomp_res = if mode != CompressMode::Lzp && mode != CompressMode::Fast {
        precomp_encode(input)
    } else {
        None
    };
    let (after_precomp_slice, mut precomp_owned, precomp_meta, precomp_streams, precomp_ranges): (
        &[u8],
        Option<Vec<u8>>,
        Option<Vec<u8>>,
        usize,
        Vec<(usize, usize)>,
    ) = match precomp_res {
        Some((exp, meta, cnt, ranges)) => (&[], Some(exp), Some(meta), cnt, ranges),
        None => (input, None, None, 0, Vec::new()),
    };
    let after_precomp_len = match &precomp_owned {
        Some(v) => v.len(),
        None => after_precomp_slice.len(),
    };

    // В Ultra без Precomp (сырые JSON/логи/DLL) автоматически расширяем дефолтный 4-МБ блок до 20 МБ
    // ради полного словаря LZ-DualProb/BWT, а после Precomp оставляем 4 МБ (не смешиваем разнородные потоки)
    let eff_block_size = if mode == CompressMode::Ultra && precomp_meta.is_none() && block_size == 4 * 1024 * 1024 {
        20 * 1024 * 1024
    } else {
        block_size
    };

    // 1.5. Для многоблочных x86/x64 PE применяем глобальный BCJ(x64) ПОСЛЕ Precomp и ДО LRM,
    // чтобы LRM находил дальние совпадения кода с уже нормализованными относительными адресами.
    let mut bcj_x64_owned: Option<Vec<u8>> = None;
    let has_global_bcj_x64 = {
        let pre_slice: &[u8] = match &precomp_owned {
            Some(v) => v.as_slice(),
            None => after_precomp_slice,
        };
        mode != CompressMode::Lzp
            && pre_slice.len() > eff_block_size
            && pre_slice.len() <= i32::MAX as usize
            && e8e9_should_apply(pre_slice)
    };
    if has_global_bcj_x64 {
        if let Some(ref mut v) = precomp_owned {
            x64_filter_pass(v, true);
        } else {
            let mut v = after_precomp_slice.to_vec();
            x64_filter_pass(&mut v, true);
            bcj_x64_owned = Some(v);
        }
    }
    let after_precomp: &[u8] = match (&precomp_owned, &bcj_x64_owned) {
        (Some(v), _) => v.as_slice(),
        (None, Some(v)) => v.as_slice(),
        (None, None) => after_precomp_slice,
    };

    // 2. LRM запускаем на многоблочных потоках, а в Ultra с 64-МиБ блоком — уже выше 32 МиБ
    // (окно prev у LZ-DualProb ограничено 32 МиБ, а пограничная проверка Ultra сравнит +LRM и -LRM).
    let lrm_threshold = if mode == CompressMode::Ultra {
        eff_block_size.min(32 * 1024 * 1024)
    } else {
        eff_block_size
    };
    let lrm_prepared = if mode != CompressMode::Lzp && after_precomp.len() > lrm_threshold {
        let min_bridge_dist = allow_xor.then_some(eff_block_size / 2);
        lrm_encode(after_precomp, min_bridge_dist, is_cancelled).and_then(prepare_lrm)
    } else {
        None
    };
    if is_cancelled() {
        return (Vec::new(), BlockStats::default());
    }

    let is_pdf_stream = input.len() >= 8
        && input[..input.len().min(1024)].windows(5).any(|w| w == b"%PDF-");

    let precomp_significant =
        precomp_meta.is_some() && after_precomp_len > input.len().saturating_add(input.len() / 16);
    let has_precomp_global = precomp_meta.is_some();

    struct EncodedStream {
        bytes: Vec<u8>,
        stats: BlockStats,
        flags: u8,
        has_non_raw_blocks: bool,
        total_blocks: usize,
        total_bytes: usize,
    }

    let encode_variant = |lrm_opt: Option<&LrmEncoding>,
                          progress_cb: &(dyn Fn(usize, usize, usize, usize) + Sync)|
     -> EncodedStream {
        let mut v_out = Vec::with_capacity(input.len() / 2 + 32);
        v_out.extend_from_slice(MAGIC);
        v_out.extend_from_slice(&(input.len() as u64).to_le_bytes());

        let lrm_active = lrm_opt.is_some();
        let lrm_meta_is_compressed = lrm_opt.is_some_and(|lrm| lrm.meta_raw_len > 0);
        let lrm_has_xor = lrm_opt.is_some_and(|lrm| !lrm.xor.is_empty());
        let stream_flags = (if lrm_active { 1u8 } else { 0u8 })
            | (if has_precomp_global { 2u8 } else { 0u8 })
            | (if lrm_meta_is_compressed { 4u8 } else { 0u8 })
            | (if has_global_bcj_x64 { 8u8 } else { 0u8 })
            | (if lrm_has_xor { 16u8 } else { 0u8 });
        v_out.push(stream_flags);

        if let Some(ref pmeta) = precomp_meta {
            write_varint(&mut v_out, pmeta.len());
            v_out.extend_from_slice(pmeta);
            write_varint(&mut v_out, after_precomp.len());
        }

        let work_input: &[u8] = if let Some(lrm) = lrm_opt {
            write_varint(&mut v_out, lrm.meta.len());
            if lrm_meta_is_compressed {
                write_varint(&mut v_out, lrm.meta_raw_len);
            }
            v_out.extend_from_slice(&lrm.meta);
            if lrm_has_xor {
                write_varint(&mut v_out, lrm.xor.len());
                write_varint(&mut v_out, lrm.xor_raw_len);
                v_out.extend_from_slice(&lrm.xor);
            }
            write_varint(&mut v_out, lrm.literals.len());
            &lrm.literals
        } else {
            after_precomp
        };

        let chunks: Vec<(usize, &[u8])> = if mode != CompressMode::Lzp && mode != CompressMode::Fast && !is_pdf_stream {
            // Снижаем min_block до 256 КБ только если Precomp реально раскрыл >= 6.25% потока;
            // иначе держим 8 МБ, чтобы случайный мелкий zlib в 1.5-ГиБ чанке не крошил словарь LZ-DualProb.
            let ca_min_block = if precomp_significant {
                256 * 1024
            } else {
                8 * 1024 * 1024
            };
            content_aware_chunks(work_input, eff_block_size, ca_min_block)
        } else {
            work_input
                .chunks(eff_block_size)
                .enumerate()
                .map(|(i, c)| (i * eff_block_size, c))
                .collect()
        };
        let total_blocks = chunks.len();
        let total_bytes = work_input.len();
        let mut stats = BlockStats {
            precomp: precomp_streams,
            ..BlockStats::default()
        };
        let finish = |bytes, stats, has_non_raw_blocks| EncodedStream {
            bytes,
            stats,
            flags: stream_flags,
            has_non_raw_blocks,
            total_blocks,
            total_bytes,
        };

        if total_blocks == 0 {
            progress_cb(0, 0, 0, 0);
            return finish(v_out, stats, false);
        }

        let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let mut blocks: Vec<Vec<u8>> = Vec::with_capacity(total_blocks);

        let block_has_precomp = |b_start: usize, len: usize| -> bool {
            if is_pdf_stream {
                return true;
            }
            if !has_precomp_global {
                return false;
            }
            if lrm_active {
                return precomp_significant;
            }
            let b_end = b_start + len;
            precomp_ranges.iter().any(|&(s, e)| s < b_end && e > b_start)
        };
        // Детерминированный Multi-Ray BWT-NS v3.2 (mode = 11): число лучей зависит только от числа
        // блоков и размера потока (не от числа ядер CPU!), поэтому архив побайтово воспроизводим на любой машине.
        let rays_per_block = if mode == CompressMode::Ultra {
            1usize
        } else if total_blocks == 1 && total_bytes >= 2 * 1024 * 1024 {
            4usize
        } else if total_blocks <= 4 && total_bytes >= 1024 * 1024 {
            2usize
        } else {
            1usize
        };

        if total_blocks == 1 {
            let (b_start, c) = chunks[0];
            let b = compress_block_mode(c, mode, block_has_precomp(b_start, c.len()), rays_per_block);
            if is_cancelled() {
                return finish(Vec::new(), stats, false);
            }
            progress_cb(1, 1, c.len(), total_bytes);
            blocks.push(b);
        } else {
            let ram_gb = total_system_ram_bytes() / (1024 * 1024 * 1024);
            let ram_worker_cap = if eff_block_size >= 16 * 1024 * 1024 {
                if ram_gb < 12 {
                    4
                } else if ram_gb < 20 {
                    8
                } else {
                    max_threads
                }
            } else {
                max_threads
            };
            let workers = max_threads.min(ram_worker_cap).min(total_blocks).max(1);
            let next_idx = AtomicUsize::new(0);
            let results: Vec<Mutex<Option<Vec<u8>>>> = (0..total_blocks).map(|_| Mutex::new(None)).collect();
            let chunks_ref = &chunks;
            let results_ref = &results;
            let next_idx_ref = &next_idx;
            let completed = Mutex::new((0, 0));
            let completed_ref = &completed;
            let block_has_precomp_ref = &block_has_precomp;

            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(move || {
                        loop {
                            if is_cancelled() {
                                break;
                            }
                            let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= total_blocks {
                                break;
                            }
                            let (b_start, c) = chunks_ref[idx];
                            let r = if c.len() >= 1024 * 1024 { rays_per_block } else { 1usize };
                            let res = compress_block_mode(c, mode, block_has_precomp_ref(b_start, c.len()), r);
                            *results_ref[idx].lock().unwrap() = Some(res);
                            report_completed_block(completed_ref, c.len(), (total_blocks, total_bytes), progress_cb);
                        }
                    });
                }
            });
            if is_cancelled() {
                return finish(Vec::new(), stats, false);
            }
            for slot in results {
                if let Some(b) = slot.into_inner().unwrap() {
                    blocks.push(b);
                }
            }
        }

        let mut has_non_raw_blocks = false;
        for block in blocks {
            if block[8] != 0 {
                has_non_raw_blocks = true;
            }
            match block[8] {
                0 => stats.raw += 1,
                1 | 3 | 5 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 => stats.bwt_ns += 1,
                2 => stats.lzp += 1,
                4 => stats.lz += 1,
                9 => stats.precomp += 1,
                _ => {}
            }
            v_out.extend_from_slice(&block);
        }
        finish(v_out, stats, has_non_raw_blocks)
    };

    let ultra_borderline = |lrm: &LrmEncoding| {
        mode == CompressMode::Ultra
            && (lrm.literals.len() + lrm.meta.len() + lrm.xor.len()) as u128 * 10
                > after_precomp.len() as u128 * 7
    };
    let has_xor = lrm_prepared.as_ref().is_some_and(|lrm| !lrm.xor.is_empty());
    let first_borderline = lrm_prepared.as_ref().is_some_and(ultra_borderline);
    let possible_plain = first_borderline || (has_xor && mode == CompressMode::Ultra);
    let total_passes = 1 + usize::from(has_xor) + usize::from(possible_plain);
    let encode_pass = |lrm: Option<&LrmEncoding>, completed: usize| {
        if total_passes == 1 {
            return encode_variant(lrm, &on_progress);
        }
        let progress = |done_blocks, total_blocks, done_bytes, total_bytes| {
            // Each pass occupies the same fraction even if its block count or byte count changes.
            let scale = |done: usize, total: usize| {
                let per_pass = total.clamp(1, usize::MAX / total_passes);
                let partial = if total == 0 {
                    per_pass
                } else {
                    (done as u128 * per_pass as u128 / total as u128) as usize
                };
                (completed * per_pass + partial, total_passes * per_pass)
            };
            let (db, tb) = scale(done_blocks, total_blocks);
            let (dbytes, tbytes) = scale(done_bytes, total_bytes);
            on_progress(db, tb, dbytes, tbytes);
        };
        encode_variant(lrm, &progress)
    };

    let mut best = encode_pass(lrm_prepared.as_ref(), 0);
    if is_cancelled() {
        return (Vec::new(), best.stats);
    }
    let mut compare_plain = first_borderline && best.has_non_raw_blocks;
    let mut completed = 1;
    drop(lrm_prepared);

    if has_xor {
        // Compare finished streams. Moving the gaps out of the literals can hurt their block
        // compression enough to outweigh any savings from the XOR matches.
        let exact = lrm_encode(after_precomp, None, is_cancelled).and_then(prepare_lrm);
        if is_cancelled() {
            return (Vec::new(), best.stats);
        }
        let baseline = encode_pass(exact.as_ref(), completed);
        if is_cancelled() {
            return (Vec::new(), baseline.stats);
        }
        compare_plain = exact.as_ref().is_some_and(|lrm| {
            compare_plain || (ultra_borderline(lrm) && baseline.has_non_raw_blocks)
        });
        if baseline.bytes.len() <= best.bytes.len() {
            best = baseline;
        }
        completed += 1;
    }
    if compare_plain {
        let plain = encode_pass(None, completed);
        if is_cancelled() {
            return (Vec::new(), plain.stats);
        }
        if plain.bytes.len() < best.bytes.len() {
            best = plain;
        }
        completed += 1;
    }
    if completed < total_passes {
        let bytes = best.total_bytes.max(1);
        on_progress(best.total_blocks, best.total_blocks, bytes, bytes);
    }
    let EncodedStream { bytes: out, stats, flags: stream_flags, .. } = best;
    if is_cancelled() {
        return (Vec::new(), stats);
    }

    // Страховка: если Precomp/LRM на криптошуме раздул итоговый поток больше чистого RAW — откатываем в RAW!
    if stream_flags != 0 && out.len() >= input.len() + 24 {
        let raw_len = 13 + input.len() + input.len().div_ceil(block_size) * 9;
        if raw_len >= out.len() {
            return (out, stats);
        }
        let mut raw_out = Vec::with_capacity(raw_len);
        raw_out.extend_from_slice(MAGIC);
        raw_out.extend_from_slice(&(input.len() as u64).to_le_bytes());
        raw_out.push(0u8);
        let mut raw_blocks = 0usize;
        for c in input.chunks(block_size) {
            if is_cancelled() {
                return (Vec::new(), stats);
            }
            raw_out.extend_from_slice(&wrap_block(c.len(), 0, c));
            raw_blocks += 1;
        }
        if is_cancelled() {
            return (Vec::new(), stats);
        }
        return (
            raw_out,
            BlockStats {
                raw: raw_blocks,
                ..BlockStats::default()
            },
        );
    }

    (out, stats)
}

pub(crate) const STREAM_HEADER_LEN: usize = 13;

pub(crate) fn read_stream_header(input: &[u8]) -> Result<(usize, u8), String> {
    if input.len() < STREAM_HEADER_LEN || (&input[0..4] != MAGIC && &input[0..4] != MAGIC_V11) {
        return Err("Неподдерживаемый формат файла (ожидается NS12/NS11)".into());
    }
    let orig_len = usize::try_from(u64::from_le_bytes(input[4..12].try_into().unwrap()))
        .map_err(|_| "Некорректная исходная длина потока NS12".to_string())?;
    let stream_flags = input[12];
    if (stream_flags & !31) != 0
        || ((stream_flags & 4) != 0 && (stream_flags & 1) == 0)
        || ((stream_flags & 16) != 0 && (stream_flags & 1) == 0)
    {
        return Err(format!("Неизвестный флаг потока: {}", stream_flags));
    }
    Ok((orig_len, stream_flags))
}

pub fn decompress_bytes_with_progress<F>(input: &[u8], on_progress: F) -> Result<Vec<u8>, String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    if is_cancelled() {
        return Err("Операция отменена пользователем".into());
    }
    let (orig_len, stream_flags) = read_stream_header(input)?;
    let mut pos = STREAM_HEADER_LEN;

    let (precomp_meta, after_precomp_len): (Option<&[u8]>, usize) = if (stream_flags & 2) != 0 {
        let meta_len = read_varint(input, &mut pos)?;
        let meta_end = pos
            .checked_add(meta_len)
            .ok_or_else(|| "Повреждённый заголовок Precomp".to_string())?;
        if meta_end > input.len() {
            return Err("Повреждённый заголовок Precomp".into());
        }
        let meta = &input[pos..meta_end];
        pos = meta_end;
        let exp_len = read_varint(input, &mut pos)?;
        (Some(meta), exp_len)
    } else {
        (None, orig_len)
    };
    if (stream_flags & 8) != 0 && after_precomp_len > i32::MAX as usize {
        return Err("Некорректный размер потока для фильтра x64 BCJ".into());
    }

    let (lrm_meta, lrm_xor_patches, target_len): (
        Option<std::borrow::Cow<'_, [u8]>>,
        Option<std::borrow::Cow<'_, [u8]>>,
        usize,
    ) = if (stream_flags & 1) != 0 {
        let meta_len = read_varint(input, &mut pos)?;
        let meta_cow = if (stream_flags & 4) != 0 {
            let raw_meta_len = read_varint(input, &mut pos)?;
            let meta_end = pos
                .checked_add(meta_len)
                .ok_or_else(|| "Повреждённый заголовок сжатого LRM".to_string())?;
            if meta_end > input.len() || raw_meta_len > after_precomp_len.saturating_add(64 * 1024) {
                return Err("Повреждённый заголовок сжатого LRM".into());
            }
            let comp_meta = &input[pos..meta_end];
            pos = meta_end;
            let dec_meta = decode_lrm_lz_section(comp_meta, raw_meta_len)?;
            std::borrow::Cow::Owned(dec_meta)
        } else {
            let meta_end = pos
                .checked_add(meta_len)
                .ok_or_else(|| "Повреждённый заголовок LRM".to_string())?;
            if meta_end > input.len() {
                return Err("Повреждённый заголовок LRM".into());
            }
            let meta = &input[pos..meta_end];
            pos = meta_end;
            std::borrow::Cow::Borrowed(meta)
        };
        let xor_cow = if (stream_flags & 16) != 0 {
            let x_len = read_varint(input, &mut pos)?;
            let x_raw_len = read_varint(input, &mut pos)?;
            let x_end = pos
                .checked_add(x_len)
                .ok_or_else(|| "Повреждённый заголовок XOR-патчей LRM".to_string())?;
            if x_len == 0 || x_end > input.len() {
                return Err("Повреждённый заголовок XOR-патчей LRM".into());
            }
            let x_slice = &input[pos..x_end];
            pos = x_end;
            if x_raw_len > 0 {
                if x_raw_len > after_precomp_len {
                    return Err("Повреждённый заголовок сжатых XOR-патчей LRM".into());
                }
                let dec_x = decode_lrm_lz_section(x_slice, x_raw_len)?;
                Some(std::borrow::Cow::Owned(dec_x))
            } else {
                if x_len > after_precomp_len {
                    return Err("Повреждённый заголовок XOR-патчей LRM".into());
                }
                Some(std::borrow::Cow::Borrowed(x_slice))
            }
        } else {
            None
        };
        let lits_len = read_varint(input, &mut pos)?;
        if lits_len > after_precomp_len {
            return Err("Некорректная длина литералов LRM".into());
        }
        (Some(meta_cow), xor_cow, lits_len)
    } else {
        (None, None, after_precomp_len)
    };

    // Сканируем заголовки всех блоков за O(num_blocks) для многопоточной распаковки
    let mut block_slices: Vec<(usize, &[u8])> = Vec::new();
    let mut expected_total = 0usize;
    while expected_total < target_len {
        let hdr_end = pos
            .checked_add(9)
            .ok_or_else(|| "Повреждённый заголовок блока при сканировании".to_string())?;
        if hdr_end > input.len() {
            return Err("Повреждённый заголовок блока при сканировании".into());
        }
        let bn = u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap()) as usize;
        let comp_len = u32::from_le_bytes(input[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let total_blk_bytes = 9usize
            .checked_add(comp_len)
            .ok_or_else(|| "Неожиданный конец сжатого блока".to_string())?;
        let blk_end = pos
            .checked_add(total_blk_bytes)
            .ok_or_else(|| "Неожиданный конец сжатого блока".to_string())?;
        if blk_end > input.len() {
            return Err("Неожиданный конец сжатого блока".into());
        }
        block_slices.push((bn, &input[pos..blk_end]));
        pos = blk_end;
        expected_total = expected_total
            .checked_add(bn)
            .ok_or_else(|| "Переполнение суммарного размера блоков NS12".to_string())?;
    }
    if expected_total != target_len {
        return Err("Суммарный размер блоков не совпадает с заголовком".into());
    }
    if pos != input.len() {
        return Err("Обнаружены лишние данные в хвосте потока NS12 (повреждённый архив)".into());
    }

    let total_blocks = block_slices.len();
    let mut out = Vec::new();
    out.try_reserve_exact(target_len)
        .map_err(|_| "Недостаточно памяти для распаковки потока NS12".to_string())?;

    let report_progress = |done_blocks, total_blocks, done_bytes: usize, total_bytes: usize| {
        // The block stream can expand or shrink before the original bytes are restored.
        let restored_bytes =
            ((done_bytes.min(total_bytes) as u128 * orig_len as u128) / total_bytes as u128) as usize;
        on_progress(done_blocks, total_blocks, restored_bytes, orig_len);
    };

    if total_blocks == 1 {
        if is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        let mut p = 0usize;
        let blk = decompress_block(block_slices[0].1, &mut p)?;
        out.extend_from_slice(&blk);
        report_progress(1, 1, out.len(), target_len);
    } else if total_blocks > 1 {
        let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let workers = max_threads.min(total_blocks);
        let next_idx = AtomicUsize::new(0);
        let results: Vec<Mutex<Option<Result<Vec<u8>, String>>>> = (0..total_blocks).map(|_| Mutex::new(None)).collect();
        let slices_ref = &block_slices;
        let results_ref = &results;
        let next_idx_ref = &next_idx;
        let report_progress_ref = &report_progress;
        let completed = Mutex::new((0, 0));
        let completed_ref = &completed;

        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(move || {
                    loop {
                        let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= total_blocks {
                            break;
                        }
                        if is_cancelled() {
                            *results_ref[idx].lock().unwrap() =
                                Some(Err("Операция отменена пользователем".into()));
                            continue;
                        }
                        let (bn, slice) = slices_ref[idx];
                        let mut p = 0usize;
                        let res = decompress_block(slice, &mut p);
                        if res.is_ok() {
                            report_completed_block(completed_ref, bn, (total_blocks, target_len), report_progress_ref);
                        }
                        *results_ref[idx].lock().unwrap() = Some(res);
                    }
                });
            }
        });
        for slot in results {
            let blk = slot.into_inner().unwrap().unwrap()?;
            out.extend_from_slice(&blk);
        }
    }

    if out.len() != target_len {
        return Err("Размер распакованных данных не совпадает с заголовком".into());
    }
    if is_cancelled() {
        return Err("Операция отменена пользователем".into());
    }

    let mut restored = if let Some(ref meta) = lrm_meta {
        lrm_decode(&out, meta.as_ref(), lrm_xor_patches.as_deref(), after_precomp_len)?
    } else {
        out
    };

    if (stream_flags & 8) != 0 {
        if is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        x64_filter_pass(&mut restored, false);
    }

    if let Some(pmeta) = precomp_meta {
        restored = precomp_decode(&restored, pmeta, orig_len)?;
    }

    if total_blocks == 0 {
        on_progress(0, 0, orig_len, orig_len);
    }
    if is_cancelled() {
        return Err("Операция отменена пользователем".into());
    }

    Ok(restored)
}

#[cfg(test)]
mod bwt_ns_v3_tests {
    use super::*;

    #[test]
    fn test_bwt_ns_v2_and_v3_roundtrip() {
        let mut sample = Vec::new();
        for i in 0..400 {
            sample.extend_from_slice(
                format!(
                    "{{\"id\":{},\"name\":\"item_{}\",\"price\":{:.2},\"tags\":[\"alpha\",\"beta\",\"nscomp\"]}}\n",
                    i,
                    i % 37,
                    (i as f64) * 1.25
                )
                .as_bytes(),
            );
        }
        let (bwt, primary) = bwt_encode(&sample);

        // 1. Обратная совместимость с legacy BWT-NS v2 (flags = 0x00)
        let v2_wrapped = wrap_filtered_payload(0, 0, sample.len(), &encode_bwt_ns_v2_payload(&bwt, primary));
        let mut p2 = 0usize;
        let dec_v2 = decompress_block_bwt_ns_v2(&v2_wrapped, &mut p2, sample.len()).unwrap();
        assert_eq!(dec_v2, sample);

        // 2. BWT-NS v3 cap=3 (flags = 0xC0)
        let v3_c3 = wrap_filtered_payload(0xC0, 0, sample.len(), &encode_bwt_ns_v3_payload(&bwt, primary, 3));
        let mut p3 = 0usize;
        let dec_v3_c3 = decompress_block_bwt_ns_v2(&v3_c3, &mut p3, sample.len()).unwrap();
        assert_eq!(dec_v3_c3, sample);

        // 3. BWT-NS v3 cap=5 (flags = 0x40)
        let v3_c5 = wrap_filtered_payload(0x40, 0, sample.len(), &encode_bwt_ns_v3_payload(&bwt, primary, 5));
        let mut p5 = 0usize;
        let dec_v3_c5 = decompress_block_bwt_ns_v2(&v3_c5, &mut p5, sample.len()).unwrap();
        assert_eq!(dec_v3_c5, sample);

        // v3 должен сжимать не хуже v2 на структурированном JSON
        assert!(v3_c3.len() < v2_wrapped.len(), "v3 ({}) should beat v2 ({})", v3_c3.len(), v2_wrapped.len());

        // 4. BWT-NS v3 cap=0 и cap=2 (v0.25.0 shuf_code == 6)
        let v3_c0 = wrap_filtered_payload((6 << 3) | 0xC0, 0, sample.len(), &encode_bwt_ns_v3_payload(&bwt, primary, 0));
        let mut p0 = 0usize;
        assert_eq!(decompress_block_bwt_ns_v2(&v3_c0, &mut p0, sample.len()).unwrap(), sample);

        let v3_c2 = wrap_filtered_payload((6 << 3) | 0x40, 0, sample.len(), &encode_bwt_ns_v3_payload(&bwt, primary, 2));
        let mut p2b = 0usize;
        assert_eq!(decompress_block_bwt_ns_v2(&v3_c2, &mut p2b, sample.len()).unwrap(), sample);

        // 5. Fuzz-защита: повреждённый primary == 0 или primary > n не паникует, а возвращает Err
        let mut bad = v3_c3.clone();
        bad[1..5].copy_from_slice(&0u32.to_le_bytes());
        let mut pb = 0usize;
        assert!(decompress_block_bwt_ns_v2(&bad, &mut pb, sample.len()).is_err());

        // 6. BWT-NS v3.1 (v0.28.0: Q20 LogMix + 17-pt SSE, mode = 7) и LZ-DualProb (lz_flags & 4)
        let v31_c2 = wrap_filtered_payload((6 << 3) | 0x40, 0, sample.len(), &encode_bwt_ns_v31_payload(&bwt, primary, 2));
        let mut p31 = 0usize;
        assert_eq!(decompress_block_bwt_ns_v31(&v31_c2, &mut p31, sample.len()).unwrap(), sample);

        let lz_fast = encode_lz_dp_payload_fast(&sample);
        assert_eq!(lz_fast[0] & 4, 0);
        let mut plf = 0usize;
        assert_eq!(decompress_block_lz_dp(&lz_fast, &mut plf, sample.len()).unwrap(), sample);

        let lz_q20 = encode_lz_dp_payload(&sample);
        assert_ne!(lz_q20[0] & 4, 0);
        let mut plq = 0usize;
        assert_eq!(decompress_block_lz_dp(&lz_q20, &mut plq, sample.len()).unwrap(), sample);

        // 7. Content-Aware Chunking: на границе текст -> бинарник должен найти разрез и побитово восстановиться
        let mut mixed = Vec::with_capacity(900 * 1024);
        while mixed.len() < 450 * 1024 {
            mixed.extend_from_slice(b"{\"name\":\"nscomp\",\"section\":\"text_header\",\"ok\":true}\n");
        }
        mixed.truncate(450 * 1024);
        let mut x = 0x9E3779B9u32;
        while mixed.len() < 900 * 1024 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            mixed.push((x >> 24) as u8);
        }
        let chs = content_aware_chunks(&mixed, 4 * 1024 * 1024, 256 * 1024);
        assert_eq!(chs.len(), 2, "expected 2 chunks at text/binary boundary, got {}", chs.len());
        assert!((chs[0].1.len() as isize - (450 * 1024) as isize).abs() <= 8192);
        let (comp, _) = compress_bytes_with_progress(&mixed, CompressMode::Auto, 4 * 1024 * 1024, |_, _, _, _| {});
        assert_eq!(decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap(), mixed);

        // 8. BWT-NS v3.1 Multi-Ray (mode = 8, 2T и 4T) + fuzz-защита
        let mut big_txt = Vec::with_capacity(350_000);
        for i in 0..7500usize {
            big_txt.extend_from_slice(format!("<row r=\"{}\"><c t=\"s\"><v>{}</v></c></row>\n", i, (i * 13) % 97).as_bytes());
        }
        let (bbwt, bprim) = bwt_encode(&big_txt);
        for rays in [2usize, 4usize] {
            let mr = encode_bwt_ns_v31_multiray_payload(&bbwt, bprim, 2, rays).unwrap();
            let wrapped = wrap_filtered_payload((6 << 3) | 0x40, 0, big_txt.len(), &mr);
            let mut p = 0usize;
            let dec = decompress_block_bwt_ns_v31_multiray(&wrapped, &mut p, big_txt.len()).unwrap();
            assert_eq!(dec, big_txt, "Multi-Ray {rays}T roundtrip mismatch");
            let mut bad_mr = wrapped.clone();
            bad_mr[5] = 3; // некорректное число лучей (допустимо только 2 или 4)
            let mut pb = 0usize;
            assert!(decompress_block_bwt_ns_v31_multiray(&bad_mr, &mut pb, big_txt.len()).is_err());
        }

        // 9. PNG-2D Palette (color_type = 3) и Gray+Alpha (color_type = 4)
        for &(l, u, nw) in &[(0u8, 0u8, 0u8), (5, 5, 10), (10, 20, 30), (255, 0, 128), (42, 17, 42)] {
            for px in 0..=255u8 {
                let c = png_palette_2d_encode(px, l, u, nw);
                assert_eq!(png_palette_2d_decode(c, l, u, nw), px);
            }
        }
        let (w, h) = (32usize, 24usize);
        let mut pal_raw = Vec::with_capacity(h * (w + 1));
        for y in 0..h {
            pal_raw.push((y % 5) as u8);
            for x in 0..w {
                pal_raw.push(((x / 4 + y / 4) * 17) as u8);
            }
        }
        let pal_enc = png_pixels_encode(&pal_raw, w, h, 3).unwrap();
        assert_eq!(png_pixels_decode(&pal_enc, w, h, 3).unwrap(), pal_raw);

        let mut ga_raw = Vec::with_capacity(h * (w * 2 + 1));
        for y in 0..h {
            ga_raw.push((y % 5) as u8);
            for x in 0..w {
                ga_raw.push(((x * 5 + y * 3) & 0xFF) as u8);
                ga_raw.push(if (x + y) % 7 == 0 { 0 } else { 255 });
            }
        }
        let ga_enc = png_pixels_encode(&ga_raw, w, h, 4).unwrap();
        assert_eq!(png_pixels_decode(&ga_enc, w, h, 4).unwrap(), ga_raw);
    }

    #[test]
    fn test_rmeta_filter_and_lrm_meta_compression() {
        // 1. Положительные 32-битные индексы (как в .rmeta) не должны триггерить x64_filter_pass
        let mut fake_rmeta = vec![0x11u8; 64 * 1024];
        for i in 0..200usize {
            let off = i * 200;
            fake_rmeta[off] = 0xE8;
            fake_rmeta[off + 1..off + 5].copy_from_slice(&((i as u32 + 1) * 17).to_le_bytes());
        }
        assert!(!e8e9_should_apply(&fake_rmeta), "positive-only table must not trigger e8e9");

        // Реальный x64-поток (~30% переходов назад hi == 0xFF) должен срабатывать
        let mut fake_x64 = fake_rmeta.clone();
        for i in 0..60usize {
            let off = i * 200;
            let neg = -((i as i32 + 1) * 32);
            fake_x64[off + 1..off + 5].copy_from_slice(&neg.to_le_bytes());
        }
        assert!(e8e9_should_apply(&fake_x64), "real x64 stream with backward calls must trigger e8e9");

        // 2. Сжатие lrm_meta (stream_flags & 4) на многоблочном потоке с длинными повторами + защита от битого флага
        let mut lrm_src = Vec::with_capacity(600 * 1024);
        let mut seed = 0x1234_5678u32;
        let mut unit = Vec::with_capacity(200);
        for _ in 0..200 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            unit.push((seed >> 24) as u8);
        }
        for i in 0..1600usize {
            lrm_src.extend_from_slice(&unit);
            // Разделяем уникальной вставкой, чтобы LRM породил много записей (> 1 КБ метаданных)
            lrm_src.extend_from_slice(&(i as u32).to_le_bytes());
            for j in 0..24u8 {
                lrm_src.push(((i as u8).wrapping_mul(31)).wrapping_add(j));
            }
        }
        let (comp, _) = compress_bytes_with_progress(&lrm_src, CompressMode::Auto, 64 * 1024, |_, _, _, _| {});
        assert_ne!(comp[12] & 1, 0, "expected LRM active");
        assert_ne!(comp[12] & 4, 0, "expected compressed lrm_meta flag (bit 2)");
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, lrm_src);

        let mut bad_flag = comp.clone();
        bad_flag[12] = 4; // бит сжатия LRM без самого флага LRM (bit 0)
        assert!(decompress_bytes_with_progress(&bad_flag, |_, _, _, _| {}).is_err());
    }

    #[test]
    fn test_bwt_and_multiray_reject_overflowing_rc_len() {
        // 1. BWT-NS: flags=0, primary=1, m=1, mask=[0;32], rc_len = usize::MAX
        let mut bwt_payload = Vec::new();
        bwt_payload.push(0u8); // flags
        bwt_payload.extend_from_slice(&1u32.to_le_bytes()); // primary
        write_varint(&mut bwt_payload, 1); // m
        bwt_payload.extend_from_slice(&[0u8; 32]); // mask
        write_varint(&mut bwt_payload, usize::MAX); // overflowing rc_len
        let mut pos = 0usize;
        assert!(
            decompress_block_bwt_ns_v2(&bwt_payload, &mut pos, 4).is_err(),
            "BWT-NS должен вернуть Err при переполнении rc_len, без паники"
        );

        // 2. Multi-Ray: flags=0, primary=1, num_rays=2, mask=[0;32], rn=2, rm=1, rc_len = usize::MAX
        let mut mr_payload = Vec::new();
        mr_payload.push(0u8); // flags
        mr_payload.extend_from_slice(&1u32.to_le_bytes()); // primary
        mr_payload.push(2u8); // num_rays
        mr_payload.extend_from_slice(&[0u8; 32]); // mask
        write_varint(&mut mr_payload, 2); // rn
        write_varint(&mut mr_payload, 1); // rm
        write_varint(&mut mr_payload, usize::MAX); // overflowing rc_len
        let mut mr_pos = 0usize;
        assert!(
            decompress_block_bwt_ns_v31_multiray(&mr_payload, &mut mr_pos, 4).is_err(),
            "Multi-Ray должен вернуть Err при переполнении rc_len, без паники"
        );
    }

    #[test]
    fn test_ultra_borderline_lrm_roundtrip() {
        // Пограничный поток (> 256 КБ, 2 блока по 200 КБ) с ~5% длинных повторов (>= 128 Б),
        // чтобы в Ultra сработала двойная проверка (+LRM vs -LRM) и вернулся побайтово верный поток.
        let mut data = vec![0u8; 400 * 1024];
        let mut rng = 0x9E37_79B9u32;
        for b in &mut data {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (rng >> 24) as u8;
        }
        let stamp: Vec<u8> = (0..256).map(|i| ((i * 29) & 0xFF) as u8).collect();
        for off in (0..data.len() - 256).step_by(4096) {
            data[off..off + 256].copy_from_slice(&stamp);
        }
        assert!(lrm_encode(&data, Some(100 * 1024), || false).is_some(), "ожидалось срабатывание LRM на пограничном потоке");

        let last_prog = std::sync::Mutex::new((0usize, 0usize, 0usize, 0usize));
        let (comp, _) = compress_bytes_with_progress(&data, CompressMode::Ultra, 200 * 1024, |db, tb, dbytes, tbytes| {
            *last_prog.lock().unwrap() = (db, tb, dbytes, tbytes);
        });
        let (db, tb, dbytes, tbytes) = *last_prog.lock().unwrap();
        assert!(tb > 0 && db == tb && dbytes == tbytes, "прогресс должен доходить до 100%, получено ({}/{}, {}/{})", db, tb, dbytes, tbytes);
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, data);
    }

    #[test]
    fn test_bt4_preserves_bst_invariant_on_long_partial_matches() {
        // Стресс-тест на баг BST-инварианта BT4: множество записей с общим префиксом 50..90 байт
        // (больше nice_len=48 в Auto, но меньше LZ_MAX_LEN=273), расходящихся в хвосте.
        let mut data = Vec::with_capacity(512 * 1024);
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let base_a = [0x48u8, 0x89, 0x5C, 0x24, 0x08, 0x57, 0x48, 0x83, 0xEC, 0x20];
        for i in 0..4500usize {
            // 64-байтный общий префикс (> nice_len=48)
            for k in 0..64usize {
                data.push(base_a[k % base_a.len()] ^ ((i & 3) as u8));
            }
            // Расходящийся хвост 48 байт (нарушал BST при подмене потомков на l=64 < 273)
            for _ in 0..48 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                data.push((rng >> 56) as u8);
            }
        }
        for level in [1u8, 2u8] {
            let p = encode_lz_dp_payload_level(&data, level);
            let mut pos = 0usize;
            let dec = decompress_block_lz_dp(&p, &mut pos, data.len()).expect("LZ-DP BT4 decode failed");
            assert_eq!(pos, p.len());
            assert_eq!(dec, data, "LZ-DP BT4 roundtrip mismatch at level={}", level);
        }
    }

    #[test]
    fn test_sais_u8_parallel_matches_exact_sais() {
        // 1. Смешанный текст + нулевые байты + хвост длиной > 128 КиБ (проверяет быстрый параллельный путь)
        let mut data = Vec::with_capacity(160_000);
        let mut x = 0x9E37_79B9u32;
        for i in 0..160_000usize {
            if (i % 97) == 0 {
                data.push(0u8);
            } else if (i & 31) < 22 {
                data.push(b"<title>Wikipedia article 00\0</title>\n"[i % 37]);
            } else {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                data.push((x >> 24) as u8);
            }
        }
        // Добавим нули в самом конце (граничный случай EOF vs 0x00)
        data.extend_from_slice(&[0u8; 16]);

        let sa_fast = sais_u8(&data);
        let mut text_u32: Vec<u32> = data.iter().map(|&b| (b as u32) + 1).collect();
        text_u32.push(0);
        let sa_ref = sais(&text_u32, 257);
        assert_eq!(sa_fast, sa_ref, "parallel 2-byte LMS sais_u8 diverged from reference sais!");

        // 2. Патологические повторы (должны корректно откатиться на O(n) SA-IS без паники и зависания)
        let mut rep = vec![b'A'; 140_000];
        rep[70_000] = 0;
        let sa_rep = sais_u8(&rep);
        let mut rep_u32: Vec<u32> = rep.iter().map(|&b| (b as u32) + 1).collect();
        rep_u32.push(0);
        assert_eq!(sa_rep, sais(&rep_u32, 257));
    }

    #[test]
    fn test_lz_sample_margins_calibrated() {
        // Откалибровано по Silesia (osdb=115.9%, samba=112.7% через NS-Text) и табличным JSON (~102%)
        assert!((105..=109).contains(&LZ_SAMPLE_MARGIN_AUTO_PCT));
        assert!((106..=110).contains(&LZ_SAMPLE_MARGIN_ULTRA_NSTEXT_PCT));
        assert!((110..=114).contains(&LZ_SAMPLE_MARGIN_ULTRA_PCT));
        assert!(LZ_SAMPLE_MARGIN_AUTO_PCT <= LZ_SAMPLE_MARGIN_ULTRA_NSTEXT_PCT);
        assert!(LZ_SAMPLE_MARGIN_ULTRA_NSTEXT_PCT <= LZ_SAMPLE_MARGIN_ULTRA_PCT);
    }

    #[test]
    fn test_bwt_ns_v3_and_multiray_roundtrip() {
        let mut src = Vec::with_capacity(300 * 1024);
        for i in 0..4000usize {
            src.extend_from_slice(
                format!("fn item_{:04}(x: usize) -> usize {{ x.wrapping_mul({}) ^ 0x5A }}\n", i, (i % 13) + 3)
                    .as_bytes(),
            );
        }
        for i in 0..80_000usize {
            src.push(((i * 37) ^ (i >> 5)) as u8);
        }
        let n = src.len();
        let (bwt, primary) = bwt_encode(&src);

        // 1-Way (mode 13: BWT-NS v4 + AdapProb) + обратная совместимость mode 10 (v3.2) и mode 7 (v3.1)
        let (m, p) = encode_bwt_ns_v3_wrapped(0, 0, n, &bwt, primary, &[], 1);
        assert_eq!(m, 13);
        let blk = wrap_block(n, m, &p);
        let mut pos = 0;
        assert_eq!(decompress_block(&blk, &mut pos).unwrap(), src);

        let p10 = wrap_filtered_payload((6 << 3) | 0x40, 0, n, &encode_bwt_ns_v32_payload(&bwt, primary, &[], 2));
        let blk10 = wrap_block(n, 10, &p10);
        assert_eq!(decompress_block(&blk10, &mut 0).unwrap(), src);

        let p7 = wrap_filtered_payload((6 << 3) | 0x40, 0, n, &encode_bwt_ns_v31_payload(&bwt, primary, 2));
        let blk7 = wrap_block(n, 7, &p7);
        assert_eq!(decompress_block(&blk7, &mut 0).unwrap(), src);

        // Multi-Ray v4 (mode 14) + обратная совместимость v3.2 (mode 11) и v3.1 (mode 8) на 2 и 4 лучах
        for rays in [2usize, 4] {
            let (m14, p14) = encode_bwt_ns_v3_wrapped(0, 0, n, &bwt, primary, &[], rays);
            assert_eq!(m14, 14);
            let blk14 = wrap_block(n, m14, &p14);
            assert_eq!(
                decompress_block(&blk14, &mut 0).unwrap(),
                src,
                "multi-ray v4 ({} rays) roundtrip mismatch",
                rays
            );

            if let Some(mr32) = encode_bwt_ns_v32_multiray_payload(&bwt, primary, &[], 2, rays) {
                let pmr32 = wrap_filtered_payload((6 << 3) | 0x40, 0, n, &mr32);
                let blkmr32 = wrap_block(n, 11, &pmr32);
                assert_eq!(
                    decompress_block(&blkmr32, &mut 0).unwrap(),
                    src,
                    "multi-ray v3.2 ({} rays) roundtrip mismatch",
                    rays
                );
            }

            if let Some(mr) = encode_bwt_ns_v31_multiray_payload(&bwt, primary, 2, rays) {
                let pmr = wrap_filtered_payload((6 << 3) | 0x40, 0, n, &mr);
                let blkmr = wrap_block(n, 8, &pmr);
                let mut posmr = 0;
                assert_eq!(
                    decompress_block(&blkmr, &mut posmr).unwrap(),
                    src,
                    "multi-ray v3.1 ({} rays) roundtrip mismatch",
                    rays
                );
            }
        }
    }

    #[test]
    fn test_bwt_decode_anchors_roundtrip_and_malformed() {
        // 1.15 MiB (> BWT_ANCHOR_MIN_LEN = 1 MiB) с неровной длиной
        let n = 1_205_137usize;
        let mut src = Vec::with_capacity(n);
        let mut x = 0x1234_5678u32;
        for i in 0..n {
            if (i & 31) < 20 {
                src.push(b"alpha beta gamma delta\n"[i % 23]);
            } else {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                src.push((x >> 24) as u8);
            }
        }
        let (bwt, primary, anchors) = bwt_encode_anchors(&src);
        assert_eq!(anchors.len(), BWT_ANCHOR_COUNT);
        let dec = bwt_decode_anchors(&bwt, primary, &anchors);
        assert_eq!(dec, src);

        // Полный roundtrip через mode 13 (1-Way v4) и mode 14 (Multi-Ray 4T v4) с якорями
        let (m13, p13) = encode_bwt_ns_v3_wrapped(0, 0, n, &bwt, primary, &anchors, 1);
        assert_eq!(m13, 13);
        let blk13 = wrap_block(n, m13, &p13);
        assert_eq!(decompress_block(&blk13, &mut 0).unwrap(), src);

        let (m14, p14) = encode_bwt_ns_v3_wrapped(0, 0, n, &bwt, primary, &anchors, 4);
        assert_eq!(m14, 14);
        let blk14 = wrap_block(n, m14, &p14);
        assert_eq!(decompress_block(&blk14, &mut 0).unwrap(), src);

        // Повреждённая таблица якорей (num_anchors = 255) не должна паниковать
        let mut bad_p13 = p13.clone();
        bad_p13[5] = 255; // flags(1) + primary(4) -> num_anchors
        let bad_blk = wrap_block(n, 13, &bad_p13);
        assert!(decompress_block(&bad_blk, &mut 0).is_err());
    }

    #[test]
    fn test_global_bcj_x64_before_lrm_roundtrip_and_limits() {
        // Синтетический x64-поток > 256 КиБ с повторяющимися функциями и E8/E9-вызовами (вперёд и назад)
        let n = 600 * 1024;
        let mut pe = vec![0x90u8; n];
        let mut pos = 128usize;
        let mut idx = 0i32;
        while pos + 32 < n {
            let op = if idx % 3 == 0 { 0xE9u8 } else { 0xE8u8 };
            pe[pos] = op;
            // Чередуем вызовы вперёд (+target) и назад (-target) на общие адреса, чтобы сработал и детектор, и LRM
            let target: i32 = if idx % 2 == 0 {
                ((idx % 16) + 1) * 4096
            } else {
                -((idx % 16 + 1) * 2048)
            };
            let rel = if target >= 0 {
                (target - (pos as i32)).clamp(-(pos as i32), (n as i32) - (pos as i32) - 1)
            } else {
                target.max(-(pos as i32))
            };
            pe[pos + 1..pos + 5].copy_from_slice(&rel.to_le_bytes());
            // Повторяющийся пролог/эпилог функции
            pe[pos + 5..pos + 13].copy_from_slice(&[0x48, 0x89, 0x5C, 0x24, 0x08, 0x57, 0x48, 0x83]);
            pos += 24;
            idx += 1;
        }
        assert!(e8e9_should_apply(&pe), "тестовый x64-поток должен распознаваться e8e9_should_apply");

        // 1. Многоблочный режим (bs = 128 КиБ) — должен выставить stream_flags & 8
        let (comp_multi, _) = compress_bytes_with_progress(&pe, CompressMode::Auto, 128 * 1024, |_, _, _, _| {});
        assert_ne!(comp_multi[12] & 8, 0, "многоблочный x64-поток должен использовать глобальный BCJ(x64)");
        let dec_multi = decompress_bytes_with_progress(&comp_multi, |_, _, _, _| {}).unwrap();
        assert_eq!(dec_multi, pe);

        // 2. Одноблочный режим (bs = 1 МиБ > n) — глобальный BCJ(x64) не активируется
        let (comp_single, _) = compress_bytes_with_progress(&pe, CompressMode::Auto, 1024 * 1024, |_, _, _, _| {});
        assert_eq!(comp_single[12] & 8, 0, "одноблочный x64-поток не должен выставлять глобальный флаг BCJ(x64)");
        let dec_single = decompress_bytes_with_progress(&comp_single, |_, _, _, _| {}).unwrap();
        assert_eq!(dec_single, pe);

        // 3. Проверка защиты заголовка: неизвестный бит флага (32), бит 16 без LRM, и переполнение i32::MAX при флаге 8
        let mut bad_flag = comp_single.clone();
        bad_flag[12] = 32;
        assert!(decompress_bytes_with_progress(&bad_flag, |_, _, _, _| {}).is_err());
        bad_flag[12] = 16;
        assert!(decompress_bytes_with_progress(&bad_flag, |_, _, _, _| {}).is_err());

        let mut bad_len = Vec::with_capacity(13);
        bad_len.extend_from_slice(MAGIC);
        bad_len.extend_from_slice(&((i32::MAX as u64) + 1).to_le_bytes());
        bad_len.push(8u8);
        assert!(decompress_bytes_with_progress(&bad_len, |_, _, _, _| {}).is_err());
    }

    fn near_duplicate_input(edit: impl Fn(&mut [u8])) -> Vec<u8> {
        let half = 512 * 1024;
        let mut v1 = vec![0u8; half];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for b in &mut v1 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (rng >> 32) as u8;
        }
        let mut v2 = v1.clone();
        for off in (160..half - 16).step_by(256) {
            edit(&mut v2[off..off + 16]);
        }
        v1.extend_from_slice(&v2);
        v1
    }

    #[test]
    fn test_lrm_xor_bridged_near_duplicate_roundtrip() {
        let combined = near_duplicate_input(|gap| {
            gap[0] ^= 0x03;
            gap[1] = gap[1].wrapping_add(1);
        });

        let (comp, _) = compress_bytes_with_progress(&combined, CompressMode::Auto, 256 * 1024, |_, _, _, _| {});
        assert_ne!(comp[12] & 16, 0, "должен активироваться XOR-поток LRM (флаг 16)");
        assert!(
            comp.len() < combined.len() / 2 + 96 * 1024,
            "вторая версия должна сжаться за счёт XOR-склейки: {} Б",
            comp.len()
        );
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, combined);
    }

    #[test]
    fn test_lrm_prefers_exact_when_xor_loses_literal_compression() {
        let combined = near_duplicate_input(|gap| gap[..12].fill(0));
        let block_size = 256 * 1024;
        let trace = Mutex::new(Vec::new());
        let (encoded, _) =
            compress_bytes_with_progress(&combined, CompressMode::Auto, block_size, |db, tb, dy, ty| {
                trace.lock().unwrap().push((db, tb, dy, ty));
            });
        let (exact, _) = compress_stream(&combined, CompressMode::Auto, block_size, false, |_, _, _, _| {});
        assert_eq!(encoded, exact);
        assert_eq!(encoded[12] & 17, 1);
        assert_eq!(decompress_bytes_with_progress(&encoded, |_, _, _, _| {}).unwrap(), combined);

        let trace = trace.into_inner().unwrap();
        let &(db, tb, dy, ty) = trace.last().unwrap();
        assert_eq!((db, dy), (tb, ty));
        for pair in trace.windows(2) {
            let (db1, tb1, dy1, ty1) = pair[0];
            let (db2, tb2, dy2, ty2) = pair[1];
            assert!(db1 * tb2 <= db2 * tb1 && dy1 * ty2 <= dy2 * ty1);
        }
    }

    #[test]
    fn test_lrm_checks_cancellation_through_bridge_chain() {
        let combined = near_duplicate_input(|gap| gap[0] ^= 0x03);
        let (_, _, patches) = lrm_encode(&combined, Some(128 * 1024), || false).unwrap();
        assert!(patches.len() > 1024);
        let mut checks = 0;
        let result = lrm_encode(&combined, Some(128 * 1024), || {
            checks += 1;
            checks == 13
        });
        assert!(result.is_none());
        assert_eq!(checks, 13);
    }

    #[test]
    fn test_lrm_sections_consume_their_full_payloads() {
        let raw = b"some compressed side data".repeat(12);
        let mut encoded = encode_lz_dp_payload_fast(&raw);
        assert_eq!(decode_lrm_lz_section(&encoded, raw.len()).unwrap(), raw);
        encoded.push(0);
        assert!(decode_lrm_lz_section(&encoded, raw.len()).is_err());

        // One literal followed by an exact repeat at distance 1.
        let mut meta = vec![1, 1, 1, 0];
        let expected = vec![b'a'; 1 + LRM_MIN_MATCH];
        assert_eq!(lrm_decode(b"a", &meta, None, expected.len()).unwrap(), expected);
        meta.push(0);
        assert!(lrm_decode(b"a", &meta, None, expected.len()).is_err());
    }

    #[test]
    fn test_varint_rejects_values_beyond_usize() {
        let mut encoded = Vec::new();
        write_varint(&mut encoded, usize::MAX);
        assert_eq!(read_varint(&encoded, &mut 0).unwrap(), usize::MAX);
        *encoded.last_mut().unwrap() += 1;
        assert!(read_varint(&encoded, &mut 0).is_err());
    }

    #[test]
    fn test_legacy_decoders_reject_malformed_inputs_without_panicking() {
        // 1. LZP: валидный раундтрип + защита от завышенного ex_count, нехватки токенов и лишнего хвоста
        let sample = b"ABCDABCDABCDABCD0123456789ABCDEF".repeat(32);
        let lzp_payload = encode_lzp_payload(&sample);
        let mut lzp_pos = 0usize;
        assert_eq!(
            decompress_block_lzp(&lzp_payload, &mut lzp_pos, sample.len()).unwrap(),
            sample
        );
        assert_eq!(lzp_pos, lzp_payload.len());

        let mut lzp_trailing = lzp_payload.clone();
        lzp_trailing.push(0xAA);
        assert!(decompress_block(&wrap_block(sample.len(), 2, &lzp_trailing), &mut 0).is_err());

        // Подменяем ex_count на usize::MAX в LZP-блоке (не должно быть паники аллокатора)
        let mut p_scan = 0usize;
        let _ = rans_decode_seg0(&lzp_payload, &mut p_scan, 256).unwrap();
        let _ = rans_decode_seg0(&lzp_payload, &mut p_scan, 256).unwrap();
        let mut bad_ex_count = lzp_payload[..p_scan].to_vec();
        write_varint(&mut bad_ex_count, usize::MAX);
        assert!(decompress_block_lzp(&bad_ex_count, &mut 0, sample.len()).is_err());

        // Неверная длина n при валидном LZP-потоке
        assert!(decompress_block_lzp(&lzp_payload, &mut 0, sample.len() + 10).is_err());

        // 2. BWT-NS v1 (mode == 1): валидный раундтрип + обрезка/порча без паники
        let (bwt, primary) = bwt_encode(&sample);
        let v1_inner = encode_bwt_ns_payload(&bwt, primary);
        let mut v1_payload = Vec::with_capacity(1 + v1_inner.len());
        v1_payload.push(0u8); // flags = 0
        v1_payload.extend_from_slice(&v1_inner);
        let v1_block = wrap_block(sample.len(), 1, &v1_payload);
        assert_eq!(decompress_block(&v1_block, &mut 0).unwrap(), sample);

        let mut v1_bad = v1_payload.clone();
        v1_bad.push(0);
        assert!(decompress_block(&wrap_block(sample.len(), 1, &v1_bad), &mut 0).is_err());
        // Пустая маска алфавита при m > 0 должна вернуть Err (пустой список кандидатов), а не panic
        let mut v1_empty_mask = v1_payload.clone();
        v1_empty_mask[7..39].fill(0);
        assert!(decompress_block(&wrap_block(sample.len(), 1, &v1_empty_mask), &mut 0).is_err());

        // 3. BWT-NS v2 (mode == 3): валидный раундтрип + пустая маска алфавита без panic
        let v2_payload = wrap_filtered_payload(0, 0, sample.len(), &encode_bwt_ns_v2_payload(&bwt, primary));
        let v2_block = wrap_block(sample.len(), 3, &v2_payload);
        assert_eq!(decompress_block(&v2_block, &mut 0).unwrap(), sample);
        let mut v2_empty_mask = v2_payload.clone();
        v2_empty_mask[7..39].fill(0);
        assert!(decompress_block(&wrap_block(sample.len(), 3, &v2_empty_mask), &mut 0).is_err());

        // 4. BCJ-Planar substream: проверка строгой изоляции comp_len
        let mut substream = Vec::new();
        let inner = wrap_filtered_payload(0x40, 0, sample.len(), &encode_bwt_ns_v31_payload(&bwt, primary, 5));
        write_varint(&mut substream, sample.len());
        substream.push(2u8);
        write_varint(&mut substream, inner.len() - 1);
        substream.extend_from_slice(&inner);
        assert!(decode_substream_bwt_ns(&substream, &mut 0, sample.len()).is_err());
    }

    #[test]
    fn test_delta16_planar_roundtrip_and_ultra_single_ray() {
        // Плавный 16-битный сигнал (имитация x-ray / 16-bit сенсора) с нечётным хвостом
        let mut img = Vec::with_capacity(65_537);
        let mut rng = 0x1357_9BDF_2468_ACE0u64;
        let mut val: i32 = 16000;
        for i in 0..32_768usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = ((rng >> 56) as i8 as i32) / 16; // -8..+7
            let wave = (((i as f64) * 0.01).sin() * 20.0) as i32;
            val = (val + noise + (wave / 8)).clamp(0, 65535);
            img.extend_from_slice(&(val as u16).to_le_bytes());
        }
        img.push(0x7F); // проверка нечётного хвоста

        assert!(is_delta16_block(&img), "16-битный плавный сигнал должен распознаваться is_delta16_block");
        assert!(!is_delta16_block(include_bytes!("codec.rs")), "исходный код не должен распознаваться как delta16");
        let enc = delta16_planar_encode(&img);
        assert_eq!(delta16_planar_decode(&enc), img);

        let (comp_d16, _) = compress_bytes_with_progress(&img, CompressMode::Auto, 1024 * 1024, |_, _, _, _| {});
        assert_eq!(decompress_bytes_with_progress(&comp_d16, |_, _, _, _| {}).unwrap(), img);

        // Проверяем, что delta16_planar жмёт ощутимо лучше обычного Byte-Shuffle(2)
        let shuf2 = byte_shuffle_encode(&img, 2);
        let (bwt_s2, prim_s2) = bwt_encode(&shuf2);
        let len_s2 = encode_bwt_ns_v31_payload(&bwt_s2, prim_s2, 3).len();
        let (bwt_d16, prim_d16) = bwt_encode(&enc);
        let len_d16 = encode_bwt_ns_v31_payload(&bwt_d16, prim_d16, 3).len();
        assert!(
            len_d16 < len_s2,
            "delta16_planar ({}) должен быть меньше byte_shuffle(2) ({})",
            len_d16,
            len_s2
        );
    }

    #[test]
    #[ignore]
    fn bench_bwt_ns_profile_and_corpora() {
        use std::time::Instant;

        fn profile_dataset(name: &str, data: &[u8], num_cap: usize) {
            let t0 = Instant::now();
            let (bwt, primary) = bwt_encode(data);
            let dt_bwt = t0.elapsed().as_secs_f64() * 1000.0;

            let t1 = Instant::now();
            let mut prof = BwtNsBitProfile::default();
            let (m, mask, rc_bytes) = encode_bwt_ns_v3_stream_impl::<DualProb, true, false, false, true>(&bwt, num_cap, None, Some(&mut prof));
            let dt_enc = t1.elapsed().as_secs_f64() * 1000.0;
            prof.total_bytes = rc_bytes.len();
            prof.m_runs = m;

            let t2 = Instant::now();
            let mut rc = RangeDecoder::new(&rc_bytes).unwrap();
            let dec_bwt = decode_bwt_ns_v3_stream_impl::<DualProb, true, false, false>(&mut rc, m, &mask, bwt.len(), num_cap).unwrap();
            let dt_dec_ns = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let dec_raw = bwt_decode(&dec_bwt, primary);
            let dt_ibwt = t3.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(dec_raw, data);

            // A/B тест BWT-NS v3.2 + AdapProb (mode = 10)
            let t4 = Instant::now();
            let (m32, mask32, rc32) = encode_bwt_ns_v3_stream_impl::<AdapProb, true, true, false, false>(&bwt, num_cap, None, None);
            let dt_enc32 = t4.elapsed().as_secs_f64() * 1000.0;
            let t5 = Instant::now();
            let mut dec_rc32 = RangeDecoder::new(&rc32).unwrap();
            let dec_bwt32 = decode_bwt_ns_v3_stream_impl::<AdapProb, true, true, false>(&mut dec_rc32, m32, &mask32, bwt.len(), num_cap).unwrap();
            let dt_dec32 = t5.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(dec_bwt32, bwt, "BWT-NS v3.2 roundtrip mismatch!");
            let diff32 = rc32.len() as isize - rc_bytes.len() as isize;
            let diff32_pct = diff32 as f64 / rc_bytes.len().max(1) as f64 * 100.0;
            println!(
                "  A/B v3.2+AdapProb: {} B ({:+} B, {:+.2}%) | enc={:.1}ms, dec={:.1}ms",
                rc32.len(),
                diff32,
                diff32_pct,
                dt_enc32,
                dt_dec32
            );

            // A/B тест BWT-NS v4 + AdapProb (mode = 13)
            let t6 = Instant::now();
            let (m4, mask4, rc4) = encode_bwt_ns_v3_stream_impl::<AdapProb, true, true, true, false>(&bwt, num_cap, None, None);
            let dt_enc4 = t6.elapsed().as_secs_f64() * 1000.0;
            let t7 = Instant::now();
            let mut dec_rc4 = RangeDecoder::new(&rc4).unwrap();
            let dec_bwt4 = decode_bwt_ns_v3_stream_impl::<AdapProb, true, true, true>(&mut dec_rc4, m4, &mask4, bwt.len(), num_cap).unwrap();
            let dt_dec4 = t7.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(dec_bwt4, bwt, "BWT-NS v4 roundtrip mismatch!");
            let diff4 = rc4.len() as isize - rc32.len() as isize;
            let diff4_pct = diff4 as f64 / rc32.len().max(1) as f64 * 100.0;
            println!(
                "  A/B v4 vs v3.2:    {} B ({:+} B, {:+.2}%) | enc={:.1}ms, dec={:.1}ms",
                rc4.len(),
                diff4,
                diff4_pct,
                dt_enc4,
                dt_dec4
            );

            let tot = prof.total_bytes.max(1) as f64;
            println!(
                "\n=== {} ({} B -> {} B, {:.2}%) ===",
                name,
                data.len(),
                prof.total_bytes,
                prof.total_bytes as f64 / data.len() as f64 * 100.0
            );
            println!(
                "  Timing: bwt={:.1}ms, ns_enc={:.1}ms | ns_dec={:.1}ms, ibwt={:.1}ms (ibwt share={:.1}%)",
                dt_bwt,
                dt_enc,
                dt_dec_ns,
                dt_ibwt,
                dt_ibwt / (dt_dec_ns + dt_ibwt).max(0.001) * 100.0
            );
            println!(
                "  Runs m={}, sym_events={}, rank0_hit={:.1}%, next_fixed_known={:.1}%",
                prof.m_runs,
                prof.sym_events,
                prof.rank0_hits as f64 / prof.sym_events.max(1) as f64 * 100.0,
                prof.next_fixed_known as f64 / prof.sym_events.max(1) as f64 * 100.0
            );
            println!(
                "  Bytes: rank0={} ({:.1}%) | rank1={} ({:.1}%) | rank2+={} ({:.1}%) | has_run={} ({:.1}%) | run_len={} ({:.1}%) | is_num={} ({:.1}%) | num_idx={} ({:.1}%) | is_end={} ({:.1}%)",
                prof.rank0_bytes, prof.rank0_bytes as f64 / tot * 100.0,
                prof.rank1_bytes, prof.rank1_bytes as f64 / tot * 100.0,
                prof.rank2p_bytes, prof.rank2p_bytes as f64 / tot * 100.0,
                prof.has_run_bytes, prof.has_run_bytes as f64 / tot * 100.0,
                prof.run_len_bytes, prof.run_len_bytes as f64 / tot * 100.0,
                prof.is_num_bytes, prof.is_num_bytes as f64 / tot * 100.0,
                prof.num_idx_bytes, prof.num_idx_bytes as f64 / tot * 100.0,
                prof.is_end_bytes, prof.is_end_bytes as f64 / tot * 100.0,
            );
        }

        // 1. Реальный Rust-код проекта (~420 КБ)
        let rust_code = include_bytes!("codec.rs");
        profile_dataset("src/codec.rs", rust_code, 2);

        // 2. Синтетический табличный JSON (3 МБ, имитация 12.json) -> проверка LZ_SAMPLE_MARGIN_PCT
        let mut json_tbl = Vec::with_capacity(3 * 1024 * 1024);
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        json_tbl.extend_from_slice(b"[\n");
        let mut row = 0u64;
        while json_tbl.len() < 3 * 1024 * 1024 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let ts = 1_700_000_000u64 + row * 13;
            let price = 100.0 + ((rng & 0xFFFF) as f64) * 0.01;
            let qty = ((rng >> 16) % 500) + 1;
            let uid = (rng >> 32) % 100_000;
            let line = format!(
                "  {{\"id\":{},\"ts\":{},\"uid\":{},\"price\":{:.2},\"qty\":{},\"ok\":true}},\n",
                row, ts, uid, price, qty
            );
            json_tbl.extend_from_slice(line.as_bytes());
            row += 1;
        }
        json_tbl.extend_from_slice(b"{}]\n");
        let t_a = Instant::now();
        let (c_auto, st_auto) = compress_bytes_with_progress(&json_tbl, CompressMode::Auto, 32 * 1024 * 1024, |_, _, _, _| {});
        let dt_a = t_a.elapsed().as_secs_f64() * 1000.0;
        let t_u = Instant::now();
        let (c_ultra, st_ultra) = compress_bytes_with_progress(&json_tbl, CompressMode::Ultra, 32 * 1024 * 1024, |_, _, _, _| {});
        let dt_u = t_u.elapsed().as_secs_f64() * 1000.0;
        println!(
            "\n=== Tabular JSON ({} B): Auto={} B ({:.0}ms, NS:{} LZ:{}) vs Ultra={} B ({:.0}ms, NS:{} LZ:{}) | promising(auto={}, ultra={}) ===",
            json_tbl.len(),
            c_auto.len(), dt_a, st_auto.bwt_ns, st_auto.lz,
            c_ultra.len(), dt_u, st_ultra.bwt_ns, st_ultra.lz,
            lz_dp_candidate_promising(&json_tbl, 1, LZ_SAMPLE_MARGIN_AUTO_PCT, false),
            lz_dp_candidate_promising(&json_tbl, 2, LZ_SAMPLE_MARGIN_ULTRA_PCT, false),
        );
        profile_dataset("tabular_json_3MB", &json_tbl, 2);

        // 3. 16-битное плавное изображение (2 МБ, имитация x-ray): Byte-Shuffle(2) vs Delta16-Planar
        let mut img = Vec::with_capacity(2 * 1024 * 1024);
        let mut val: i32 = 16000;
        for i in 0..(1024 * 1024usize) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = ((rng >> 56) as i8 as i32) / 8;
            let wave = (((i as f64) * 0.005).sin() * 40.0) as i32;
            val = (val + noise + (wave / 16)).clamp(0, 65535);
            img.extend_from_slice(&(val as u16).to_le_bytes());
        }
        let s2 = byte_shuffle_encode(&img, 2);
        let d16 = delta16_planar_encode(&img);
        profile_dataset("xray_sim_2MB (Byte-Shuffle-2)", &s2, 3);
        profile_dataset("xray_sim_2MB (Delta16-ZigZag-Planar)", &d16, 3);

        // 4. Реальный x86-64 PE бинарник (target/release/nscomp.exe): LZ-DualProb vs BCJ-Planar
        if let Ok(exe) = std::fs::read("target/release/nscomp.exe") {
            let t_lz = Instant::now();
            let p_lz = encode_lz_dp_payload_level(&exe, 1);
            let dt_lz = t_lz.elapsed().as_secs_f64() * 1000.0;
            let t_bcj = Instant::now();
            let p_bcj = encode_bcj_planar_bwt_ns_payload(&exe);
            let dt_bcj = t_bcj.elapsed().as_secs_f64() * 1000.0;
            println!(
                "\n=== PE x86-64 target/release/nscomp.exe ({} B) | bcj_promising={} ===\n  LZ-DP(lvl1): {} B ({:.2}%) in {:.0}ms\n  BCJ-Planar:  {} B ({:.2}%) in {:.0}ms",
                exe.len(),
                bcj_planar_candidate_promising(&exe, false, 1, BCJ_SAMPLE_MARGIN_AUTO_PCT),
                p_lz.len(), p_lz.len() as f64 / exe.len() as f64 * 100.0, dt_lz,
                p_bcj.len(), p_bcj.len() as f64 / exe.len() as f64 * 100.0, dt_bcj,
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_enwik8_breakdown() {
        use std::time::Instant;
        let path = r"C:\Users\Alexander\.gemini\antigravity\brain\5881673d-0559-4400-83a0-1577d6f329c8\scratch\bench_tools\enwik8";
        let full = std::fs::read(path).expect("enwik8 not found");
        let blk = &full[..32 * 1024 * 1024];

        let t = Instant::now();
        let _ = precomp_encode(blk);
        println!("precomp_encode(32M): {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let dec_nst = ns_text_sample_decision(blk, false);
        println!("ns_text_sample_decision: {:.1}ms (prefer_only={}, try_both={}, pre_lzp={}, no_pre_lzp={})",
            t.elapsed().as_secs_f64() * 1000.0,
            dec_nst.decision == NsTextDecision::PreferOnly,
            dec_nst.decision == NsTextDecision::TryBoth,
            dec_nst.try_pre_lzp,
            dec_nst.try_no_pre_lzp);

        let t = Instant::now();
        let enc = crate::ns_text::encode_ns_text(blk).unwrap();
        println!("encode_ns_text(32M -> {} B): {:.1}ms", enc.data.len(), t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let (filt, flags, _) = apply_bwt_prefilters(&enc.data);
        println!("apply_bwt_prefilters(ns_text -> {} B, flags={:#x}): {:.1}ms", filt.len(), flags, t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let (bwt, prim, anc) = bwt_encode_anchors(&filt);
        println!("bwt_encode_anchors({} B): {:.1}ms", filt.len(), t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let p2 = encode_bwt_ns_v32_multiray_payload(&bwt, prim, &anc, 2, 2).unwrap();
        println!("encode_bwt_ns_v32_multiray(2R, {} B -> {} B): {:.1}ms", bwt.len(), p2.len(), t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let _ = bwt_decode(&bwt, prim);
        println!("bwt_decode(1T): {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let _ = bwt_decode_anchors(&bwt, prim, &anc);
        println!("bwt_decode_anchors(16seg): {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let (bwt_r, _, _) = bwt_encode_anchors(blk);
        println!("bwt_encode_anchors(raw 32M -> {} B): {:.1}ms", bwt_r.len(), t.elapsed().as_secs_f64() * 1000.0);
    }
}
