//! Движок BWT-NS (v1/v2/v3.1/v3.2/v4 + Multi-Ray), Q20 LogMix/SSE и BCJ-Planar (x86-64 / ARM64).
use crate::bwt::*;
use crate::codec::{undo_bwt_prefilters, NUM_CAP};
use crate::entropy::{AdapProb, DualProb16 as DualProb, RangeDecoder, RangeEncoder, read_varint, write_varint};
use crate::prefilters::*;
use crate::rans::*;
use std::convert::TryInto;

const NUM_CAP_V2: usize = 5;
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
const OP_ALPHABET: usize = TOK_NUM_BASE as usize + NUM_CAP + 1;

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

// --- Режим 1: BWT + RLE-серии + твоя схема numbers/symbols (32-байтная маска + 16-символьный sym_tokens + barrier + LIFO) + rANS ---
#[allow(dead_code)]
pub(crate) fn encode_bwt_ns_payload(bwt: &[u8], primary: u32) -> Vec<u8> {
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
pub(crate) fn encode_bwt_ns_v2_payload(bwt: &[u8], primary: u32) -> Vec<u8> {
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

pub(crate) fn decompress_block_bwt_ns_v2(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, false, false, false)
}

pub(crate) fn decompress_block_bwt_ns_v31(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, true, false, false)
}

pub(crate) fn decompress_block_bwt_ns_v32(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, true, true, false)
}

pub(crate) fn decompress_block_bwt_ns_v4(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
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
    pub(crate) fn stretch(&self, p: u16) -> i32 {
        self.stretch[(p as usize) & 4095] as i32
    }

    #[inline(always)]
    pub(crate) fn squash(&self, x: i32) -> u16 {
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
pub(crate) struct BwtNsBitProfile {
    pub(crate) rank0_bytes: usize,
    pub(crate) rank1_bytes: usize,
    pub(crate) rank2p_bytes: usize,
    pub(crate) has_run_bytes: usize,
    pub(crate) run_len_bytes: usize,
    pub(crate) is_num_bytes: usize,
    pub(crate) num_idx_bytes: usize,
    pub(crate) is_end_bytes: usize,
    pub(crate) total_bytes: usize,
    pub(crate) m_runs: usize,
    pub(crate) sym_events: usize,
    pub(crate) rank0_hits: usize,
    pub(crate) next_fixed_known: usize,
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

/// SOA-таблица активных символов BWT-NS на стеке (0 аллокаций, ~2.8 КиБ в L1-кэше).
/// Инвариант: префикс `0..unseen` содержит только символы с `bar == -1`,
/// суффикс `unseen..len` — только символы с `bar >= 0`; `pos_of[ch]` хранит текущий индекс `ch` (или `u16::MAX`).
struct SymTable {
    c: [u8; 256],
    bar: [i32; 256],
    base: [i32; 256],
    pos_of: [u16; 256],
    len: usize,
    unseen: usize,
    max_bar: i32,
    bars_monotonic: bool,
}

impl SymTable {
    #[inline]
    fn from_mask(mask: &[u8]) -> Self {
        let mut t = Self {
            c: [0u8; 256],
            bar: [-1i32; 256],
            base: [0i32; 256],
            pos_of: [u16::MAX; 256],
            len: 0,
            unseen: 0,
            max_bar: -1,
            bars_monotonic: true,
        };
        for b in 0..256usize {
            if (mask[b >> 3] & (1 << (b & 7))) != 0 {
                t.c[t.len] = b as u8;
                t.pos_of[b] = t.len as u16;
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
        self.pos_of[c as usize] = idx as u16;
        self.len = idx + 1;
        if bar < self.max_bar {
            self.bars_monotonic = false;
        } else {
            self.max_bar = bar;
        }
    }

    #[inline(always)]
    fn remove(&mut self, idx: usize) -> u8 {
        let ch = self.c[idx];
        self.pos_of[ch as usize] = u16::MAX;
        let n = self.len;
        if idx + 1 < n {
            self.c.copy_within(idx + 1..n, idx);
            self.bar.copy_within(idx + 1..n, idx);
            self.base.copy_within(idx + 1..n, idx);
            for k in idx..n - 1 {
                unsafe {
                    let sym = *self.c.get_unchecked(k) as usize;
                    *self.pos_of.get_unchecked_mut(sym) = k as u16;
                }
            }
        }
        self.len = n - 1;
        if idx < self.unseen {
            self.unseen -= 1;
        }
        ch
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_min_base_rev_avx2(bases: &[i32]) -> Option<(i32, usize)> {
    use core::arch::x86_64::*;
    let len = bases.len();
    if len == 0 {
        return None;
    }
    let ptr = bases.as_ptr();
    let mut vmin = _mm256_set1_epi32(i32::MAX);
    let mut i = 0usize;
    while i + 8 <= len {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        vmin = _mm256_min_epi32(vmin, v);
        i += 8;
    }
    let lo128 = _mm256_castsi256_si128(vmin);
    let hi128 = _mm256_extracti128_si256(vmin, 1);
    let m128 = _mm_min_epi32(lo128, hi128);
    let m64 = _mm_min_epi32(m128, _mm_shuffle_epi32(m128, 0x4E));
    let m32 = _mm_min_epi32(m64, _mm_shuffle_epi32(m64, 0xB1));
    let mut mv = _mm_cvtsi128_si32(m32);
    while i < len {
        let v = *ptr.add(i);
        if v < mv {
            mv = v;
        }
        i += 1;
    }
    if mv == i32::MAX {
        return None;
    }
    let mut j = len;
    let rem = len & 7;
    if rem != 0 {
        let start = len - rem;
        while j > start {
            j -= 1;
            if *ptr.add(j) == mv {
                return Some((mv, j));
            }
        }
    }
    let v_mv = _mm256_set1_epi32(mv);
    while j >= 8 {
        j -= 8;
        let v = _mm256_loadu_si256(ptr.add(j) as *const __m256i);
        let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi32(v, v_mv)) as u32;
        if mask != 0 {
            let lane = (31 - mask.leading_zeros()) >> 2;
            return Some((mv, j + lane as usize));
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_lt_i32_avx2(bases: &[i32], threshold: i32) -> usize {
    use core::arch::x86_64::*;
    let len = bases.len();
    let ptr = bases.as_ptr();
    let v_thr = _mm256_set1_epi32(threshold);
    let mut vacc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 8 <= len {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let cmp = _mm256_cmpgt_epi32(v_thr, v); // -1 where v < threshold
        vacc = _mm256_sub_epi32(vacc, cmp);
        i += 8;
    }
    let lo128 = _mm256_castsi256_si128(vacc);
    let hi128 = _mm256_extracti128_si256(vacc, 1);
    let s128 = _mm_add_epi32(lo128, hi128);
    let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
    let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0xB1));
    let mut cnt = _mm_cvtsi128_si32(s32) as usize;
    while i < len {
        cnt += (*ptr.add(i) < threshold) as usize;
        i += 1;
    }
    cnt
}

#[inline(always)]
fn find_min_base_rev(bases: &[i32], use_avx2: bool) -> Option<(i32, usize)> {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && bases.len() >= 16 {
        return unsafe { find_min_base_rev_avx2(bases) };
    }
    let _ = use_avx2;
    let mut mv = i32::MAX;
    let mut best_off = 0usize;
    let mut k = bases.len();
    while k > 0 {
        k -= 1;
        let v = unsafe { *bases.get_unchecked(k) };
        if v < mv {
            mv = v;
            best_off = k;
        }
    }
    if mv == i32::MAX { None } else { Some((mv, best_off)) }
}

#[inline(always)]
fn count_lt_i32(bases: &[i32], threshold: i32, use_avx2: bool) -> usize {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && bases.len() >= 16 {
        return unsafe { count_lt_i32_avx2(bases, threshold) };
    }
    let _ = use_avx2;
    let mut cnt = 0usize;
    for &v in bases {
        cnt += (v < threshold) as usize;
    }
    cnt
}

#[inline(always)]
fn collect_boosted_indices(
    pos_of: &[u16; 256],
    unseen: usize,
    elig_end: usize,
    pos: usize,
    la: [u8; 2],
    la2: [u8; 2],
    lb_opt: Option<[u8; 2]>,
    out: &mut [usize; 6],
) -> usize {
    if pos == 0 {
        return 0;
    }
    let mut n = 0usize;
    let mut add = |b: u8| {
        let idx = unsafe { *pos_of.get_unchecked(b as usize) } as usize;
        if idx >= unseen && idx < elig_end {
            for k in 0..n {
                if out[k] == idx {
                    return;
                }
            }
            out[n] = idx;
            n += 1;
        }
    };
    add(la[0]);
    add(la[1]);
    if pos > 1 {
        add(la2[0]);
        add(la2[1]);
    }
    if let Some(lb) = lb_opt {
        add(lb[0]);
        add(lb[1]);
    }
    n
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
pub(crate) fn encode_bwt_ns_v3_payload(bwt: &[u8], primary: u32, num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<DualProb, false, false, false>(bwt, primary, &[], num_cap)
}

pub(crate) fn encode_bwt_ns_v31_payload(bwt: &[u8], primary: u32, num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<DualProb, true, false, false>(bwt, primary, &[], num_cap)
}

pub(crate) fn encode_bwt_ns_v32_payload(bwt: &[u8], primary: u32, anchors: &[u32], num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<AdapProb, true, true, false>(bwt, primary, anchors, num_cap)
}

pub(crate) fn encode_bwt_ns_v4_payload(bwt: &[u8], primary: u32, anchors: &[u32], num_cap: usize) -> Vec<u8> {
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

pub(crate) fn encode_bwt_ns_v3_stream_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool, const V4: bool, const PROFILE: bool>(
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
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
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
            let sym_len = symbols.len;
            let unseen = symbols.unseen;
            let has_pos2 = pos > 1;
            let mut el_len = 0usize;
            let mut target_sym_idx = 0usize;
            let mut target_key = 0u64;
            let mut found_target = false;
            let mut min_key = u64::MAX;
            let mut top_ch = 0u8;
            let seen_el_len: usize;
            let mut unseen_rank = 0usize;
            let mut fast_rank: Option<usize> = None;

            if symbols.bars_monotonic {
                let mut elig_end = sym_len;
                while elig_end > unseen && symbols.bar[elig_end - 1] >= pos_i32 {
                    elig_end -= 1;
                }
                seen_el_len = elig_end - unseen;
                el_len = seen_el_len + unseen;

                let t_idx = symbols.pos_of[ch as usize] as usize;
                debug_assert!(t_idx < elig_end);
                target_sym_idx = t_idx;

                if seen_el_len == 0 {
                    if unseen > 0 {
                        min_key = (1_000_000_000u64 << 10) | (3u64 << 8);
                        top_ch = symbols.c[unseen - 1];
                        unseen_rank = unseen - 1 - t_idx;
                    }
                } else {
                    let mut boost_idx = [0usize; 6];
                    let n_boost = collect_boosted_indices(
                        &symbols.pos_of,
                        unseen,
                        elig_end,
                        pos,
                        la,
                        la2,
                        if V32 { lb_opt } else { None },
                        &mut boost_idx,
                    );
                    let mut boost_saved = [(0usize, 0i32, 0u64); 6];
                    for k in 0..n_boost {
                        let idx = boost_idx[k];
                        let old_base = symbols.base[idx];
                        let c = symbols.c[idx];
                        let sc0 = (pos_i32 + old_base) as u64;
                        let (sc, src) = apply_smask_boost::<V32>(c, sc0, has_pos2, la, la2, lb_opt);
                        let el_i = elig_end - 1 - idx;
                        let key = (sc << 10) | ((3 - src) << 8) | (el_i as u64);
                        boost_saved[k] = (idx, old_base, key);
                        if key < min_key {
                            min_key = key;
                            top_ch = c;
                        }
                        if idx == t_idx {
                            target_key = key;
                            found_target = true;
                        }
                        symbols.base[idx] = i32::MAX;
                    }
                    if t_idx >= unseen && !found_target {
                        let sc0 = (pos_i32 + symbols.base[t_idx]) as u64;
                        let el_i = elig_end - 1 - t_idx;
                        target_key = (sc0 << 10) | (3u64 << 8) | (el_i as u64);
                        found_target = true;
                    } else if t_idx < unseen {
                        unseen_rank = seen_el_len + (unseen - 1 - t_idx);
                    }
                    if let Some((mv, off)) = find_min_base_rev(&symbols.base[unseen..elig_end], use_avx2) {
                        let idx = unseen + off;
                        let sc0 = (pos_i32 + mv) as u64;
                        let el_i = elig_end - 1 - idx;
                        let key = (sc0 << 10) | (3u64 << 8) | (el_i as u64);
                        if key < min_key {
                            min_key = key;
                            top_ch = symbols.c[idx];
                        }
                    }
                    if el_len > 1 && found_target && target_key != min_key {
                        let t_sc = (target_key >> 10) as i64;
                        let t_src_inv = (target_key >> 8) & 3;
                        let t_el = (target_key & 255) as usize;
                        let t_base = (t_sc - pos_i32 as i64) as i32;
                        let bases_sl = &symbols.base[unseen..elig_end];
                        let mut r = count_lt_i32(bases_sl, t_base, use_avx2);
                        if t_src_inv == 3 {
                            let start_tie = seen_el_len - t_el;
                            for &v in &bases_sl[start_tie..] {
                                r += (v == t_base) as usize;
                            }
                        }
                        for k in 0..n_boost {
                            r += (boost_saved[k].2 < target_key) as usize;
                        }
                        fast_rank = Some(r);
                    }
                    for k in 0..n_boost {
                        symbols.base[boost_saved[k].0] = boost_saved[k].1;
                    }
                }
            } else {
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
                seen_el_len = el_len;
                el_len = seen_el_len + unseen;
                if seen_el_len == 0 && unseen > 0 {
                    min_key = (1_000_000_000u64 << 10) | (3u64 << 8);
                    top_ch = symbols.c[unseen - 1];
                }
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
            }

            if el_len > 1 {
                let rank = if !found_target {
                    unseen_rank
                } else if target_key == min_key {
                    0
                } else if let Some(r) = fast_rank {
                    r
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
pub(crate) fn encode_bwt_ns_v31_multiray_payload(
    bwt: &[u8],
    primary: u32,
    num_cap: usize,
    num_rays: usize,
) -> Option<Vec<u8>> {
    encode_bwt_ns_v3_multiray_payload_impl::<DualProb, true, false, false>(bwt, primary, &[], num_cap, num_rays)
}

#[allow(dead_code)]
pub(crate) fn encode_bwt_ns_v32_multiray_payload(
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_cap: usize,
    num_rays: usize,
) -> Option<Vec<u8>> {
    encode_bwt_ns_v3_multiray_payload_impl::<AdapProb, true, true, false>(bwt, primary, anchors, num_cap, num_rays)
}

pub(crate) fn encode_bwt_ns_v4_multiray_payload(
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

pub(crate) fn decompress_block_bwt_ns_v31_multiray(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_v3_multiray_impl::<DualProb, true, false, false>(data, pos, orig_n)
}

pub(crate) fn decompress_block_bwt_ns_v32_multiray(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_v3_multiray_impl::<AdapProb, true, true, false>(data, pos, orig_n)
}

pub(crate) fn decompress_block_bwt_ns_v4_multiray(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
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

pub(crate) fn decode_bwt_ns_v3_stream_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool, const V4: bool>(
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
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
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
            let sym_len = symbols.len;
            let unseen = symbols.unseen;
            let has_pos2 = cur_pos > 1;
            let mut min_item = u64::MAX;
            let mut min_item1 = u64::MAX;
            let seen_el_len: usize;
            let el_len: usize;
            let mut fast_elig_end = 0usize;
            let mut fast_n_boost = 0usize;
            let mut fast_boost_saved = [(0usize, 0i32, 0u64); 6];
            let mut fast_top0_boost: Option<usize> = None;
            let mut fast_nb0: Option<(u64, usize, i32)> = None;
            let fast_path_used = symbols.bars_monotonic;

            if fast_path_used {
                let mut elig_end = sym_len;
                while elig_end > unseen && symbols.bar[elig_end - 1] >= pos_i32 {
                    elig_end -= 1;
                }
                fast_elig_end = elig_end;
                seen_el_len = elig_end - unseen;
                el_len = seen_el_len + unseen;
                if seen_el_len > 0 {
                    let mut boost_idx = [0usize; 6];
                    let n_boost = collect_boosted_indices(
                        &symbols.pos_of,
                        unseen,
                        elig_end,
                        cur_pos,
                        la,
                        la2,
                        if V32 { lb_opt } else { None },
                        &mut boost_idx,
                    );
                    fast_n_boost = n_boost;
                    for k in 0..n_boost {
                        let idx = boost_idx[k];
                        let old_base = symbols.base[idx];
                        let c = symbols.c[idx];
                        let sc0 = (pos_i32 + old_base) as u64;
                        let (sc, src) = apply_smask_boost::<V32>(c, sc0, has_pos2, la, la2, lb_opt);
                        let el_i = elig_end - 1 - idx;
                        let it = (sc << 18) | ((3 - src) << 16) | ((el_i as u64) << 8) | (idx as u64);
                        fast_boost_saved[k] = (idx, old_base, it);
                        if it < min_item {
                            min_item = it;
                            fast_top0_boost = Some(k);
                        }
                        symbols.base[idx] = i32::MAX;
                    }
                    if let Some((mv0, off0)) = find_min_base_rev(&symbols.base[unseen..elig_end], use_avx2) {
                        let idx0 = unseen + off0;
                        let sc0 = (pos_i32 + mv0) as u64;
                        let el_i0 = elig_end - 1 - idx0;
                        let it0 = (sc0 << 18) | (3u64 << 16) | ((el_i0 as u64) << 8) | (idx0 as u64);
                        fast_nb0 = Some((it0, idx0, mv0));
                        if it0 < min_item {
                            min_item = it0;
                            fast_top0_boost = None;
                        }
                    }
                }
            } else {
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
                let mut el_c = 0usize;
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
                        let it = (sc << 18) | ((3 - src) << 16) | ((el_c as u64) << 8) | (i as u64);
                        items[el_c & 255] = it;
                        if it < min_item1 {
                            if it < min_item {
                                min_item1 = min_item;
                                min_item = it;
                            } else {
                                min_item1 = it;
                            }
                        }
                        el_c += 1;
                    }
                }
                seen_el_len = el_c;
                el_len = seen_el_len + unseen;
            }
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
                if fast_path_used {
                    for k in 0..fast_n_boost {
                        symbols.base[fast_boost_saved[k].0] = fast_boost_saved[k].1;
                    }
                }
                if seen_el_len == 1 {
                    (min_item & 0xFF) as usize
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
                    if fast_path_used {
                        for k in 0..fast_n_boost {
                            symbols.base[fast_boost_saved[k].0] = fast_boost_saved[k].1;
                        }
                    }
                    unseen - 1 - (rank - seen_el_len)
                } else if fast_path_used {
                    let chosen_item = if rank == 0 {
                        min_item
                    } else if rank <= 7 {
                        let mut boost_used = 0u8;
                        let mut masked_nb = [(0usize, 0i32); 8];
                        let mut n_masked = 0usize;
                        let mut cur_nb = fast_nb0;
                        if let Some(bk) = fast_top0_boost {
                            boost_used |= 1u8 << bk;
                        } else if let Some((_, idx0, mv0)) = cur_nb {
                            masked_nb[0] = (idx0, mv0);
                            n_masked = 1;
                            symbols.base[idx0] = i32::MAX;
                            cur_nb = None;
                        }
                        let mut res_item = min_item;
                        for step in 1..=rank {
                            if cur_nb.is_none() {
                                if let Some((mv, off)) = find_min_base_rev(&symbols.base[unseen..fast_elig_end], use_avx2) {
                                    let idx = unseen + off;
                                    let el_i = fast_elig_end - 1 - idx;
                                    let it = (((pos_i32 + mv) as u64) << 18) | (3u64 << 16) | ((el_i as u64) << 8) | (idx as u64);
                                    cur_nb = Some((it, idx, mv));
                                }
                            }
                            let mut best_b_item = u64::MAX;
                            let mut best_b_k = 0usize;
                            for k in 0..fast_n_boost {
                                if (boost_used & (1u8 << k)) == 0 && fast_boost_saved[k].2 < best_b_item {
                                    best_b_item = fast_boost_saved[k].2;
                                    best_b_k = k;
                                }
                            }
                            let nb_it = cur_nb.map_or(u64::MAX, |x| x.0);
                            if best_b_item < nb_it {
                                if step == rank {
                                    res_item = best_b_item;
                                    break;
                                }
                                boost_used |= 1u8 << best_b_k;
                            } else {
                                let (it, idx, mv) = cur_nb.unwrap();
                                if step == rank {
                                    res_item = it;
                                    break;
                                }
                                masked_nb[n_masked] = (idx, mv);
                                n_masked += 1;
                                symbols.base[idx] = i32::MAX;
                                cur_nb = None;
                            }
                        }
                        for k in 0..n_masked {
                            symbols.base[masked_nb[k].0] = masked_nb[k].1;
                        }
                        res_item
                    } else {
                        for k in 0..fast_n_boost {
                            symbols.base[fast_boost_saved[k].0] = fast_boost_saved[k].1;
                        }
                        let bases_sl = &symbols.base[unseen..fast_elig_end];
                        for off in 0..seen_el_len {
                            let idx = unseen + off;
                            let el_i = seen_el_len - 1 - off;
                            let sc0 = (pos_i32 + unsafe { *bases_sl.get_unchecked(off) }) as u64;
                            unsafe {
                                *items.get_unchecked_mut(el_i) =
                                    (sc0 << 18) | (3u64 << 16) | ((el_i as u64) << 8) | (idx as u64);
                            }
                        }
                        for k in 0..fast_n_boost {
                            let (idx, _, b_item) = fast_boost_saved[k];
                            let el_i = fast_elig_end - 1 - idx;
                            unsafe { *items.get_unchecked_mut(el_i) = b_item; }
                        }
                        let (_, nth, _) = items[..seen_el_len].select_nth_unstable(rank);
                        *nth
                    };
                    if rank <= 7 {
                        for k in 0..fast_n_boost {
                            symbols.base[fast_boost_saved[k].0] = fast_boost_saved[k].1;
                        }
                    }
                    (chosen_item & 0xFF) as usize
                } else {
                    let chosen_item = match rank {
                        0 => min_item,
                        1 => min_item1,
                        2 => {
                            let mut m0 = u64::MAX;
                            let mut m1 = u64::MAX;
                            let mut m2 = u64::MAX;
                            for j in 0..seen_el_len {
                                let v = unsafe { *items.get_unchecked(j) };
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

pub(crate) fn decode_substream_bwt_ns(data: &[u8], pos: &mut usize, max_n: usize) -> Result<Vec<u8>, String> {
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

pub(crate) fn encode_bcj_planar_bwt_ns_payload(data: &[u8]) -> Vec<u8> {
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

pub(crate) fn decompress_block_bcj_planar(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    let main_stm = decode_substream_bwt_ns(data, pos, orig_n)?;
    let call_p = decode_substream_bwt_ns(data, pos, orig_n)?;
    let jump_p = decode_substream_bwt_ns(data, pos, orig_n)?;
    let data_p = decode_substream_bwt_ns(data, pos, orig_n)?;
    bcj_planar_decode(&main_stm, &call_p, &jump_p, &data_p, orig_n)
}

// --- Режим 6 (NS12 v0.19): ARM64 (AArch64) BCJ-Planar (BL + B + ADRP -> 4 плоскости -> BWT-NS v2) ---
pub(crate) fn arm64_should_apply(data: &[u8]) -> bool {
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

pub(crate) fn encode_arm64_bcj_planar_payload(data: &[u8]) -> Vec<u8> {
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

pub(crate) fn decompress_block_arm64_bcj_planar(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    let p3 = decode_substream_bwt_ns(data, pos, orig_n)?;
    let p2 = decode_substream_bwt_ns(data, pos, orig_n)?;
    let p1 = decode_substream_bwt_ns(data, pos, orig_n)?;
    let p0 = decode_substream_bwt_ns(data, pos, orig_n)?;
    arm64_bcj_planar_decode(&p3, &p2, &p1, &p0, orig_n)
}


pub(crate) fn decompress_block_bwt_ns_v1(data: &[u8], pos: &mut usize, n: usize) -> Result<Vec<u8>, String> {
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

