//! Режим 4 (NS12): LZ-DualProb с BT4 бинарным деревом поиска, DP GetOptimum, Q20 LogMix2 + SSE.

use crate::bwt_ns::LogLut;
use crate::codec::{is_cancelled, log_lut, BwtNsModel, BwtNsV3Model, LogMix2, SseRow, CANCEL_CHECK_INTERVAL};
use crate::entropy::{DualProb16 as DualProb, RangeDecoder, RangeEncoder, read_varint, write_varint};
use crate::prefilters::{e8e9_should_apply, stride_delta_entropy, x64_filter_pass};

// --- Режим 4 (NS12 v0.14): LZ-DualProb (rep0..rep3 + pos&3 + match_byte + align_probs + lazy) ---
const LZ_MAX_LEN: usize = 273;
const LZ_HASH3_BITS: usize = 18;
const LZ_HASH3_SIZE: usize = 1 << LZ_HASH3_BITS;
const LZ_HASH4_BITS: usize = 22;
const LZ_HASH4_SIZE: usize = 1 << LZ_HASH4_BITS;
const LZ_HASH8_BITS: usize = 21;
const LZ_HASH8_SIZE: usize = 1 << LZ_HASH8_BITS;

#[inline(always)]
fn lz_hash3_shift(data: &[u8], i: usize, shift: u32) -> usize {
    debug_assert!(i + 3 <= data.len());
    let v = unsafe {
        (*data.get_unchecked(i) as u32)
            | ((*data.get_unchecked(i + 1) as u32) << 8)
            | ((*data.get_unchecked(i + 2) as u32) << 16)
    };
    (v.wrapping_mul(0x9E37_79B1) >> shift) as usize
}

#[inline(always)]
fn lz_hash4_shift(data: &[u8], i: usize, shift: u32) -> usize {
    debug_assert!(i + 4 <= data.len());
    let v = unsafe { data.as_ptr().add(i).cast::<u32>().read_unaligned() };
    (v.wrapping_mul(0x9E37_79B1) >> shift) as usize
}

#[inline(always)]
fn lz_hash3(data: &[u8], i: usize) -> usize {
    lz_hash3_shift(data, i, (32 - LZ_HASH3_BITS) as u32)
}

#[inline(always)]
fn lz_hash4(data: &[u8], i: usize) -> usize {
    lz_hash4_shift(data, i, (32 - LZ_HASH4_BITS) as u32)
}

#[inline(always)]
fn lz_hash8(data: &[u8], i: usize) -> usize {
    debug_assert!(i + 8 <= data.len());
    let v = unsafe { data.as_ptr().add(i).cast::<u64>().read_unaligned().to_le() };
    (v.wrapping_mul(0x9E37_79B1_85EB_CA87) >> (64 - LZ_HASH8_BITS)) as usize
}

#[inline]
fn lz_dist_slot(d: usize) -> usize {
    if d < 4 {
        d
    } else {
        let b = (31 - (d as u32).leading_zeros()) as usize;
        (b << 1) + ((d >> (b - 1)) & 1)
    }
}

#[inline]
fn lz_state_lit(s: usize) -> usize {
    if s < 4 { 0 } else if s < 10 { s - 3 } else { s - 6 }
}
#[inline]
fn lz_state_match(s: usize) -> usize {
    if s < 7 { 7 } else { 10 }
}
#[inline]
fn lz_state_rep(s: usize) -> usize {
    if s < 7 { 8 } else { 11 }
}
#[inline]
fn lz_state_short_rep(s: usize) -> usize {
    if s < 7 { 9 } else { 11 }
}

struct LzLenCoder {
    choice: DualProb,
    choice2: DualProb,
    low: Vec<[DualProb; 8]>,
    mid: Vec<[DualProb; 8]>,
    high: [DualProb; 256],
}

impl LzLenCoder {
    fn new(num_pos_states: usize) -> Self {
        Self {
            choice: DualProb::new(2048),
            choice2: DualProb::new(2048),
            low: vec![[DualProb::new(2048); 8]; num_pos_states],
            mid: vec![[DualProb::new(2048); 8]; num_pos_states],
            high: [DualProb::new(2048); 256],
        }
    }

    #[inline]
    fn enc_tree(rc: &mut RangeEncoder, probs: &mut [DualProb], nbits: usize, val: usize) {
        let mut sym = 1usize;
        for i in (0..nbits).rev() {
            let bit = ((val >> i) & 1) != 0;
            BwtNsModel::enc_bit(rc, &mut probs[sym], bit);
            sym = (sym << 1) | (bit as usize);
        }
    }

    #[inline]
    fn dec_tree(rc: &mut RangeDecoder, probs: &mut [DualProb], nbits: usize) -> usize {
        let mut sym = 1usize;
        for _ in 0..nbits {
            let bit = BwtNsModel::dec_bit(rc, &mut probs[sym]);
            sym = (sym << 1) | (bit as usize);
        }
        sym - (1usize << nbits)
    }

    fn encode(&mut self, rc: &mut RangeEncoder, len: usize, pos_state: usize) {
        let l = len - 2;
        if l < 8 {
            BwtNsModel::enc_bit(rc, &mut self.choice, false);
            Self::enc_tree(rc, &mut self.low[pos_state], 3, l);
        } else {
            BwtNsModel::enc_bit(rc, &mut self.choice, true);
            if l < 16 {
                BwtNsModel::enc_bit(rc, &mut self.choice2, false);
                Self::enc_tree(rc, &mut self.mid[pos_state], 3, l - 8);
            } else {
                BwtNsModel::enc_bit(rc, &mut self.choice2, true);
                Self::enc_tree(rc, &mut self.high, 8, l - 16);
            }
        }
    }

    fn decode(&mut self, rc: &mut RangeDecoder, pos_state: usize) -> usize {
        if !BwtNsModel::dec_bit(rc, &mut self.choice) {
            2 + Self::dec_tree(rc, &mut self.low[pos_state], 3)
        } else if !BwtNsModel::dec_bit(rc, &mut self.choice2) {
            10 + Self::dec_tree(rc, &mut self.mid[pos_state], 3)
        } else {
            18 + Self::dec_tree(rc, &mut self.high, 8)
        }
    }

    #[allow(dead_code)]
    #[inline]
    fn tree_price(pt: &LzPriceTable, probs: &[DualProb], nbits: usize, val: usize) -> u32 {
        let mut sym = 1usize;
        let mut pr = 0u32;
        for i in (0..nbits).rev() {
            let bit = ((val >> i) & 1) != 0;
            pr += pt.bit_price(&probs[sym], bit);
            sym = (sym << 1) | (bit as usize);
        }
        pr
    }

    #[allow(dead_code)]
    #[inline]
    fn price(&self, pt: &LzPriceTable, len: usize, pos_state: usize) -> u32 {
        let l = len - 2;
        if l < 8 {
            pt.bit_price(&self.choice, false) + Self::tree_price(pt, &self.low[pos_state], 3, l)
        } else if l < 16 {
            pt.bit_price(&self.choice, true)
                + pt.bit_price(&self.choice2, false)
                + Self::tree_price(pt, &self.mid[pos_state], 3, l - 8)
        } else {
            pt.bit_price(&self.choice, true)
                + pt.bit_price(&self.choice2, true)
                + Self::tree_price(pt, &self.high, 8, l - 16)
        }
    }
}

struct LzPriceTable {
    prob_price: [u16; 4096], // 1 бит = 64 единицы цены (6 дробных бит, max ~768 -> помещается в u16 = 8 КиБ в L1)
}

impl LzPriceTable {
    fn new() -> Self {
        let mut t = [0u16; 4096];
        for p in 1..4096usize {
            let bits = -((p as f64) / 4096.0).log2();
            t[p] = (bits * 64.0).round() as u16;
        }
        t[0] = t[1];
        Self { prob_price: t }
    }

    #[inline(always)]
    fn bit_price(&self, dp: &DualProb, bit: bool) -> u32 {
        let p = dp.prob() as usize;
        unsafe { *self.prob_price.get_unchecked(if bit { p } else { 4096 - p }) as u32 }
    }

    #[inline(always)]
    fn prob_bit_price(&self, p: u16, bit: bool) -> u32 {
        let p = p as usize;
        unsafe { *self.prob_price.get_unchecked(if bit { p } else { 4096 - p }) as u32 }
    }
}

struct LzLenPriceCache {
    low_mid: Vec<[u32; 18]>,
    high: [u32; 256],
    high_base: u32,
    cnt_ps: [u16; 16],
    cnt_high: u16,
    refresh_period: u16,
}

impl LzLenPriceCache {
    fn new(lc: &LzLenCoder, pt: &LzPriceTable, pos_states: usize, refresh_period: u16) -> Self {
        let mut c = Self {
            low_mid: vec![[0u32; 18]; pos_states],
            high: [0u32; 256],
            high_base: 0,
            cnt_ps: [0u16; 16],
            cnt_high: 0,
            refresh_period,
        };
        for ps in 0..pos_states {
            c.update_ps(lc, pt, ps);
        }
        c.update_high(lc, pt);
        c
    }

    fn update_ps(&mut self, lc: &LzLenCoder, pt: &LzPriceTable, ps: usize) {
        let c0 = pt.bit_price(&lc.choice, false);
        let c1 = pt.bit_price(&lc.choice, true);
        let c10 = c1 + pt.bit_price(&lc.choice2, false);
        self.high_base = c1 + pt.bit_price(&lc.choice2, true);
        let dst = &mut self.low_mid[ps];
        let lp = &lc.low[ps];
        let l0 = c0 + pt.bit_price(&lp[1], false);
        let l1 = c0 + pt.bit_price(&lp[1], true);
        let l00 = l0 + pt.bit_price(&lp[2], false);
        let l01 = l0 + pt.bit_price(&lp[2], true);
        let l10 = l1 + pt.bit_price(&lp[3], false);
        let l11 = l1 + pt.bit_price(&lp[3], true);
        dst[2] = l00 + pt.bit_price(&lp[4], false);
        dst[3] = l00 + pt.bit_price(&lp[4], true);
        dst[4] = l01 + pt.bit_price(&lp[5], false);
        dst[5] = l01 + pt.bit_price(&lp[5], true);
        dst[6] = l10 + pt.bit_price(&lp[6], false);
        dst[7] = l10 + pt.bit_price(&lp[6], true);
        dst[8] = l11 + pt.bit_price(&lp[7], false);
        dst[9] = l11 + pt.bit_price(&lp[7], true);

        let mp = &lc.mid[ps];
        let m0 = c10 + pt.bit_price(&mp[1], false);
        let m1 = c10 + pt.bit_price(&mp[1], true);
        let m00 = m0 + pt.bit_price(&mp[2], false);
        let m01 = m0 + pt.bit_price(&mp[2], true);
        let m10 = m1 + pt.bit_price(&mp[3], false);
        let m11 = m1 + pt.bit_price(&mp[3], true);
        dst[10] = m00 + pt.bit_price(&mp[4], false);
        dst[11] = m00 + pt.bit_price(&mp[4], true);
        dst[12] = m01 + pt.bit_price(&mp[5], false);
        dst[13] = m01 + pt.bit_price(&mp[5], true);
        dst[14] = m10 + pt.bit_price(&mp[6], false);
        dst[15] = m10 + pt.bit_price(&mp[6], true);
        dst[16] = m11 + pt.bit_price(&mp[7], false);
        dst[17] = m11 + pt.bit_price(&mp[7], true);
    }

    fn update_high(&mut self, lc: &LzLenCoder, pt: &LzPriceTable) {
        let mut node_p = [0u32; 256];
        for i in 1..128usize {
            let base = node_p[i];
            node_p[i * 2] = base + pt.bit_price(&lc.high[i], false);
            node_p[i * 2 + 1] = base + pt.bit_price(&lc.high[i], true);
        }
        for i in 0..128usize {
            let base = node_p[128 + i];
            self.high[i * 2] = base + pt.bit_price(&lc.high[128 + i], false);
            self.high[i * 2 + 1] = base + pt.bit_price(&lc.high[128 + i], true);
        }
    }

    #[inline(always)]
    fn note_encode(&mut self, lc: &LzLenCoder, pt: &LzPriceTable, len: usize, ps: usize) {
        self.cnt_ps[ps] += 1;
        if self.cnt_ps[ps] >= self.refresh_period {
            self.cnt_ps[ps] = 0;
            self.update_ps(lc, pt, ps);
        }
        if len >= 18 {
            self.cnt_high += 1;
            if self.cnt_high >= self.refresh_period {
                self.cnt_high = 0;
                self.update_high(lc, pt);
            }
        }
    }

    #[inline(always)]
    fn price(&self, len: usize, ps: usize) -> u32 {
        debug_assert!((2..=LZ_MAX_LEN).contains(&len) && ps < self.low_mid.len());
        if len < 18 {
            unsafe { *self.low_mid.get_unchecked(ps).get_unchecked(len) }
        } else {
            self.high_base + unsafe { *self.high.get_unchecked(len - 18) }
        }
    }
}

struct LzDistPriceCache {
    pos_slot_price: [[u32; 64]; 4],
    dist_price_128: [[u32; 128]; 4],
    align_price: [u32; 16],
    cnt_dist: u16,
    cnt_align: u16,
    dist_period: u16,
}

impl LzDistPriceCache {
    fn new(model: &LzDpModel, pt: &LzPriceTable, dist_period: u16) -> Self {
        let mut c = Self {
            pos_slot_price: [[0u32; 64]; 4],
            dist_price_128: [[0u32; 128]; 4],
            align_price: [0u32; 16],
            cnt_dist: 0,
            cnt_align: 0,
            dist_period,
        };
        c.update_dist(model, pt);
        c.update_align(model, pt);
        c
    }

    fn update_dist(&mut self, model: &LzDpModel, pt: &LzPriceTable) {
        for ls in 0..4usize {
            let mut node_p = [0u32; 64];
            let ps_arr = &model.pos_slot[ls];
            for i in 1..32usize {
                let base = node_p[i];
                node_p[i * 2] = base + pt.bit_price(&ps_arr[i], false);
                node_p[i * 2 + 1] = base + pt.bit_price(&ps_arr[i], true);
            }
            for i in 0..32usize {
                let base = node_p[32 + i];
                self.pos_slot_price[ls][i * 2] = base + pt.bit_price(&ps_arr[32 + i], false);
                self.pos_slot_price[ls][i * 2 + 1] = base + pt.bit_price(&ps_arr[32 + i], true);
            }
            for d in 0..4usize {
                self.dist_price_128[ls][d] = self.pos_slot_price[ls][d];
            }
        }
        for slot in 4..14usize {
            let extra_bits = (slot >> 1) - 1;
            let base = (2 | (slot & 1)) << extra_bits;
            let count = 1usize << extra_bits;
            let spec = &model.spec_pos[slot - 4];
            for rem in 0..count {
                let rp = LzDpModel::rev_tree_price(pt, spec, extra_bits, rem);
                let d = base + rem;
                self.dist_price_128[0][d] = self.pos_slot_price[0][slot] + rp;
                self.dist_price_128[1][d] = self.pos_slot_price[1][slot] + rp;
                self.dist_price_128[2][d] = self.pos_slot_price[2][slot] + rp;
                self.dist_price_128[3][d] = self.pos_slot_price[3][slot] + rp;
            }
        }
    }

    fn update_align(&mut self, model: &LzDpModel, pt: &LzPriceTable) {
        for rem in 0..16usize {
            self.align_price[rem] = LzDpModel::rev_tree_price(pt, &model.align_probs, 4, rem);
        }
    }

    #[inline(always)]
    fn note_encode(&mut self, model: &LzDpModel, pt: &LzPriceTable, dist: usize) {
        self.cnt_dist += 1;
        if self.cnt_dist >= self.dist_period {
            self.cnt_dist = 0;
            self.update_dist(model, pt);
        }
        if dist > 128 {
            self.cnt_align += 1;
            if self.cnt_align >= 16 {
                self.cnt_align = 0;
                self.update_align(model, pt);
            }
        }
    }

    #[inline(always)]
    fn price_ls(&self, dist: usize, len_state: usize) -> u32 {
        let d = dist - 1;
        if d < 128 {
            unsafe { *self.dist_price_128.get_unchecked(len_state).get_unchecked(d) }
        } else {
            let slot = lz_dist_slot(d);
            let extra_bits = (slot >> 1) - 1;
            unsafe {
                *self.pos_slot_price.get_unchecked(len_state).get_unchecked(slot)
                    + (((extra_bits - 4) as u32) << 6)
                    + *self.align_price.get_unchecked(d & 15)
            }
        }
    }
}

struct LzDpModel {
    lut: &'static LogLut,
    pos_states: usize,
    use_q20_sse: bool,
    is_match: Vec<DualProb>,     // state(12) * pos_states (4 или 16)
    is_rep: [DualProb; 12],
    is_rep0: [DualProb; 12],
    is_rep0_long: Vec<DualProb>, // state(12) * pos_states
    is_rep1: [DualProb; 12],
    is_rep2: [DualProb; 12],
    lit_probs: Vec<[DualProb; 0x300]>, // 16 контекстов (lp=2, lc=2): ((pos & 3) << 2) | (prev_byte >> 6)
    match_len: LzLenCoder,
    rep_len: LzLenCoder,
    pos_slot: [[DualProb; 64]; 4],
    spec_pos: [[DualProb; 32]; 10], // слоты 4..13 (1..5 доп. бит, LSB-first)
    align_probs: [DualProb; 16],    // младшие 4 бита для слотов >= 14 (LSB-first)

    // v0.28.0: Q20 LogMix2 + 17-pt SSE (включается при lz_flags & 4 != 0)
    fast_price: bool,
    lit_prev: Vec<[DualProb; 256]>, // 256 контекстов (Order-1 по полному prev_byte)
    is_match_prev: [DualProb; 64],  // prev_byte >> 2
    mix_is_match: [LogMix2; 12],
    mix_lit2: [LogMix2; 16],
    sse_is_match: [SseRow; 12],
    sse_is_rep: [SseRow; 4],
    sse_is_rep0: [SseRow; 4],
    sse_is_rep0_long: [SseRow; 4],
    sse_lit: [SseRow; 16],
    sse_pos_slot: [SseRow; 4],
}

impl LzDpModel {
    fn new(pos_states: usize, use_q20_sse: bool) -> Self {
        let lut = log_lut();
        Self {
            lut,
            pos_states,
            use_q20_sse,
            is_match: vec![DualProb::new(1024); 12 * pos_states],
            is_rep: [DualProb::new(1024); 12],
            is_rep0: [DualProb::new(2048); 12],
            is_rep0_long: vec![DualProb::new(1536); 12 * pos_states],
            is_rep1: [DualProb::new(1536); 12],
            is_rep2: [DualProb::new(1536); 12],
            lit_probs: vec![[DualProb::new(2048); 0x300]; 16],
            match_len: LzLenCoder::new(pos_states),
            rep_len: LzLenCoder::new(pos_states),
            pos_slot: [[DualProb::new(2048); 64]; 4],
            spec_pos: [[DualProb::new(2048); 32]; 10],
            align_probs: [DualProb::new(2048); 16],

            fast_price: false,
            lit_prev: if use_q20_sse { vec![[DualProb::new(2048); 256]; 256] } else { Vec::new() },
            is_match_prev: [DualProb::new(1024); 64],
            mix_is_match: [LogMix2::new(768, 256); 12],
            mix_lit2: [LogMix2::new(512, 512); 16],
            sse_is_match: [SseRow::new(lut); 12],
            sse_is_rep: [SseRow::new(lut); 4],
            sse_is_rep0: [SseRow::new(lut); 4],
            sse_is_rep0_long: [SseRow::new(lut); 4],
            sse_lit: [SseRow::new(lut); 16],
            sse_pos_slot: [SseRow::new(lut); 4],
        }
    }

    #[inline(always)]
    fn enc_is_match(&mut self, rc: &mut RangeEncoder, state: usize, ps: usize, prev_byte: u8, bit: bool) {
        let idx = state * self.pos_states + ps;
        if self.use_q20_sse {
            BwtNsV3Model::enc_lmix2_sse(
                rc,
                self.lut,
                &mut self.mix_is_match[state],
                &mut self.sse_is_match[state],
                &mut self.is_match[idx],
                &mut self.is_match_prev[(prev_byte >> 2) as usize],
                bit,
            );
        } else {
            BwtNsModel::enc_bit(rc, &mut self.is_match[idx], bit);
        }
    }

    #[inline(always)]
    fn dec_is_match(&mut self, rc: &mut RangeDecoder, state: usize, ps: usize, prev_byte: u8) -> bool {
        let idx = state * self.pos_states + ps;
        if self.use_q20_sse {
            BwtNsV3Model::dec_lmix2_sse(
                rc,
                self.lut,
                &mut self.mix_is_match[state],
                &mut self.sse_is_match[state],
                &mut self.is_match[idx],
                &mut self.is_match_prev[(prev_byte >> 2) as usize],
            )
        } else {
            BwtNsModel::dec_bit(rc, &mut self.is_match[idx])
        }
    }

    #[inline(always)]
    fn enc_is_rep(&mut self, rc: &mut RangeEncoder, state: usize, bit: bool) {
        if self.use_q20_sse {
            BwtNsV3Model::enc_dp_sse(rc, self.lut, &mut self.sse_is_rep[state & 3], &mut self.is_rep[state], bit);
        } else {
            BwtNsModel::enc_bit(rc, &mut self.is_rep[state], bit);
        }
    }

    #[inline(always)]
    fn dec_is_rep(&mut self, rc: &mut RangeDecoder, state: usize) -> bool {
        if self.use_q20_sse {
            BwtNsV3Model::dec_dp_sse(rc, self.lut, &mut self.sse_is_rep[state & 3], &mut self.is_rep[state])
        } else {
            BwtNsModel::dec_bit(rc, &mut self.is_rep[state])
        }
    }

    #[inline(always)]
    fn enc_is_rep0(&mut self, rc: &mut RangeEncoder, state: usize, bit: bool) {
        if self.use_q20_sse {
            BwtNsV3Model::enc_dp_sse(rc, self.lut, &mut self.sse_is_rep0[state & 3], &mut self.is_rep0[state], bit);
        } else {
            BwtNsModel::enc_bit(rc, &mut self.is_rep0[state], bit);
        }
    }

    #[inline(always)]
    fn dec_is_rep0(&mut self, rc: &mut RangeDecoder, state: usize) -> bool {
        if self.use_q20_sse {
            BwtNsV3Model::dec_dp_sse(rc, self.lut, &mut self.sse_is_rep0[state & 3], &mut self.is_rep0[state])
        } else {
            BwtNsModel::dec_bit(rc, &mut self.is_rep0[state])
        }
    }

    #[inline(always)]
    fn enc_is_rep0_long(&mut self, rc: &mut RangeEncoder, state: usize, ps: usize, bit: bool) {
        let idx = state * self.pos_states + ps;
        if self.use_q20_sse {
            BwtNsV3Model::enc_dp_sse(rc, self.lut, &mut self.sse_is_rep0_long[state & 3], &mut self.is_rep0_long[idx], bit);
        } else {
            BwtNsModel::enc_bit(rc, &mut self.is_rep0_long[idx], bit);
        }
    }

    #[inline(always)]
    fn dec_is_rep0_long(&mut self, rc: &mut RangeDecoder, state: usize, ps: usize) -> bool {
        let idx = state * self.pos_states + ps;
        if self.use_q20_sse {
            BwtNsV3Model::dec_dp_sse(rc, self.lut, &mut self.sse_is_rep0_long[state & 3], &mut self.is_rep0_long[idx])
        } else {
            BwtNsModel::dec_bit(rc, &mut self.is_rep0_long[idx])
        }
    }

    #[inline]
    fn enc_rev_tree(rc: &mut RangeEncoder, probs: &mut [DualProb], nbits: usize, mut val: usize) {
        let mut m = 1usize;
        for _ in 0..nbits {
            let bit = (val & 1) != 0;
            BwtNsModel::enc_bit(rc, &mut probs[m], bit);
            m = (m << 1) | (bit as usize);
            val >>= 1;
        }
    }

    #[inline]
    fn dec_rev_tree(rc: &mut RangeDecoder, probs: &mut [DualProb], nbits: usize) -> usize {
        let mut m = 1usize;
        let mut val = 0usize;
        for i in 0..nbits {
            let bit = BwtNsModel::dec_bit(rc, &mut probs[m]);
            m = (m << 1) | (bit as usize);
            if bit {
                val |= 1usize << i;
            }
        }
        val
    }

    fn encode_lit(&mut self, rc: &mut RangeEncoder, lit: u8, prev_byte: u8, pos_state: usize, state: usize, match_byte: u8) {
        let ctx = (pos_state << 2) | ((prev_byte >> 6) as usize);
        if self.use_q20_sse {
            let lut = self.lut;
            let probs = &mut self.lit_probs[ctx];
            let p_prev = &mut self.lit_prev[prev_byte as usize];
            let mut sym = 1usize;
            let mut matched = state >= 7;
            for i in (0..8).rev() {
                let bit = ((lit >> i) & 1) != 0;
                let bit_idx = 7 - i;
                let (idx, mflag) = if matched {
                    let mb = ((match_byte >> i) & 1) as usize;
                    (((1 + mb) << 8) + sym, 1usize)
                } else {
                    (sym, 0usize)
                };
                let s_idx = mflag * 8 + bit_idx;
                BwtNsV3Model::enc_lmix2_sse(
                    rc,
                    lut,
                    &mut self.mix_lit2[s_idx],
                    &mut self.sse_lit[s_idx],
                    &mut probs[idx],
                    &mut p_prev[sym],
                    bit,
                );
                if matched && (bit as usize) != (((match_byte >> i) & 1) as usize) {
                    matched = false;
                }
                sym = (sym << 1) | (bit as usize);
            }
            return;
        }
        let probs = &mut self.lit_probs[ctx];
        let mut sym = 1usize;
        if state < 7 {
            for i in (0..8).rev() {
                let bit = ((lit >> i) & 1) != 0;
                BwtNsModel::enc_bit(rc, &mut probs[sym], bit);
                sym = (sym << 1) | (bit as usize);
            }
        } else {
            let mut matched = true;
            for i in (0..8).rev() {
                let bit = ((lit >> i) & 1) != 0;
                let mb = ((match_byte >> i) & 1) as usize;
                let idx = if matched { ((1 + mb) << 8) + sym } else { sym };
                BwtNsModel::enc_bit(rc, &mut probs[idx], bit);
                if matched && (bit as usize) != mb {
                    matched = false;
                }
                sym = (sym << 1) | (bit as usize);
            }
        }
    }

    fn decode_lit(&mut self, rc: &mut RangeDecoder, prev_byte: u8, pos_state: usize, state: usize, match_byte: u8) -> u8 {
        let ctx = (pos_state << 2) | ((prev_byte >> 6) as usize);
        if self.use_q20_sse {
            let lut = self.lut;
            let probs = &mut self.lit_probs[ctx];
            let p_prev = &mut self.lit_prev[prev_byte as usize];
            let mut sym = 1usize;
            if state < 7 {
                for bit_idx in 0..8usize {
                    let bit = BwtNsV3Model::dec_lmix2_sse(
                        rc,
                        lut,
                        &mut self.mix_lit2[bit_idx],
                        &mut self.sse_lit[bit_idx],
                        &mut probs[sym],
                        &mut p_prev[sym],
                    );
                    sym = (sym << 1) | (bit as usize);
                }
            } else {
                let mut matched = true;
                for i in (0..8).rev() {
                    let bit_idx = 7 - i;
                    let mb = ((match_byte >> i) & 1) as usize;
                    let (idx, s_idx) = if matched {
                        (((1 + mb) << 8) + sym, 8 + bit_idx)
                    } else {
                        (sym, bit_idx)
                    };
                    let bit = BwtNsV3Model::dec_lmix2_sse(
                        rc,
                        lut,
                        &mut self.mix_lit2[s_idx],
                        &mut self.sse_lit[s_idx],
                        &mut probs[idx],
                        &mut p_prev[sym],
                    );
                    if matched && (bit as usize) != mb {
                        matched = false;
                    }
                    sym = (sym << 1) | (bit as usize);
                }
            }
            return (sym & 0xFF) as u8;
        }
        let probs = &mut self.lit_probs[ctx];
        let mut sym = 1usize;
        if state < 7 {
            for _ in 0..8 {
                let bit = BwtNsModel::dec_bit(rc, &mut probs[sym]);
                sym = (sym << 1) | (bit as usize);
            }
        } else {
            let mut matched = true;
            for i in (0..8).rev() {
                let mb = ((match_byte >> i) & 1) as usize;
                let idx = if matched { ((1 + mb) << 8) + sym } else { sym };
                let bit = BwtNsModel::dec_bit(rc, &mut probs[idx]);
                if matched && (bit as usize) != mb {
                    matched = false;
                }
                sym = (sym << 1) | (bit as usize);
            }
        }
        (sym & 0xFF) as u8
    }

    fn encode_dist(&mut self, rc: &mut RangeEncoder, dist: usize, len: usize) {
        let d = dist - 1;
        let len_state = (len - 2).min(3);
        let slot = lz_dist_slot(d);
        if self.use_q20_sse {
            let lut = self.lut;
            let mut sym = 1usize;
            for i in (0..6).rev() {
                let bit = ((slot >> i) & 1) != 0;
                BwtNsV3Model::enc_dp_sse(rc, lut, &mut self.sse_pos_slot[len_state], &mut self.pos_slot[len_state][sym], bit);
                sym = (sym << 1) | (bit as usize);
            }
        } else {
            LzLenCoder::enc_tree(rc, &mut self.pos_slot[len_state], 6, slot);
        }
        if slot >= 4 {
            let extra_bits = (slot >> 1) - 1;
            let base = (2 | (slot & 1)) << extra_bits;
            let rem = d - base;
            if slot < 14 {
                Self::enc_rev_tree(rc, &mut self.spec_pos[slot - 4], extra_bits, rem);
            } else {
                rc.encode_direct(rem >> 4, extra_bits - 4);
                Self::enc_rev_tree(rc, &mut self.align_probs, 4, rem & 15);
            }
        }
    }

    fn decode_dist(&mut self, rc: &mut RangeDecoder, len: usize) -> usize {
        let len_state = (len - 2).min(3);
        let slot = if self.use_q20_sse {
            let lut = self.lut;
            let mut sym = 1usize;
            for _ in 0..6 {
                let bit = BwtNsV3Model::dec_dp_sse(rc, lut, &mut self.sse_pos_slot[len_state], &mut self.pos_slot[len_state][sym]);
                sym = (sym << 1) | (bit as usize);
            }
            sym - 64
        } else {
            LzLenCoder::dec_tree(rc, &mut self.pos_slot[len_state], 6)
        };
        let d = if slot < 4 {
            slot
        } else {
            let extra_bits = (slot >> 1) - 1;
            let base = (2 | (slot & 1)) << extra_bits;
            let rem = if slot < 14 {
                Self::dec_rev_tree(rc, &mut self.spec_pos[slot - 4], extra_bits)
            } else {
                let hi = rc.decode_direct(extra_bits - 4) << 4;
                let lo = Self::dec_rev_tree(rc, &mut self.align_probs, 4);
                hi | lo
            };
            base + rem
        };
        d + 1
    }

    #[inline]
    fn rev_tree_price(pt: &LzPriceTable, probs: &[DualProb], nbits: usize, mut val: usize) -> u32 {
        let mut m = 1usize;
        let mut pr = 0u32;
        for _ in 0..nbits {
            let bit = (val & 1) != 0;
            pr += pt.bit_price(&probs[m], bit);
            m = (m << 1) | (bit as usize);
            val >>= 1;
        }
        pr
    }

    #[inline(always)]
    fn lit_price(&self, pt: &LzPriceTable, lit: u8, prev_byte: u8, pos_state: usize, state: usize, match_byte: u8) -> u32 {
        let ctx = (pos_state << 2) | ((prev_byte >> 6) as usize);
        let probs = unsafe { self.lit_probs.get_unchecked(ctx) };
        let mut sym = 1usize;
        let mut pr = 0u32;
        if self.use_q20_sse {
            let p_prev = unsafe { self.lit_prev.get_unchecked(prev_byte as usize) };
            if self.fast_price {
                if state < 7 {
                    for i in (0..8).rev() {
                        let bit = ((lit >> i) & 1) != 0;
                        let pm = unsafe { (probs.get_unchecked(sym).prob() + p_prev.get_unchecked(sym).prob()) >> 1 };
                        pr += pt.prob_bit_price(pm, bit);
                        sym = (sym << 1) | (bit as usize);
                    }
                } else {
                    let mut matched = true;
                    for i in (0..8).rev() {
                        let bit = ((lit >> i) & 1) != 0;
                        let mb = ((match_byte >> i) & 1) as usize;
                        let idx = if matched { ((1 + mb) << 8) + sym } else { sym };
                        let pm = unsafe { (probs.get_unchecked(idx).prob() + p_prev.get_unchecked(sym).prob()) >> 1 };
                        pr += pt.prob_bit_price(pm, bit);
                        if matched && (bit as usize) != mb {
                            matched = false;
                        }
                        sym = (sym << 1) | (bit as usize);
                    }
                }
                return pr;
            }
            let lut = self.lut;
            let mut matched = state >= 7;
            for i in (0..8).rev() {
                let bit = ((lit >> i) & 1) != 0;
                let bit_idx = 7 - i;
                let mb = ((match_byte >> i) & 1) as usize;
                let (idx, s_idx) = if matched {
                    (((1 + mb) << 8) + sym, 8 + bit_idx)
                } else {
                    (sym, bit_idx)
                };
                let (pm, _, _) = self.mix_lit2[s_idx].predict(lut, probs[idx].prob(), p_prev[sym].prob());
                pr += pt.prob_bit_price(pm, bit);
                if matched && (bit as usize) != mb {
                    matched = false;
                }
                sym = (sym << 1) | (bit as usize);
            }
            return pr;
        }
        if state < 7 {
            for i in (0..8).rev() {
                let bit = ((lit >> i) & 1) != 0;
                pr += pt.bit_price(&probs[sym], bit);
                sym = (sym << 1) | (bit as usize);
            }
        } else {
            let mut matched = true;
            for i in (0..8).rev() {
                let bit = ((lit >> i) & 1) != 0;
                let mb = ((match_byte >> i) & 1) as usize;
                let idx = if matched { ((1 + mb) << 8) + sym } else { sym };
                pr += pt.bit_price(&probs[idx], bit);
                if matched && (bit as usize) != mb {
                    matched = false;
                }
                sym = (sym << 1) | (bit as usize);
            }
        }
        pr
    }

    #[allow(dead_code)]
    #[inline]
    fn dist_price(&self, pt: &LzPriceTable, dist: usize, len: usize) -> u32 {
        let d = dist - 1;
        let len_state = (len - 2).min(3);
        let slot = lz_dist_slot(d);
        let mut pr = LzLenCoder::tree_price(pt, &self.pos_slot[len_state], 6, slot);
        if slot >= 4 {
            let extra_bits = (slot >> 1) - 1;
            let base = (2 | (slot & 1)) << extra_bits;
            let rem = d - base;
            if slot < 14 {
                pr += Self::rev_tree_price(pt, &self.spec_pos[slot - 4], extra_bits, rem);
            } else {
                pr += ((extra_bits - 4) as u32) * 64 + Self::rev_tree_price(pt, &self.align_probs, 4, rem & 15);
            }
        }
        pr
    }

    #[inline(always)]
    fn is_match_price(&self, pt: &LzPriceTable, state: usize, pos_state: usize, prev_byte: u8, bit: bool) -> u32 {
        let idx = state * self.pos_states + pos_state;
        if self.use_q20_sse {
            let pm = if self.fast_price {
                unsafe {
                    (self.is_match.get_unchecked(idx).prob() * 3
                        + self.is_match_prev.get_unchecked((prev_byte >> 2) as usize).prob())
                        >> 2
                }
            } else {
                self.mix_is_match[state]
                    .predict(
                        self.lut,
                        self.is_match[idx].prob(),
                        self.is_match_prev[(prev_byte >> 2) as usize].prob(),
                    )
                    .0
            };
            pt.prob_bit_price(pm, bit)
        } else {
            pt.bit_price(&self.is_match[idx], bit)
        }
    }

    #[inline(always)]
    fn rep_price_from_hdr(&self, pt: &LzPriceTable, rep_hdr: u32, rep_idx: usize, state: usize, pos_state: usize) -> u32 {
        if rep_idx == 0 {
            rep_hdr
                + pt.bit_price(&self.is_rep0[state], true)
                + pt.bit_price(&self.is_rep0_long[state * self.pos_states + pos_state], true)
        } else {
            let mut pr = rep_hdr + pt.bit_price(&self.is_rep0[state], false);
            if rep_idx == 1 {
                pr += pt.bit_price(&self.is_rep1[state], true);
            } else {
                pr += pt.bit_price(&self.is_rep1[state], false) + pt.bit_price(&self.is_rep2[state], rep_idx == 2);
            }
            pr
        }
    }

    #[inline]
    fn rep_price(&self, pt: &LzPriceTable, rep_idx: usize, state: usize, pos_state: usize, prev_byte: u8) -> u32 {
        let mut pr = self.is_match_price(pt, state, pos_state, prev_byte, true)
            + pt.bit_price(&self.is_rep[state], true);
        if rep_idx == 0 {
            pr += pt.bit_price(&self.is_rep0[state], true)
                + pt.bit_price(&self.is_rep0_long[state * self.pos_states + pos_state], true);
        } else {
            pr += pt.bit_price(&self.is_rep0[state], false);
            if rep_idx == 1 {
                pr += pt.bit_price(&self.is_rep1[state], true);
            } else {
                pr += pt.bit_price(&self.is_rep1[state], false) + pt.bit_price(&self.is_rep2[state], rep_idx == 2);
            }
        }
        pr
    }

    #[inline]
    fn short_rep_price(&self, pt: &LzPriceTable, state: usize, pos_state: usize, prev_byte: u8) -> u32 {
        self.is_match_price(pt, state, pos_state, prev_byte, true)
            + pt.bit_price(&self.is_rep[state], true)
            + pt.bit_price(&self.is_rep0[state], true)
            + pt.bit_price(&self.is_rep0_long[state * self.pos_states + pos_state], false)
    }
}

const LZ_OPT_BUF: usize = 512;
const LZ_INF_PRICE: u32 = 1 << 28;

#[derive(Clone, Copy)]
struct LzOptNode {
    price: u32,
    state: u8,
    prev_idx: u16,
    kind: u8,        // 0 = lit, 1 = short_rep, 2..=5 = rep(0..3), 6 = normal match
    bridge_kind: u8, // если bridge_len > 0: тип первого шага (0 = Lit+Rep0, 2..=5 = Rep+Lit+Rep0, 6 = Match+Lit+Rep0)
    bridge_len: u16, // 0 = обычный 1-шаговый переход; >0 = длина первого шага мостика к Rep0
    dist: u32,
    reps: [u32; 4],
}

impl LzOptNode {
    const fn empty() -> Self {
        Self {
            price: LZ_INF_PRICE,
            state: 0,
            prev_idx: 0,
            kind: 0,
            bridge_kind: 0,
            bridge_len: 0,
            dist: 0,
            reps: [1; 4],
        }
    }
}

#[inline(always)]
fn lz_match_len(data: &[u8], a: usize, b: usize, max_len: usize) -> usize {
    debug_assert!(a + max_len <= data.len() && b + max_len <= data.len());
    let ptr = data.as_ptr();
    let mut k = 0usize;
    unsafe {
        while k + 8 <= max_len {
            let va = ptr.add(a + k).cast::<u64>().read_unaligned();
            let vb = ptr.add(b + k).cast::<u64>().read_unaligned();
            if va != vb {
                #[cfg(target_endian = "little")]
                {
                    return k + ((va ^ vb).trailing_zeros() >> 3) as usize;
                }
                #[cfg(target_endian = "big")]
                {
                    return k + ((va ^ vb).leading_zeros() >> 3) as usize;
                }
            }
            k += 8;
        }
        while k < max_len && *ptr.add(a + k) == *ptr.add(b + k) {
            k += 1;
        }
    }
    k
}

const LZ_PREV_WIN: usize = 32 * 1024 * 1024;
const LZ_PREV_MASK: usize = LZ_PREV_WIN - 1;

/// Бинарное дерево поиска BT4 (как в LZMA2) для `LZ-DualProb GetOptimum`:
/// ищет совпадения и вставляет позицию за O(log N) без повторного сравнения `min(len0, len1)` байт,
/// ускоряя бинарники (mozilla/PE/DLL) и табличный JSON в 1.5–2.5× при сохранении или улучшении сжатия.
struct Bt4Matcher {
    head3: Vec<u32>,
    head4: Vec<u32>,
    head8: Vec<[u32; 4]>,
    son: Vec<u32>,
    hash3_shift: u32,
    hash4_shift: u32,
}

impl Bt4Matcher {
    fn new(n: usize, ultra: bool) -> Self {
        let win = n.min(LZ_PREV_WIN);
        let h3_bits = if n <= 512 * 1024 { 16usize } else { LZ_HASH3_BITS };
        let h4_bits = if n <= 256 * 1024 {
            16usize
        } else if n <= 1024 * 1024 {
            18usize
        } else if n <= 4 * 1024 * 1024 {
            20usize
        } else if ultra {
            LZ_HASH4_BITS
        } else {
            21usize
        };
        Self {
            head3: vec![u32::MAX; 1usize << h3_bits],
            head4: vec![u32::MAX; 1usize << h4_bits],
            head8: if ultra {
                vec![[u32::MAX; 4]; LZ_HASH8_SIZE]
            } else {
                Vec::new()
            },
            son: vec![u32::MAX; win * 2],
            hash3_shift: (32 - h3_bits) as u32,
            hash4_shift: (32 - h4_bits) as u32,
        }
    }

    #[inline(always)]
    fn skip(&mut self, data: &[u8], pos: usize, depth_limit: usize, skip_odd_h8: bool) {
        let n = data.len();
        let max_len = (n - pos).min(LZ_MAX_LEN);
        if max_len >= 3 {
            let h3 = lz_hash3_shift(data, pos, self.hash3_shift);
            unsafe { *self.head3.get_unchecked_mut(h3) = pos as u32; }
        }
        if max_len >= 4 {
            let h4 = lz_hash4_shift(data, pos, self.hash4_shift);
            let mut cur = unsafe { *self.head4.get_unchecked(h4) };
            unsafe { *self.head4.get_unchecked_mut(h4) = pos as u32; }
            let pos_slot = pos & LZ_PREV_MASK;
            let mut ptr0 = pos_slot * 2 + 1;
            let mut ptr1 = pos_slot * 2;
            let mut len0 = 0usize;
            let mut len1 = 0usize;
            let mut count = depth_limit;
            let son = self.son.as_mut_ptr();
            let dptr = data.as_ptr();
            unsafe {
                loop {
                    if cur == u32::MAX || count == 0 {
                        *son.add(ptr0) = u32::MAX;
                        *son.add(ptr1) = u32::MAX;
                        break;
                    }
                    let p = cur as usize;
                    if p >= pos || pos - p >= LZ_PREV_WIN {
                        *son.add(ptr0) = u32::MAX;
                        *son.add(ptr1) = u32::MAX;
                        break;
                    }
                    count -= 1;
                    let p_slot = p & LZ_PREV_MASK;
                    #[cfg(target_arch = "x86_64")]
                    core::arch::x86_64::_mm_prefetch(
                        son.add(p_slot * 2) as *const i8,
                        core::arch::x86_64::_MM_HINT_T0,
                    );
                    let mut l = len0.min(len1);
                    l += lz_match_len(data, p + l, pos + l, max_len - l);
                    if l == LZ_MAX_LEN {
                        *son.add(ptr1) = *son.add(p_slot * 2);
                        *son.add(ptr0) = *son.add(p_slot * 2 + 1);
                        break;
                    }
                    if l == max_len {
                        *son.add(ptr0) = u32::MAX;
                        *son.add(ptr1) = u32::MAX;
                        break;
                    }
                    if *dptr.add(p + l) < *dptr.add(pos + l) {
                        *son.add(ptr1) = cur;
                        ptr1 = p_slot * 2 + 1;
                        cur = *son.add(ptr1);
                        len1 = l;
                    } else {
                        *son.add(ptr0) = cur;
                        ptr0 = p_slot * 2;
                        cur = *son.add(ptr0);
                        len0 = l;
                    }
                }
            }
        }
        if !self.head8.is_empty() && (!skip_odd_h8 || (pos & 1) == 0) && max_len >= 8 {
            let s = &mut self.head8[lz_hash8(data, pos)];
            s[3] = s[2];
            s[2] = s[1];
            s[1] = s[0];
            s[0] = pos as u32;
        }
    }

    #[inline(always)]
    fn find_and_insert(
        &mut self,
        data: &[u8],
        pos: usize,
        depth_limit: usize,
        max_dist3: usize,
        nice_len: usize,
        use_head8_lookup: bool,
        skip_odd_h8: bool,
        out: &mut Vec<(usize, usize)>,
    ) {
        out.clear();
        let n = data.len();
        let max_len = (n - pos).min(LZ_MAX_LEN);
        if max_len < 3 {
            return;
        }
        let stop_len = nice_len.min(max_len);
        let mut best_len = 2usize;

        let h3 = lz_hash3_shift(data, pos, self.hash3_shift);
        let p3 = unsafe { *self.head3.get_unchecked(h3) };
        unsafe { *self.head3.get_unchecked_mut(h3) = pos as u32; }
        let dptr = data.as_ptr();
        if max_dist3 > 0 && p3 != u32::MAX {
            let p = p3 as usize;
            if p < pos {
                let dist = pos - p;
                if dist <= max_dist3
                    && unsafe {
                        *dptr.add(p) == *dptr.add(pos)
                            && *dptr.add(p + 1) == *dptr.add(pos + 1)
                            && *dptr.add(p + 2) == *dptr.add(pos + 2)
                    }
                {
                    let l = 3 + lz_match_len(data, p + 3, pos + 3, max_len - 3);
                    out.push((l, dist));
                    best_len = l;
                }
            }
        }

        if max_len >= 4 {
            let h4 = lz_hash4_shift(data, pos, self.hash4_shift);
            let mut cur = unsafe { *self.head4.get_unchecked(h4) };
            unsafe { *self.head4.get_unchecked_mut(h4) = pos as u32; }
            let pos_slot = pos & LZ_PREV_MASK;
            let mut ptr0 = pos_slot * 2 + 1;
            let mut ptr1 = pos_slot * 2;
            let mut len0 = 0usize;
            let mut len1 = 0usize;
            let mut count = depth_limit;
            let son = self.son.as_mut_ptr();
            unsafe {
                loop {
                    if cur == u32::MAX || count == 0 {
                        *son.add(ptr0) = u32::MAX;
                        *son.add(ptr1) = u32::MAX;
                        break;
                    }
                    let p = cur as usize;
                    if p >= pos || pos - p >= LZ_PREV_WIN {
                        *son.add(ptr0) = u32::MAX;
                        *son.add(ptr1) = u32::MAX;
                        break;
                    }
                    count -= 1;
                    let p_slot = p & LZ_PREV_MASK;
                    #[cfg(target_arch = "x86_64")]
                    core::arch::x86_64::_mm_prefetch(
                        son.add(p_slot * 2) as *const i8,
                        core::arch::x86_64::_MM_HINT_T0,
                    );
                    let mut l = len0.min(len1);
                    l += lz_match_len(data, p + l, pos + l, max_len - l);
                    if l > best_len && l >= 4 {
                        debug_assert_eq!(&data[p..p + l], &data[pos..pos + l], "BT4 phantom match");
                        out.push((l, pos - p));
                        best_len = l;
                        if l >= stop_len {
                            if l == LZ_MAX_LEN {
                                *son.add(ptr1) = *son.add(p_slot * 2);
                                *son.add(ptr0) = *son.add(p_slot * 2 + 1);
                            } else {
                                *son.add(ptr0) = u32::MAX;
                                *son.add(ptr1) = u32::MAX;
                            }
                            break;
                        }
                    } else if l == max_len {
                        if l == LZ_MAX_LEN {
                            *son.add(ptr1) = *son.add(p_slot * 2);
                            *son.add(ptr0) = *son.add(p_slot * 2 + 1);
                        } else {
                            *son.add(ptr0) = u32::MAX;
                            *son.add(ptr1) = u32::MAX;
                        }
                        break;
                    }
                    if *dptr.add(p + l) < *dptr.add(pos + l) {
                        *son.add(ptr1) = cur;
                        ptr1 = p_slot * 2 + 1;
                        cur = *son.add(ptr1);
                        len1 = l;
                    } else {
                        *son.add(ptr0) = cur;
                        ptr0 = p_slot * 2;
                        cur = *son.add(ptr0);
                        len0 = l;
                    }
                }
            }
        }

        if !self.head8.is_empty() && max_len >= 8 {
            let h8 = lz_hash8(data, pos);
            if use_head8_lookup && best_len < stop_len {
                let slots = self.head8[h8];
                let target8 = unsafe { dptr.add(pos).cast::<u64>().read_unaligned() };
                let mut target_end = unsafe { *dptr.add(pos + best_len) };
                for &sp in &slots {
                    if sp == u32::MAX {
                        break;
                    }
                    let p = sp as usize;
                    if p >= pos {
                        continue;
                    }
                    if (best_len < 8 || unsafe { *dptr.add(p + best_len) } == target_end)
                        && unsafe { dptr.add(p).cast::<u64>().read_unaligned() } == target8
                    {
                        let l = 8 + lz_match_len(data, p + 8, pos + 8, max_len - 8);
                        if l > best_len {
                            out.push((l, pos - p));
                            best_len = l;
                            if best_len >= stop_len {
                                break;
                            }
                            target_end = unsafe { *dptr.add(pos + best_len) };
                        }
                    }
                }
            }
            if !skip_odd_h8 || (pos & 1) == 0 {
                let s = &mut self.head8[h8];
                s[3] = s[2];
                s[2] = s[1];
                s[1] = s[0];
                s[0] = pos as u32;
            }
        }
    }
}

pub(crate) fn encode_lz_dp_payload_fast(raw_data: &[u8]) -> Vec<u8> {
    encode_lz_dp_payload_fast_inner(raw_data, || false).unwrap()
}

pub(crate) fn encode_lz_dp_payload_fast_inner(
    raw_data: &[u8],
    cancelled: impl Fn() -> bool,
) -> Option<Vec<u8>> {
    if cancelled() {
        return None;
    }
    let mut lz_flags = 0u8;
    let owned_buf: Option<Vec<u8>> = if e8e9_should_apply(raw_data) {
        let mut b = raw_data.to_vec();
        x64_filter_pass(&mut b, true);
        lz_flags |= 1;
        Some(b)
    } else {
        None
    };
    let data: &[u8] = match &owned_buf {
        Some(b) => b.as_slice(),
        None => raw_data,
    };

    let n = data.len();
    let pos_states = 4usize;
    let pos_mask = 3usize;
    let mut head3 = vec![u32::MAX; LZ_HASH3_SIZE];
    let mut head4 = vec![u32::MAX; LZ_HASH4_SIZE];
    let mut prev = vec![u32::MAX; n.min(LZ_PREV_WIN)];
    let mut model = LzDpModel::new(pos_states, false);
    let mut rc = RangeEncoder::with_capacity(n / 3 + 64);
    let mut reps = [1usize; 4];
    let mut state = 0usize;
    let mut pos = 0usize;
    let mut lit_streak = 0usize;

    let insert_fast = |p: usize, head3: &mut [u32], head4: &mut [u32], prev: &mut [u32]| {
        if p + 3 <= n {
            head3[lz_hash3(data, p)] = p as u32;
        }
        if p + 4 <= n {
            let h4 = lz_hash4(data, p);
            prev[p & LZ_PREV_MASK] = head4[h4];
            head4[h4] = p as u32;
        }
    };

    let mut next_cancel_check = CANCEL_CHECK_INTERVAL;
    while pos < n {
        if pos >= next_cancel_check {
            if cancelled() {
                return None;
            }
            next_cancel_check = pos + CANCEL_CHECK_INTERVAL;
        }
        let ps = pos & pos_mask;
        let max_len = (n - pos).min(LZ_MAX_LEN);
        let chain_limit = if lit_streak >= 64 { 4 } else { 16 };

        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let mut best_rep: Option<usize> = None;

        if pos > 0 {
            for r in 0..4 {
                let d = reps[r];
                if d <= pos && data[pos - d] == data[pos] {
                    let l = 1 + lz_match_len(data, pos - d + 1, pos + 1, max_len - 1);
                    if (r == 0 && l >= 1) || l >= 2 {
                        if l > best_len {
                            best_len = l;
                            best_dist = d;
                            best_rep = Some(r);
                        }
                    }
                }
            }
        }

        if best_len < 16 && max_len >= 3 {
            let p3 = head3[lz_hash3(data, pos)];
            if p3 != u32::MAX {
                let p = p3 as usize;
                let dist = pos - p;
                if dist <= 4096 && data[p] == data[pos] && data[p + 1] == data[pos + 1] && data[p + 2] == data[pos + 2] {
                    let l = 3 + lz_match_len(data, p + 3, pos + 3, max_len - 3);
                    if l > best_len + (if best_rep.is_some() { 1 } else { 0 }) {
                        best_len = l;
                        best_dist = dist;
                        best_rep = None;
                    }
                }
            }
        }

        if best_len < 24 && max_len >= 4 {
            let mut cur = head4[lz_hash4(data, pos)];
            let mut steps = 0usize;
            let b0 = data[pos];
            let b1 = data[pos + 1];
            let b2 = data[pos + 2];
            let b3 = data[pos + 3];
            while cur != u32::MAX && steps < chain_limit {
                let p = cur as usize;
                if p >= pos || pos - p >= LZ_PREV_WIN {
                    break;
                }
                cur = prev[p & LZ_PREV_MASK];
                let dist = pos - p;
                if data[p] == b0 && data[p + 1] == b1 && data[p + 2] == b2 && data[p + 3] == b3 {
                    if best_len < 4 || data[p + best_len - 1] == data[pos + best_len - 1] {
                        let l = 4 + lz_match_len(data, p + 4, pos + 4, max_len - 4);
                        let better = if best_rep.is_some() {
                            l >= best_len + 2
                        } else if l > best_len {
                            l > best_len + 1 || best_len == 0 || dist < best_dist.saturating_mul(16).max(4096)
                        } else {
                            false
                        };
                        if better {
                            best_len = l;
                            best_dist = dist;
                            best_rep = None;
                            if l == max_len {
                                break;
                            }
                        }
                    }
                }
                steps += 1;
            }
        }

        insert_fast(pos, &mut head3, &mut head4, &mut prev);

        let use_match = best_len >= 3 || (best_rep.is_some() && best_len >= 1);
        if !use_match {
            lit_streak += 1;
            BwtNsModel::enc_bit(&mut rc, &mut model.is_match[state * pos_states + ps], false);
            let pb = if pos == 0 { 0 } else { data[pos - 1] };
            let mb = if state >= 7 { data[pos - reps[0]] } else { 0 };
            model.encode_lit(&mut rc, data[pos], pb, pos & 3, state, mb);
            state = lz_state_lit(state);
            pos += 1;
        } else {
            lit_streak = 0;
            BwtNsModel::enc_bit(&mut rc, &mut model.is_match[state * pos_states + ps], true);
            if let Some(r) = best_rep {
                BwtNsModel::enc_bit(&mut rc, &mut model.is_rep[state], true);
                if r == 0 {
                    BwtNsModel::enc_bit(&mut rc, &mut model.is_rep0[state], true);
                    if best_len == 1 {
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep0_long[state * pos_states + ps], false);
                        state = lz_state_short_rep(state);
                    } else {
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep0_long[state * pos_states + ps], true);
                        model.rep_len.encode(&mut rc, best_len, ps);
                        state = lz_state_rep(state);
                    }
                } else {
                    BwtNsModel::enc_bit(&mut rc, &mut model.is_rep0[state], false);
                    let d = reps[r];
                    if r == 1 {
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep1[state], true);
                    } else {
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep1[state], false);
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep2[state], r == 2);
                        if r == 3 {
                            reps[3] = reps[2];
                        }
                        reps[2] = reps[1];
                    }
                    reps[1] = reps[0];
                    reps[0] = d;
                    model.rep_len.encode(&mut rc, best_len, ps);
                    state = lz_state_rep(state);
                }
            } else {
                BwtNsModel::enc_bit(&mut rc, &mut model.is_rep[state], false);
                reps[3] = reps[2];
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = best_dist;
                model.match_len.encode(&mut rc, best_len, ps);
                model.encode_dist(&mut rc, best_dist, best_len);
                state = lz_state_match(state);
            }

            let step_end = pos + best_len;
            let mut p = pos + 1;
            let stride = if best_len > 64 { 2 } else { 1 };
            while p < step_end {
                insert_fast(p, &mut head3, &mut head4, &mut prev);
                p += stride;
            }
            pos = step_end;
        }
    }

    let rc_bytes = rc.finish();
    let mut payload = Vec::with_capacity(16 + rc_bytes.len());
    payload.push(lz_flags);
    write_varint(&mut payload, rc_bytes.len());
    payload.extend_from_slice(&rc_bytes);
    Some(payload)
}

pub(crate) fn encode_lz_dp_payload(raw_data: &[u8]) -> Vec<u8> {
    encode_lz_dp_payload_level(raw_data, 2)
}

pub(crate) fn encode_lz_dp_payload_level(raw_data: &[u8], level: u8) -> Vec<u8> {
    if level == 0 {
        return encode_lz_dp_payload_fast(raw_data);
    }
    let ultra = level >= 2;
    let mut lz_flags = 0u8;
    let owned_buf: Option<Vec<u8>> = if e8e9_should_apply(raw_data) {
        let mut b = raw_data.to_vec();
        x64_filter_pass(&mut b, true);
        lz_flags |= 1;
        Some(b)
    } else {
        None
    };
    let data: &[u8] = match &owned_buf {
        Some(b) => b.as_slice(),
        None => raw_data,
    };

    let n = data.len();
    // Мульти-оконный детектор 128-битного GPU-кода (CUDA SASS) и 16-байтных таблиц: 8 окон по 8 КБ
    let pos_states = if (lz_flags & 1) == 0 && n >= 65_536 {
        let win = 8192usize;
        let num_wins = 8usize;
        let step = (n - win) / (num_wins - 1).max(1);
        let mut hits = 0usize;
        for w in 0..num_wins {
            let off = (w * step).min(n - win);
            let sample = &data[off..off + win];
            if stride_delta_entropy(sample, 16) + 0.25 < stride_delta_entropy(sample, 4) {
                hits += 1;
                if hits >= 2 {
                    break;
                }
            }
        }
        if hits >= 2 {
            lz_flags |= 2;
            16usize
        } else {
            4usize
        }
    } else {
        4usize
    };
    let pos_mask = pos_states - 1;

    let pt = LzPriceTable::new();
    let mut mf = Bt4Matcher::new(n, ultra);

    lz_flags |= 4; // v0.28.0: Q20 LogMix2 + 17-pt SSE
    let mut model = LzDpModel::new(pos_states, true);
    model.fast_price = !ultra;
    let len_period = if ultra { 16u16 } else { 32u16 };
    let dist_period = if ultra { 32u16 } else { 64u16 };
    let mut match_len_cache = LzLenPriceCache::new(&model.match_len, &pt, pos_states, len_period);
    let mut rep_len_cache = LzLenPriceCache::new(&model.rep_len, &pt, pos_states, len_period);
    let mut dist_cache = LzDistPriceCache::new(&model, &pt, dist_period);
    let opt_buf = if ultra { LZ_OPT_BUF } else { 128usize };
    let mut rc = RangeEncoder::with_capacity(n / 3 + 64);
    let mut reps = [1usize; 4];
    let mut state = 0usize;
    let mut pos = 0usize;
    let mut indexed_up_to = 0usize;
    let mut lit_streak = 0usize;

    let mut opt = vec![LzOptNode::empty(); LZ_OPT_BUF + LZ_MAX_LEN + 4];
    let mut matches: Vec<(usize, usize)> = Vec::with_capacity(64);
    let mut cached_pos: usize = usize::MAX;
    let mut cached_matches: Vec<(usize, usize)> = Vec::with_capacity(64);
    let mut actions: Vec<(u8, usize, usize)> = Vec::with_capacity(LZ_OPT_BUF);

    let nice_len = if ultra { 128usize } else { 48usize };

    while pos < n {
        if (pos & 0xFFFF) == 0 && is_cancelled() {
            return Vec::new();
        }
        let noisy_auto = !ultra && lit_streak >= 32;
        let chain_limit = if lit_streak >= 64 { 8 } else if ultra { 48 } else { 24 };
        let skip_limit = (chain_limit >> 1).max(6);
        if indexed_up_to < pos {
            for p in indexed_up_to..pos {
                mf.skip(data, p, skip_limit, noisy_auto);
            }
            indexed_up_to = pos;
        }

        let max_dist3 = if ultra { 8192 } else if noisy_auto { 0 } else { 1024 };
        let max_len0 = (n - pos).min(LZ_MAX_LEN);

        let mut rep_lens = [0usize; 4];
        let mut best_rep = 0usize;
        let mut best_rep_len = 0usize;
        if pos > 0 {
            for r in 0..4 {
                let d = reps[r];
                if d <= pos && data[pos - d] == data[pos] {
                    let l = 1 + lz_match_len(data, pos - d + 1, pos + 1, max_len0 - 1);
                    // В формате short_rep существует только для r == 0; 1-байтный rep[1..3] не должен срывать быстрый путь литерала
                    if r == 0 || l >= 2 {
                        rep_lens[r] = l;
                        if l > best_rep_len {
                            best_rep_len = l;
                            best_rep = r;
                        }
                    }
                }
            }
        }

        if pos == cached_pos {
            std::mem::swap(&mut matches, &mut cached_matches);
            cached_pos = usize::MAX;
        } else {
            debug_assert_eq!(pos, indexed_up_to);
            mf.find_and_insert(data, pos, chain_limit, max_dist3, nice_len, true, noisy_auto, &mut matches);
            indexed_up_to = pos + 1;
        }

        // На шумных участках в Auto отсекаем случайные далёкие 4-байтные коллизии, чтобы не входить вхолостую в DP
        if noisy_auto {
            while let Some(&(ml, md)) = matches.last() {
                if ml == 4 && md > 16_384 {
                    matches.pop();
                } else {
                    break;
                }
            }
        }
        let max_m_len = matches.last().map(|x| x.0).unwrap_or(0);

        // Быстрый путь для длинных матчей >= nice_len (48 в Auto, 128 в Ultra)
        if best_rep_len >= nice_len || max_m_len >= nice_len {
            lit_streak = 0;
            let ps = pos & pos_mask;
            let prev_byte = if pos == 0 { 0 } else { data[pos - 1] };
            if best_rep_len >= max_m_len {
                let r = best_rep;
                let len = best_rep_len;
                model.enc_is_match(&mut rc, state, ps, prev_byte, true);
                model.enc_is_rep(&mut rc, state, true);
                if r == 0 {
                    model.enc_is_rep0(&mut rc, state, true);
                    model.enc_is_rep0_long(&mut rc, state, ps, true);
                } else {
                    model.enc_is_rep0(&mut rc, state, false);
                    if r == 1 {
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep1[state], true);
                        reps.swap(0, 1);
                    } else if r == 2 {
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep1[state], false);
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep2[state], true);
                        let d = reps[2];
                        reps[2] = reps[1];
                        reps[1] = reps[0];
                        reps[0] = d;
                    } else {
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep1[state], false);
                        BwtNsModel::enc_bit(&mut rc, &mut model.is_rep2[state], false);
                        let d = reps[3];
                        reps[3] = reps[2];
                        reps[2] = reps[1];
                        reps[1] = reps[0];
                        reps[0] = d;
                    }
                }
                model.rep_len.encode(&mut rc, len, ps);
                rep_len_cache.note_encode(&model.rep_len, &pt, len, ps);
                state = lz_state_rep(state);
                pos += len;
            } else {
                let (len, dist) = *matches.last().unwrap();
                model.enc_is_match(&mut rc, state, ps, prev_byte, true);
                model.enc_is_rep(&mut rc, state, false);
                model.match_len.encode(&mut rc, len, ps);
                match_len_cache.note_encode(&model.match_len, &pt, len, ps);
                model.encode_dist(&mut rc, dist, len);
                dist_cache.note_encode(&model, &pt, dist);
                reps[3] = reps[2];
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = dist;
                state = lz_state_match(state);
                pos += len;
            }
            continue;
        }

        // Быстрый путь для чистого литерала без матчей
        if best_rep_len == 0 && max_m_len == 0 {
            lit_streak += 1;
            let ps = pos & pos_mask;
            let prev_byte = if pos == 0 { 0 } else { data[pos - 1] };
            model.enc_is_match(&mut rc, state, ps, prev_byte, false);
            let match_byte = if state >= 7 { data[pos - reps[0]] } else { 0 };
            model.encode_lit(&mut rc, data[pos], prev_byte, pos & 3, state, match_byte);
            state = lz_state_lit(state);
            pos += 1;
            continue;
        }

        // === Оптимальный DP-парсер GetOptimum (v0.26.0: head8 + мостики Lit/Rep/Match+Lit+Rep0, 100% совместим с декодером NS12) ===
        opt[0] = LzOptNode {
            price: 0,
            state: state as u8,
            prev_idx: 0,
            kind: 0,
            bridge_kind: 0,
            bridge_len: 0,
            dist: 0,
            reps: [reps[0] as u32, reps[1] as u32, reps[2] as u32, reps[3] as u32],
        };
        let mut len_end = 1usize;
        let max_cur = (n - pos).min(opt_buf);

        let ps0 = pos & pos_mask;
        let prev_b0 = if pos == 0 { 0 } else { data[pos - 1] };
        let mb0 = if state >= 7 { data[pos - reps[0]] } else { 0 };
        let lit_p0 = model.is_match_price(&pt, state, ps0, prev_b0, false)
            + model.lit_price(&pt, data[pos], prev_b0, pos & 3, state, mb0);
        let st_lit0 = lz_state_lit(state);
        opt[1] = LzOptNode {
            price: lit_p0,
            state: st_lit0 as u8,
            prev_idx: 0,
            kind: 0,
            bridge_kind: 0,
            bridge_len: 0,
            dist: 0,
            reps: opt[0].reps,
        };
        if rep_lens[0] >= 1 {
            let srp = model.short_rep_price(&pt, state, ps0, prev_b0);
            if srp < opt[1].price {
                opt[1] = LzOptNode {
                    price: srp,
                    state: lz_state_short_rep(state) as u8,
                    prev_idx: 0,
                    kind: 1,
                    bridge_kind: 0,
                    bridge_len: 0,
                    dist: 0,
                    reps: opt[0].reps,
                };
            }
        }
        // Мостик Lit + Rep0 из cur = 0
        if max_cur >= 3 && reps[0] <= pos + 1 {
            let d0 = reps[0];
            if data[pos + 1 - d0] == data[pos + 1] {
                let l2 = 1 + lz_match_len(data, pos + 2 - d0, pos + 2, (max_cur - 1).min(LZ_MAX_LEN) - 1);
                if l2 >= 2 {
                    let ps1 = (pos + 1) & pos_mask;
                    let pr = lit_p0 + model.rep_price(&pt, 0, st_lit0, ps1, data[pos]) + rep_len_cache.price(l2, ps1);
                    let end_i = 1 + l2;
                    if end_i > len_end {
                        for k in (len_end + 1)..=end_i {
                            opt[k].price = LZ_INF_PRICE;
                        }
                        len_end = end_i;
                    }
                    if pr < opt[end_i].price {
                        opt[end_i] = LzOptNode {
                            price: pr,
                            state: lz_state_rep(st_lit0) as u8,
                            prev_idx: 0,
                            kind: 2,
                            bridge_kind: 0,
                            bridge_len: 1,
                            dist: 0,
                            reps: opt[0].reps,
                        };
                    }
                }
            }
        }
        for r in 0..4 {
            let rl = rep_lens[r];
            if rl < 2 {
                continue;
            }
            let base_p = model.rep_price(&pt, r, state, ps0, prev_b0);
            let mut nreps = opt[0].reps;
            if r == 1 {
                nreps.swap(0, 1);
            } else if r == 2 {
                let d = nreps[2];
                nreps[2] = nreps[1];
                nreps[1] = nreps[0];
                nreps[0] = d;
            } else if r == 3 {
                let d = nreps[3];
                nreps[3] = nreps[2];
                nreps[2] = nreps[1];
                nreps[1] = nreps[0];
                nreps[0] = d;
            }
            let nst_u = lz_state_rep(state);
            let nst = nst_u as u8;
            if rl > len_end {
                for k in (len_end + 1)..=rl {
                    opt[k].price = LZ_INF_PRICE;
                }
                len_end = rl;
            }
            for l in 2..=rl {
                let pr = base_p + rep_len_cache.price(l, ps0);
                if pr < opt[l].price {
                    opt[l] = LzOptNode {
                        price: pr,
                        state: nst,
                        prev_idx: 0,
                        kind: (2 + r) as u8,
                        bridge_kind: 0,
                        bridge_len: 0,
                        dist: 0,
                        reps: nreps,
                    };
                }
            }
            // Мостик Rep(r) + Lit + Rep0 из cur = 0
            let d0 = nreps[0] as usize;
            if rl + 3 <= max_cur && d0 <= pos + rl + 1 && data[pos + rl + 1 - d0] == data[pos + rl + 1] {
                let l2 = 1 + lz_match_len(
                    data,
                    pos + rl + 2 - d0,
                    pos + rl + 2,
                    (max_cur - rl - 1).min(LZ_MAX_LEN) - 1,
                );
                if l2 >= 2 {
                    let p_mid = pos + rl;
                    let ps_mid = p_mid & pos_mask;
                    let lit_p = model.is_match_price(&pt, nst_u, ps_mid, data[p_mid - 1], false)
                        + model.lit_price(&pt, data[p_mid], data[p_mid - 1], p_mid & 3, nst_u, data[p_mid - d0]);
                    let st2 = lz_state_lit(nst_u);
                    let ps2 = (p_mid + 1) & pos_mask;
                    let pr = base_p
                        + rep_len_cache.price(rl, ps0)
                        + lit_p
                        + model.rep_price(&pt, 0, st2, ps2, data[p_mid])
                        + rep_len_cache.price(l2, ps2);
                    let end_i = rl + 1 + l2;
                    if end_i > len_end {
                        for k in (len_end + 1)..=end_i {
                            opt[k].price = LZ_INF_PRICE;
                        }
                        len_end = end_i;
                    }
                    if pr < opt[end_i].price {
                        opt[end_i] = LzOptNode {
                            price: pr,
                            state: lz_state_rep(st2) as u8,
                            prev_idx: 0,
                            kind: 2,
                            bridge_kind: (2 + r) as u8,
                            bridge_len: rl as u16,
                            dist: 0,
                            reps: nreps,
                        };
                    }
                }
            }
        }
        let match_hdr0 = model.is_match_price(&pt, state, ps0, prev_b0, true)
            + pt.bit_price(&model.is_rep[state], false);
        let nst_m0_u = lz_state_match(state);
        let nst_m0 = nst_m0_u as u8;
        let mut prev_l = 2usize;
        for &(ml, md) in &matches {
            if ml > len_end {
                for k in (len_end + 1)..=ml {
                    opt[k].price = LZ_INF_PRICE;
                }
                len_end = ml;
            }
            let mut nreps = opt[0].reps;
            nreps[3] = nreps[2];
            nreps[2] = nreps[1];
            nreps[1] = nreps[0];
            nreps[0] = md as u32;
            let start_l = (prev_l + 1).max(3);
            let dist_p3 = dist_cache.price_ls(md, 3);
            for l in start_l..=ml {
                let dp = if l < 5 { dist_cache.price_ls(md, l - 2) } else { dist_p3 };
                let pr = match_hdr0 + match_len_cache.price(l, ps0) + dp;
                if pr < opt[l].price {
                    opt[l] = LzOptNode {
                        price: pr,
                        state: nst_m0,
                        prev_idx: 0,
                        kind: 6,
                        bridge_kind: 0,
                        bridge_len: 0,
                        dist: md as u32,
                        reps: nreps,
                    };
                }
            }
            // Мостик Match(ml, md) + Lit + Rep0 из cur = 0
            if ml + 3 <= max_cur && md <= pos + ml + 1 && data[pos + ml + 1 - md] == data[pos + ml + 1] {
                let l2 = 1 + lz_match_len(
                    data,
                    pos + ml + 2 - md,
                    pos + ml + 2,
                    (max_cur - ml - 1).min(LZ_MAX_LEN) - 1,
                );
                if l2 >= 2 {
                    let p_mid = pos + ml;
                    let ps_mid = p_mid & pos_mask;
                    let lit_p = model.is_match_price(&pt, nst_m0_u, ps_mid, data[p_mid - 1], false)
                        + model.lit_price(&pt, data[p_mid], data[p_mid - 1], p_mid & 3, nst_m0_u, data[p_mid - md]);
                    let st2 = lz_state_lit(nst_m0_u);
                    let ps2 = (p_mid + 1) & pos_mask;
                    let pr = match_hdr0
                        + match_len_cache.price(ml, ps0)
                        + if ml < 5 { dist_cache.price_ls(md, ml - 2) } else { dist_p3 }
                        + lit_p
                        + model.rep_price(&pt, 0, st2, ps2, data[p_mid])
                        + rep_len_cache.price(l2, ps2);
                    let end_i = ml + 1 + l2;
                    if end_i > len_end {
                        for k in (len_end + 1)..=end_i {
                            opt[k].price = LZ_INF_PRICE;
                        }
                        len_end = end_i;
                    }
                    if pr < opt[end_i].price {
                        opt[end_i] = LzOptNode {
                            price: pr,
                            state: lz_state_rep(st2) as u8,
                            prev_idx: 0,
                            kind: 2,
                            bridge_kind: 6,
                            bridge_len: ml as u16,
                            dist: md as u32,
                            reps: nreps,
                        };
                    }
                }
            }
            prev_l = ml;
        }

        let mut cur = 1usize;
        while cur < len_end && cur < max_cur {
            let p_abs = pos + cur;
            let cur_node = unsafe { *opt.get_unchecked(cur) };
            let cur_price = cur_node.price;
            let cur_state = cur_node.state as usize;
            let cur_reps = cur_node.reps;
            let ps = p_abs & pos_mask;

            mf.find_and_insert(data, p_abs, chain_limit, max_dist3, nice_len, ultra, noisy_auto, &mut matches);
            indexed_up_to = p_abs + 1;

            let max_rem = (n - p_abs).min(LZ_MAX_LEN).min(opt_buf - cur);
            if max_rem == 0 {
                break;
            }

            if matches.last().map(|x| x.0).unwrap_or(0) >= nice_len {
                cached_pos = p_abs;
                std::mem::swap(&mut cached_matches, &mut matches);
                len_end = cur;
                break;
            }

            // 1. Литерал (+ мостик Lit + Rep0)
            let pb = data[p_abs - 1];
            let mb = if cur_state >= 7 { data[p_abs - cur_reps[0] as usize] } else { 0 };
            let lp = cur_price
                + model.is_match_price(&pt, cur_state, ps, pb, false)
                + model.lit_price(&pt, data[p_abs], pb, p_abs & 3, cur_state, mb);
            let st_lit = lz_state_lit(cur_state);
            if cur + 1 > len_end {
                opt[cur + 1].price = LZ_INF_PRICE;
                len_end = cur + 1;
            }
            if lp < opt[cur + 1].price {
                opt[cur + 1] = LzOptNode {
                    price: lp,
                    state: st_lit as u8,
                    prev_idx: cur as u16,
                    kind: 0,
                    bridge_kind: 0,
                    bridge_len: 0,
                    dist: 0,
                    reps: cur_reps,
                };
            }
            let d0_cur = cur_reps[0] as usize;
            if cur + 3 <= max_cur && d0_cur <= p_abs + 1 && data[p_abs + 1 - d0_cur] == data[p_abs + 1] {
                let l2 = 1 + lz_match_len(
                    data,
                    p_abs + 2 - d0_cur,
                    p_abs + 2,
                    (max_cur - cur - 1).min(LZ_MAX_LEN) - 1,
                );
                if l2 >= 2 {
                    let ps1 = (p_abs + 1) & pos_mask;
                    let pr = lp + model.rep_price(&pt, 0, st_lit, ps1, data[p_abs]) + rep_len_cache.price(l2, ps1);
                    let end_i = cur + 1 + l2;
                    if end_i > len_end {
                        for k in (len_end + 1)..=end_i {
                            opt[k].price = LZ_INF_PRICE;
                        }
                        len_end = end_i;
                    }
                    if pr < opt[end_i].price {
                        opt[end_i] = LzOptNode {
                            price: pr,
                            state: lz_state_rep(st_lit) as u8,
                            prev_idx: cur as u16,
                            kind: 2,
                            bridge_kind: 0,
                            bridge_len: 1,
                            dist: 0,
                            reps: cur_reps,
                        };
                    }
                }
            }

            let is_match_true = cur_price + model.is_match_price(&pt, cur_state, ps, pb, true);
            let rep_hdr = is_match_true + pt.bit_price(&model.is_rep[cur_state], true);

            // 2. Short rep0 & full rep0..3 (+ мостик Rep + Lit + Rep0)
            for r in 0..4 {
                let d = cur_reps[r] as usize;
                if d <= p_abs && data[p_abs - d] == data[p_abs] {
                    let rl = 1 + lz_match_len(data, p_abs - d + 1, p_abs + 1, max_rem - 1);
                    if r == 0 {
                        let srp = rep_hdr
                            + pt.bit_price(&model.is_rep0[cur_state], true)
                            + pt.bit_price(&model.is_rep0_long[cur_state * model.pos_states + ps], false);
                        if srp < opt[cur + 1].price {
                            opt[cur + 1] = LzOptNode {
                                price: srp,
                                state: lz_state_short_rep(cur_state) as u8,
                                prev_idx: cur as u16,
                                kind: 1,
                                bridge_kind: 0,
                                bridge_len: 0,
                                dist: 0,
                                reps: cur_reps,
                            };
                        }
                    }
                    if rl >= 2 {
                        let base_p = model.rep_price_from_hdr(&pt, rep_hdr, r, cur_state, ps);
                        let mut nreps = cur_reps;
                        if r == 1 {
                            nreps.swap(0, 1);
                        } else if r == 2 {
                            let x = nreps[2];
                            nreps[2] = nreps[1];
                            nreps[1] = nreps[0];
                            nreps[0] = x;
                        } else if r == 3 {
                            let x = nreps[3];
                            nreps[3] = nreps[2];
                            nreps[2] = nreps[1];
                            nreps[1] = nreps[0];
                            nreps[0] = x;
                        }
                        let nst_u = lz_state_rep(cur_state);
                        let nst = nst_u as u8;
                        if cur + rl > len_end {
                            for k in (len_end + 1)..=(cur + rl) {
                                opt[k].price = LZ_INF_PRICE;
                            }
                            len_end = cur + rl;
                        }
                        for l in 2..=rl {
                            let pr = base_p + rep_len_cache.price(l, ps);
                            let dst = unsafe { opt.get_unchecked_mut(cur + l) };
                            if pr < dst.price {
                                *dst = LzOptNode {
                                    price: pr,
                                    state: nst,
                                    prev_idx: cur as u16,
                                    kind: (2 + r) as u8,
                                    bridge_kind: 0,
                                    bridge_len: 0,
                                    dist: 0,
                                    reps: nreps,
                                };
                            }
                        }
                        let d0 = nreps[0] as usize;
                        if cur + rl + 3 <= max_cur
                            && d0 <= p_abs + rl + 1
                            && data[p_abs + rl + 1 - d0] == data[p_abs + rl + 1]
                        {
                            let l2 = 1 + lz_match_len(
                                data,
                                p_abs + rl + 2 - d0,
                                p_abs + rl + 2,
                                (max_cur - cur - rl - 1).min(LZ_MAX_LEN) - 1,
                            );
                            if l2 >= 2 {
                                let p_mid = p_abs + rl;
                                let ps_mid = p_mid & pos_mask;
                                let lit_p = model.is_match_price(&pt, nst_u, ps_mid, data[p_mid - 1], false)
                                    + model.lit_price(&pt, data[p_mid], data[p_mid - 1], p_mid & 3, nst_u, data[p_mid - d0]);
                                let st2 = lz_state_lit(nst_u);
                                let ps2 = (p_mid + 1) & pos_mask;
                                let pr = base_p
                                    + rep_len_cache.price(rl, ps)
                                    + lit_p
                                    + model.rep_price(&pt, 0, st2, ps2, data[p_mid])
                                    + rep_len_cache.price(l2, ps2);
                                let end_i = cur + rl + 1 + l2;
                                if end_i > len_end {
                                    for k in (len_end + 1)..=end_i {
                                        opt[k].price = LZ_INF_PRICE;
                                    }
                                    len_end = end_i;
                                }
                                if pr < opt[end_i].price {
                                    opt[end_i] = LzOptNode {
                                        price: pr,
                                        state: lz_state_rep(st2) as u8,
                                        prev_idx: cur as u16,
                                        kind: 2,
                                        bridge_kind: (2 + r) as u8,
                                        bridge_len: rl as u16,
                                        dist: 0,
                                        reps: nreps,
                                    };
                                }
                            }
                        }
                    }
                }
            }

            // 3. Обычные матчи (+ мостик Match + Lit + Rep0)
            if !matches.is_empty() {
                let mhdr = is_match_true + pt.bit_price(&model.is_rep[cur_state], false);
                let nst_m_u = lz_state_match(cur_state);
                let nst_m = nst_m_u as u8;
                let mut pl = 2usize;
                for &(ml_raw, md) in &matches {
                    let ml = ml_raw.min(max_rem);
                    if ml < 3 {
                        continue;
                    }
                    if cur + ml > len_end {
                        for k in (len_end + 1)..=(cur + ml) {
                            opt[k].price = LZ_INF_PRICE;
                        }
                        len_end = cur + ml;
                    }
                    let mut nreps = cur_reps;
                    nreps[3] = nreps[2];
                    nreps[2] = nreps[1];
                    nreps[1] = nreps[0];
                    nreps[0] = md as u32;
                    let start_l = (pl + 1).max(3);
                    let dist_p3 = dist_cache.price_ls(md, 3);
                    for l in start_l..=ml {
                        let dp = if l < 5 { dist_cache.price_ls(md, l - 2) } else { dist_p3 };
                        let pr = mhdr + match_len_cache.price(l, ps) + dp;
                        let dst = unsafe { opt.get_unchecked_mut(cur + l) };
                        if pr < dst.price {
                            *dst = LzOptNode {
                                price: pr,
                                state: nst_m,
                                prev_idx: cur as u16,
                                kind: 6,
                                bridge_kind: 0,
                                bridge_len: 0,
                                dist: md as u32,
                                reps: nreps,
                            };
                        }
                    }
                    if cur + ml + 3 <= max_cur
                        && md <= p_abs + ml + 1
                        && data[p_abs + ml + 1 - md] == data[p_abs + ml + 1]
                    {
                        let l2 = 1 + lz_match_len(
                            data,
                            p_abs + ml + 2 - md,
                            p_abs + ml + 2,
                            (max_cur - cur - ml - 1).min(LZ_MAX_LEN) - 1,
                        );
                        if l2 >= 2 {
                            let p_mid = p_abs + ml;
                            let ps_mid = p_mid & pos_mask;
                            let lit_p = model.is_match_price(&pt, nst_m_u, ps_mid, data[p_mid - 1], false)
                                + model.lit_price(&pt, data[p_mid], data[p_mid - 1], p_mid & 3, nst_m_u, data[p_mid - md]);
                            let st2 = lz_state_lit(nst_m_u);
                            let ps2 = (p_mid + 1) & pos_mask;
                            let pr = mhdr
                                + match_len_cache.price(ml, ps)
                                + if ml < 5 { dist_cache.price_ls(md, ml - 2) } else { dist_p3 }
                                + lit_p
                                + model.rep_price(&pt, 0, st2, ps2, data[p_mid])
                                + rep_len_cache.price(l2, ps2);
                            let end_i = cur + ml + 1 + l2;
                            if end_i > len_end {
                                for k in (len_end + 1)..=end_i {
                                    opt[k].price = LZ_INF_PRICE;
                                }
                                len_end = end_i;
                            }
                            if pr < opt[end_i].price {
                                opt[end_i] = LzOptNode {
                                    price: pr,
                                    state: lz_state_rep(st2) as u8,
                                    prev_idx: cur as u16,
                                    kind: 2,
                                    bridge_kind: 6,
                                    bridge_len: ml as u16,
                                    dist: md as u32,
                                    reps: nreps,
                                };
                            }
                        }
                    }
                    pl = ml;
                }
            }

            cur += 1;
        }

        // Обратный проход по оптимальному пути DP (с разворачиванием составных мостиков Rep0)
        actions.clear();
        let mut back = len_end;
        while back > 0 {
            let node = opt[back];
            let prev_i = node.prev_idx as usize;
            let step_len = back - prev_i;
            if node.bridge_len == 0 {
                actions.push((node.kind, step_len, node.dist as usize));
            } else if node.bridge_kind == 0 {
                // Lit + Rep0
                actions.push((2, step_len - 1, 0));
                actions.push((0, 1, 0));
            } else {
                // Match/Rep(bridge_len) + Lit(1) + Rep0
                let bl = node.bridge_len as usize;
                actions.push((2, step_len - bl - 1, 0));
                actions.push((0, 1, 0));
                actions.push((node.bridge_kind, bl, node.dist as usize));
            }
            back = prev_i;
        }
        actions.reverse();

        for &(kind, step_len, dist) in &actions {
            let ps = pos & pos_mask;
            let pb = if pos == 0 { 0 } else { data[pos - 1] };
            match kind {
                0 => {
                    lit_streak += 1;
                    model.enc_is_match(&mut rc, state, ps, pb, false);
                    let mb = if state >= 7 { data[pos - reps[0]] } else { 0 };
                    model.encode_lit(&mut rc, data[pos], pb, pos & 3, state, mb);
                    state = lz_state_lit(state);
                    pos += 1;
                }
                1 => {
                    model.enc_is_match(&mut rc, state, ps, pb, true);
                    model.enc_is_rep(&mut rc, state, true);
                    model.enc_is_rep0(&mut rc, state, true);
                    model.enc_is_rep0_long(&mut rc, state, ps, false);
                    state = lz_state_short_rep(state);
                    pos += 1;
                }
                2..=5 => {
                    if step_len < 6 {
                        lit_streak = lit_streak.saturating_sub(step_len * 4);
                    } else {
                        lit_streak = 0;
                    }
                    let r = (kind - 2) as usize;
                    model.enc_is_match(&mut rc, state, ps, pb, true);
                    model.enc_is_rep(&mut rc, state, true);
                    if r == 0 {
                        model.enc_is_rep0(&mut rc, state, true);
                        model.enc_is_rep0_long(&mut rc, state, ps, true);
                    } else {
                        model.enc_is_rep0(&mut rc, state, false);
                        if r == 1 {
                            BwtNsModel::enc_bit(&mut rc, &mut model.is_rep1[state], true);
                            reps.swap(0, 1);
                        } else if r == 2 {
                            BwtNsModel::enc_bit(&mut rc, &mut model.is_rep1[state], false);
                            BwtNsModel::enc_bit(&mut rc, &mut model.is_rep2[state], true);
                            let d = reps[2];
                            reps[2] = reps[1];
                            reps[1] = reps[0];
                            reps[0] = d;
                        } else {
                            BwtNsModel::enc_bit(&mut rc, &mut model.is_rep1[state], false);
                            BwtNsModel::enc_bit(&mut rc, &mut model.is_rep2[state], false);
                            let d = reps[3];
                            reps[3] = reps[2];
                            reps[2] = reps[1];
                            reps[1] = reps[0];
                            reps[0] = d;
                        }
                    }
                    model.rep_len.encode(&mut rc, step_len, ps);
                    rep_len_cache.note_encode(&model.rep_len, &pt, step_len, ps);
                    state = lz_state_rep(state);
                    pos += step_len;
                }
                _ => {
                    if step_len < 6 {
                        lit_streak = lit_streak.saturating_sub(step_len * 4);
                    } else {
                        lit_streak = 0;
                    }
                    model.enc_is_match(&mut rc, state, ps, pb, true);
                    model.enc_is_rep(&mut rc, state, false);
                    model.match_len.encode(&mut rc, step_len, ps);
                    match_len_cache.note_encode(&model.match_len, &pt, step_len, ps);
                    model.encode_dist(&mut rc, dist, step_len);
                    dist_cache.note_encode(&model, &pt, dist);
                    reps[3] = reps[2];
                    reps[2] = reps[1];
                    reps[1] = reps[0];
                    reps[0] = dist;
                    state = lz_state_match(state);
                    pos += step_len;
                }
            }
        }
    }

    let rc_bytes = rc.finish();
    let mut payload = Vec::with_capacity(16 + rc_bytes.len());
    payload.push(lz_flags);
    write_varint(&mut payload, rc_bytes.len());
    payload.extend_from_slice(&rc_bytes);
    // Самопроверка декодированием в debug-сборках (и юнит-тестах) гарантирует отсутствие расхождений DP-парсера.
    #[cfg(debug_assertions)]
    if !is_cancelled() {
        let mut verify_pos = 0usize;
        let ok = match decompress_block_lz_dp(&payload, &mut verify_pos, raw_data.len()) {
            Ok(dec) => verify_pos == payload.len() && dec.as_slice() == raw_data,
            Err(_) => false,
        };
        if !ok {
            return encode_lz_dp_payload_fast(raw_data);
        }
    }
    payload
}

pub(crate) fn decompress_block_lz_dp(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_lz_dp::<false>(data, pos, orig_n)
}

pub(crate) fn decompress_lz_dp<const EXACT: bool>(
    data: &[u8],
    pos: &mut usize,
    orig_n: usize,
) -> Result<Vec<u8>, String> {
    if *pos >= data.len() {
        return Err("Неожиданный конец заголовка LZ-DualProb".into());
    }
    let lz_flags = data[*pos];
    *pos += 1;
    let rc_len = read_varint(data, pos)?;
    let rc_end = pos
        .checked_add(rc_len)
        .ok_or_else(|| "Повреждённый поток LZ-DualProb".to_string())?;
    if rc_end > data.len() {
        return Err("Повреждённый поток LZ-DualProb".into());
    }
    let mut rc = RangeDecoder::new(&data[*pos..rc_end])?;
    *pos = rc_end;

    let pos_states = if (lz_flags & 2) != 0 { 16usize } else { 4usize };
    let use_q20_sse = (lz_flags & 4) != 0;
    let pos_mask = pos_states - 1;
    let mut model = LzDpModel::new(pos_states, use_q20_sse);
    let mut out = Vec::new();
    out.try_reserve_exact(orig_n)
        .map_err(|_| "Недостаточно памяти для распаковки LZ-DualProb".to_string())?;
    let mut reps = [1usize; 4];
    let mut state = 0usize;

    let rc_limit = rc.data.len().saturating_add(8);
    let mut next_cancel_check = 0;
    while out.len() < orig_n {
        let cur_pos = out.len();
        if cur_pos >= next_cancel_check {
            if rc.ptr > rc_limit {
                return Err("Обрезанный или повреждённый поток LZ-DualProb".into());
            }
            if is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            next_cancel_check = cur_pos + CANCEL_CHECK_INTERVAL;
        }
        let pos_state = cur_pos & pos_mask;
        let prev_byte = if cur_pos == 0 { 0 } else { out[cur_pos - 1] };
        if !model.dec_is_match(&mut rc, state, pos_state, prev_byte) {
            let match_byte = if state >= 7 {
                if reps[0] == 0 || reps[0] > cur_pos {
                    return Err("Некорректная дистанция rep0 в LZ-DualProb".into());
                }
                out[cur_pos - reps[0]]
            } else {
                0
            };
            let b = model.decode_lit(&mut rc, prev_byte, cur_pos & 3, state, match_byte);
            out.push(b);
            state = lz_state_lit(state);
        } else {
            let (dist, len) = if model.dec_is_rep(&mut rc, state) {
                if model.dec_is_rep0(&mut rc, state) {
                    if !model.dec_is_rep0_long(&mut rc, state, pos_state) {
                        state = lz_state_short_rep(state);
                        (reps[0], 1usize)
                    } else {
                        let l = model.rep_len.decode(&mut rc, pos_state);
                        state = lz_state_rep(state);
                        (reps[0], l)
                    }
                } else {
                    let d = if BwtNsModel::dec_bit(&mut rc, &mut model.is_rep1[state]) {
                        let d = reps[1];
                        reps[1] = reps[0];
                        reps[0] = d;
                        d
                    } else if BwtNsModel::dec_bit(&mut rc, &mut model.is_rep2[state]) {
                        let d = reps[2];
                        reps[2] = reps[1];
                        reps[1] = reps[0];
                        reps[0] = d;
                        d
                    } else {
                        let d = reps[3];
                        reps[3] = reps[2];
                        reps[2] = reps[1];
                        reps[1] = reps[0];
                        reps[0] = d;
                        d
                    };
                    let l = model.rep_len.decode(&mut rc, pos_state);
                    state = lz_state_rep(state);
                    (d, l)
                }
            } else {
                let l = model.match_len.decode(&mut rc, pos_state);
                let d = model.decode_dist(&mut rc, l);
                reps[3] = reps[2];
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = d;
                state = lz_state_match(state);
                (d, l)
            };

            if dist == 0 || dist > out.len() || out.len() + len > orig_n {
                return Err("Некорректный матч в LZ-DualProb".into());
            }
            if dist >= len {
                let src = out.len() - dist;
                out.extend_from_within(src..src + len);
            } else {
                for _ in 0..len {
                    let b = out[out.len() - dist];
                    out.push(b);
                }
            }
        }
    }

    if rc.ptr > rc_limit {
        return Err("Обрезанный или повреждённый поток LZ-DualProb".into());
    }
    if EXACT && (rc.ptr != rc.data.len() || rc.code != 0) {
        return Err("Некорректное завершение потока LZ-DualProb".into());
    }
    if (lz_flags & 1) != 0 {
        x64_filter_pass(&mut out, false);
    }
    Ok(out)
}

