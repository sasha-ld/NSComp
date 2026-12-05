use crate::entropy::{AdapProb, DualProb16 as DualProb, RangeDecoder, RangeEncoder, read_varint, write_varint};
use crc32fast::Hasher as Crc32;
use flate2::{Decompress, FlushDecompress, Status};
use preflate_rs::{preflate_whole_deflate_stream, recreate_whole_deflate_stream, PreflateConfig};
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
const PRE_LZP_MIN_MATCH: usize = 12;
const LRM_MIN_MATCH: usize = 128;
const LRM_BRIDGE_MAX_GAP: usize = 16;
const LRM_BRIDGE_MIN_RUN: usize = 16;
const CANCEL_CHECK_INTERVAL: usize = 64 * 1024;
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

// Повышенная точность шкалы rANS: 14 бит (M = 16384) -> в 4 раза ниже ошибка квантования
const RANS_SCALE_BITS: u32 = 14;
const RANS_M: usize = 1 << RANS_SCALE_BITS; // 16384
const RANS_L: u32 = 1 << 23;                // (L >> 14) << 8 = 1 << 17; 1<<17 * 16384 = 1<<31 < u32::MAX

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
fn stride_delta_entropy(s: &[u8], stride: usize) -> f64 {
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

fn choose_byte_shuffle_stride(data: &[u8]) -> usize {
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

fn byte_shuffle_encode(data: &[u8], stride: usize) -> Vec<u8> {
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

fn byte_shuffle_decode(data: &[u8], stride: usize) -> Vec<u8> {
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
fn byte_order0_entropy(data: &[u8]) -> f64 {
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

fn delta16_planar_encode(data: &[u8]) -> Vec<u8> {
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

fn delta16_planar_decode(data: &[u8]) -> Vec<u8> {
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

fn is_delta16_block(data: &[u8]) -> bool {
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

// --- Биективный префильтр IEEE-754 Float32: rotate_left(1) совмещает всю 8-битную экспоненту в 1 байт + Planar(4) ---
fn is_float32_block(data: &[u8]) -> bool {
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

fn float32_planar_encode(data: &[u8]) -> Vec<u8> {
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

fn float32_planar_decode(data: &[u8]) -> Vec<u8> {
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
fn x64_transform_rel32(buf: &mut [u8], disp_off: usize, pos: i32, n: i32, encode: bool) {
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

fn x64_filter_pass(buf: &mut [u8], encode: bool) {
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
fn e8e9_should_apply(data: &[u8]) -> bool {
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

fn e8e9_encode(buf: &mut [u8]) {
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

fn e8e9_decode(buf: &mut [u8]) {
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

// --- Префильтр Pre-BWT LZP(min_match = 12) с редчайшим байтом как escape (архитектура libbsc) ---
fn pre_lzp_encode(data: &[u8]) -> Option<(Vec<u8>, u8)> {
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

fn pre_lzp_decode(inp: &[u8], esc: u8, orig_len: usize) -> Result<Vec<u8>, String> {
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

fn apply_bwt_prefilters(data: &[u8]) -> (Vec<u8>, u8, u8) {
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

fn wrap_filtered_payload(flags: u8, esc: u8, filtered_len: usize, inner: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(10 + inner.len());
    out.push(flags);
    if (flags & 2) != 0 {
        out.push(esc);
        write_varint(&mut out, filtered_len);
    }
    out.extend_from_slice(inner);
    out
}

fn normalize_freqs(counts: &[usize]) -> Vec<u16> {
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
fn rans_encode_u16(tokens: &[u16], alphabet_size: usize) -> Vec<u8> {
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

fn rans_decode_u16(data: &[u8], pos: &mut usize, alphabet_size: usize) -> Result<Vec<u16>, String> {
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
fn rans_encode_seg0(tokens: &[u16], alphabet_size: usize, seg_size: usize) -> Vec<u8> {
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

fn rans_decode_seg0(data: &[u8], pos: &mut usize, alphabet_size: usize) -> Result<Vec<u16>, String> {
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
fn rans_encode_ctx_chunk(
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
fn rans_encode_seg_order1(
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

fn rans_decode_seg_order1(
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
fn rans_encode_ctx_seg(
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

struct RansCtxSeg {
    count: usize,
    freqs: Vec<Vec<u32>>,
    cums: Vec<Vec<u32>>,
    slot_to_sym: Vec<Vec<u16>>,
    buf: Vec<u8>,
    x: u32,
    ptr: usize,
    rem: usize,
}

struct RansCtxSegDecoder {
    segs: Vec<RansCtxSeg>,
    seg_idx: usize,
}

impl RansCtxSegDecoder {
    fn parse(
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
    fn next_sym(&mut self, ctx: usize) -> Result<u16, String> {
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

// --- Линейный SA-IS (O(n)) ---
fn sais(text: &[u32], alpha: usize) -> Vec<u32> {
    let n = text.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    if n == 2 {
        return if text[0] < text[1] { vec![0, 1] } else { vec![1, 0] };
    }

    let mut is_s = vec![false; n];
    is_s[n - 1] = true;
    for i in (0..n - 1).rev() {
        is_s[i] = text[i] < text[i + 1] || (text[i] == text[i + 1] && is_s[i + 1]);
    }
    let is_lms = |i: usize| -> bool { i > 0 && is_s[i] && !is_s[i - 1] };

    let mut bucket_sizes = vec![0u32; alpha];
    for &c in text {
        bucket_sizes[c as usize] += 1;
    }

    let get_heads = |sizes: &[u32]| -> Vec<u32> {
        let mut heads = vec![0u32; sizes.len()];
        let mut sum = 0u32;
        for i in 0..sizes.len() {
            heads[i] = sum;
            sum += sizes[i];
        }
        heads
    };
    let get_tails = |sizes: &[u32]| -> Vec<u32> {
        let mut tails = vec![0u32; sizes.len()];
        let mut sum = 0u32;
        for i in 0..sizes.len() {
            sum += sizes[i];
            tails[i] = sum;
        }
        tails
    };

    let induce = |sa: &mut [u32]| {
        let mut heads = get_heads(&bucket_sizes);
        for i in 0..n {
            let p = sa[i];
            if p != u32::MAX && p > 0 {
                let prev = (p - 1) as usize;
                if !is_s[prev] {
                    let c = text[prev] as usize;
                    sa[heads[c] as usize] = prev as u32;
                    heads[c] += 1;
                }
            }
        }
        let mut tails = get_tails(&bucket_sizes);
        for i in (0..n).rev() {
            let p = sa[i];
            if p != u32::MAX && p > 0 {
                let prev = (p - 1) as usize;
                if is_s[prev] {
                    let c = text[prev] as usize;
                    tails[c] -= 1;
                    sa[tails[c] as usize] = prev as u32;
                }
            }
        }
    };

    let mut sa = vec![u32::MAX; n];
    let mut tails = get_tails(&bucket_sizes);
    for i in 1..n {
        if is_lms(i) {
            let c = text[i] as usize;
            tails[c] -= 1;
            sa[tails[c] as usize] = i as u32;
        }
    }
    induce(&mut sa);

    let mut lms_names = vec![u32::MAX; n];
    let mut cur_name = 0u32;
    let mut prev_lms = usize::MAX;
    let mut lms_count = 0usize;

    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms(p) {
            lms_count += 1;
            if prev_lms != usize::MAX {
                let mut same = true;
                let mut d = 0usize;
                loop {
                    let a = prev_lms + d;
                    let b = p + d;
                    if text[a] != text[b] || is_s[a] != is_s[b] {
                        same = false;
                        break;
                    }
                    if d > 0 && (is_lms(a) || is_lms(b)) {
                        if is_lms(a) != is_lms(b) {
                            same = false;
                        }
                        break;
                    }
                    d += 1;
                }
                if !same {
                    cur_name += 1;
                }
            }
            lms_names[p] = cur_name;
            prev_lms = p;
        }
    }

    let mut lms_pos = Vec::with_capacity(lms_count);
    let mut reduced = Vec::with_capacity(lms_count);
    for i in 0..n {
        if lms_names[i] != u32::MAX {
            lms_pos.push(i as u32);
            reduced.push(lms_names[i]);
        }
    }

    let lms_sa = if (cur_name as usize) + 1 < lms_count {
        sais(&reduced, (cur_name as usize) + 1)
    } else {
        let mut direct = vec![0u32; lms_count];
        for (i, &name) in reduced.iter().enumerate() {
            direct[name as usize] = i as u32;
        }
        direct
    };

    sa.fill(u32::MAX);
    let mut tails = get_tails(&bucket_sizes);
    for i in (0..lms_count).rev() {
        let p = lms_pos[lms_sa[i] as usize];
        let c = text[p as usize] as usize;
        tails[c] -= 1;
        sa[tails[c] as usize] = p;
    }
    induce(&mut sa);
    sa
}

#[inline(always)]
fn suffix_u64_be(data: &[u8], p: usize, off: usize) -> u64 {
    let start = p + off;
    let n = data.len();
    if start + 8 <= n {
        u64::from_be_bytes(data[start..start + 8].try_into().unwrap())
    } else {
        let mut buf = [0u8; 8];
        if start < n {
            let rem = n - start;
            buf[..rem].copy_from_slice(&data[start..n]);
        }
        u64::from_be_bytes(buf)
    }
}

#[inline]
fn cmp_suffix_exact(data: &[u8], a: usize, b: usize, mut off: usize) -> std::cmp::Ordering {
    let n = data.len();
    while a + off + 8 <= n && b + off + 8 <= n {
        let va = u64::from_be_bytes(data[a + off..a + off + 8].try_into().unwrap());
        let vb = u64::from_be_bytes(data[b + off..b + off + 8].try_into().unwrap());
        if va != vb {
            return va.cmp(&vb);
        }
        off += 8;
    }
    while a + off < n && b + off < n {
        let ca = data[a + off];
        let cb = data[b + off];
        if ca != cb {
            return ca.cmp(&cb);
        }
        off += 1;
    }
    // Суффикс, раньше достигший конца (виртуальный стоп-символ 0), строго меньше
    b.cmp(&a)
}

fn mkqsort_lms_u64(
    data: &[u8],
    mut slice: &mut [u32],
    mut off: usize,
    aborted: &std::sync::atomic::AtomicBool,
) {
    use std::sync::atomic::Ordering;
    loop {
        let len = slice.len();
        if len <= 1 || aborted.load(Ordering::Relaxed) {
            return;
        }
        if len <= 24 {
            for i in 1..len {
                let x = slice[i];
                let mut j = i;
                while j > 0
                    && cmp_suffix_exact(data, slice[j - 1] as usize, x as usize, off)
                        == std::cmp::Ordering::Greater
                {
                    slice[j] = slice[j - 1];
                    j -= 1;
                }
                slice[j] = x;
            }
            return;
        }
        if off >= 2048 {
            aborted.store(true, Ordering::Relaxed);
            return;
        }
        let k0 = suffix_u64_be(data, slice[0] as usize, off);
        let km = suffix_u64_be(data, slice[len >> 1] as usize, off);
        let k1 = suffix_u64_be(data, slice[len - 1] as usize, off);
        let pv = if k0 < km {
            if km < k1 { km } else if k0 < k1 { k1 } else { k0 }
        } else if k0 < k1 {
            k0
        } else if km < k1 {
            k1
        } else {
            km
        };

        let mut lt = 0usize;
        let mut i = 0usize;
        let mut gt = len;
        while i < gt {
            let k = suffix_u64_be(data, slice[i] as usize, off);
            if k < pv {
                slice.swap(lt, i);
                lt += 1;
                i += 1;
            } else if k > pv {
                gt -= 1;
                slice.swap(i, gt);
            } else {
                i += 1;
            }
        }

        let (left, rest) = slice.split_at_mut(lt);
        let (mid, right) = rest.split_at_mut(gt - lt);
        if left.len() > 1 {
            mkqsort_lms_u64(data, left, off, aborted);
        }
        if right.len() > 1 {
            mkqsort_lms_u64(data, right, off, aborted);
        }
        if mid.len() <= 1 || aborted.load(Ordering::Relaxed) {
            return;
        }
        // Если младший байт pivot == 0 и в mid есть суффикс у самого конца буфера, разрешаем точно
        if (pv & 0xFF) == 0 {
            let n = data.len();
            if mid.iter().any(|&p| (p as usize) + off + 8 > n) {
                mid.sort_unstable_by(|&a, &b| cmp_suffix_exact(data, a as usize, b as usize, off));
                return;
            }
        }
        slice = mid;
        off += 8;
    }
}

/// Быстрая параллельная 2-байтная сортировка LMS-суффиксов (65 536 корзин + 64-битный 3-way quicksort).
/// При аномально длинных повторах (LCP >= 160 на > 24 суффиксах) мгновенно возвращает `None`,
/// и `sais_u8` откатывается на гарантированно линейный O(n) SA-IS.
fn try_sort_lms_parallel_2byte(data: &[u8], is_s_bits: &[u64]) -> Option<Vec<u32>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let raw_n = data.len();
    if raw_n < 131_072 {
        return None;
    }
    let num_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(8);
    // На 1–2 ядрах накладные расходы 65536-корзинной сортировки не окупаются против линейного SA-IS
    if num_threads < 4 {
        return None;
    }
    #[inline(always)]
    fn is_lms_fast(bits: &[u64], i: usize) -> bool {
        let s_i = ((bits[i >> 6] >> (i & 63)) & 1) != 0;
        let s_prev = ((bits[(i - 1) >> 6] >> ((i - 1) & 63)) & 1) != 0;
        s_i && !s_prev
    }

    let mut counts = vec![0u32; 65_536];
    let mut total_lms = 0usize;
    // Не-стоп LMS-позиции всегда лежат в 1..=raw_n-2 (позиция raw_n-1 всегда L-типа)
    for i in 1..raw_n.saturating_sub(1) {
        if is_lms_fast(is_s_bits, i) {
            let key = ((data[i] as usize) << 8) | (data[i + 1] as usize);
            counts[key] += 1;
            total_lms += 1;
        }
    }
    if total_lms == 0 {
        return Some(Vec::new());
    }

    let mut offsets = vec![0u32; 65_537];
    let mut sum = 0u32;
    for k in 0..65_536 {
        offsets[k] = sum;
        sum += counts[k];
    }
    offsets[65_536] = sum;

    let mut lms_buf = vec![0u32; total_lms];
    let mut write_pos = offsets[..65_536].to_vec();
    for i in 1..raw_n.saturating_sub(1) {
        if is_lms_fast(is_s_bits, i) {
            let key = ((data[i] as usize) << 8) | (data[i + 1] as usize);
            let dst = write_pos[key] as usize;
            lms_buf[dst] = i as u32;
            write_pos[key] += 1;
        }
    }
    drop(write_pos);

    // Делим 65 536 корзин на сбалансированные диапазоны для параллельной сортировки
    let target_per_thread = (total_lms / num_threads).max(16_384);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(num_threads);
    let mut b_start = 0usize;
    let mut acc = 0usize;
    for b in 0..65_536 {
        acc += counts[b] as usize;
        if acc >= target_per_thread && ranges.len() + 1 < num_threads {
            ranges.push((b_start, b + 1));
            b_start = b + 1;
            acc = 0;
        }
    }
    if b_start < 65_536 {
        ranges.push((b_start, 65_536));
    }

    let aborted = AtomicBool::new(false);
    let counts_ref = counts.as_slice();
    let offsets_ref = offsets.as_slice();
    let aborted_ref = &aborted;

    std::thread::scope(|scope| {
        let mut rest = lms_buf.as_mut_slice();
        for &(bk_lo, bk_hi) in &ranges {
            let elem_lo = offsets_ref[bk_lo] as usize;
            let elem_hi = offsets_ref[bk_hi] as usize;
            let (chunk, tail) = rest.split_at_mut(elem_hi - elem_lo);
            rest = tail;
            scope.spawn(move || {
                for b in bk_lo..bk_hi {
                    if aborted_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let c = counts_ref[b] as usize;
                    if c > 1 {
                        let s_lo = offsets_ref[b] as usize - elem_lo;
                        mkqsort_lms_u64(data, &mut chunk[s_lo..s_lo + c], 2, aborted_ref);
                    }
                }
            });
        }
    });

    if aborted.load(Ordering::Relaxed) {
        None
    } else {
        Some(lms_buf)
    }
}

/// Верхнеуровневый SA-IS напрямую по `&[u8]` (без аллокации `Vec<u32>` на 4*n байт и с битовой упаковкой `is_s`!):
/// для блоков >= 128 КиБ использует параллельную 2-байтную сортировку LMS-суффиксов + 1 проход `induce` (3–5× быстрее).
fn sais_u8(data: &[u8]) -> Vec<u32> {
    let raw_n = data.len();
    let n = raw_n + 1; // виртуальный стоп-символ 0 на позиции raw_n

    #[inline(always)]
    fn sym(data: &[u8], i: usize) -> usize {
        if i < data.len() {
            (data[i] as usize) + 1
        } else {
            0
        }
    }

    let mut is_s_bits = vec![0u64; (n + 63) >> 6];
    #[inline(always)]
    fn get_s(bits: &[u64], i: usize) -> bool {
        ((bits[i >> 6] >> (i & 63)) & 1) != 0
    }
    #[inline(always)]
    fn set_s(bits: &mut [u64], i: usize) {
        bits[i >> 6] |= 1u64 << (i & 63);
    }

    set_s(&mut is_s_bits, n - 1);
    let mut next_s = true;
    for i in (0..raw_n).rev() {
        let ci = (data[i] as usize) + 1;
        let cn = sym(data, i + 1);
        let cur_s = ci < cn || (ci == cn && next_s);
        if cur_s {
            set_s(&mut is_s_bits, i);
        }
        next_s = cur_s;
    }

    let is_lms = |bits: &[u64], i: usize| -> bool { i > 0 && get_s(bits, i) && !get_s(bits, i - 1) };

    let mut bucket_sizes = [0u32; 257];
    bucket_sizes[0] = 1;
    for &b in data {
        bucket_sizes[(b as usize) + 1] += 1;
    }

    let get_heads = |sizes: &[u32; 257]| -> [u32; 257] {
        let mut heads = [0u32; 257];
        let mut sum = 0u32;
        for i in 0..257 {
            heads[i] = sum;
            sum += sizes[i];
        }
        heads
    };
    let get_tails = |sizes: &[u32; 257]| -> [u32; 257] {
        let mut tails = [0u32; 257];
        let mut sum = 0u32;
        for i in 0..257 {
            sum += sizes[i];
            tails[i] = sum;
        }
        tails
    };

    let induce = |sa: &mut [u32], bits: &[u64]| {
        let mut heads = get_heads(&bucket_sizes);
        for i in 0..n {
            let p = sa[i];
            if p != u32::MAX && p > 0 {
                let prev = (p - 1) as usize;
                if !get_s(bits, prev) {
                    let c = (data[prev] as usize) + 1;
                    sa[heads[c] as usize] = prev as u32;
                    heads[c] += 1;
                }
            }
        }
        let mut tails = get_tails(&bucket_sizes);
        for i in (0..n).rev() {
            let p = sa[i];
            if p != u32::MAX && p > 0 {
                let prev = (p - 1) as usize;
                if get_s(bits, prev) {
                    let c = (data[prev] as usize) + 1;
                    tails[c] -= 1;
                    sa[tails[c] as usize] = prev as u32;
                }
            }
        }
    };

    let mut sa = vec![u32::MAX; n];
    if let Some(sorted_lms) = try_sort_lms_parallel_2byte(data, &is_s_bits) {
        let mut tails = get_tails(&bucket_sizes);
        for &p in sorted_lms.iter().rev() {
            let c = (data[p as usize] as usize) + 1;
            tails[c] -= 1;
            sa[tails[c] as usize] = p;
        }
        // Виртуальный стоп-символ на позиции raw_n (бакет 0)
        sa[0] = raw_n as u32;
        induce(&mut sa, &is_s_bits);
        return sa;
    }

    let mut tails = get_tails(&bucket_sizes);
    for i in 1..n {
        if is_lms(&is_s_bits, i) {
            let c = sym(data, i);
            tails[c] -= 1;
            sa[tails[c] as usize] = i as u32;
        }
    }
    induce(&mut sa, &is_s_bits);

    let mut lms_count = 0usize;
    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms(&is_s_bits, p) {
            sa[lms_count] = p as u32;
            lms_count += 1;
        }
    }
    sa[lms_count..n].fill(u32::MAX);

    let mut cur_name = 0u32;
    let mut prev_lms = usize::MAX;
    for i in 0..lms_count {
        let p = sa[i] as usize;
        if prev_lms != usize::MAX {
            let mut same = true;
            let mut d = 0usize;
            loop {
                let a = prev_lms + d;
                let b = p + d;
                if sym(data, a) != sym(data, b) || get_s(&is_s_bits, a) != get_s(&is_s_bits, b) {
                    same = false;
                    break;
                }
                if d > 0 && (is_lms(&is_s_bits, a) || is_lms(&is_s_bits, b)) {
                    if is_lms(&is_s_bits, a) != is_lms(&is_s_bits, b) {
                        same = false;
                    }
                    break;
                }
                d += 1;
            }
            if !same {
                cur_name += 1;
            }
        }
        sa[lms_count + (p >> 1)] = cur_name;
        prev_lms = p;
    }

    let mut reduced = Vec::with_capacity(lms_count);
    for i in lms_count..n {
        let name = sa[i];
        if name != u32::MAX {
            reduced.push(name);
        }
    }
    let mut lms_pos = Vec::with_capacity(lms_count);
    for i in 1..n {
        if is_lms(&is_s_bits, i) {
            lms_pos.push(i as u32);
        }
    }

    let lms_sa = if (cur_name as usize) + 1 < lms_count {
        sais(&reduced, (cur_name as usize) + 1)
    } else {
        let mut direct = vec![0u32; lms_count];
        for (i, &name) in reduced.iter().enumerate() {
            direct[name as usize] = i as u32;
        }
        direct
    };

    sa.fill(u32::MAX);
    let mut tails = get_tails(&bucket_sizes);
    for i in (0..lms_count).rev() {
        let p = lms_pos[lms_sa[i] as usize];
        let c = sym(data, p as usize);
        tails[c] -= 1;
        sa[tails[c] as usize] = p;
    }
    induce(&mut sa, &is_s_bits);
    sa
}

const BWT_ANCHOR_MIN_LEN: usize = 1024 * 1024;
const BWT_ANCHOR_SEGMENTS: usize = 16;
const BWT_ANCHOR_COUNT: usize = BWT_ANCHOR_SEGMENTS - 1;
const BWT_ANCHOR_ALIGN_MASK: usize = 4095;

#[inline]
fn bwt_anchor_boundary(n: usize, k: usize, segs: usize) -> usize {
    ((n * (k + 1)) / segs) & !BWT_ANCHOR_ALIGN_MASK
}

fn bwt_encode_anchors(data: &[u8]) -> (Vec<u8>, u32, Vec<u32>) {
    let n = data.len();
    if n <= 1 {
        return (data.to_vec(), 0, Vec::new());
    }
    let sa = sais_u8(data);
    let mut out = Vec::with_capacity(n);
    let mut primary = 0u32;
    if n < BWT_ANCHOR_MIN_LEN {
        for (i, &p) in sa.iter().enumerate() {
            if p == 0 {
                primary = i as u32;
            } else {
                out.push(data[(p - 1) as usize]);
            }
        }
        return (out, primary, Vec::new());
    }
    let mut targets = [0u32; BWT_ANCHOR_COUNT];
    for k in 0..BWT_ANCHOR_COUNT {
        targets[k] = bwt_anchor_boundary(n, k, BWT_ANCHOR_SEGMENTS) as u32;
    }
    let mut anchors = vec![0u32; BWT_ANCHOR_COUNT];
    for (i, &p) in sa.iter().enumerate() {
        if p == 0 {
            primary = i as u32;
        } else {
            out.push(data[(p - 1) as usize]);
            if (p as usize & BWT_ANCHOR_ALIGN_MASK) == 0 {
                for k in 0..BWT_ANCHOR_COUNT {
                    if p == targets[k] {
                        anchors[k] = i as u32;
                        break;
                    }
                }
            }
        }
    }
    (out, primary, anchors)
}

fn bwt_encode(data: &[u8]) -> (Vec<u8>, u32) {
    let n = data.len();
    if n <= 1 {
        return (data.to_vec(), 0);
    }
    let sa = sais_u8(data);
    let mut out = Vec::with_capacity(n);
    let mut primary = 0u32;
    for (i, &p) in sa.iter().enumerate() {
        if p == 0 {
            primary = i as u32;
        } else {
            out.push(data[(p - 1) as usize]);
        }
    }
    (out, primary)
}

fn bwt_decode_anchors(last: &[u8], primary: u32, anchors: &[u32]) -> Vec<u8> {
    let n = last.len();
    let prim = primary as usize;
    if n <= 1 || anchors.is_empty() || n < BWT_ANCHOR_MIN_LEN || prim == 0 || prim > n {
        return bwt_decode(last, primary);
    }
    let segs = anchors.len() + 1;
    let mut bounds = Vec::with_capacity(segs + 1);
    bounds.push(0usize);
    for k in 0..anchors.len() {
        let b = bwt_anchor_boundary(n, k, segs);
        if b <= *bounds.last().unwrap() || b >= n {
            return bwt_decode(last, primary);
        }
        bounds.push(b);
    }
    bounds.push(n);

    let mut cnt = [0u32; 256];
    for &b in last {
        cnt[b as usize] += 1;
    }
    let mut starts = [0u32; 256];
    let mut sum = 1u32;
    for i in 0..256 {
        starts[i] = sum;
        sum += cnt[i];
    }

    let mut start_rows = Vec::with_capacity(segs);
    for &a in anchors {
        if a == 0 || (a as usize) > n || (a as usize) == prim {
            return bwt_decode(last, primary);
        }
        start_rows.push(a as usize);
    }
    start_rows.push(0usize);

    let mut out = vec![0u8; n];
    let num_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(8)
        .min(segs);

    if n < (1 << 24) {
        let mut lf = vec![0u32; n + 1];
        let mut pos = starts;
        for i in 0..n {
            let row = if i < prim { i } else { i + 1 };
            let b = last[i] as usize;
            lf[row] = (pos[b] << 8) | (b as u32);
            pos[b] += 1;
        }
        let lf_ref = lf.as_slice();
        let mut tasks: Vec<(usize, &mut [u8])> = Vec::with_capacity(segs);
        let mut rest = out.as_mut_slice();
        for s in 0..segs {
            let len = bounds[s + 1] - bounds[s];
            let (head, tail) = rest.split_at_mut(len);
            tasks.push((start_rows[s], head));
            rest = tail;
        }
        let per_thread = (segs + num_threads - 1) / num_threads;
        std::thread::scope(|scope| {
            let mut it = tasks.into_iter();
            for _ in 0..num_threads {
                let mut chunk: Vec<(usize, &mut [u8])> = Vec::with_capacity(per_thread);
                for _ in 0..per_thread {
                    if let Some(t) = it.next() {
                        chunk.push(t);
                    }
                }
                if chunk.is_empty() {
                    break;
                }
                scope.spawn(move || {
                    let mut ci = 0usize;
                    while ci + 1 < chunk.len() {
                        let (left, right) = chunk.split_at_mut(ci + 1);
                        let (mut c0, ref mut s0) = left[ci];
                        let (mut c1, ref mut s1) = right[0];
                        let mut i0 = s0.len();
                        let mut i1 = s1.len();
                        let common = i0.min(i1);
                        for _ in 0..common {
                            i0 -= 1;
                            i1 -= 1;
                            let e0 = lf_ref[c0];
                            let e1 = lf_ref[c1];
                            s0[i0] = (e0 & 0xFF) as u8;
                            s1[i1] = (e1 & 0xFF) as u8;
                            c0 = (e0 >> 8) as usize;
                            c1 = (e1 >> 8) as usize;
                        }
                        while i0 > 0 {
                            i0 -= 1;
                            let e0 = lf_ref[c0];
                            s0[i0] = (e0 & 0xFF) as u8;
                            c0 = (e0 >> 8) as usize;
                        }
                        while i1 > 0 {
                            i1 -= 1;
                            let e1 = lf_ref[c1];
                            s1[i1] = (e1 & 0xFF) as u8;
                            c1 = (e1 >> 8) as usize;
                        }
                        ci += 2;
                    }
                    if ci < chunk.len() {
                        let (mut c0, ref mut s0) = chunk[ci];
                        for i in (0..s0.len()).rev() {
                            let e0 = lf_ref[c0];
                            s0[i] = (e0 & 0xFF) as u8;
                            c0 = (e0 >> 8) as usize;
                        }
                    }
                });
            }
        });
        return out;
    }

    let mut lf = vec![0u32; n + 1];
    let mut pos = starts;
    for i in 0..n {
        let row = if i < prim { i } else { i + 1 };
        let b = last[i] as usize;
        lf[row] = pos[b];
        pos[b] += 1;
    }
    let lf_ref = lf.as_slice();
    let mut tasks: Vec<(usize, &mut [u8])> = Vec::with_capacity(segs);
    let mut rest = out.as_mut_slice();
    for s in 0..segs {
        let len = bounds[s + 1] - bounds[s];
        let (head, tail) = rest.split_at_mut(len);
        tasks.push((start_rows[s], head));
        rest = tail;
    }
    let per_thread = (segs + num_threads - 1) / num_threads;
    std::thread::scope(|scope| {
        let mut it = tasks.into_iter();
        for _ in 0..num_threads {
            let mut chunk: Vec<(usize, &mut [u8])> = Vec::with_capacity(per_thread);
            for _ in 0..per_thread {
                if let Some(t) = it.next() {
                    chunk.push(t);
                }
            }
            if chunk.is_empty() {
                break;
            }
            scope.spawn(move || {
                let mut ci = 0usize;
                while ci + 1 < chunk.len() {
                    let (left, right) = chunk.split_at_mut(ci + 1);
                    let (mut c0, ref mut s0) = left[ci];
                    let (mut c1, ref mut s1) = right[0];
                    let mut i0 = s0.len();
                    let mut i1 = s1.len();
                    let common = i0.min(i1);
                    for _ in 0..common {
                        i0 -= 1;
                        i1 -= 1;
                        let li0 = if c0 < prim { c0 } else { c0 - 1 };
                        let li1 = if c1 < prim { c1 } else { c1 - 1 };
                        s0[i0] = last[li0];
                        s1[i1] = last[li1];
                        c0 = lf_ref[c0] as usize;
                        c1 = lf_ref[c1] as usize;
                    }
                    while i0 > 0 {
                        i0 -= 1;
                        let li0 = if c0 < prim { c0 } else { c0 - 1 };
                        s0[i0] = last[li0];
                        c0 = lf_ref[c0] as usize;
                    }
                    while i1 > 0 {
                        i1 -= 1;
                        let li1 = if c1 < prim { c1 } else { c1 - 1 };
                        s1[i1] = last[li1];
                        c1 = lf_ref[c1] as usize;
                    }
                    ci += 2;
                }
                if ci < chunk.len() {
                    let (mut c0, ref mut s0) = chunk[ci];
                    for i in (0..s0.len()).rev() {
                        let li0 = if c0 < prim { c0 } else { c0 - 1 };
                        s0[i] = last[li0];
                        c0 = lf_ref[c0] as usize;
                    }
                }
            });
        }
    });
    out
}

fn bwt_decode(last: &[u8], primary: u32) -> Vec<u8> {
    let n = last.len();
    if n <= 1 {
        return last.to_vec();
    }
    let mut cnt = [0u32; 256];
    for &b in last {
        cnt[b as usize] += 1;
    }
    let mut starts = [0u32; 256];
    let mut sum = 1u32;
    for i in 0..256 {
        starts[i] = sum;
        sum += cnt[i];
    }

    let prim = primary as usize;
    if n < (1 << 24) {
        // Merged-TL: упаковываем (next_row << 8) | byte -> 1 случайное чтение памяти на байт вместо 2!
        let mut lf = vec![0u32; n + 1];
        let mut pos = starts;
        for i in 0..n {
            let row = if i < prim { i } else { i + 1 };
            let b = last[i] as usize;
            lf[row] = (pos[b] << 8) | (b as u32);
            pos[b] += 1;
        }
        let mut out = vec![0u8; n];
        let mut cur = 0usize;
        for i in (0..n).rev() {
            let entry = lf[cur];
            out[i] = (entry & 0xFF) as u8;
            cur = (entry >> 8) as usize;
        }
        return out;
    }

    let mut lf = vec![0u32; n + 1];
    let mut pos = starts;
    for i in 0..n {
        let row = if i < prim { i } else { i + 1 };
        let b = last[i] as usize;
        lf[row] = pos[b];
        pos[b] += 1;
    }

    let mut out = vec![0u8; n];
    let mut cur = 0usize;
    for i in (0..n).rev() {
        let last_idx = if cur < prim { cur } else { cur - 1 };
        out[i] = last[last_idx];
        cur = lf[cur] as usize;
    }
    out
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
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) / 4;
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

#[inline]
fn gap_bucket(g: i32) -> usize {
    match g {
        ..=3 => 0,
        4..=7 => 1,
        8..=15 => 2,
        16..=31 => 3,
        32..=63 => 4,
        _ => 5,
    }
}

#[inline]
fn run_bucket(r: i32) -> usize {
    match r {
        ..=4 => 0,
        5..=16 => 1,
        17..=48 => 2,
        _ => 3,
    }
}

struct BwtNsModel {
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
    fn enc_bit(rc: &mut RangeEncoder, dp: &mut DualProb, bit: bool) {
        rc.encode_bit(bit, dp.prob());
        dp.update(bit);
    }

    #[inline]
    fn dec_bit(rc: &mut RangeDecoder, dp: &mut DualProb) -> bool {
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
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) / 4;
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
        ewma_run[ch as usize] = (ewma_run[ch as usize] * 3 + (raw_extra.min(64) as i32) * 16) / 4;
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
    decompress_block_bwt_ns_inner(data, pos, orig_n, false, false)
}

fn decompress_block_bwt_ns_v31(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, true, false)
}

fn decompress_block_bwt_ns_v32(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_inner(data, pos, orig_n, true, true)
}

fn decompress_block_bwt_ns_inner(
    data: &[u8],
    pos: &mut usize,
    orig_n: usize,
    use_q20_sse: bool,
    use_v32: bool,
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
        let bwt = if use_v32 {
            decode_bwt_ns_v3_stream_impl::<AdapProb, true, true>(&mut rc, m, mask, n, num_cap)?
        } else if use_q20_sse {
            decode_bwt_ns_v3_stream_impl::<DualProb, true, false>(&mut rc, m, mask, n, num_cap)?
        } else {
            decode_bwt_ns_v3_stream_impl::<DualProb, false, false>(&mut rc, m, mask, n, num_cap)?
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
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) / 4;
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
        ewma_run[ch as usize] = (ewma_run[ch as usize] * 3 + (extra.min(64) as i32) * 16) / 4;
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
struct LogLut {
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
fn log_lut() -> &'static LogLut {
    static LUT: std::sync::OnceLock<LogLut> = std::sync::OnceLock::new();
    LUT.get_or_init(LogLut::new)
}

#[derive(Clone, Copy)]
struct LogMix2 {
    w: [i32; 2],
}
impl LogMix2 {
    const fn new(w0: i32, w1: i32) -> Self {
        Self { w: [w0 << 10, w1 << 10] }
    }
    #[inline(always)]
    fn predict(&self, lut: &LogLut, p0: u16, p1: u16) -> (u16, i32, i32) {
        let x0 = lut.stretch(p0);
        let x1 = lut.stretch(p1);
        let s = (((self.w[0] as i64) * (x0 as i64) + (self.w[1] as i64) * (x1 as i64)) >> 20) as i32;
        (lut.squash(s), x0, x1)
    }
    #[inline(always)]
    fn update(&mut self, bit: bool, p_mix: u16, x0: i32, x1: i32) {
        let err = if bit { 4096 - p_mix as i32 } else { -(p_mix as i32) };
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
        let err = if bit { 4096 - p_mix as i32 } else { -(p_mix as i32) };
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
        let err = if bit { 4096 - p_mix as i32 } else { -(p_mix as i32) };
        self.w[0] = (self.w[0] + (err * x[0]) / 512).clamp(0, 2048 << 10);
        self.w[1] = (self.w[1] + (err * x[1]) / 512).clamp(0, 2048 << 10);
        self.w[2] = (self.w[2] + (err * x[2]) / 512).clamp(0, 2048 << 10);
        self.w[3] = (self.w[3] + (err * x[3]) / 512).clamp(0, 2048 << 10);
    }
}

#[derive(Clone, Copy)]
struct SseRow {
    p: [u16; 17],
}
impl SseRow {
    fn new(lut: &LogLut) -> Self {
        let mut p = [0u16; 17];
        for i in 0..17 {
            let x = (i as i32 - 8) * 256;
            p[i] = lut.squash(x) << 4;
        }
        Self { p }
    }
    #[inline(always)]
    fn refine(&self, lut: &LogLut, prob: u16) -> (u16, usize, u32) {
        let st = (lut.stretch(prob) + 2048).clamp(0, 4095) as u32;
        let idx = ((st >> 8) as usize).min(15);
        let frac = st & 255;
        let p0 = self.p[idx] as u32;
        let p1 = self.p[idx + 1] as u32;
        let interp = ((p0 * (256 - frac) + p1 * frac) >> 12).clamp(1, 4095) as u16;
        let out = (((interp as u32 * 3 + prob as u32) >> 2) as u16).clamp(1, 4095);
        (out, idx, frac)
    }
    #[inline(always)]
    fn update(&mut self, bit: bool, idx: usize, frac: u32) {
        let slot = if frac >= 128 { idx + 1 } else { idx };
        let v = self.p[slot] as u32;
        self.p[slot] = if bit {
            (v + ((65535 - v) >> 6)) as u16
        } else {
            (v - (v >> 6)) as u16
        };
    }
}

#[inline(always)]
fn bwt_ns_v31_o2_hash(prev2: u8, prev: u8, top_src: usize) -> usize {
    ((prev2 as usize).wrapping_mul(131) ^ ((prev as usize) << 2) ^ (top_src * 257)) & 1023
}

// --- BWT-NS v3 / v3.1 (v0.24.0–v0.28.0): Order-2 last_after2 + адаптивное дерево rank_bits + Q20 LogMix + 17-pt SSE ---
#[inline]
fn bwt_ns_v3_ch_class(c: u8) -> usize {
    match c {
        0 => 0,
        b'\n' | b'\r' | b'\t' | b' ' => 1,
        b'0'..=b'9' => 2,
        b'a'..=b'z' => 3,
        b'A'..=b'Z' => 4,
        b'"' | b',' | b':' | b'{' | b'}' | b'[' | b']' | b'<' | b'>' | b'/' => 5,
        33..=126 => 6,
        _ => 7,
    }
}

trait ProbCell: Copy {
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

struct BwtNsV3Model<P: ProbCell> {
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
}

impl<P: ProbCell> BwtNsV3Model<P> {
    fn new(use_q20_sse: bool, use_v32: bool) -> Self {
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
    fn enc_dp_sse(rc: &mut RangeEncoder, lut: &LogLut, sse: &mut SseRow, dp: &mut P, bit: bool) {
        let (ps, idx, frac) = sse.refine(lut, dp.prob());
        rc.encode_bit(bit, ps);
        sse.update(bit, idx, frac);
        dp.update(bit);
    }

    #[inline(always)]
    fn dec_dp_sse(rc: &mut RangeDecoder, lut: &LogLut, sse: &mut SseRow, dp: &mut P) -> bool {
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
    fn enc_lmix2_sse(rc: &mut RangeEncoder, lut: &LogLut, m: &mut LogMix2, sse: &mut SseRow, a: &mut P, b: &mut P, bit: bool) {
        let (pm, x0, x1) = m.predict(lut, a.prob(), b.prob());
        let (ps, idx, frac) = sse.refine(lut, pm);
        rc.encode_bit(bit, ps);
        m.update(bit, pm, x0, x1);
        sse.update(bit, idx, frac);
        a.update(bit);
        b.update(bit);
    }

    #[inline(always)]
    fn dec_lmix2_sse(rc: &mut RangeDecoder, lut: &LogLut, m: &mut LogMix2, sse: &mut SseRow, a: &mut P, b: &mut P) -> bool {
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

#[cfg(test)]
fn encode_bwt_ns_v3_payload(bwt: &[u8], primary: u32, num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<DualProb, false, false>(bwt, primary, &[], num_cap)
}

fn encode_bwt_ns_v31_payload(bwt: &[u8], primary: u32, num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<DualProb, true, false>(bwt, primary, &[], num_cap)
}

fn encode_bwt_ns_v32_payload(bwt: &[u8], primary: u32, anchors: &[u32], num_cap: usize) -> Vec<u8> {
    encode_bwt_ns_v3_payload_impl::<AdapProb, true, true>(bwt, primary, anchors, num_cap)
}

fn encode_bwt_ns_v3_payload_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool>(
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_cap: usize,
) -> Vec<u8> {
    let (m, mask, rc_bytes) = encode_bwt_ns_v3_stream_impl::<P, Q20_SSE, V32, false>(bwt, num_cap, None, None);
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

fn encode_bwt_ns_v3_stream_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool, const PROFILE: bool>(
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

    let mut symbols: Vec<(u8, i32, i32)> = Vec::with_capacity(256);
    for b in 0..256usize {
        if (mask[b >> 3] & (1 << (b & 7))) != 0 {
            symbols.push((b as u8, -1, 0));
        }
    }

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
    let mut mdl = BwtNsV3Model::<P>::new(Q20_SSE, V32);
    let mut rc = RangeEncoder::with_capacity(n / 3 + 64);
    let mut r0_hist = 0usize;
    let mut run_hist = 0usize;
    let mut num_hist = 0usize;
    let mut prev_ch = 0u8;
    let mut prev2_ch = 0u8;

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
            let mut min_key = u64::MAX;
            let mut top_ch = 0u8;

            for i in (0..symbols.len()).rev() {
                let (c, bar, base_sc) = symbols[i];
                if bar < pos_i32 {
                    let mut sc = if bar < 0 {
                        1_000_000_000u64
                    } else {
                        (pos_i32 + base_sc) as u64
                    };
                    let mut src = 0u64;
                    if bar >= 0 && (smask[(c >> 6) as usize] & (1u64 << (c & 63))) != 0 {
                        if pos > 1 && c == la2[0] {
                            sc >>= 3;
                            src = if c == la[0] { 3 } else { 2 };
                        } else if c == la[0] {
                            sc >>= 2;
                            src = 1;
                        } else if pos > 1 && c == la2[1] {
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
                    }
                    let k = (sc << 10) | ((3 - src) << 8) | (el_len as u64);
                    keys[el_len] = k;
                    if k < min_key {
                        min_key = k;
                        top_ch = c;
                    }
                    if c == ch {
                        target_sym_idx = i;
                        target_key = k;
                    }
                    el_len += 1;
                }
            }

            if el_len > 1 {
                let mut rank = 0usize;
                if target_key != min_key {
                    for j in 0..el_len {
                        if keys[j] < target_key {
                            rank += 1;
                        }
                    }
                }
                let el_b = sym_len_context(el_len) as usize;
                let top_src = (3 - ((min_key >> 8) & 3)) as usize;
                let rh = r0_hist & 7;
                let rh2 = r0_hist & 3;

                let is_r0 = rank == 0;
                #[cfg(test)]
                let b_r0 = if PROFILE { rc.approx_bytes() } else { 0 };
                let r0_idx = (el_b * 8 + rh) * 4 + top_src;
                if Q20_SSE {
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
                    if Q20_SSE {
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
                                    if V32 {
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
                                for b in (0..bits).rev() {
                                    let mid = (lo + hi) >> 1;
                                    let bit = ((off >> b) & 1) != 0;
                                    if max_off > mid {
                                        if V32 {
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
        prev2_ch = prev_ch;
        prev_ch = ch;

        if prev_pos[ch as usize] >= 0 {
            let g = pos_i32 - prev_pos[ch as usize];
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) / 4;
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
        if Q20_SSE {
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
                let is_eq1 = raw_extra == 1;
                BwtNsV3Model::enc_lmix2_sse(
                    &mut rc,
                    lut,
                    &mut mdl.mix_run_eq1[mc],
                    &mut mdl.sse_run_eq1[mc],
                    &mut mdl.run_eq1_g[eq_g],
                    &mut mdl.run_eq1_ch[eq_ch],
                    is_eq1,
                );
                if is_eq1 {
                    0
                } else {
                    let is_eq2 = raw_extra == 2;
                    BwtNsV3Model::enc_lmix2_sse(
                        &mut rc,
                        lut,
                        &mut mdl.mix_run_eq2[mc],
                        &mut mdl.sse_run_eq2[mc],
                        &mut mdl.run_eq2_g[eq_g],
                        &mut mdl.run_eq2_ch[eq_ch],
                        is_eq2,
                    );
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
                    if Q20_SSE {
                        BwtNsV3Model::enc_dp_sse(&mut rc, lut, &mut mdl.sse_run_digit[cls], &mut mdl.run_digit[(d_idx * 8 + cls) * 4 + rb], d_bit);
                    } else {
                        BwtNsV3Model::enc_dp(&mut rc, &mut mdl.run_digit[(d_idx * 8 + cls) * 4 + rb], d_bit);
                    }
                    let cont = extra > 0;
                    let cont_idx = ((d_idx * 2 + (d_bit as usize)) * 4 + rb) * 2 + (from_sym as usize);
                    if Q20_SSE {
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
        ewma_run[ch as usize] = (ewma_run[ch as usize] * 3 + (raw_extra.min(64) as i32) * 16) / 4;
        run_hist = ((run_hist << 1) | (had_run as usize)) & 7;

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
            if Q20_SSE {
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
                    symbols.push((ch, barrier, ewma_gap[ch as usize] - barrier));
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
    encode_bwt_ns_v3_multiray_payload_impl::<DualProb, true, false>(bwt, primary, &[], num_cap, num_rays)
}

fn encode_bwt_ns_v32_multiray_payload(
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_cap: usize,
    num_rays: usize,
) -> Option<Vec<u8>> {
    encode_bwt_ns_v3_multiray_payload_impl::<AdapProb, true, true>(bwt, primary, anchors, num_cap, num_rays)
}

fn encode_bwt_ns_v3_multiray_payload_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool>(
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
                    encode_bwt_ns_v3_stream_impl::<P, Q20_SSE, V32, false>(&rev_buf, num_cap, Some(mask_ref), None)
                } else {
                    encode_bwt_ns_v3_stream_impl::<P, Q20_SSE, V32, false>(slice, num_cap, Some(mask_ref), None)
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
    decompress_block_bwt_ns_v3_multiray_impl::<DualProb, true, false>(data, pos, orig_n)
}

fn decompress_block_bwt_ns_v32_multiray(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    decompress_block_bwt_ns_v3_multiray_impl::<AdapProb, true, true>(data, pos, orig_n)
}

fn decompress_block_bwt_ns_v3_multiray_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool>(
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
                let mut part = decode_bwt_ns_v3_stream_impl::<P, Q20_SSE, V32>(&mut rc, rm, mask, rn, num_cap)?;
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

fn decode_bwt_ns_v3_stream_impl<P: ProbCell, const Q20_SSE: bool, const V32: bool>(
    rc: &mut RangeDecoder,
    m: usize,
    mask: &[u8],
    n: usize,
    num_cap: usize,
) -> Result<Vec<u8>, String> {
    let mut symbols: Vec<(u8, i32, i32)> = Vec::with_capacity(256);
    for b in 0..256usize {
        if (mask[b >> 3] & (1 << (b & 7))) != 0 {
            symbols.push((b as u8, -1, 0));
        }
    }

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
    let mut mdl = BwtNsV3Model::<P>::new(Q20_SSE, V32);
    let mut r0_hist = 0usize;
    let mut run_hist = 0usize;
    let mut num_hist = 0usize;
    let mut prev_ch = 0u8;
    let mut prev2_ch = 0u8;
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

            for i in (0..symbols.len()).rev() {
                let (c, bar, base_sc) = symbols[i];
                if bar < pos_i32 {
                    let mut sc = if bar < 0 {
                        1_000_000_000u64
                    } else {
                        (pos_i32 + base_sc) as u64
                    };
                    let mut src = 0u64;
                    if bar >= 0 && (smask[(c >> 6) as usize] & (1u64 << (c & 63))) != 0 {
                        if cur_pos > 1 && c == la2[0] {
                            sc >>= 3;
                            src = if c == la[0] { 3 } else { 2 };
                        } else if c == la[0] {
                            sc >>= 2;
                            src = 1;
                        } else if cur_pos > 1 && c == la2[1] {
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
                    }
                    let it = (sc << 18) | ((3 - src) << 16) | ((el_len as u64) << 8) | (i as u64);
                    items[el_len] = it;
                    if it < min_item {
                        min_item1 = min_item;
                        min_item = it;
                    } else if it < min_item1 {
                        min_item1 = it;
                    }
                    el_len += 1;
                }
            }

            if el_len == 0 {
                return Err("Повреждённый поток BWT-NS v3: пустой список кандидатов".into());
            }

            let chosen_sym_idx = if el_len == 1 {
                (items[0] & 0xFF) as usize
            } else {
                let el_b = sym_len_context(el_len) as usize;
                let top_src = (3 - ((min_item >> 16) & 3)) as usize;
                let rh = r0_hist & 7;
                let rh2 = r0_hist & 3;

                let r0_idx = (el_b * 8 + rh) * 4 + top_src;
                let is_r0 = if Q20_SSE {
                    let m0_idx = el_b * 4 + top_src;
                    let top_ch = symbols[(min_item & 0xFF) as usize].0;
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
                    || if Q20_SSE {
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
                        let eq = if V32 {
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
                    for b in (0..bits).rev() {
                        let mid = (lo + hi) >> 1;
                        let bit = if max_off > mid {
                            if V32 {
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

                let chosen_item = match rank {
                    0 => min_item,
                    1 => min_item1,
                    2 => {
                        let mut m0 = u64::MAX;
                        let mut m1 = u64::MAX;
                        let mut m2 = u64::MAX;
                        for j in 0..el_len {
                            let v = items[j];
                            if v < m0 { m2 = m1; m1 = m0; m0 = v; }
                            else if v < m1 { m2 = m1; m1 = v; }
                            else if v < m2 { m2 = v; }
                        }
                        m2
                    }
                    _ => {
                        let (_, nth, _) = items[..el_len].select_nth_unstable(rank);
                        *nth
                    }
                };
                (chosen_item & 0xFF) as usize
            };
            let (c, _, _) = symbols.remove(chosen_sym_idx);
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
        prev2_ch = prev_ch;
        prev_ch = ch;

        if prev_pos[ch as usize] >= 0 {
            let g = pos_i32 - prev_pos[ch as usize];
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) / 4;
        }
        prev_pos[ch as usize] = pos_i32;

        // 1. Декодирование серии extra
        let cls = bwt_ns_v3_ch_class(ch);
        let rb = run_bucket(ewma_run[ch as usize]);
        let run_ctx = ((from_sym as usize) * 4 + rb) * 8 + (run_hist & 7);
        let ch_ctx = (ch as usize) * 8 + (from_sym as usize) * 4 + (run_hist & 3);
        let mc = cls * 2 + (from_sym as usize);
        let had_run = if Q20_SSE {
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
                if BwtNsV3Model::dec_lmix2_sse(
                    rc,
                    lut,
                    &mut mdl.mix_run_eq1[mc],
                    &mut mdl.sse_run_eq1[mc],
                    &mut mdl.run_eq1_g[eq_g],
                    &mut mdl.run_eq1_ch[eq_ch],
                ) {
                    extra = 1;
                    false
                } else if BwtNsV3Model::dec_lmix2_sse(
                    rc,
                    lut,
                    &mut mdl.mix_run_eq2[mc],
                    &mut mdl.sse_run_eq2[mc],
                    &mut mdl.run_eq2_g[eq_g],
                    &mut mdl.run_eq2_ch[eq_ch],
                ) {
                    extra = 2;
                    false
                } else {
                    extra = 2;
                    true
                }
            } else {
                true
            };
            if decode_tail {
                let mut weight = 1usize;
                let mut depth = 0usize;
                loop {
                    let d_idx = depth.min(15);
                    let d_bit = if Q20_SSE {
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
                    let cont = if Q20_SSE {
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
        ewma_run[ch as usize] = (ewma_run[ch as usize] * 3 + (extra.min(64) as i32) * 16) / 4;
        run_hist = ((run_hist << 1) | (had_run as usize)) & 7;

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
            let is_num = if Q20_SSE {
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
                    symbols.push((ch, barrier, ewma_gap[ch as usize] - barrier));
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

// --- Режим 4 (NS12 v0.14): LZ-DualProb (rep0..rep3 + pos&3 + match_byte + align_probs + lazy) ---
const LZ_MAX_LEN: usize = 273;
const LZ_HASH3_BITS: usize = 18;
const LZ_HASH3_SIZE: usize = 1 << LZ_HASH3_BITS;
const LZ_HASH4_BITS: usize = 22;
const LZ_HASH4_SIZE: usize = 1 << LZ_HASH4_BITS;
const LZ_HASH8_BITS: usize = 21;
const LZ_HASH8_SIZE: usize = 1 << LZ_HASH8_BITS;

#[inline]
fn lz_hash3(data: &[u8], i: usize) -> usize {
    let v = (data[i] as u32) | ((data[i + 1] as u32) << 8) | ((data[i + 2] as u32) << 16);
    (v.wrapping_mul(0x9E37_79B1) >> (32 - LZ_HASH3_BITS)) as usize
}

#[inline]
fn lz_hash4(data: &[u8], i: usize) -> usize {
    let v = u32::from_ne_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
    (v.wrapping_mul(0x9E37_79B1) >> (32 - LZ_HASH4_BITS)) as usize
}

#[inline]
fn lz_hash8(data: &[u8], i: usize) -> usize {
    let v = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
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
    prob_price: [u32; 4096], // 1 бит = 64 единицы цены (6 дробных бит)
}

impl LzPriceTable {
    fn new() -> Self {
        let mut t = [0u32; 4096];
        for p in 1..4096usize {
            let bits = -((p as f64) / 4096.0).log2();
            t[p] = (bits * 64.0).round() as u32;
        }
        t[0] = t[1];
        Self { prob_price: t }
    }

    #[inline]
    fn bit_price(&self, dp: &DualProb, bit: bool) -> u32 {
        let p = dp.prob() as usize;
        self.prob_price[if bit { p } else { 4096 - p }]
    }

    #[inline]
    fn prob_bit_price(&self, p: u16, bit: bool) -> u32 {
        let p = p as usize;
        self.prob_price[if bit { p } else { 4096 - p }]
    }
}

struct LzDpModel {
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
            let lut = log_lut();
            BwtNsV3Model::enc_lmix2_sse(
                rc,
                lut,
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
            let lut = log_lut();
            BwtNsV3Model::dec_lmix2_sse(
                rc,
                lut,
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
            BwtNsV3Model::enc_dp_sse(rc, log_lut(), &mut self.sse_is_rep[state & 3], &mut self.is_rep[state], bit);
        } else {
            BwtNsModel::enc_bit(rc, &mut self.is_rep[state], bit);
        }
    }

    #[inline(always)]
    fn dec_is_rep(&mut self, rc: &mut RangeDecoder, state: usize) -> bool {
        if self.use_q20_sse {
            BwtNsV3Model::dec_dp_sse(rc, log_lut(), &mut self.sse_is_rep[state & 3], &mut self.is_rep[state])
        } else {
            BwtNsModel::dec_bit(rc, &mut self.is_rep[state])
        }
    }

    #[inline(always)]
    fn enc_is_rep0(&mut self, rc: &mut RangeEncoder, state: usize, bit: bool) {
        if self.use_q20_sse {
            BwtNsV3Model::enc_dp_sse(rc, log_lut(), &mut self.sse_is_rep0[state & 3], &mut self.is_rep0[state], bit);
        } else {
            BwtNsModel::enc_bit(rc, &mut self.is_rep0[state], bit);
        }
    }

    #[inline(always)]
    fn dec_is_rep0(&mut self, rc: &mut RangeDecoder, state: usize) -> bool {
        if self.use_q20_sse {
            BwtNsV3Model::dec_dp_sse(rc, log_lut(), &mut self.sse_is_rep0[state & 3], &mut self.is_rep0[state])
        } else {
            BwtNsModel::dec_bit(rc, &mut self.is_rep0[state])
        }
    }

    #[inline(always)]
    fn enc_is_rep0_long(&mut self, rc: &mut RangeEncoder, state: usize, ps: usize, bit: bool) {
        let idx = state * self.pos_states + ps;
        if self.use_q20_sse {
            BwtNsV3Model::enc_dp_sse(rc, log_lut(), &mut self.sse_is_rep0_long[state & 3], &mut self.is_rep0_long[idx], bit);
        } else {
            BwtNsModel::enc_bit(rc, &mut self.is_rep0_long[idx], bit);
        }
    }

    #[inline(always)]
    fn dec_is_rep0_long(&mut self, rc: &mut RangeDecoder, state: usize, ps: usize) -> bool {
        let idx = state * self.pos_states + ps;
        if self.use_q20_sse {
            BwtNsV3Model::dec_dp_sse(rc, log_lut(), &mut self.sse_is_rep0_long[state & 3], &mut self.is_rep0_long[idx])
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
            let lut = log_lut();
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
            let lut = log_lut();
            let probs = &mut self.lit_probs[ctx];
            let p_prev = &mut self.lit_prev[prev_byte as usize];
            let mut sym = 1usize;
            let mut matched = state >= 7;
            for i in (0..8).rev() {
                let bit_idx = 7 - i;
                let (idx, mflag) = if matched {
                    let mb = ((match_byte >> i) & 1) as usize;
                    (((1 + mb) << 8) + sym, 1usize)
                } else {
                    (sym, 0usize)
                };
                let s_idx = mflag * 8 + bit_idx;
                let bit = BwtNsV3Model::dec_lmix2_sse(
                    rc,
                    lut,
                    &mut self.mix_lit2[s_idx],
                    &mut self.sse_lit[s_idx],
                    &mut probs[idx],
                    &mut p_prev[sym],
                );
                if matched && (bit as usize) != (((match_byte >> i) & 1) as usize) {
                    matched = false;
                }
                sym = (sym << 1) | (bit as usize);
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
            let lut = log_lut();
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
            let lut = log_lut();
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

    #[inline]
    fn lit_price(&self, pt: &LzPriceTable, lit: u8, prev_byte: u8, pos_state: usize, state: usize, match_byte: u8) -> u32 {
        let ctx = (pos_state << 2) | ((prev_byte >> 6) as usize);
        let probs = &self.lit_probs[ctx];
        let mut sym = 1usize;
        let mut pr = 0u32;
        if self.use_q20_sse {
            let p_prev = &self.lit_prev[prev_byte as usize];
            let mut matched = state >= 7;
            if self.fast_price {
                for i in (0..8).rev() {
                    let bit = ((lit >> i) & 1) != 0;
                    let idx = if matched {
                        let mb = ((match_byte >> i) & 1) as usize;
                        ((1 + mb) << 8) + sym
                    } else {
                        sym
                    };
                    let pm = (probs[idx].prob() + p_prev[sym].prob()) >> 1;
                    pr += pt.prob_bit_price(pm, bit);
                    if matched && (bit as usize) != (((match_byte >> i) & 1) as usize) {
                        matched = false;
                    }
                    sym = (sym << 1) | (bit as usize);
                }
                return pr;
            }
            let lut = log_lut();
            for i in (0..8).rev() {
                let bit = ((lit >> i) & 1) != 0;
                let bit_idx = 7 - i;
                let (idx, mflag) = if matched {
                    let mb = ((match_byte >> i) & 1) as usize;
                    (((1 + mb) << 8) + sym, 1usize)
                } else {
                    (sym, 0usize)
                };
                let (pm, _, _) = self.mix_lit2[mflag * 8 + bit_idx].predict(lut, probs[idx].prob(), p_prev[sym].prob());
                pr += pt.prob_bit_price(pm, bit);
                if matched && (bit as usize) != (((match_byte >> i) & 1) as usize) {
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

    #[inline]
    fn is_match_price(&self, pt: &LzPriceTable, state: usize, pos_state: usize, prev_byte: u8, bit: bool) -> u32 {
        let idx = state * self.pos_states + pos_state;
        if self.use_q20_sse {
            let pm = if self.fast_price {
                (self.is_match[idx].prob() * 3 + self.is_match_prev[(prev_byte >> 2) as usize].prob()) >> 2
            } else {
                self.mix_is_match[state]
                    .predict(
                        log_lut(),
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

#[inline]
fn lz_match_len(data: &[u8], a: usize, b: usize, max_len: usize) -> usize {
    let mut k = 0usize;
    while k + 8 <= max_len {
        let va = u64::from_ne_bytes(data[a + k..a + k + 8].try_into().unwrap());
        let vb = u64::from_ne_bytes(data[b + k..b + k + 8].try_into().unwrap());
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
    while k < max_len && data[a + k] == data[b + k] {
        k += 1;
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
}

impl Bt4Matcher {
    fn new(n: usize, use_head8: bool) -> Self {
        let win = n.min(LZ_PREV_WIN);
        Self {
            head3: vec![u32::MAX; LZ_HASH3_SIZE],
            head4: vec![u32::MAX; LZ_HASH4_SIZE],
            head8: if use_head8 {
                vec![[u32::MAX; 4]; LZ_HASH8_SIZE]
            } else {
                Vec::new()
            },
            son: vec![u32::MAX; win * 2],
        }
    }

    #[inline]
    fn skip(&mut self, data: &[u8], pos: usize, depth_limit: usize, skip_odd_h8: bool) {
        let n = data.len();
        let max_len = (n - pos).min(LZ_MAX_LEN);
        if max_len >= 3 {
            self.head3[lz_hash3(data, pos)] = pos as u32;
        }
        if max_len >= 4 {
            let h4 = lz_hash4(data, pos);
            let mut cur = self.head4[h4];
            self.head4[h4] = pos as u32;
            let pos_slot = pos & LZ_PREV_MASK;
            let mut ptr0 = pos_slot * 2 + 1;
            let mut ptr1 = pos_slot * 2;
            let mut len0 = 0usize;
            let mut len1 = 0usize;
            let mut count = depth_limit;
            loop {
                if cur == u32::MAX || count == 0 {
                    self.son[ptr0] = u32::MAX;
                    self.son[ptr1] = u32::MAX;
                    break;
                }
                let p = cur as usize;
                if p >= pos || pos - p >= LZ_PREV_WIN {
                    self.son[ptr0] = u32::MAX;
                    self.son[ptr1] = u32::MAX;
                    break;
                }
                count -= 1;
                let p_slot = p & LZ_PREV_MASK;
                let mut l = len0.min(len1);
                l += lz_match_len(data, p + l, pos + l, max_len - l);
                if l == LZ_MAX_LEN {
                    self.son[ptr1] = self.son[p_slot * 2];
                    self.son[ptr0] = self.son[p_slot * 2 + 1];
                    break;
                }
                if l == max_len {
                    self.son[ptr0] = u32::MAX;
                    self.son[ptr1] = u32::MAX;
                    break;
                }
                if data[p + l] < data[pos + l] {
                    self.son[ptr1] = cur;
                    ptr1 = p_slot * 2 + 1;
                    cur = self.son[ptr1];
                    len1 = l;
                } else {
                    self.son[ptr0] = cur;
                    ptr0 = p_slot * 2;
                    cur = self.son[ptr0];
                    len0 = l;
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

    #[inline]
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

        let h3 = lz_hash3(data, pos);
        let p3 = self.head3[h3];
        self.head3[h3] = pos as u32;
        if max_dist3 > 0 && p3 != u32::MAX {
            let p = p3 as usize;
            if p < pos {
                let dist = pos - p;
                if dist <= max_dist3
                    && data[p] == data[pos]
                    && data[p + 1] == data[pos + 1]
                    && data[p + 2] == data[pos + 2]
                {
                    let l = 3 + lz_match_len(data, p + 3, pos + 3, max_len - 3);
                    out.push((l, dist));
                    best_len = l;
                }
            }
        }

        if max_len >= 4 {
            let h4 = lz_hash4(data, pos);
            let mut cur = self.head4[h4];
            self.head4[h4] = pos as u32;
            let pos_slot = pos & LZ_PREV_MASK;
            let mut ptr0 = pos_slot * 2 + 1;
            let mut ptr1 = pos_slot * 2;
            let mut len0 = 0usize;
            let mut len1 = 0usize;
            let mut count = depth_limit;
            loop {
                if cur == u32::MAX || count == 0 {
                    self.son[ptr0] = u32::MAX;
                    self.son[ptr1] = u32::MAX;
                    break;
                }
                let p = cur as usize;
                if p >= pos || pos - p >= LZ_PREV_WIN {
                    self.son[ptr0] = u32::MAX;
                    self.son[ptr1] = u32::MAX;
                    break;
                }
                count -= 1;
                let p_slot = p & LZ_PREV_MASK;
                let mut l = len0.min(len1);
                l += lz_match_len(data, p + l, pos + l, max_len - l);
                if l > best_len && l >= 4 {
                    debug_assert_eq!(&data[p..p + l], &data[pos..pos + l], "BT4 phantom match");
                    out.push((l, pos - p));
                    best_len = l;
                    if l >= stop_len {
                        if l == LZ_MAX_LEN {
                            self.son[ptr1] = self.son[p_slot * 2];
                            self.son[ptr0] = self.son[p_slot * 2 + 1];
                        } else {
                            self.son[ptr0] = u32::MAX;
                            self.son[ptr1] = u32::MAX;
                        }
                        break;
                    }
                } else if l == max_len {
                    if l == LZ_MAX_LEN {
                        self.son[ptr1] = self.son[p_slot * 2];
                        self.son[ptr0] = self.son[p_slot * 2 + 1];
                    } else {
                        self.son[ptr0] = u32::MAX;
                        self.son[ptr1] = u32::MAX;
                    }
                    break;
                }
                if data[p + l] < data[pos + l] {
                    self.son[ptr1] = cur;
                    ptr1 = p_slot * 2 + 1;
                    cur = self.son[ptr1];
                    len1 = l;
                } else {
                    self.son[ptr0] = cur;
                    ptr0 = p_slot * 2;
                    cur = self.son[ptr0];
                    len0 = l;
                }
            }
        }

        if !self.head8.is_empty() && max_len >= 8 {
            let h8 = lz_hash8(data, pos);
            if use_head8_lookup && best_len < stop_len {
                let slots = self.head8[h8];
                let target8 = u64::from_ne_bytes(data[pos..pos + 8].try_into().unwrap());
                let mut target_end = data[pos + best_len];
                for &sp in &slots {
                    if sp == u32::MAX {
                        break;
                    }
                    let p = sp as usize;
                    if p >= pos {
                        continue;
                    }
                    if (best_len < 8 || data[p + best_len] == target_end)
                        && u64::from_ne_bytes(data[p..p + 8].try_into().unwrap()) == target8
                    {
                        let l = 8 + lz_match_len(data, p + 8, pos + 8, max_len - 8);
                        if l > best_len {
                            out.push((l, pos - p));
                            best_len = l;
                            if best_len >= stop_len {
                                break;
                            }
                            target_end = data[pos + best_len];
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

fn encode_lz_dp_payload_fast_inner(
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

fn encode_lz_dp_payload(raw_data: &[u8]) -> Vec<u8> {
    encode_lz_dp_payload_level(raw_data, 2)
}

fn encode_lz_dp_payload_level(raw_data: &[u8], level: u8) -> Vec<u8> {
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
    let mut mf = Bt4Matcher::new(n, ultra || n >= 1024 * 1024);

    lz_flags |= 4; // v0.28.0: Q20 LogMix2 + 17-pt SSE
    let mut model = LzDpModel::new(pos_states, true);
    model.fast_price = !ultra;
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
                state = lz_state_rep(state);
                pos += len;
            } else {
                let (len, dist) = *matches.last().unwrap();
                model.enc_is_match(&mut rc, state, ps, prev_byte, true);
                model.enc_is_rep(&mut rc, state, false);
                model.match_len.encode(&mut rc, len, ps);
                model.encode_dist(&mut rc, dist, len);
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
                    let pr = lit_p0 + model.rep_price(&pt, 0, st_lit0, ps1, data[pos]) + model.rep_len.price(&pt, l2, ps1);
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
                let pr = base_p + model.rep_len.price(&pt, l, ps0);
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
                        + model.rep_len.price(&pt, rl, ps0)
                        + lit_p
                        + model.rep_price(&pt, 0, st2, ps2, data[p_mid])
                        + model.rep_len.price(&pt, l2, ps2);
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
            for l in start_l..=ml {
                let pr = match_hdr0 + model.match_len.price(&pt, l, ps0) + model.dist_price(&pt, md, l);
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
                        + model.match_len.price(&pt, ml, ps0)
                        + model.dist_price(&pt, md, ml)
                        + lit_p
                        + model.rep_price(&pt, 0, st2, ps2, data[p_mid])
                        + model.rep_len.price(&pt, l2, ps2);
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
            let cur_node = opt[cur];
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
                    let pr = lp + model.rep_price(&pt, 0, st_lit, ps1, data[p_abs]) + model.rep_len.price(&pt, l2, ps1);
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

            // 2. Short rep0 & full rep0..3 (+ мостик Rep + Lit + Rep0)
            for r in 0..4 {
                let d = cur_reps[r] as usize;
                if d <= p_abs && data[p_abs - d] == data[p_abs] {
                    let rl = 1 + lz_match_len(data, p_abs - d + 1, p_abs + 1, max_rem - 1);
                    if r == 0 {
                        let srp = cur_price + model.short_rep_price(&pt, cur_state, ps, pb);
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
                        let base_p = cur_price + model.rep_price(&pt, r, cur_state, ps, pb);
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
                            let pr = base_p + model.rep_len.price(&pt, l, ps);
                            if pr < opt[cur + l].price {
                                opt[cur + l] = LzOptNode {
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
                                    + model.rep_len.price(&pt, rl, ps)
                                    + lit_p
                                    + model.rep_price(&pt, 0, st2, ps2, data[p_mid])
                                    + model.rep_len.price(&pt, l2, ps2);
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
                let mhdr = cur_price
                    + model.is_match_price(&pt, cur_state, ps, pb, true)
                    + pt.bit_price(&model.is_rep[cur_state], false);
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
                    for l in start_l..=ml {
                        let pr = mhdr + model.match_len.price(&pt, l, ps) + model.dist_price(&pt, md, l);
                        if pr < opt[cur + l].price {
                            opt[cur + l] = LzOptNode {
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
                                + model.match_len.price(&pt, ml, ps)
                                + model.dist_price(&pt, md, ml)
                                + lit_p
                                + model.rep_price(&pt, 0, st2, ps2, data[p_mid])
                                + model.rep_len.price(&pt, l2, ps2);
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
                    model.encode_dist(&mut rc, dist, step_len);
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
    // Быстрая самопроверка декодированием (~300 МБ/с, <0.5% от времени сжатия):
    // гарантирует отсутствие тихой порчи данных в оптимальном парсере LZ-DualProb.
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

fn decompress_lz_dp<const EXACT: bool>(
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

    let mut next_cancel_check = 0;
    while out.len() < orig_n {
        let cur_pos = out.len();
        if cur_pos >= next_cancel_check {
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

    if EXACT && (rc.ptr != rc.data.len() || rc.code != 0) {
        return Err("Некорректное завершение потока LZ-DualProb".into());
    }
    if (lz_flags & 1) != 0 {
        x64_filter_pass(&mut out, false);
    }
    Ok(out)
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
fn lzp_hash4(data: &[u8], i: usize) -> usize {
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
    // BWT-NS v3.2 + AdapProb: mode = 10 (1-Way) или mode = 11 (Multi-Ray 2T/4T)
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
        if let Some(mr) = encode_bwt_ns_v32_multiray_payload(bwt, primary, anchors, num_cap, num_rays) {
            return (11u8, wrap_filtered_payload(full_flags, esc, filtered_len, &mr));
        }
    }
    (10u8, wrap_filtered_payload(full_flags, esc, filtered_len, &encode_bwt_ns_v32_payload(bwt, primary, anchors, num_cap)))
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
}

fn ns_text_sample_decision(data: &[u8], is_ultra: bool) -> NsTextPlan {
    let skip = NsTextPlan { decision: NsTextDecision::Skip, try_pre_lzp: true, try_no_pre_lzp: true };
    if !crate::ns_text::is_text_dict_candidate(data) {
        return skip;
    }
    let n = data.len();
    if n < LZ_SAMPLE_MIN_BLOCK {
        return NsTextPlan { decision: NsTextDecision::TryBoth, try_pre_lzp: true, try_no_pre_lzp: true };
    }
    if is_cancelled() {
        return skip;
    }
    let mut sample = Vec::with_capacity(2 * LZ_SAMPLE_PART);
    for k in [1usize, 2] {
        let start = (n / 3) * k - LZ_SAMPLE_PART / 2;
        sample.extend_from_slice(&data[start..start + LZ_SAMPLE_PART]);
    }
    let enc = match crate::ns_text::encode_ns_text(&sample) {
        Some(e) => e,
        None => return skip,
    };
    if is_cancelled() {
        return skip;
    }
    // Сравниваем NS-Text (+ Pre-LZP и без Pre-LZP) против обычного BWT-NS v3.2 на выборке.
    // На 512 КиБ сжатый словарь (~6 КиБ) весит ~1.2%, а на 32 МиБ — ~0.02%, поэтому учитываем 15% его сырого размера.
    let dict_est = enc.dict_bytes.len() / 6;
    let (filt_t, flags_t, _) = apply_bwt_prefilters(&enc.data);
    let (bwt_t, prim_t) = bwt_encode(&filt_t);
    let cap_t = if (flags_t & 0x38) == 0 { if (flags_t & 2) != 0 { 0 } else { 2 } } else { 3 };
    let text_lzp_len = encode_bwt_ns_v32_payload(&bwt_t, prim_t, &[], cap_t).len() + dict_est;
    if is_cancelled() {
        return skip;
    }
    let (text_best, try_pre_lzp, try_no_pre_lzp) = if (flags_t & 2) != 0 && (flags_t & 0x38) == 0 {
        let (bwt_t0, prim_t0) = bwt_encode(&enc.data);
        let text_raw_len = encode_bwt_ns_v32_payload(&bwt_t0, prim_t0, &[], 2).len() + dict_est;
        if is_ultra {
            let best = text_lzp_len.min(text_raw_len);
            let close = text_lzp_len.abs_diff(text_raw_len).saturating_mul(100) <= best.saturating_mul(2);
            (best, close || text_lzp_len <= text_raw_len, close || text_raw_len < text_lzp_len)
        } else if text_raw_len <= text_lzp_len {
            (text_raw_len, false, true)
        } else {
            (text_lzp_len, true, false)
        }
    } else {
        (text_lzp_len, true, false)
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
    NsTextPlan { decision, try_pre_lzp, try_no_pre_lzp }
}

fn encode_ns_text_bwt_payload(data: &[u8], num_rays: usize, plan: NsTextPlan) -> Option<Vec<u8>> {
    let enc = crate::ns_text::encode_ns_text(data)?;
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
                    NsTextPlan { decision: NsTextDecision::Skip, try_pre_lzp: true, try_no_pre_lzp: true }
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
            ewma_gap[ch as usize] = (ewma_gap[ch as usize] * 3 + g) / 4;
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

// --- Межблочный дедупликатор длинных повторов (Long-Range Matcher, как zstd --long) ---
// Находит точные повторы >= 128 байт по ВСЕМУ файлу независимо от размера блока и фазы (якорь b & 0x1F == 0, SWAR 8 байт/такт, 4-way FIFO)
fn lrm_encode(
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

struct LrmEncoding {
    literals: Vec<u8>,
    meta: Vec<u8>,
    meta_raw_len: usize,
    xor: Vec<u8>,
    xor_raw_len: usize,
}

fn prepare_lrm(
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

fn decode_lrm_lz_section(section: &[u8], raw_len: usize) -> Result<Vec<u8>, String> {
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

fn lrm_decode(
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

// --- Прозрачный preflate-префильтр Deflate / Zlib / многочанковый PNG (.docx, .xlsx, .pptx, .epub, .jar, .apk, .zip, .pdf, .png) ---
// Работает с ЛЮБЫМ Deflate-кодером (Office, .NET, Java, zlib, 7-Zip, WinRAR, miniz, Pillow) со 100% побайтовой верификацией!
#[inline]
fn quick_deflate_header_ok(src: &[u8]) -> bool {
    if src.is_empty() {
        return false;
    }
    let btype = (src[0] >> 1) & 3;
    if btype == 3 {
        return false; // BTYPE == 3 запрещён стандартом Deflate
    }
    if btype == 0 {
        // Несжатый блок: после 1-го байта идут LEN (u16) и NLEN == !LEN (u16)
        if src.len() < 5 {
            return false;
        }
        let len = u16::from_le_bytes([src[1], src[2]]);
        let nlen = u16::from_le_bytes([src[3], src[4]]);
        return len == !nlen;
    }
    true
}

fn inflate_bounds(
    dec: &mut Decompress,
    zlib_header: bool,
    src: &[u8],
    max_out: usize,
    tmp: &mut [u8; 16_384],
) -> Option<(usize, usize)> {
    dec.reset(zlib_header);
    let mut out_len = 0usize;
    let mut first = true;
    loop {
        let in_pos = dec.total_in() as usize;
        let in_slice = if in_pos < src.len() { &src[in_pos..] } else { &[] };
        let before_in = dec.total_in();
        let before_out = dec.total_out();
        // На первом шаге используем микро-срез 128 байт — ложные 78 9C отсекаются за ~50 нс!
        let buf: &mut [u8] = if first { &mut tmp[..128] } else { &mut tmp[..] };
        first = false;
        let status = dec.decompress(in_slice, buf, FlushDecompress::None).ok()?;
        let produced = (dec.total_out() - before_out) as usize;
        out_len += produced;
        if out_len > max_out {
            return None;
        }
        match status {
            Status::StreamEnd => return Some((out_len, dec.total_in() as usize)),
            Status::Ok | Status::BufError => {
                if dec.total_in() == before_in && produced == 0 {
                    return None;
                }
            }
        }
    }
}

fn safe_preflate(slice: &[u8], cfg: &PreflateConfig) -> Option<(preflate_rs::PreflateStreamChunkResult, preflate_rs::PlainText)> {
    // Защита от возможных внутренних паник preflate-rs на нестандартных/битых Deflate-потоках (напр. внутри ISO/WIM)
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        preflate_whole_deflate_stream(slice, cfg)
    })) {
        Ok(Ok(pair)) => Some(pair),
        _ => None,
    }
}

/// Пробует сначала быстрый preflate-rs, а если он вернул None (Windows WIC, zlib-ng min_len=3, zopfli, libdeflate),
/// переключается на собственный универсальный бит-точный NS-Preflate (`is_universal = true`).
fn preflate_any(slice: &[u8], cfg: &PreflateConfig) -> Option<(Vec<u8>, Vec<u8>, bool)> {
    if let Some((res, pt)) = safe_preflate(slice, cfg) {
        let raw = pt.text();
        if res.compressed_size == slice.len()
            && raw.len() >= 128
            && raw.len() > slice.len()
            && res.corrections.len() < slice.len() / 2
        {
            return Some((raw.to_vec(), res.corrections, false));
        }
    }
    if let Some((raw, corr)) = crate::ns_deflate::preflate_universal(slice, cfg.plain_text_limit) {
        return Some((raw, corr, true));
    }
    None
}

// --- Биективный префильтр пикселей PNG: Unfilter -> SubtractGreen (u8) -> Planar -> 2D MED ---
#[inline]
fn png_paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[inline]
fn med_pred(w: u8, n: u8, nw: u8) -> u8 {
    let (w, n, nw) = (w as i32, n as i32, nw as i32);
    let lo = w.min(n);
    let hi = w.max(n);
    if nw >= hi {
        lo as u8
    } else if nw <= lo {
        hi as u8
    } else {
        (w + n - nw) as u8
    }
}

#[inline]
fn png_bpp(color_type: u8) -> usize {
    match color_type {
        0 => 1, // Grayscale 8-bit
        2 => 3, // RGB 8-bit
        3 => 1, // Palette / Indexed 8-bit (v0.29.0: 2D neighbor-match bijection)
        4 => 2, // Grayscale + Alpha 8-bit (v0.29.0: Planar + 2D MED)
        6 => 4, // RGBA 8-bit
        _ => 0,
    }
}

#[inline(always)]
fn png_palette_preds(left: u8, up: u8, nw: u8) -> ([u8; 3], usize) {
    let mut p = [left, 0, 0];
    let mut k = 1usize;
    if up != left {
        p[k] = up;
        k += 1;
    }
    if nw != left && nw != up {
        p[k] = nw;
        k += 1;
    }
    (p, k)
}

#[inline(always)]
fn png_palette_2d_encode(px: u8, left: u8, up: u8, nw: u8) -> u8 {
    let (preds, k) = png_palette_preds(left, up, nw);
    let mut greater = 0u8;
    for j in 0..k {
        if px == preds[j] {
            return j as u8;
        }
        if preds[j] > px {
            greater += 1;
        }
    }
    px + greater
}

#[inline(always)]
fn png_palette_2d_decode(code: u8, left: u8, up: u8, nw: u8) -> u8 {
    let (mut preds, k) = png_palette_preds(left, up, nw);
    if (code as usize) < k {
        return preds[code as usize];
    }
    // Сортируем 1..3 уникальных предсказателя по возрастанию
    if k >= 2 && preds[0] > preds[1] {
        preds.swap(0, 1);
    }
    if k == 3 {
        if preds[1] > preds[2] {
            preds.swap(1, 2);
        }
        if preds[0] > preds[1] {
            preds.swap(0, 1);
        }
    }
    let mut val = code - (k as u8);
    for j in 0..k {
        if val >= preds[j] {
            val += 1;
        }
    }
    val
}

fn png_pixels_encode(raw: &[u8], width: usize, height: usize, color_type: u8) -> Option<Vec<u8>> {
    let bpp = png_bpp(color_type);
    if bpp == 0 || width == 0 || height == 0 {
        return None;
    }
    let row_bytes = width.checked_mul(bpp)?;
    let stride = row_bytes + 1;
    if raw.len() != height.checked_mul(stride)? {
        return None;
    }

    let mut filter_types = Vec::with_capacity(height);
    let mut recon = vec![0u8; height * row_bytes];

    for y in 0..height {
        let src_row = &raw[y * stride..(y + 1) * stride];
        let ft = src_row[0];
        if ft > 4 {
            return None;
        }
        filter_types.push(ft);
        let filt = &src_row[1..];
        let dst_off = y * row_bytes;
        for x in 0..row_bytes {
            let left = if x >= bpp { recon[dst_off + x - bpp] } else { 0 };
            let up = if y > 0 { recon[dst_off - row_bytes + x] } else { 0 };
            let up_left = if y > 0 && x >= bpp { recon[dst_off - row_bytes + x - bpp] } else { 0 };
            let pred = match ft {
                0 => 0,
                1 => left,
                2 => up,
                3 => (((left as u16) + (up as u16)) >> 1) as u8,
                _ => png_paeth(left, up, up_left),
            };
            recon[dst_off + x] = filt[x].wrapping_add(pred);
        }
    }

    // SubtractGreen (чистая u8-биекция!) + Planar + 2D MED (для color_type == 3 — 2D neighbor-match биекция!)
    let plane_sz = width * height;
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(&filter_types);

    if color_type == 3 {
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { recon[row + x - 1] } else { 0 };
                let n = if y > 0 { recon[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { recon[row - width + x - 1] } else { 0 };
                out.push(png_palette_2d_encode(recon[row + x], w, n, nw));
            }
        }
        debug_assert_eq!(out.len(), raw.len());
        return Some(out);
    }

    let mut plane = vec![0u8; plane_sz];
    for ch in 0..bpp {
        for i in 0..plane_sz {
            let base = i * bpp;
            plane[i] = if bpp >= 3 {
                let r = recon[base];
                let g = recon[base + 1];
                let b = recon[base + 2];
                match ch {
                    0 => g,
                    1 => r.wrapping_sub(g),
                    2 => b.wrapping_sub(g),
                    _ => recon[base + 3],
                }
            } else {
                recon[base + ch]
            };
        }
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { plane[row + x - 1] } else { 0 };
                let n = if y > 0 { plane[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { plane[row - width + x - 1] } else { 0 };
                out.push(plane[row + x].wrapping_sub(med_pred(w, n, nw)));
            }
        }
    }

    debug_assert_eq!(out.len(), raw.len());
    Some(out)
}

fn png_pixels_decode(enc: &[u8], width: usize, height: usize, color_type: u8) -> Result<Vec<u8>, String> {
    let bpp = png_bpp(color_type);
    if bpp == 0 || width == 0 || height == 0 {
        return Err("Некорректные параметры PNG".into());
    }
    let row_bytes = width.checked_mul(bpp).ok_or("Переполнение размеров PNG")?;
    let plane_sz = width.checked_mul(height).ok_or("Переполнение размеров PNG")?;
    let expected_len = plane_sz
        .checked_mul(bpp)
        .and_then(|v| v.checked_add(height))
        .ok_or("Переполнение размеров PNG")?;
    if enc.len() != expected_len {
        return Err("Некорректная длина пиксельного потока PNG".into());
    }

    let filter_types = &enc[..height];
    let mut recon = vec![0u8; plane_sz * bpp];

    if color_type == 3 {
        let src = &enc[height..height + plane_sz];
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { recon[row + x - 1] } else { 0 };
                let n = if y > 0 { recon[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { recon[row - width + x - 1] } else { 0 };
                recon[row + x] = png_palette_2d_decode(src[row + x], w, n, nw);
            }
        }
    } else {
        let mut planes = vec![vec![0u8; plane_sz]; bpp];

        for ch in 0..bpp {
            let src = &enc[height + ch * plane_sz..height + (ch + 1) * plane_sz];
            let p = &mut planes[ch];
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    let w = if x > 0 { p[row + x - 1] } else { 0 };
                    let n = if y > 0 { p[row - width + x] } else { 0 };
                    let nw = if x > 0 && y > 0 { p[row - width + x - 1] } else { 0 };
                    p[row + x] = src[row + x].wrapping_add(med_pred(w, n, nw));
                }
            }
        }

        for i in 0..plane_sz {
            let base = i * bpp;
            if bpp >= 3 {
                let g = planes[0][i];
                let dr = planes[1][i];
                let db = planes[2][i];
                recon[base] = dr.wrapping_add(g);
                recon[base + 1] = g;
                recon[base + 2] = db.wrapping_add(g);
                if bpp == 4 {
                    recon[base + 3] = planes[3][i];
                }
            } else {
                for ch in 0..bpp {
                    recon[base + ch] = planes[ch][i];
                }
            }
        }
    }

    // Накладываем ровно исходные фильтры строк (0..4)
    let stride = row_bytes + 1;
    let mut raw = Vec::with_capacity(height * stride);
    for y in 0..height {
        let ft = filter_types[y];
        raw.push(ft);
        let cur_off = y * row_bytes;
        for x in 0..row_bytes {
            let left = if x >= bpp { recon[cur_off + x - bpp] } else { 0 };
            let up = if y > 0 { recon[cur_off - row_bytes + x] } else { 0 };
            let up_left = if y > 0 && x >= bpp { recon[cur_off - row_bytes + x - bpp] } else { 0 };
            let pred = match ft {
                0 => 0,
                1 => left,
                2 => up,
                3 => (((left as u16) + (up as u16)) >> 1) as u8,
                _ => png_paeth(left, up, up_left),
            };
            raw.push(recon[cur_off + x].wrapping_sub(pred));
        }
    }
    Ok(raw)
}

// --- Биективный префильтр WAV PCM-16 / PCM-24 (RIFF/WAVE): Stereo Mid/Side + 2nd-order Δ² + ZigZag + Planar ---
fn parse_wav_pcm(data: &[u8], start: usize) -> Option<(usize, usize, u8, u8)> {
    let n = data.len();
    if start + 44 > n || &data[start..start + 4] != b"RIFF" || &data[start + 8..start + 12] != b"WAVE" {
        return None;
    }
    let riff_sz = u32::from_le_bytes(data[start + 4..start + 8].try_into().unwrap()) as usize;
    let riff_end = start.saturating_add(8).saturating_add(riff_sz).min(n);
    let mut cp = start + 12;
    let mut channels = 0u8;
    let mut bps_bytes = 0u8;
    let mut fmt_ok = false;

    while cp + 8 <= riff_end {
        let cid = &data[cp..cp + 4];
        let clen = u32::from_le_bytes(data[cp + 4..cp + 8].try_into().unwrap()) as usize;
        let payload_off = cp + 8;
        if payload_off + clen > n {
            return None;
        }
        if cid == b"fmt " && clen >= 16 {
            let audio_fmt = u16::from_le_bytes([data[payload_off], data[payload_off + 1]]);
            let ch = u16::from_le_bytes([data[payload_off + 2], data[payload_off + 3]]);
            let bps = u16::from_le_bytes([data[payload_off + 14], data[payload_off + 15]]);
            if audio_fmt == 1 && (ch == 1 || ch == 2) && (bps == 16 || bps == 24) {
                channels = ch as u8;
                bps_bytes = (bps / 8) as u8;
                fmt_ok = true;
            } else {
                return None;
            }
        } else if cid == b"data" && fmt_ok {
            let frame_sz = (channels as usize) * (bps_bytes as usize);
            let usable = (clen / frame_sz) * frame_sz;
            if usable >= 4096 {
                return Some((payload_off, usable, channels, bps_bytes));
            }
            return None;
        }
        let step = clen + (clen & 1); // RIFF чанки выровнены по 2 байта
        cp = payload_off.saturating_add(step);
    }
    None
}

#[inline]
fn sext24(v: i32) -> i32 {
    (v << 8) >> 8
}

fn wav_pcm24_encode(raw: &[u8], channels: u8) -> Vec<u8> {
    let ch = channels as usize;
    let frames = raw.len() / (ch * 3);
    let mut out = vec![0u8; raw.len()];
    let mut p1 = [0i32; 2];
    let mut p2 = [0i32; 2];

    for f in 0..frames {
        let base = f * ch * 3;
        let s0 = sext24(
            (raw[base] as i32) | ((raw[base + 1] as i32) << 8) | ((raw[base + 2] as i32) << 16),
        );
        let vals = if ch == 2 {
            let s1 = sext24(
                (raw[base + 3] as i32)
                    | ((raw[base + 4] as i32) << 8)
                    | ((raw[base + 5] as i32) << 16),
            );
            [s0, sext24(s1.wrapping_sub(s0))]
        } else {
            [s0, 0]
        };

        for c in 0..ch {
            let cur = vals[c];
            let pred = sext24(p1[c].wrapping_mul(2).wrapping_sub(p2[c]));
            let res = sext24(cur.wrapping_sub(pred));
            p2[c] = p1[c];
            p1[c] = cur;
            let zz = (((res << 1) ^ (res >> 31)) as u32) & 0x00FF_FFFF;
            let ch_off = c * frames * 3;
            out[ch_off + f] = ((zz >> 16) & 0xFF) as u8;
            out[ch_off + frames + f] = ((zz >> 8) & 0xFF) as u8;
            out[ch_off + frames * 2 + f] = (zz & 0xFF) as u8;
        }
    }
    out
}

fn wav_pcm24_decode(enc: &[u8], channels: u8) -> Result<Vec<u8>, String> {
    let ch = channels as usize;
    if (ch != 1 && ch != 2) || enc.len() % (ch * 3) != 0 {
        return Err("Некорректные параметры WAV PCM-24".into());
    }
    let frames = enc.len() / (ch * 3);
    let mut out = vec![0u8; enc.len()];
    let mut p1 = [0i32; 2];
    let mut p2 = [0i32; 2];

    for f in 0..frames {
        let mut vals = [0i32; 2];
        for c in 0..ch {
            let ch_off = c * frames * 3;
            let zz = ((enc[ch_off + f] as u32) << 16)
                | ((enc[ch_off + frames + f] as u32) << 8)
                | (enc[ch_off + frames * 2 + f] as u32);
            let res = sext24(((zz >> 1) as i32) ^ -((zz & 1) as i32));
            let pred = sext24(p1[c].wrapping_mul(2).wrapping_sub(p2[c]));
            let cur = sext24(res.wrapping_add(pred));
            p2[c] = p1[c];
            p1[c] = cur;
            vals[c] = cur;
        }
        let base = f * ch * 3;
        let v0 = (vals[0] as u32) & 0x00FF_FFFF;
        out[base] = (v0 & 0xFF) as u8;
        out[base + 1] = ((v0 >> 8) & 0xFF) as u8;
        out[base + 2] = ((v0 >> 16) & 0xFF) as u8;
        if ch == 2 {
            let r = (sext24(vals[1].wrapping_add(vals[0])) as u32) & 0x00FF_FFFF;
            out[base + 3] = (r & 0xFF) as u8;
            out[base + 4] = ((r >> 8) & 0xFF) as u8;
            out[base + 5] = ((r >> 16) & 0xFF) as u8;
        }
    }
    Ok(out)
}

// --- Биективный префильтр BMP (24-bit BGR / 32-bit BGRA BI_RGB): SubtractGreen(u8) + Planar + 2D MED ---
fn parse_bmp_rgb(data: &[u8], start: usize) -> Option<(usize, usize, u32, u32, u8)> {
    let n = data.len();
    if start + 54 > n || data[start] != b'B' || data[start + 1] != b'M' {
        return None;
    }
    let pixel_off = u32::from_le_bytes(data[start + 10..start + 14].try_into().unwrap()) as usize;
    let dib_size = u32::from_le_bytes(data[start + 14..start + 18].try_into().unwrap());
    if pixel_off < 54 || pixel_off > 65_536 || dib_size < 40 || dib_size > 124 {
        return None;
    }
    let width_i = i32::from_le_bytes(data[start + 18..start + 22].try_into().unwrap());
    let height_i = i32::from_le_bytes(data[start + 22..start + 26].try_into().unwrap());
    let planes = u16::from_le_bytes([data[start + 26], data[start + 27]]);
    let bpp_bits = u16::from_le_bytes([data[start + 28], data[start + 29]]);
    let compression = u32::from_le_bytes(data[start + 30..start + 34].try_into().unwrap());
    if width_i <= 0 || width_i > 32_768 || height_i == 0 || height_i.unsigned_abs() > 32_768 {
        return None;
    }
    if planes != 1 || compression != 0 || (bpp_bits != 24 && bpp_bits != 32) {
        return None;
    }
    let w = width_i as usize;
    let h = height_i.unsigned_abs() as usize;
    let bpp = (bpp_bits / 8) as usize;
    let row_stride = (w.checked_mul(bpp)?.checked_add(3)?) & !3;
    let data_len = row_stride.checked_mul(h)?;
    if data_len < 4096 || start.checked_add(pixel_off)?.checked_add(data_len)? > n {
        return None;
    }
    Some((start + pixel_off, data_len, w as u32, h as u32, bpp as u8))
}

fn bmp_rgb_encode(raw: &[u8], width: usize, height: usize, bpp: usize) -> Vec<u8> {
    let row_bytes = width * bpp;
    let row_stride = (row_bytes + 3) & !3;
    let pad_len = row_stride - row_bytes;
    let plane_sz = width * height;
    let mut out = Vec::with_capacity(raw.len());

    // Сохраняем точные байты выравнивания строк (0..3 байта на строку) в начале
    if pad_len > 0 {
        for y in 0..height {
            let off = y * row_stride + row_bytes;
            out.extend_from_slice(&raw[off..off + pad_len]);
        }
    }

    // BGR(A) -> SubtractGreen (G, B-G, R-G, [A]) + Planar + 2D MED
    let mut plane = vec![0u8; plane_sz];
    for ch in 0..bpp {
        for y in 0..height {
            let src_row = y * row_stride;
            let dst_row = y * width;
            for x in 0..width {
                let p = src_row + x * bpp;
                let b = raw[p];
                let g = raw[p + 1];
                let r = raw[p + 2];
                plane[dst_row + x] = match ch {
                    0 => g,
                    1 => b.wrapping_sub(g),
                    2 => r.wrapping_sub(g),
                    _ => raw[p + 3],
                };
            }
        }
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { plane[row + x - 1] } else { 0 };
                let n = if y > 0 { plane[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { plane[row - width + x - 1] } else { 0 };
                out.push(plane[row + x].wrapping_sub(med_pred(w, n, nw)));
            }
        }
    }
    debug_assert_eq!(out.len(), raw.len());
    out
}

fn bmp_rgb_decode(enc: &[u8], width: usize, height: usize, bpp: usize) -> Result<Vec<u8>, String> {
    if (bpp != 3 && bpp != 4) || width == 0 || height == 0 {
        return Err("Некорректные параметры BMP".into());
    }
    let row_bytes = width.checked_mul(bpp).ok_or("Переполнение BMP")?;
    let row_stride = (row_bytes.checked_add(3).ok_or("Переполнение BMP")?) & !3;
    let pad_len = row_stride - row_bytes;
    let pad_total = pad_len.checked_mul(height).ok_or("Переполнение BMP")?;
    let plane_sz = width.checked_mul(height).ok_or("Переполнение BMP")?;
    let expected = plane_sz
        .checked_mul(bpp)
        .and_then(|v| v.checked_add(pad_total))
        .ok_or("Переполнение BMP")?;
    if enc.len() != expected {
        return Err("Некорректная длина потока BMP".into());
    }

    let mut planes = vec![vec![0u8; plane_sz]; bpp];
    for ch in 0..bpp {
        let src = &enc[pad_total + ch * plane_sz..pad_total + (ch + 1) * plane_sz];
        let p = &mut planes[ch];
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { p[row + x - 1] } else { 0 };
                let n = if y > 0 { p[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { p[row - width + x - 1] } else { 0 };
                p[row + x] = src[row + x].wrapping_add(med_pred(w, n, nw));
            }
        }
    }

    let mut out = vec![0u8; expected];
    for y in 0..height {
        let dst_row = y * row_stride;
        let src_row = y * width;
        for x in 0..width {
            let idx = src_row + x;
            let g = planes[0][idx];
            let db = planes[1][idx];
            let dr = planes[2][idx];
            let p = dst_row + x * bpp;
            out[p] = db.wrapping_add(g);
            out[p + 1] = g;
            out[p + 2] = dr.wrapping_add(g);
            if bpp == 4 {
                out[p + 3] = planes[3][idx];
            }
        }
        if pad_len > 0 {
            let po = y * pad_len;
            out[dst_row + row_bytes..dst_row + row_stride].copy_from_slice(&enc[po..po + pad_len]);
        }
    }
    Ok(out)
}

fn wav_pcm16_encode(raw: &[u8], channels: u8) -> Vec<u8> {
    let ch = channels as usize;
    let frames = raw.len() / (ch * 2);
    let mut out = vec![0u8; raw.len()];
    let mut p1 = [0i16; 2];
    let mut p2 = [0i16; 2];

    for f in 0..frames {
        let base = f * ch * 2;
        let s0 = i16::from_le_bytes([raw[base], raw[base + 1]]);
        let vals = if ch == 2 {
            let s1 = i16::from_le_bytes([raw[base + 2], raw[base + 3]]);
            [s0, s1.wrapping_sub(s0)] // Биективное Stereo Mid/Side: (L, R - L)
        } else {
            [s0, 0]
        };

        for c in 0..ch {
            let cur = vals[c];
            let pred = p1[c].wrapping_mul(2).wrapping_sub(p2[c]);
            let res = cur.wrapping_sub(pred);
            p2[c] = p1[c];
            p1[c] = cur;
            let zz = ((res << 1) ^ (res >> 15)) as u16;
            let ch_off = c * frames * 2;
            out[ch_off + f] = (zz >> 8) as u8;
            out[ch_off + frames + f] = (zz & 0xFF) as u8;
        }
    }
    out
}

fn wav_pcm16_decode(enc: &[u8], channels: u8) -> Result<Vec<u8>, String> {
    let ch = channels as usize;
    if (ch != 1 && ch != 2) || enc.len() % (ch * 2) != 0 {
        return Err("Некорректные параметры WAV PCM-16".into());
    }
    let frames = enc.len() / (ch * 2);
    let mut out = vec![0u8; enc.len()];
    let mut p1 = [0i16; 2];
    let mut p2 = [0i16; 2];

    for f in 0..frames {
        let mut vals = [0i16; 2];
        for c in 0..ch {
            let ch_off = c * frames * 2;
            let zz = ((enc[ch_off + f] as u16) << 8) | (enc[ch_off + frames + f] as u16);
            let res = ((zz >> 1) as i16) ^ -((zz & 1) as i16);
            let pred = p1[c].wrapping_mul(2).wrapping_sub(p2[c]);
            let cur = res.wrapping_add(pred);
            p2[c] = p1[c];
            p1[c] = cur;
            vals[c] = cur;
        }
        let base = f * ch * 2;
        out[base..base + 2].copy_from_slice(&vals[0].to_le_bytes());
        if ch == 2 {
            let r = vals[1].wrapping_add(vals[0]);
            out[base + 2..base + 4].copy_from_slice(&r.to_le_bytes());
        }
    }
    Ok(out)
}

enum PrecompRec {
    Deflate {
        lit_len: usize,
        corr: Vec<u8>,
        raw_len: usize,
        comp_len: usize,
        universal: bool,
    },
    PngIdat {
        lit_len: usize,
        zlib_hdr: [u8; 2],
        adler32: [u8; 4],
        idat_lens: Vec<usize>,
        corr: Vec<u8>,
        raw_len: usize,
        comp_len: usize,
        pixel_meta: Option<(u32, u32, u8)>, // (width, height, color_type) если применён SubtractGreen+Planar+MED
        universal: bool,
    },
    WavPcm {
        lit_len: usize,
        channels: u8,
        bps_bytes: u8, // 2 = PCM-16 (kind=3), 3 = PCM-24 (kind=8)
        data_len: usize,
    },
    JpegScan {
        lit_len: usize,
        hdr_len: usize,
        payload: Vec<u8>,
        orig_scan_len: usize,
    },
    BmpRgb {
        lit_len: usize,
        width: u32,
        height: u32,
        bpp: u8,
        data_len: usize,
    },
    ProgJpeg {
        lit_len: usize,
        hdr_len: usize,
        payload: Vec<u8>,
        orig_body_len: usize,
    },
    WavLpc {
        lit_len: usize,
        channels: u8,
        bps_bytes: u8,
        data_len: usize,
        payload: Vec<u8>,
    },
    Mp3Stream {
        lit_len: usize,
        orig_len: usize,
        payload: Vec<u8>,
    },
}

/// Разбирает заголовок GZIP (RFC 1952, 1F 8B 08) и возвращает смещение начала сырого Deflate-потока.
fn parse_gzip_header(data: &[u8], i: usize) -> Option<usize> {
    let n = data.len();
    if i + 18 > n || data[i] != 0x1F || data[i + 1] != 0x8B || data[i + 2] != 0x08 {
        return None;
    }
    let flg = data[i + 3];
    if (flg & 0xE0) != 0 {
        return None;
    }
    let mut p = i + 10;
    let max_hdr = (i + 4096).min(n);
    if (flg & 0x04) != 0 {
        if p + 2 > max_hdr {
            return None;
        }
        let xlen = u16::from_le_bytes([data[p], data[p + 1]]) as usize;
        p += 2 + xlen;
        if p > max_hdr {
            return None;
        }
    }
    if (flg & 0x08) != 0 {
        while p < max_hdr && data[p] != 0 {
            p += 1;
        }
        if p >= max_hdr {
            return None;
        }
        p += 1;
    }
    if (flg & 0x10) != 0 {
        while p < max_hdr && data[p] != 0 {
            p += 1;
        }
        if p >= max_hdr {
            return None;
        }
        p += 1;
    }
    if (flg & 0x02) != 0 {
        p += 2;
        if p > max_hdr {
            return None;
        }
    }
    if p + 10 <= n { Some(p) } else { None }
}

fn precomp_scan_range(data: &[u8], start: usize, end: usize, max_single: usize) -> Vec<usize> {
    let n = data.len();
    let lim = end.min(n.saturating_sub(8));
    let mut hits = Vec::new();
    let mut zlib_dec = Decompress::new(true);
    let mut raw_dec = Decompress::new(false);
    let mut tmp = [0u8; 16_384];
    let mut i = start;

    while i < lim {
        let b0 = data[i];
        if b0 == 0x89
            && i + 33 < n
            && &data[i..i + 8] == b"\x89PNG\r\n\x1a\n"
            && &data[i + 12..i + 16] == b"IHDR"
        {
            let ihdr_len = u32::from_be_bytes(data[i + 8..i + 12].try_into().unwrap()) as usize;
            if ihdr_len == 13 && i + 33 <= n {
                let mut cp = i + 8;
                let mut idat_start = None;
                let mut idat_end = 0usize;
                let mut idat_concat: Vec<u8> = Vec::new();
                let mut crc_ok = true;
                while cp + 12 <= n {
                    let clen = u32::from_be_bytes(data[cp..cp + 4].try_into().unwrap()) as usize;
                    let ctype = &data[cp + 4..cp + 8];
                    if cp + 12 + clen > n {
                        crc_ok = false;
                        break;
                    }
                    if ctype == b"IDAT" {
                        let expected_crc = u32::from_be_bytes(data[cp + 8 + clen..cp + 12 + clen].try_into().unwrap());
                        let mut h = Crc32::new();
                        h.update(&data[cp + 4..cp + 8 + clen]);
                        if h.finalize() != expected_crc {
                            crc_ok = false;
                            break;
                        }
                        if idat_start.is_none() {
                            idat_start = Some(cp);
                        }
                        idat_concat.extend_from_slice(&data[cp + 8..cp + 8 + clen]);
                        idat_end = cp + 12 + clen;
                        cp = idat_end;
                    } else if idat_start.is_some() {
                        break;
                    } else {
                        cp += 12 + clen;
                        if ctype == b"IEND" {
                            break;
                        }
                    }
                }
                if crc_ok
                    && idat_start.is_some()
                    && idat_concat.len() >= 38
                    && idat_concat[0] == 0x78
                    && quick_deflate_header_ok(&idat_concat[2..])
                {
                    if let Some((raw_sz, consumed)) = inflate_bounds(&mut zlib_dec, true, &idat_concat, max_single, &mut tmp) {
                        if consumed == idat_concat.len() && raw_sz >= 128 && raw_sz > consumed {
                            hits.push(i);
                            i = idat_end;
                            continue;
                        }
                    }
                }
            }
            i += 8;
            continue;
        }

        if b0 == 0xFF && i + 16 < n && data[i + 1] == 0xD8 && data[i + 2] == 0xFF {
            if let Some(info) = crate::ns_jpeg::parse_baseline_jpeg(data, i) {
                hits.push(i);
                i = info.jpeg_end;
                continue;
            }
            if let Some(pinfo) = crate::ns_jpeg::parse_progressive_jpeg(data, i) {
                hits.push(i);
                i = pinfo.jpeg_end;
                continue;
            }
            i += 2;
            continue;
        }

        if b0 == 0xFF && i + 4096 <= n && (data[i + 1] & 0xFE) == 0xFA {
            let scan_cap = (lim.saturating_sub(i)).max(16_384).min(max_single);
            if let Some(mp3_end) = crate::ns_mp3::probe_mp3_stream(data, i, scan_cap) {
                hits.push(i);
                i = mp3_end;
                continue;
            }
            i += 1;
            continue;
        }

        if b0 == 0x52 && i + 44 <= n && &data[i..i + 4] == b"RIFF" && &data[i + 8..i + 12] == b"WAVE" {
            if let Some((data_off, usable, _ch, _bps)) = parse_wav_pcm(data, i) {
                hits.push(i);
                i = data_off + usable;
                continue;
            }
            i += 4;
            continue;
        }

        if b0 == b'B' && i + 54 <= n && data[i + 1] == b'M' {
            if let Some((data_off, data_len, _, _, _)) = parse_bmp_rgb(data, i) {
                hits.push(i);
                i = data_off + data_len;
                continue;
            }
            i += 2;
            continue;
        }

        if b0 == 0x1F && i + 18 < n && data[i + 1] == 0x8B && data[i + 2] == 0x08 {
            if let Some(data_off) = parse_gzip_header(data, i) {
                if quick_deflate_header_ok(&data[data_off..]) {
                    if let Some((raw_sz, infl_consumed)) = inflate_bounds(&mut raw_dec, false, &data[data_off..], max_single, &mut tmp) {
                        let trailer_off = data_off + infl_consumed;
                        if raw_sz >= 128 && infl_consumed >= 32 && raw_sz > infl_consumed && trailer_off + 8 <= n {
                            let isize_le = u32::from_le_bytes(data[trailer_off + 4..trailer_off + 8].try_into().unwrap());
                            if isize_le == (raw_sz as u32) {
                                hits.push(i);
                                i = trailer_off + 8;
                                continue;
                            }
                        }
                    }
                }
            }
            i += 2;
            continue;
        }

        if b0 == 0x50 && i + 30 < n && data[i + 1] == 0x4B && data[i + 2] == 0x03 && data[i + 3] == 0x04 {
            let flags = u16::from_le_bytes([data[i + 6], data[i + 7]]);
            let method = u16::from_le_bytes([data[i + 8], data[i + 9]]);
            let comp_sz_hdr = u32::from_le_bytes([data[i + 18], data[i + 19], data[i + 20], data[i + 21]]) as usize;
            let name_len = u16::from_le_bytes([data[i + 26], data[i + 27]]) as usize;
            let extra_len = u16::from_le_bytes([data[i + 28], data[i + 29]]) as usize;
            let data_off = i + 30 + name_len + extra_len;
            if (flags & 1) == 0 && method == 8 && data_off + 16 < n && quick_deflate_header_ok(&data[data_off..]) {
                let slice = if comp_sz_hdr > 0 && data_off + comp_sz_hdr <= n {
                    &data[data_off..data_off + comp_sz_hdr]
                } else {
                    &data[data_off..]
                };
                if let Some((raw_sz, infl_consumed)) = inflate_bounds(&mut raw_dec, false, slice, max_single, &mut tmp) {
                    if raw_sz >= 128 && infl_consumed >= 32 && raw_sz > infl_consumed {
                        hits.push(i);
                        i = data_off + infl_consumed;
                        continue;
                    }
                }
            }
            i += 4;
            continue;
        }

        if b0 == 0x78
            && matches!(data[i + 1], 0x01 | 0x5E | 0x9C | 0xDA)
            && quick_deflate_header_ok(&data[i + 2..])
        {
            if let Some((raw_sz, consumed)) = inflate_bounds(&mut zlib_dec, true, &data[i..], max_single, &mut tmp) {
                if raw_sz >= 128 && consumed >= 38 && raw_sz > consumed {
                    hits.push(i);
                    i += consumed;
                    continue;
                }
            }
        }

        i += 1;
    }
    hits
}

fn precomp_encode(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>, usize, Vec<(usize, usize)>)> {
    let n = data.len();
    if n < 512 {
        return None;
    }

    let max_expanded = n.saturating_mul(16).saturating_add(32 * 1024 * 1024).min(512 * 1024 * 1024);
    let max_single = max_expanded.min(128 * 1024 * 1024);

    // Многопоточный пред-сканер кандидатов на крупных чанках (>= 2 МБ):
    // все ядра параллельно отсеивают ложные 78 9C через inflate_bounds, 0 МБ аллокаций при отсутствии потоков!
    let candidates: Vec<usize> = if n >= 2 * 1024 * 1024 {
        let max_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
        let workers = max_threads.min(n / (1024 * 1024)).max(1);
        let slice_len = (n + workers - 1) / workers;
        let parts: Vec<Mutex<Vec<usize>>> = (0..workers).map(|_| Mutex::new(Vec::new())).collect();
        let parts_ref = &parts;
        std::thread::scope(|s| {
            for w in 0..workers {
                let start = w * slice_len;
                let end = ((w + 1) * slice_len).min(n);
                if start >= end {
                    continue;
                }
                s.spawn(move || {
                    let local = precomp_scan_range(data, start, end, max_single);
                    *parts_ref[w].lock().unwrap() = local;
                });
            }
        });
        let mut all = Vec::new();
        for p in parts {
            all.extend(p.into_inner().unwrap());
        }
        all
    } else {
        precomp_scan_range(data, 0, n, max_single)
    };

    if candidates.is_empty() {
        return None;
    }

    let mut expanded: Vec<u8> = Vec::new(); // Ленивая аллокация: только при первой подтверждённой записи!
    let mut records: Vec<PrecompRec> = Vec::new();
    let mut exp_ranges: Vec<(usize, usize)> = Vec::new();
    let mut lit_start = 0usize;
    let mut cur_min_i = 0usize;
    let mut total_raw = 0usize;
    let mut total_comp = 0usize;
    let mut total_corr = 0usize;
    let mut has_wav = false;
    let mut has_jpeg = false;
    let mut zlib_dec = Decompress::new(true);
    let mut raw_dec = Decompress::new(false);
    let mut tmp = [0u8; 16_384];

    for i in candidates {
        if i < cur_min_i || i + 8 >= n || expanded.len() >= max_expanded {
            continue;
        }
        let b0 = data[i];

        // 0. Многочанковый PNG (\x89PNG\r\n\x1a\n): склейка цепочки IDAT + Preflate + (Unfilter + SubtractGreen + Planar + MED)
        if b0 == 0x89
            && i + 33 < n
            && &data[i..i + 8] == b"\x89PNG\r\n\x1a\n"
            && &data[i + 12..i + 16] == b"IHDR"
        {
            let ihdr_len = u32::from_be_bytes(data[i + 8..i + 12].try_into().unwrap()) as usize;
            if ihdr_len == 13 && i + 33 <= n {
                let width = u32::from_be_bytes(data[i + 16..i + 20].try_into().unwrap());
                let height = u32::from_be_bytes(data[i + 20..i + 24].try_into().unwrap());
                let bit_depth = data[i + 24];
                let color_type = data[i + 25];
                let compression = data[i + 26];
                let filter_method = data[i + 27];
                let interlace = data[i + 28];

                let mut cp = i + 8;
                let mut idat_start = None;
                let mut idat_end = 0usize;
                let mut idat_lens: Vec<usize> = Vec::new();
                let mut idat_concat: Vec<u8> = Vec::new();
                let mut crc_ok = true;

                while cp + 12 <= n {
                    let clen = u32::from_be_bytes(data[cp..cp + 4].try_into().unwrap()) as usize;
                    let ctype = &data[cp + 4..cp + 8];
                    if cp + 12 + clen > n {
                        crc_ok = false;
                        break;
                    }
                    if ctype == b"IDAT" {
                        let expected_crc = u32::from_be_bytes(data[cp + 8 + clen..cp + 12 + clen].try_into().unwrap());
                        let mut h = Crc32::new();
                        h.update(&data[cp + 4..cp + 8 + clen]);
                        if h.finalize() != expected_crc {
                            crc_ok = false;
                            break;
                        }
                        if idat_start.is_none() {
                            idat_start = Some(cp);
                        }
                        idat_lens.push(clen);
                        idat_concat.extend_from_slice(&data[cp + 8..cp + 8 + clen]);
                        idat_end = cp + 12 + clen;
                        cp = idat_end;
                    } else if idat_start.is_some() {
                        break;
                    } else {
                        cp += 12 + clen;
                        if ctype == b"IEND" {
                            break;
                        }
                    }
                }

                if crc_ok
                    && idat_start.is_some()
                    && idat_concat.len() >= 38
                    && idat_concat[0] == 0x78
                    && quick_deflate_header_ok(&idat_concat[2..])
                {
                    let budget = (max_expanded - expanded.len()).min(128 * 1024 * 1024);
                    if let Some((raw_sz, consumed)) = inflate_bounds(&mut zlib_dec, true, &idat_concat, budget, &mut tmp) {
                        if consumed == idat_concat.len() && raw_sz >= 128 && raw_sz > consumed {
                            let deflate_len = consumed - 6;
                            let cfg = PreflateConfig {
                                max_chain_length: 4096,
                                plain_text_limit: budget,
                                verify_compression: true,
                            };
                            if let Some((raw, corr, universal)) = preflate_any(&idat_concat[2..2 + deflate_len], &cfg) {
                                let istart = idat_start.unwrap();
                                let zlib_hdr = [idat_concat[0], idat_concat[1]];
                                let adler32: [u8; 4] = idat_concat[consumed - 4..consumed].try_into().unwrap();

                                let (payload_bytes, pixel_meta) = if compression == 0
                                    && filter_method == 0
                                    && bit_depth == 8
                                    && interlace == 0
                                    && png_bpp(color_type) > 0
                                {
                                    if let Some(enc_px) = png_pixels_encode(&raw, width as usize, height as usize, color_type) {
                                        (enc_px, Some((width, height, color_type)))
                                    } else {
                                        (raw, None)
                                    }
                                } else {
                                    (raw, None)
                                };

                                if expanded.capacity() == 0 {
                                    expanded.reserve(n);
                                }
                                let lit_len = istart - lit_start;
                                expanded.extend_from_slice(&data[lit_start..istart]);
                                let exp_s = expanded.len();
                                expanded.extend_from_slice(&payload_bytes);
                                exp_ranges.push((exp_s, expanded.len()));
                                total_raw += payload_bytes.len();
                                total_comp += deflate_len;
                                total_corr += corr.len();
                                records.push(PrecompRec::PngIdat {
                                    lit_len,
                                    zlib_hdr,
                                    adler32,
                                    idat_lens,
                                    corr,
                                    raw_len: payload_bytes.len(),
                                    comp_len: deflate_len,
                                    pixel_meta,
                                    universal,
                                });
                                lit_start = idat_end;
                                cur_min_i = idat_end;
                                continue;
                            }
                        }
                    }
                }
            }
            continue;
        }

        // 0c. Baseline SOF0 & Progressive SOF2 JPEG (FF D8 FF): Huffman -> 2D-контекстный DualProb Range Coder
        if b0 == 0xFF && i + 16 < n && data[i + 1] == 0xD8 && data[i + 2] == 0xFF {
            if let Some(info) = crate::ns_jpeg::parse_baseline_jpeg(data, i) {
                let orig_scan = &data[info.scan_start..info.scan_end];
                if let Some(payload) = crate::ns_jpeg::compress_jpeg_scan(&info, orig_scan) {
                    if expanded.capacity() == 0 {
                        expanded.reserve(n.min(4 * 1024 * 1024));
                    }
                    let lit_len = info.scan_start - lit_start;
                    let hdr_len = info.scan_start - i;
                    expanded.extend_from_slice(&data[lit_start..info.scan_start]);
                    has_jpeg = true;
                    total_corr += payload.len();
                    records.push(PrecompRec::JpegScan {
                        lit_len,
                        hdr_len,
                        payload,
                        orig_scan_len: orig_scan.len(),
                    });
                    lit_start = info.scan_end;
                    cur_min_i = info.jpeg_end;
                    continue;
                }
            } else if let Some(pinfo) = crate::ns_jpeg::parse_progressive_jpeg(data, i) {
                if let Some(payload) = crate::ns_jpeg::compress_prog_jpeg(&pinfo, data) {
                    let hdr_slice = &data[i..pinfo.first_scan_start];
                    let orig_body = &data[pinfo.first_scan_start..pinfo.eoi_pos];
                    // Строгая 100% побайтовая самопроверка Progressive SOF2 перед принятием!
                    if let Ok(rebuilt) = crate::ns_jpeg::decompress_prog_jpeg(hdr_slice, &payload) {
                        if rebuilt == orig_body {
                            if expanded.capacity() == 0 {
                                expanded.reserve(n.min(4 * 1024 * 1024));
                            }
                            let lit_len = pinfo.first_scan_start - lit_start;
                            let hdr_len = pinfo.first_scan_start - i;
                            expanded.extend_from_slice(&data[lit_start..pinfo.first_scan_start]);
                            has_jpeg = true;
                            total_corr += payload.len();
                            records.push(PrecompRec::ProgJpeg {
                                lit_len,
                                hdr_len,
                                payload,
                                orig_body_len: orig_body.len(),
                            });
                            lit_start = pinfo.eoi_pos;
                            cur_min_i = pinfo.jpeg_end;
                            continue;
                        }
                    }
                }
            }
            continue;
        }

        // 0c2. MPEG-1 Layer III (.mp3): NS-MP3 (биективный репакер Хаффмана + bit reservoir -> DualProb RC;
        // каждый гранул уже побитово проверен inline внутри compress_mp3_stream!)
        if b0 == 0xFF && i + 4096 <= n && (data[i + 1] & 0xFE) == 0xFA {
            if let Some((consumed, payload)) = crate::ns_mp3::compress_mp3_stream(&data[i..], max_single) {
                if expanded.capacity() == 0 {
                    expanded.reserve(n.min(4 * 1024 * 1024));
                }
                let lit_len = i - lit_start;
                expanded.extend_from_slice(&data[lit_start..i]);
                has_jpeg = true;
                total_corr += payload.len();
                records.push(PrecompRec::Mp3Stream {
                    lit_len,
                    orig_len: consumed,
                    payload,
                });
                lit_start = i + consumed;
                cur_min_i = lit_start;
                continue;
            }
            continue;
        }

        // 0b. WAV PCM-16 / PCM-24 (RIFF/WAVE): NS-WAV-LPC (4-mode Stereo + LPC-12 + DualProb RC) с фоллбеком на Δ²+Planar
        if b0 == 0x52 && i + 44 <= n && &data[i..i + 4] == b"RIFF" && &data[i + 8..i + 12] == b"WAVE" {
            if let Some((data_off, usable, channels, bps_bytes)) = parse_wav_pcm(data, i) {
                let pcm_raw = &data[data_off..data_off + usable];
                if let Some(payload) = crate::ns_wav::compress_wav_lpc(pcm_raw, channels, bps_bytes) {
                    if payload.len() + 32 < usable {
                        if expanded.capacity() == 0 {
                            expanded.reserve(n.min(4 * 1024 * 1024));
                        }
                        let lit_len = data_off - lit_start;
                        expanded.extend_from_slice(&data[lit_start..data_off]);
                        has_wav = true;
                        total_corr += payload.len();
                        records.push(PrecompRec::WavLpc {
                            lit_len,
                            channels,
                            bps_bytes,
                            data_len: usable,
                            payload,
                        });
                        lit_start = data_off + usable;
                        cur_min_i = lit_start;
                        continue;
                    }
                }
                if expanded.capacity() == 0 {
                    expanded.reserve(n);
                }
                let lit_len = data_off - lit_start;
                expanded.extend_from_slice(&data[lit_start..data_off]);
                let exp_s = expanded.len();
                let enc = if bps_bytes == 3 {
                    wav_pcm24_encode(pcm_raw, channels)
                } else {
                    wav_pcm16_encode(pcm_raw, channels)
                };
                expanded.extend_from_slice(&enc);
                exp_ranges.push((exp_s, expanded.len()));
                has_wav = true;
                records.push(PrecompRec::WavPcm {
                    lit_len,
                    channels,
                    bps_bytes,
                    data_len: usable,
                });
                lit_start = data_off + usable;
                cur_min_i = lit_start;
                continue;
            }
            continue;
        }

        // 0d. BMP 24/32-bit BI_RGB: SubtractGreen(u8) + Planar + 2D MED -> BWT-NS v2
        if b0 == b'B' && i + 54 <= n && data[i + 1] == b'M' {
            if let Some((data_off, data_len, w, h, bpp)) = parse_bmp_rgb(data, i) {
                if expanded.capacity() == 0 {
                    expanded.reserve(n);
                }
                let lit_len = data_off - lit_start;
                expanded.extend_from_slice(&data[lit_start..data_off]);
                let exp_s = expanded.len();
                let enc = bmp_rgb_encode(&data[data_off..data_off + data_len], w as usize, h as usize, bpp as usize);
                expanded.extend_from_slice(&enc);
                exp_ranges.push((exp_s, expanded.len()));
                has_wav = true; // активируем precomp даже при raw_len == comp_len
                records.push(PrecompRec::BmpRgb {
                    lit_len,
                    width: w,
                    height: h,
                    bpp,
                    data_len,
                });
                lit_start = data_off + data_len;
                cur_min_i = lit_start;
                continue;
            }
            continue;
        }

        // 0e. GZIP-поток (1F 8B 08: .gz, .tar.gz, .tgz, multi-member gzip) — 100% обратная совместимость через PrecompRec::Deflate!
        if b0 == 0x1F && i + 18 < n && data[i + 1] == 0x8B && data[i + 2] == 0x08 {
            if let Some(data_off) = parse_gzip_header(data, i) {
                if quick_deflate_header_ok(&data[data_off..]) {
                    let budget = (max_expanded - expanded.len()).min(128 * 1024 * 1024);
                    if let Some((raw_sz, infl_consumed)) = inflate_bounds(&mut raw_dec, false, &data[data_off..], budget, &mut tmp) {
                        let trailer_off = data_off + infl_consumed;
                        if raw_sz >= 128 && infl_consumed >= 32 && raw_sz > infl_consumed && trailer_off + 8 <= n {
                            let crc_le = u32::from_le_bytes(data[trailer_off..trailer_off + 4].try_into().unwrap());
                            let isize_le = u32::from_le_bytes(data[trailer_off + 4..trailer_off + 8].try_into().unwrap());
                            if isize_le == (raw_sz as u32) {
                                let cfg = PreflateConfig {
                                    max_chain_length: 4096,
                                    plain_text_limit: budget,
                                    verify_compression: true,
                                };
                                if let Some((raw, corr, universal)) = preflate_any(&data[data_off..trailer_off], &cfg) {
                                    let mut h = Crc32::new();
                                    h.update(&raw);
                                    if h.finalize() == crc_le {
                                        if expanded.capacity() == 0 {
                                            expanded.reserve(n);
                                        }
                                        let lit_len = data_off - lit_start;
                                        expanded.extend_from_slice(&data[lit_start..data_off]);
                                        let exp_s = expanded.len();
                                        expanded.extend_from_slice(&raw);
                                        exp_ranges.push((exp_s, expanded.len()));
                                        total_raw += raw.len();
                                        total_comp += infl_consumed;
                                        total_corr += corr.len();
                                        records.push(PrecompRec::Deflate {
                                            lit_len,
                                            corr,
                                            raw_len: raw.len(),
                                            comp_len: infl_consumed,
                                            universal,
                                        });
                                        lit_start = trailer_off;
                                        cur_min_i = trailer_off + 8;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }

        // 1. ZIP Local File Header: PK\x03\x04 (docx, xlsx, pptx, epub, jar, apk, odt, zip)
        if b0 == 0x50 && i + 30 < n && data[i + 1] == 0x4B && data[i + 2] == 0x03 && data[i + 3] == 0x04 {
            let flags = u16::from_le_bytes([data[i + 6], data[i + 7]]);
            let method = u16::from_le_bytes([data[i + 8], data[i + 9]]);
            let comp_sz_hdr = u32::from_le_bytes([data[i + 18], data[i + 19], data[i + 20], data[i + 21]]) as usize;
            let name_len = u16::from_le_bytes([data[i + 26], data[i + 27]]) as usize;
            let extra_len = u16::from_le_bytes([data[i + 28], data[i + 29]]) as usize;
            let data_off = i + 30 + name_len + extra_len;

            if (flags & 1) == 0 && method == 8 && data_off + 16 < n && quick_deflate_header_ok(&data[data_off..]) {
                let slice = if comp_sz_hdr > 0 && data_off + comp_sz_hdr <= n {
                    &data[data_off..data_off + comp_sz_hdr]
                } else {
                    &data[data_off..]
                };
                let budget = (max_expanded - expanded.len()).min(128 * 1024 * 1024);
                if let Some((raw_sz, infl_consumed)) = inflate_bounds(&mut raw_dec, false, slice, budget, &mut tmp) {
                    if raw_sz >= 128 && infl_consumed >= 32 && raw_sz > infl_consumed {
                        let cfg = PreflateConfig {
                            max_chain_length: 4096,
                            plain_text_limit: budget,
                            verify_compression: true,
                        };
                        if let Some((raw, corr, universal)) = preflate_any(&data[data_off..data_off + infl_consumed], &cfg) {
                            if expanded.capacity() == 0 {
                                expanded.reserve(n);
                            }
                            let lit_len = data_off - lit_start;
                            expanded.extend_from_slice(&data[lit_start..data_off]);
                            let exp_s = expanded.len();
                            expanded.extend_from_slice(&raw);
                            exp_ranges.push((exp_s, expanded.len()));
                            total_raw += raw.len();
                            total_comp += infl_consumed;
                            total_corr += corr.len();
                            records.push(PrecompRec::Deflate {
                                lit_len,
                                corr,
                                raw_len: raw.len(),
                                comp_len: infl_consumed,
                                universal,
                            });
                            lit_start = data_off + infl_consumed;
                            cur_min_i = lit_start;
                            continue;
                        }
                    }
                }
            }
            continue;
        }

        // 2. Zlib-поток (PDF /FlateDecode, git-объекты, zlib-блоки)
        if b0 == 0x78
            && matches!(data[i + 1], 0x01 | 0x5E | 0x9C | 0xDA)
            && quick_deflate_header_ok(&data[i + 2..])
        {
            let budget = (max_expanded - expanded.len()).min(128 * 1024 * 1024);
            if let Some((raw_sz, consumed)) = inflate_bounds(&mut zlib_dec, true, &data[i..], budget, &mut tmp) {
                if raw_sz >= 128 && consumed >= 38 && raw_sz > consumed {
                    let deflate_off = i + 2;
                    let deflate_len = consumed - 6;
                    let cfg = PreflateConfig {
                        max_chain_length: 4096,
                        plain_text_limit: budget,
                        verify_compression: true,
                    };
                    if let Some((raw, corr, universal)) = preflate_any(&data[deflate_off..deflate_off + deflate_len], &cfg) {
                        if expanded.capacity() == 0 {
                            expanded.reserve(n);
                        }
                        let lit_len = deflate_off - lit_start;
                        expanded.extend_from_slice(&data[lit_start..deflate_off]);
                        let exp_s = expanded.len();
                        expanded.extend_from_slice(&raw);
                        exp_ranges.push((exp_s, expanded.len()));
                        total_raw += raw.len();
                        total_comp += deflate_len;
                        total_corr += corr.len();
                        records.push(PrecompRec::Deflate {
                            lit_len,
                            corr,
                            raw_len: raw.len(),
                            comp_len: deflate_len,
                            universal,
                        });
                        lit_start = deflate_off + deflate_len;
                        cur_min_i = lit_start + 4;
                        continue;
                    }
                }
            }
        }
    }

    if records.is_empty() || (!has_wav && !has_jpeg && (total_raw < 1024 || total_raw <= total_comp + total_corr)) {
        return None;
    }

    expanded.extend_from_slice(&data[lit_start..n]);

    let mut meta = Vec::with_capacity(records.len() * 20 + total_corr + 8);
    write_varint(&mut meta, records.len());
    for rec in &records {
        match rec {
            PrecompRec::Deflate { lit_len, corr, raw_len, comp_len, universal } => {
                meta.push(if *universal { 4u8 } else { 0u8 });
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, corr.len());
                meta.extend_from_slice(corr);
                write_varint(&mut meta, *raw_len);
                write_varint(&mut meta, *comp_len);
            }
            PrecompRec::PngIdat {
                lit_len,
                zlib_hdr,
                adler32,
                idat_lens,
                corr,
                raw_len,
                comp_len,
                pixel_meta,
                universal,
            } => {
                let kind = match (*universal, pixel_meta.is_some()) {
                    (false, false) => 1u8,
                    (false, true) => 2u8,
                    (true, false) => 5u8,
                    (true, true) => 6u8,
                };
                meta.push(kind);
                write_varint(&mut meta, *lit_len);
                meta.extend_from_slice(zlib_hdr);
                meta.extend_from_slice(adler32);
                write_varint(&mut meta, idat_lens.len());
                for &cl in idat_lens {
                    write_varint(&mut meta, cl);
                }
                if let Some((w, h, ct)) = pixel_meta {
                    write_varint(&mut meta, *w as usize);
                    write_varint(&mut meta, *h as usize);
                    meta.push(*ct);
                }
                write_varint(&mut meta, corr.len());
                meta.extend_from_slice(corr);
                write_varint(&mut meta, *raw_len);
                write_varint(&mut meta, *comp_len);
            }
            PrecompRec::WavPcm { lit_len, channels, bps_bytes, data_len } => {
                meta.push(if *bps_bytes == 3 { 8u8 } else { 3u8 });
                write_varint(&mut meta, *lit_len);
                meta.push(*channels);
                write_varint(&mut meta, *data_len);
            }
            PrecompRec::JpegScan { lit_len, hdr_len, payload, orig_scan_len } => {
                meta.push(7u8);
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, *hdr_len);
                write_varint(&mut meta, payload.len());
                meta.extend_from_slice(payload);
                write_varint(&mut meta, *orig_scan_len);
            }
            PrecompRec::BmpRgb { lit_len, width, height, bpp, data_len } => {
                meta.push(9u8);
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, *width as usize);
                write_varint(&mut meta, *height as usize);
                meta.push(*bpp);
                write_varint(&mut meta, *data_len);
            }
            PrecompRec::ProgJpeg { lit_len, hdr_len, payload, orig_body_len } => {
                meta.push(10u8);
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, *hdr_len);
                write_varint(&mut meta, payload.len());
                meta.extend_from_slice(payload);
                write_varint(&mut meta, *orig_body_len);
            }
            PrecompRec::WavLpc { lit_len, channels, bps_bytes, data_len, payload } => {
                meta.push(11u8);
                write_varint(&mut meta, *lit_len);
                meta.push(*channels);
                meta.push(*bps_bytes);
                write_varint(&mut meta, *data_len);
                write_varint(&mut meta, payload.len());
                meta.extend_from_slice(payload);
            }
            PrecompRec::Mp3Stream { lit_len, orig_len, payload } => {
                meta.push(12u8);
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, *orig_len);
                write_varint(&mut meta, payload.len());
                meta.extend_from_slice(payload);
            }
        }
    }

    Some((expanded, meta, records.len(), exp_ranges))
}

fn take_slice_checked<'a>(buf: &'a [u8], pos: &mut usize, len: usize, err: &str) -> Result<&'a [u8], String> {
    let end = pos.checked_add(len).ok_or_else(|| err.to_string())?;
    if end > buf.len() {
        return Err(err.to_string());
    }
    let slice = &buf[*pos..end];
    *pos = end;
    Ok(slice)
}

fn precomp_decode(expanded: &[u8], meta: &[u8], orig_len: usize) -> Result<Vec<u8>, String> {
    if is_cancelled() {
        return Err("Операция отменена пользователем".into());
    }
    let mut mpos = 0usize;
    let count = read_varint(meta, &mut mpos)?;
    let mut out = Vec::new();
    out.try_reserve_exact(orig_len)
        .map_err(|_| "Недостаточно памяти для восстановления Precomp".to_string())?;
    let mut epos = 0usize;

    for _ in 0..count {
        if is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        if mpos >= meta.len() {
            return Err("Повреждённые метаданные Precomp".into());
        }
        let kind = meta[mpos];
        mpos += 1;

        if kind == 0 || kind == 4 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let corr_len = read_varint(meta, &mut mpos)?;
            let corr = take_slice_checked(meta, &mut mpos, corr_len, "Повреждённые метаданные Preflate")?;
            let raw_len = read_varint(meta, &mut mpos)?;
            let expected_comp_len = read_varint(meta, &mut mpos)?;

            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец потока Preflate")?;
            let raw_slice = take_slice_checked(expanded, &mut epos, raw_len, "Неожиданный конец потока Preflate")?;
            out.extend_from_slice(lit_slice);

            let re = if kind == 4 {
                crate::ns_deflate::reconstruct_universal(raw_slice, corr)?
            } else {
                recreate_whole_deflate_stream(raw_slice, corr)
                    .map_err(|e| format!("Ошибка восстановления Deflate (Preflate): {:?}", e))?
            };
            if re.len() != expected_comp_len {
                return Err(format!(
                    "Ошибка длины восстановления Deflate: {} != {}",
                    re.len(),
                    expected_comp_len
                ));
            }
            out.extend_from_slice(&re);
        } else if kind == 1 || kind == 2 || kind == 5 || kind == 6 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let hdr6 = take_slice_checked(meta, &mut mpos, 6, "Повреждённый заголовок PNG Precomp")?;
            let zlib_hdr = [hdr6[0], hdr6[1]];
            let adler32: [u8; 4] = hdr6[2..6].try_into().unwrap();

            let num_idat = read_varint(meta, &mut mpos)?;
            if num_idat > orig_len / 12 + 1 {
                return Err("Некорректное число IDAT-чанков в PNG Precomp".into());
            }
            let mut idat_lens = Vec::new();
            idat_lens
                .try_reserve_exact(num_idat)
                .map_err(|_| "Недостаточно памяти для IDAT PNG Precomp".to_string())?;
            let mut sum_idat = 0usize;
            for _ in 0..num_idat {
                let cl = read_varint(meta, &mut mpos)?;
                sum_idat = sum_idat
                    .checked_add(cl)
                    .ok_or("Переполнение суммарной длины IDAT")?;
                idat_lens.push(cl);
            }

            let pixel_meta = if kind == 2 || kind == 6 {
                let w = read_varint(meta, &mut mpos)?;
                let h = read_varint(meta, &mut mpos)?;
                let ct_slice = take_slice_checked(meta, &mut mpos, 1, "Повреждённый color_type PNG")?;
                Some((w, h, ct_slice[0]))
            } else {
                None
            };

            let corr_len = read_varint(meta, &mut mpos)?;
            let corr = take_slice_checked(meta, &mut mpos, corr_len, "Повреждённые коррекции PNG Preflate")?;
            let raw_len = read_varint(meta, &mut mpos)?;
            let expected_comp_len = read_varint(meta, &mut mpos)?;

            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец потока PNG Precomp")?;
            let exp_slice = take_slice_checked(expanded, &mut epos, raw_len, "Неожиданный конец потока PNG Precomp")?;
            out.extend_from_slice(lit_slice);

            let raw_owned: Option<Vec<u8>> = if let Some((w, h, ct)) = pixel_meta {
                Some(png_pixels_decode(exp_slice, w, h, ct)?)
            } else {
                None
            };
            let raw_slice: &[u8] = match &raw_owned {
                Some(v) => v.as_slice(),
                None => exp_slice,
            };

            let re = if kind == 5 || kind == 6 {
                crate::ns_deflate::reconstruct_universal(raw_slice, corr)?
            } else {
                recreate_whole_deflate_stream(raw_slice, corr)
                    .map_err(|e| format!("Ошибка восстановления PNG Deflate: {:?}", e))?
            };
            if re.len() != expected_comp_len {
                return Err(format!(
                    "Ошибка длины PNG Deflate: {} != {}",
                    re.len(),
                    expected_comp_len
                ));
            }
            let zlib_total = re
                .len()
                .checked_add(6)
                .ok_or_else(|| "Переполнение длины zlib PNG".to_string())?;
            let mut zlib_full = Vec::new();
            zlib_full
                .try_reserve_exact(zlib_total)
                .map_err(|_| "Недостаточно памяти для PNG zlib".to_string())?;
            zlib_full.extend_from_slice(&zlib_hdr);
            zlib_full.extend_from_slice(&re);
            zlib_full.extend_from_slice(&adler32);
            if zlib_full.len() != sum_idat {
                return Err("Сумма длин IDAT не совпадает с восстановленным zlib".into());
            }

            let mut zoff = 0usize;
            for cl in idat_lens {
                let part = take_slice_checked(&zlib_full, &mut zoff, cl, "Повреждённая длина IDAT")?;
                out.extend_from_slice(&(cl as u32).to_be_bytes());
                out.extend_from_slice(b"IDAT");
                out.extend_from_slice(part);
                let mut h = Crc32::new();
                h.update(b"IDAT");
                h.update(part);
                out.extend_from_slice(&h.finalize().to_be_bytes());
            }
        } else if kind == 3 || kind == 8 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let ch_slice = take_slice_checked(meta, &mut mpos, 1, "Повреждённый заголовок WAV Precomp")?;
            let channels = ch_slice[0];
            let data_len = read_varint(meta, &mut mpos)?;
            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец потока WAV Precomp")?;
            let enc_slice = take_slice_checked(expanded, &mut epos, data_len, "Неожиданный конец потока WAV Precomp")?;
            out.extend_from_slice(lit_slice);
            let decoded = if kind == 8 {
                wav_pcm24_decode(enc_slice, channels)?
            } else {
                wav_pcm16_decode(enc_slice, channels)?
            };
            out.extend_from_slice(&decoded);
        } else if kind == 9 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let w = read_varint(meta, &mut mpos)?;
            let h = read_varint(meta, &mut mpos)?;
            let bpp_slice = take_slice_checked(meta, &mut mpos, 1, "Повреждённый заголовок BMP Precomp")?;
            let bpp = bpp_slice[0] as usize;
            let data_len = read_varint(meta, &mut mpos)?;
            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец потока BMP Precomp")?;
            let enc_slice = take_slice_checked(expanded, &mut epos, data_len, "Неожиданный конец потока BMP Precomp")?;
            out.extend_from_slice(lit_slice);
            let decoded = bmp_rgb_decode(enc_slice, w, h, bpp)?;
            out.extend_from_slice(&decoded);
        } else if kind == 7 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let hdr_len = read_varint(meta, &mut mpos)?;
            let payload_len = read_varint(meta, &mut mpos)?;
            let payload = take_slice_checked(meta, &mut mpos, payload_len, "Повреждённый поток NS-JPEG")?;
            let expected_scan_len = read_varint(meta, &mut mpos)?;

            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец литералов NS-JPEG")?;
            out.extend_from_slice(lit_slice);
            if hdr_len > out.len() {
                return Err("Некорректная длина заголовка NS-JPEG".into());
            }
            let hdr_slice = &out[out.len() - hdr_len..];
            let info = crate::ns_jpeg::parse_baseline_jpeg_header_only(hdr_slice)?;
            let scan = crate::ns_jpeg::decompress_jpeg_scan(&info, payload)?;
            if scan.len() != expected_scan_len {
                return Err(format!(
                    "Ошибка длины восстановления NS-JPEG: {} != {}",
                    scan.len(),
                    expected_scan_len
                ));
            }
            out.extend_from_slice(&scan);
        } else if kind == 10 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let hdr_len = read_varint(meta, &mut mpos)?;
            let payload_len = read_varint(meta, &mut mpos)?;
            let payload = take_slice_checked(meta, &mut mpos, payload_len, "Повреждённый поток Progressive NS-JPEG")?;
            let expected_body_len = read_varint(meta, &mut mpos)?;

            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец литералов Progressive NS-JPEG")?;
            out.extend_from_slice(lit_slice);
            if hdr_len > out.len() {
                return Err("Некорректная длина заголовка Progressive NS-JPEG".into());
            }
            let hdr_slice = &out[out.len() - hdr_len..];
            let body = crate::ns_jpeg::decompress_prog_jpeg(hdr_slice, payload)?;
            if body.len() != expected_body_len {
                return Err(format!(
                    "Ошибка длины восстановления Progressive NS-JPEG: {} != {}",
                    body.len(),
                    expected_body_len
                ));
            }
            out.extend_from_slice(&body);
        } else if kind == 11 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let hdr2 = take_slice_checked(meta, &mut mpos, 2, "Повреждённый заголовок NS-WAV-LPC")?;
            let channels = hdr2[0];
            let bps_bytes = hdr2[1];
            let data_len = read_varint(meta, &mut mpos)?;
            let payload_len = read_varint(meta, &mut mpos)?;
            if data_len > orig_len {
                return Err("Повреждённый поток NS-WAV-LPC".into());
            }
            let payload = take_slice_checked(meta, &mut mpos, payload_len, "Повреждённый поток NS-WAV-LPC")?;
            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец литералов NS-WAV-LPC")?;
            out.extend_from_slice(lit_slice);
            let decoded = crate::ns_wav::decompress_wav_lpc(payload, data_len, channels, bps_bytes)?;
            out.extend_from_slice(&decoded);
        } else if kind == 12 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let expected_mp3_len = read_varint(meta, &mut mpos)?;
            let payload_len = read_varint(meta, &mut mpos)?;
            if expected_mp3_len > orig_len {
                return Err("Повреждённый поток NS-MP3".into());
            }
            let payload = take_slice_checked(meta, &mut mpos, payload_len, "Повреждённый поток NS-MP3")?;
            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец литералов NS-MP3")?;
            out.extend_from_slice(lit_slice);
            let decoded = crate::ns_mp3::decompress_mp3_stream(payload, expected_mp3_len)?;
            out.extend_from_slice(&decoded);
        } else {
            return Err(format!("Неизвестный тип записи Precomp: {}", kind));
        }
    }

    if epos < expanded.len() {
        out.extend_from_slice(&expanded[epos..]);
    }
    if out.len() != orig_len {
        return Err(format!("Ошибка длины Precomp: {} != {}", out.len(), orig_len));
    }
    Ok(out)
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
                1 | 3 | 5 | 6 | 7 | 8 | 10 | 11 | 12 => stats.bwt_ns += 1,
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

        // 1-Way (mode 10: BWT-NS v3.2 + AdapProb) + проверка обратной совместимости mode 7 (v3.1)
        let (m, p) = encode_bwt_ns_v3_wrapped(0, 0, n, &bwt, primary, &[], 1);
        assert_eq!(m, 10);
        let blk = wrap_block(n, m, &p);
        let mut pos = 0;
        assert_eq!(decompress_block(&blk, &mut pos).unwrap(), src);

        let p7 = wrap_filtered_payload((6 << 3) | 0x40, 0, n, &encode_bwt_ns_v31_payload(&bwt, primary, 2));
        let blk7 = wrap_block(n, 7, &p7);
        assert_eq!(decompress_block(&blk7, &mut 0).unwrap(), src);

        // Multi-Ray v3.2 (mode 11) + проверка обратной совместимости v3.1 (mode 8) на 2 и 4 лучах
        for rays in [2usize, 4] {
            let (m11, p11) = encode_bwt_ns_v3_wrapped(0, 0, n, &bwt, primary, &[], rays);
            assert_eq!(m11, 11);
            let blk11 = wrap_block(n, m11, &p11);
            assert_eq!(
                decompress_block(&blk11, &mut 0).unwrap(),
                src,
                "multi-ray v3.2 ({} rays) roundtrip mismatch",
                rays
            );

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

        // Полный roundtrip через mode 10 (1-Way) и mode 11 (Multi-Ray 4T) с якорями
        let (m10, p10) = encode_bwt_ns_v3_wrapped(0, 0, n, &bwt, primary, &anchors, 1);
        assert_eq!(m10, 10);
        let blk10 = wrap_block(n, m10, &p10);
        assert_eq!(decompress_block(&blk10, &mut 0).unwrap(), src);

        let (m11, p11) = encode_bwt_ns_v3_wrapped(0, 0, n, &bwt, primary, &anchors, 4);
        assert_eq!(m11, 11);
        let blk11 = wrap_block(n, m11, &p11);
        assert_eq!(decompress_block(&blk11, &mut 0).unwrap(), src);

        // Повреждённая таблица якорей (num_anchors = 255) не должна паниковать
        let mut bad_p10 = p10.clone();
        bad_p10[5] = 255; // flags(1) + primary(4) -> num_anchors
        let bad_blk = wrap_block(n, 10, &bad_p10);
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
            let (m, mask, rc_bytes) = encode_bwt_ns_v3_stream_impl::<DualProb, true, false, true>(&bwt, num_cap, None, Some(&mut prof));
            let dt_enc = t1.elapsed().as_secs_f64() * 1000.0;
            prof.total_bytes = rc_bytes.len();
            prof.m_runs = m;

            let t2 = Instant::now();
            let mut rc = RangeDecoder::new(&rc_bytes).unwrap();
            let dec_bwt = decode_bwt_ns_v3_stream_impl::<DualProb, true, false>(&mut rc, m, &mask, bwt.len(), num_cap).unwrap();
            let dt_dec_ns = t2.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            let dec_raw = bwt_decode(&dec_bwt, primary);
            let dt_ibwt = t3.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(dec_raw, data);

            // A/B тест BWT-NS v3.2 + AdapProb (mode = 10)
            let t4 = Instant::now();
            let (m32, mask32, rc32) = encode_bwt_ns_v3_stream_impl::<AdapProb, true, true, false>(&bwt, num_cap, None, None);
            let dt_enc32 = t4.elapsed().as_secs_f64() * 1000.0;
            let t5 = Instant::now();
            let mut dec_rc32 = RangeDecoder::new(&rc32).unwrap();
            let dec_bwt32 = decode_bwt_ns_v3_stream_impl::<AdapProb, true, true>(&mut dec_rc32, m32, &mask32, bwt.len(), num_cap).unwrap();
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
