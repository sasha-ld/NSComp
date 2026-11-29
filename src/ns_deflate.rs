// Универсальный бит-точный диссектор и реконструктор RFC-1951 Deflate (NS-Preflate v0.20)
// Работает с ЛЮБЫМ Deflate-кодером (Windows WIC, zlib-ng min_len=3, libdeflate, zopfli, oxipng, Pillow, 7-Zip)
// со 100% побайтовой верификацией восстановления.

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

// --- LSB-first BitReader / BitWriter для RFC-1951 ---
struct LsbBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> LsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bit_cnt <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_cnt < n {
            self.fill();
            if self.bit_cnt < n {
                return Err("Неожиданный конец Deflate-потока".into());
            }
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte_save_pad(&mut self) -> (u8, u8) {
        let drop = (self.bit_cnt & 7) as u8;
        if drop == 0 {
            return (0, 0);
        }
        let pad = (self.bit_buf & ((1u64 << drop) - 1)) as u8;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop as u32;
        (drop, pad)
    }

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_bytes_aligned(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), String> {
        // Сначала дочитываем байты, уже лежащие в bit_buf
        let mut rem = len;
        while rem > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            rem -= 1;
        }
        if self.byte_pos + rem > self.data.len() {
            return Err("Неожиданный конец несжатого блока Deflate".into());
        }
        out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + rem]);
        self.byte_pos += rem;
        Ok(())
    }

    fn total_bytes_consumed(&self) -> usize {
        self.byte_pos - (self.bit_cnt as usize / 8)
    }
}

struct LsbBitWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl LsbBitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.bit_buf |= ((val as u64) & ((1u64 << n) - 1)) << self.bit_cnt;
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }

    fn finish(mut self, eof_pad_nbits: u8, eof_pad_bits: u8) -> Vec<u8> {
        if eof_pad_nbits > 0 {
            self.write_bits(eof_pad_bits as u32, eof_pad_nbits as u32);
        } else if self.bit_cnt > 0 {
            self.out.push((self.bit_buf & 0xFF) as u8);
        }
        self.out
    }
}

// --- Канонические таблицы Хаффмана (RFC 1951) ---
#[inline]
fn reverse_bits(mut v: u32, n: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..n {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

struct HuffDecoder {
    // Прямая таблица поиска (до 15 бит -> 32768 записей? Для скорости используем 9-битную первичную + медленный путь,
    // но ещё проще и быстрее: канонический цикл по длинам 1..=15 с таблицей count/first_code/sorted_syms!)
    count: [u16; 16],
    first_code: [u32; 16],
    first_sym: [u16; 16],
    syms: Vec<u16>,
    // Быстрый кэш на 9 бит: (sym << 4) | len, 0 = медленный путь
    fast: [u16; 512],
}

impl HuffDecoder {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut count = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err("Слишком длинный код Хаффмана (> 15 бит)".into());
            }
            if l > 0 {
                count[l as usize] += 1;
            }
        }
        let mut first_code = [0u32; 16];
        let mut first_sym = [0u16; 16];
        let mut code = 0u32;
        let mut total = 0u16;
        for bits in 1..=15 {
            first_code[bits] = code;
            first_sym[bits] = total;
            let c = count[bits] as u32;
            if code + c > (1u32 << bits) {
                return Err("Переполненное дерево Хаффмана".into());
            }
            code = (code + c) << 1;
            total += count[bits];
        }
        let mut syms = vec![0u16; total as usize];
        let mut next_sym = first_sym;
        let mut fast = [0u16; 512];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let lb = l as usize;
                let idx = next_sym[lb] as usize;
                let c = first_code[lb] + (idx - first_sym[lb] as usize) as u32;
                syms[idx] = sym as u16;
                next_sym[lb] += 1;
                if lb <= 9 {
                    let rev = reverse_bits(c, lb as u32) as usize;
                    let step = 1usize << lb;
                    let entry = ((sym as u16) << 4) | (lb as u16);
                    let mut k = rev;
                    while k < 512 {
                        fast[k] = entry;
                        k += step;
                    }
                }
            }
        }
        Ok(Self {
            count,
            first_code,
            first_sym,
            syms,
            fast,
        })
    }

    #[inline]
    fn decode(&self, br: &mut LsbBitReader) -> Result<u16, String> {
        if br.bit_cnt < 15 {
            br.fill();
        }
        let peek = (br.bit_buf & 511) as usize;
        let entry = self.fast[peek];
        if entry != 0 {
            let len = (entry & 15) as u32;
            if br.bit_cnt >= len {
                br.bit_buf >>= len;
                br.bit_cnt -= len;
                return Ok(entry >> 4);
            }
        }
        let mut code = 0u32;
        for bits in 1..=15 {
            let b = br.read_bits(1)?;
            code = (code << 1) | b;
            let fc = self.first_code[bits];
            let cnt = self.count[bits] as u32;
            if code >= fc && code - fc < cnt {
                let idx = self.first_sym[bits] as usize + (code - fc) as usize;
                return Ok(self.syms[idx]);
            }
        }
        Err("Некорректный код Хаффмана в Deflate".into())
    }
}

struct HuffEncoder {
    codes: Vec<u16>, // уже bit-reversed для прямой записи в LsbBitWriter!
    lens: Vec<u8>,
}

impl HuffEncoder {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut count = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err("Слишком длинный код Хаффмана".into());
            }
            if l > 0 {
                count[l as usize] += 1;
            }
        }
        let mut next_code = [0u32; 16];
        let mut code = 0u32;
        for bits in 1..=15 {
            next_code[bits] = code;
            code = (code + count[bits] as u32) << 1;
        }
        let mut codes = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let c = next_code[l as usize];
                next_code[l as usize] += 1;
                codes[sym] = reverse_bits(c, l as u32) as u16;
            }
        }
        Ok(Self {
            codes,
            lens: lengths.to_vec(),
        })
    }

    #[inline]
    fn write(&self, bw: &mut LsbBitWriter, sym: usize) -> Result<(), String> {
        if sym >= self.lens.len() || self.lens[sym] == 0 {
            return Err(format!("Символ {} отсутствует в дереве Хаффмана", sym));
        }
        bw.write_bits(self.codes[sym] as u32, self.lens[sym] as u32);
        Ok(())
    }
}

fn fixed_lengths() -> (Vec<u8>, Vec<u8>) {
    let mut lit = vec![0u8; 288];
    for i in 0..=143 {
        lit[i] = 8;
    }
    for i in 144..=255 {
        lit[i] = 9;
    }
    for i in 256..=279 {
        lit[i] = 7;
    }
    for i in 280..=287 {
        lit[i] = 8;
    }
    let dist = vec![5u8; 32];
    (lit, dist)
}

#[inline]
fn len_to_sym_extra(len: u16, use_sym284: bool) -> (usize, u32, u32) {
    if len == 258 {
        if use_sym284 {
            return (284, 31, 5);
        } else {
            return (285, 0, 0);
        }
    }
    for idx in 0..28 {
        let base = LEN_BASE[idx];
        let eb = LEN_EXTRA[idx] as u32;
        let max_v = base + (1u16 << eb) - 1;
        if len >= base && len <= max_v {
            return (257 + idx, (len - base) as u32, eb);
        }
    }
    (285, 0, 0)
}

#[inline]
fn dist_to_sym_extra(dist: u16) -> (usize, u32, u32) {
    for idx in 0..30 {
        let base = DIST_BASE[idx];
        let eb = DIST_EXTRA[idx] as u32;
        let max_v = base + (1u16 << eb) - 1;
        if dist >= base && dist <= max_v {
            return (idx, (dist - base) as u32, eb);
        }
    }
    (29, 0, 13)
}

// --- Локальный 64-битный DualProb Range Coder для ультра-компактного потока коррекций ---
#[derive(Clone, Copy)]
struct DProb {
    p1: u16,
    p2: u16,
}

impl DProb {
    #[inline]
    fn new() -> Self {
        Self { p1: 2048, p2: 2048 }
    }
    #[inline]
    fn prob(&self) -> u32 {
        (((self.p1 as u32) + (self.p2 as u32)) >> 1).clamp(1, 4095)
    }
    #[inline]
    fn update(&mut self, bit: bool) {
        if !bit {
            self.p1 += (4096 - self.p1) >> 4;
            self.p2 += (4096 - self.p2) >> 7;
        } else {
            self.p1 -= self.p1 >> 4;
            self.p2 -= self.p2 >> 7;
        }
    }
}

struct RcEnc {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl RcEnc {
    fn new() -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }
    #[inline]
    fn shift_low(&mut self) {
        let low_hi = (self.low >> 32) as u32;
        if low_hi != 0 || (self.low as u32) < 0xFF00_0000 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(low_hi as u8));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }
    #[inline]
    fn enc_bit(&mut self, dp: &mut DProb, bit: bool) {
        let bound = (self.range >> 12) * dp.prob();
        if !bit {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        dp.update(bit);
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.shift_low();
        }
    }
    #[inline]
    fn enc_direct(&mut self, val: u32, nbits: u32) {
        for b in (0..nbits).rev() {
            let bit = ((val >> b) & 1) != 0;
            self.range >>= 1;
            if bit {
                self.low += self.range as u64;
            }
            while self.range < (1 << 24) {
                self.range <<= 8;
                self.shift_low();
            }
        }
    }
    fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

struct RcDec<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
}

impl<'a> RcDec<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 5 {
            return Err("Слишком короткий поток NS-Preflate RC".into());
        }
        let mut code = 0u32;
        for i in 1..5 {
            code = (code << 8) | (data[i] as u32);
        }
        Ok(Self {
            data,
            pos: 5,
            range: u32::MAX,
            code,
        })
    }
    #[inline]
    fn next_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }
    #[inline]
    fn dec_bit(&mut self, dp: &mut DProb) -> bool {
        let bound = (self.range >> 12) * dp.prob();
        let bit = if self.code < bound {
            self.range = bound;
            false
        } else {
            self.code -= bound;
            self.range -= bound;
            true
        };
        dp.update(bit);
        while self.range < (1 << 24) {
            self.code = (self.code << 8) | (self.next_byte() as u32);
            self.range <<= 8;
        }
        bit
    }
    #[inline]
    fn dec_direct(&mut self, nbits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..nbits {
            self.range >>= 1;
            let bit = if self.code >= self.range {
                self.code -= self.range;
                1
            } else {
                0
            };
            v = (v << 1) | bit;
            while self.range < (1 << 24) {
                self.code = (self.code << 8) | (self.next_byte() as u32);
                self.range <<= 8;
            }
        }
        v
    }
}

fn write_varint(out: &mut Vec<u8>, mut val: usize) {
    loop {
        let mut b = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            b |= 0x80;
        }
        out.push(b);
        if val == 0 {
            break;
        }
    }
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("Неожиданный конец varint NS-Preflate".into());
        }
        let b = data[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("Переполнение varint NS-Preflate".into());
        }
    }
}

// --- Структуры разобранного Deflate-потока ---
enum DeflateToken {
    Lit,
    Match { len: u16, dist: u16, use_sym284: bool },
}

enum DeflateBlockHdr {
    Stored {
        bfinal: bool,
        pad_nbits: u8,
        pad_bits: u8,
        len: u16,
    },
    Fixed {
        bfinal: bool,
        raw_len: usize,
    },
    Dynamic {
        bfinal: bool,
        raw_len: usize,
        hlit: u16,
        hdist: u8,
        hclen: u8,
        cl_lens: [u8; 19],
        rle_syms: Vec<(u8, u8)>, // (sym 0..=18, extra_val)
    },
}

struct ParsedBlock {
    hdr: DeflateBlockHdr,
    tokens: Vec<DeflateToken>,
}

fn dissect_deflate(deflate: &[u8], max_out: usize) -> Result<(Vec<u8>, Vec<ParsedBlock>, u8, u8), String> {
    let mut br = LsbBitReader::new(deflate);
    let mut raw = Vec::new();
    let mut blocks = Vec::new();

    loop {
        let bfinal = br.read_bits(1)? != 0;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let (pad_nbits, pad_bits) = br.align_byte_save_pad();
                let len = br.read_u16_aligned()?;
                let nlen = br.read_u16_aligned()?;
                if len != !nlen {
                    return Err("Некорректный NLEN в несжатом блоке Deflate".into());
                }
                if raw.len() + (len as usize) > max_out {
                    return Err("Превышен лимит распаковки Deflate".into());
                }
                br.read_bytes_aligned(len as usize, &mut raw)?;
                blocks.push(ParsedBlock {
                    hdr: DeflateBlockHdr::Stored {
                        bfinal,
                        pad_nbits,
                        pad_bits,
                        len,
                    },
                    tokens: Vec::new(),
                });
            }
            1 | 2 => {
                let (lit_dec, dist_dec, hdr_stub) = if btype == 1 {
                    let (ll, dl) = fixed_lengths();
                    (
                        HuffDecoder::from_lengths(&ll)?,
                        HuffDecoder::from_lengths(&dl)?,
                        None,
                    )
                } else {
                    let hlit = (br.read_bits(5)? + 257) as usize;
                    let hdist = (br.read_bits(5)? + 1) as usize;
                    let hclen = (br.read_bits(4)? + 4) as usize;
                    if hlit > 286 || hdist > 32 {
                        return Err("Некорректные HLIT/HDIST в Deflate".into());
                    }
                    let mut cl_lens = [0u8; 19];
                    for j in 0..hclen {
                        cl_lens[CL_ORDER[j]] = br.read_bits(3)? as u8;
                    }
                    let cl_dec = HuffDecoder::from_lengths(&cl_lens)?;
                    let total_lens = hlit + hdist;
                    let mut all_lens = Vec::with_capacity(total_lens);
                    let mut rle_syms = Vec::new();
                    while all_lens.len() < total_lens {
                        let s = cl_dec.decode(&mut br)? as u8;
                        match s {
                            0..=15 => {
                                rle_syms.push((s, 0));
                                all_lens.push(s);
                            }
                            16 => {
                                let ex = br.read_bits(2)? as u8;
                                let rep = 3 + ex as usize;
                                let prev = *all_lens
                                    .last()
                                    .ok_or("RLE 16 без предыдущего значения")?;
                                rle_syms.push((s, ex));
                                for _ in 0..rep {
                                    all_lens.push(prev);
                                }
                            }
                            17 => {
                                let ex = br.read_bits(3)? as u8;
                                let rep = 3 + ex as usize;
                                rle_syms.push((s, ex));
                                for _ in 0..rep {
                                    all_lens.push(0);
                                }
                            }
                            18 => {
                                let ex = br.read_bits(7)? as u8;
                                let rep = 11 + ex as usize;
                                rle_syms.push((s, ex));
                                for _ in 0..rep {
                                    all_lens.push(0);
                                }
                            }
                            _ => return Err("Некорректный RLE-символ в Deflate".into()),
                        }
                    }
                    if all_lens.len() != total_lens {
                        return Err("Переполнение таблицы длин Deflate".into());
                    }
                    let lit_dec = HuffDecoder::from_lengths(&all_lens[..hlit])?;
                    let dist_dec = HuffDecoder::from_lengths(&all_lens[hlit..])?;
                    (
                        lit_dec,
                        dist_dec,
                        Some((hlit as u16, hdist as u8, hclen as u8, cl_lens, rle_syms)),
                    )
                };

                let start_raw = raw.len();
                let mut tokens = Vec::new();
                loop {
                    let sym = lit_dec.decode(&mut br)?;
                    if sym < 256 {
                        if raw.len() >= max_out {
                            return Err("Превышен лимит распаковки Deflate".into());
                        }
                        raw.push(sym as u8);
                        tokens.push(DeflateToken::Lit);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let lidx = (sym - 257) as usize;
                        let eb = LEN_EXTRA[lidx] as u32;
                        let extra = br.read_bits(eb)? as u16;
                        let mlen = LEN_BASE[lidx] + extra;
                        let use_sym284 = sym == 284 && mlen == 258;
                        let dsym = dist_dec.decode(&mut br)? as usize;
                        if dsym >= 30 {
                            return Err("Некорректный символ дистанции Deflate".into());
                        }
                        let deb = DIST_EXTRA[dsym] as u32;
                        let dextra = br.read_bits(deb)? as u16;
                        let dist = DIST_BASE[dsym] + dextra;
                        let d = dist as usize;
                        let l = mlen as usize;
                        if d == 0 || d > raw.len() || raw.len() + l > max_out {
                            return Err("Некорректная дистанция/длина матча Deflate".into());
                        }
                        if d >= l {
                            let s = raw.len() - d;
                            raw.extend_from_within(s..s + l);
                        } else {
                            for _ in 0..l {
                                let b = raw[raw.len() - d];
                                raw.push(b);
                            }
                        }
                        tokens.push(DeflateToken::Match {
                            len: mlen,
                            dist,
                            use_sym284,
                        });
                    } else {
                        return Err("Некорректный символ > 285 в Deflate".into());
                    }
                }
                let blk_raw_len = raw.len() - start_raw;
                let hdr = match hdr_stub {
                    None => DeflateBlockHdr::Fixed {
                        bfinal,
                        raw_len: blk_raw_len,
                    },
                    Some((hlit, hdist, hclen, cl_lens, rle_syms)) => DeflateBlockHdr::Dynamic {
                        bfinal,
                        raw_len: blk_raw_len,
                        hlit,
                        hdist,
                        hclen,
                        cl_lens,
                        rle_syms,
                    },
                };
                blocks.push(ParsedBlock { hdr, tokens });
            }
            _ => return Err("Запрещённый BTYPE=3 в Deflate".into()),
        }
        if bfinal {
            break;
        }
    }

    let (eof_pad_nbits, eof_pad_bits) = br.align_byte_save_pad();
    if br.total_bytes_consumed() != deflate.len() {
        return Err("Длина разобранного Deflate не совпадает со срезом".into());
    }
    Ok((raw, blocks, eof_pad_nbits, eof_pad_bits))
}

// --- 3-байтная хэш-цепочка для предсказания матчей (окно 32 КБ, глубина K = 16) ---
const CAND_K: usize = 16;

#[inline]
fn hash3(raw: &[u8], pos: usize) -> usize {
    let v = (raw[pos] as u32) | ((raw[pos + 1] as u32) << 8) | ((raw[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x1E35_A7BD)) >> 16) as usize
}

#[inline]
fn insert_h3(raw: &[u8], pos: usize, head3: &mut [u32; 65_536], prev: &mut [u32; 32_768]) {
    if pos + 3 <= raw.len() {
        let h = hash3(raw, pos);
        prev[pos & 32_767] = head3[h];
        head3[h] = pos as u32;
    }
}

#[inline]
fn greedy_match_len(raw: &[u8], p: usize, pos: usize, max_len: usize) -> usize {
    let mut l = 0usize;
    while l < max_len && raw[p + l] == raw[pos + l] {
        l += 1;
    }
    l
}

fn find_cands(
    raw: &[u8],
    pos: usize,
    block_end: usize,
    head3: &[u32; 65_536],
    prev: &[u32; 32_768],
    cands: &mut [(u16, u16); CAND_K],
) -> (usize, usize) {
    let max_len = (block_end - pos).min(258);
    if max_len < 3 {
        return (0, 0);
    }
    let b0 = raw[pos];
    let b1 = raw[pos + 1];
    let b2 = raw[pos + 2];
    let mut cur = head3[hash3(raw, pos)];
    let mut cnt = 0usize;
    let mut best_l = 0usize;
    let mut steps = 0usize;
    while cur != u32::MAX && steps < 128 {
        let p = cur as usize;
        if pos <= p || pos - p > 32_768 {
            break;
        }
        if raw[p] == b0 && raw[p + 1] == b1 && raw[p + 2] == b2 {
            let l = 3 + greedy_match_len(raw, p + 3, pos + 3, max_len - 3);
            let d = (pos - p) as u16;
            let l16 = l as u16;
            if l > best_l {
                best_l = l;
            }
            // Поддерживаем топ-16 кандидатов, отсортированных по (mlen DESC, dist ASC) —
            // именно так выбирает матч любой LZ77-кодер (zlib, WIC, zlib-ng, miniz, libdeflate)!
            if cnt < CAND_K {
                let mut ins = cnt;
                while ins > 0 && (cands[ins - 1].1 < l16 || (cands[ins - 1].1 == l16 && cands[ins - 1].0 > d)) {
                    cands[ins] = cands[ins - 1];
                    ins -= 1;
                }
                cands[ins] = (d, l16);
                cnt += 1;
            } else if l16 > cands[CAND_K - 1].1 || (l16 == cands[CAND_K - 1].1 && d < cands[CAND_K - 1].0) {
                let mut ins = CAND_K - 1;
                while ins > 0 && (cands[ins - 1].1 < l16 || (cands[ins - 1].1 == l16 && cands[ins - 1].0 > d)) {
                    cands[ins] = cands[ins - 1];
                    ins -= 1;
                }
                cands[ins] = (d, l16);
            }
            if l == max_len && cnt >= 4 {
                break;
            }
        }
        let nxt = prev[p & 32_767];
        if nxt >= cur {
            break;
        }
        cur = nxt;
        steps += 1;
    }
    (cnt, best_l)
}

struct TokenModel {
    is_match: [DProb; 7],
    in_cands: DProb,
    rank_tree: [DProb; 16],
    is_max_len: DProb,
    diff_is_one: DProb,
    diff_tree: [DProb; 256],
    use_sym284: DProb,
}

impl TokenModel {
    fn new() -> Self {
        Self {
            is_match: [DProb::new(); 7],
            in_cands: DProb::new(),
            rank_tree: [DProb::new(); 16],
            is_max_len: DProb::new(),
            diff_is_one: DProb::new(),
            diff_tree: [DProb::new(); 256],
            use_sym284: DProb::new(),
        }
    }

    #[inline]
    fn enc_tree(rc: &mut RcEnc, probs: &mut [DProb], nbits: u32, val: usize) {
        let mut ctx = 1usize;
        for b in (0..nbits).rev() {
            let bit = ((val >> b) & 1) != 0;
            rc.enc_bit(&mut probs[ctx], bit);
            ctx = (ctx << 1) | (bit as usize);
        }
    }

    #[inline]
    fn dec_tree(rc: &mut RcDec, probs: &mut [DProb], nbits: u32) -> usize {
        let mut ctx = 1usize;
        for _ in 0..nbits {
            let bit = rc.dec_bit(&mut probs[ctx]);
            ctx = (ctx << 1) | (bit as usize);
        }
        ctx - (1usize << nbits)
    }
}

/// Универсальный бит-точный preflate любого Deflate-потока (включая Windows WIC / zlib-ng min_len=3).
/// Возвращает `Ok((raw, corr))` ТОЛЬКО если `reconstruct_universal(&raw, &corr)` совпал с `deflate` 100% побайтово!
pub fn preflate_universal_res(deflate: &[u8], max_out: usize) -> Result<(Vec<u8>, Vec<u8>), String> {
    let (raw, blocks, eof_pad_nbits, eof_pad_bits) = dissect_deflate(deflate, max_out)?;
    if raw.len() < 128 || raw.len() <= deflate.len() {
        return Err(format!("raw.len()={} <= deflate.len()={}", raw.len(), deflate.len()));
    }

    // 1. Сериализуем заголовки блоков (обычно < 1 КБ)
    let mut corr = Vec::with_capacity(deflate.len() / 8 + 64);
    write_varint(&mut corr, blocks.len());
    corr.push(eof_pad_nbits);
    corr.push(eof_pad_bits);

    for blk in &blocks {
        match &blk.hdr {
            DeflateBlockHdr::Stored {
                bfinal,
                pad_nbits,
                pad_bits,
                len,
            } => {
                corr.push(if *bfinal { 0x80 } else { 0 });
                corr.push(*pad_nbits);
                corr.push(*pad_bits);
                corr.extend_from_slice(&len.to_le_bytes());
            }
            DeflateBlockHdr::Fixed { bfinal, raw_len } => {
                corr.push(1 | if *bfinal { 0x80 } else { 0 });
                write_varint(&mut corr, *raw_len);
            }
            DeflateBlockHdr::Dynamic {
                bfinal,
                raw_len,
                hlit,
                hdist,
                hclen,
                cl_lens,
                rle_syms,
            } => {
                corr.push(2 | if *bfinal { 0x80 } else { 0 });
                write_varint(&mut corr, *raw_len);
                corr.extend_from_slice(&hlit.to_le_bytes());
                corr.push(*hdist);
                corr.push(*hclen);
                for j in 0..(*hclen as usize) {
                    corr.push(cl_lens[CL_ORDER[j]]);
                }
                write_varint(&mut corr, rle_syms.len());
                for &(s, ex) in rle_syms {
                    corr.push(s);
                    if s >= 16 {
                        corr.push(ex);
                    }
                }
            }
        }
    }

    // 2. Кодируем решения (Lit / Match(len, dist)) через DualProb относительно 3-байтной хэш-цепочки
    let mut head3 = [u32::MAX; 65_536];
    let mut prev = [u32::MAX; 32_768];
    let mut cands = [(0u16, 0u16); CAND_K];
    let mut model = TokenModel::new();
    let mut rc = RcEnc::new();
    let mut pos = 0usize;

    for blk in &blocks {
        match &blk.hdr {
            DeflateBlockHdr::Stored { len, .. } => {
                let end = pos + (*len as usize);
                while pos < end {
                    insert_h3(&raw, pos, &mut head3, &mut prev);
                    pos += 1;
                }
            }
            DeflateBlockHdr::Fixed { raw_len, .. } | DeflateBlockHdr::Dynamic { raw_len, .. } => {
                let block_end = pos + *raw_len;
                for tok in &blk.tokens {
                    if pos + 3 > block_end {
                        // Не может быть 3-байтного матча — 0 бит!
                        insert_h3(&raw, pos, &mut head3, &mut prev);
                        pos += 1;
                        continue;
                    }
                    let (cnt, best_l) = find_cands(&raw, pos, block_end, &head3, &prev, &mut cands);
                    let ctx = if cnt == 0 { 0 } else { best_l.clamp(3, 8) - 2 };
                    match *tok {
                        DeflateToken::Lit => {
                            rc.enc_bit(&mut model.is_match[ctx], false);
                            insert_h3(&raw, pos, &mut head3, &mut prev);
                            pos += 1;
                        }
                        DeflateToken::Match {
                            len,
                            dist,
                            use_sym284,
                        } => {
                            rc.enc_bit(&mut model.is_match[ctx], true);
                            if cnt > 0 {
                                let mut found_rank = None;
                                for r in 0..cnt {
                                    if cands[r].0 == dist {
                                        found_rank = Some(r);
                                        break;
                                    }
                                }
                                if let Some(r) = found_rank {
                                    rc.enc_bit(&mut model.in_cands, true);
                                    TokenModel::enc_tree(&mut rc, &mut model.rank_tree, 4, r);
                                } else {
                                    rc.enc_bit(&mut model.in_cands, false);
                                    rc.enc_direct((dist - 1) as u32, 15);
                                }
                            } else {
                                rc.enc_direct((dist - 1) as u32, 15);
                            }

                            let max_len = (block_end - pos).min(258);
                            let greedy_l = greedy_match_len(&raw, pos - (dist as usize), pos, max_len) as u16;
                            if len == greedy_l {
                                rc.enc_bit(&mut model.is_max_len, true);
                            } else {
                                rc.enc_bit(&mut model.is_max_len, false);
                                let diff = greedy_l.saturating_sub(len) as usize;
                                if diff == 1 {
                                    rc.enc_bit(&mut model.diff_is_one, true);
                                } else {
                                    rc.enc_bit(&mut model.diff_is_one, false);
                                    TokenModel::enc_tree(&mut rc, &mut model.diff_tree, 8, diff.min(255));
                                }
                            }
                            if len == 258 {
                                rc.enc_bit(&mut model.use_sym284, use_sym284);
                            }
                            let end = pos + (len as usize);
                            while pos < end {
                                insert_h3(&raw, pos, &mut head3, &mut prev);
                                pos += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    let rc_bytes = rc.finish();
    write_varint(&mut corr, rc_bytes.len());
    corr.extend_from_slice(&rc_bytes);

    // Отказываемся, если коррекции слишком велики (> 45% исходного Deflate)
    if corr.len() >= deflate.len() * 45 / 100 {
        return Err(format!("corr too large: {} / {} ({:.1}%)", corr.len(), deflate.len(), corr.len() as f64 * 100.0 / deflate.len() as f64));
    }

    // 3. Строгая 100% побайтовая самопроверка перед принятием!
    let verified = reconstruct_universal(&raw, &corr)?;
    if verified != deflate {
        return Err(format!("verify mismatch: rebuilt {} != orig {}", verified.len(), deflate.len()));
    }

    Ok((raw, corr))
}

pub fn preflate_universal(deflate: &[u8], max_out: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    preflate_universal_res(deflate, max_out).ok()
}

/// Восстанавливает исходный Deflate-поток 100% бит-в-бит из `raw` и `corr`.
pub fn reconstruct_universal(raw: &[u8], corr: &[u8]) -> Result<Vec<u8>, String> {
    let mut cpos = 0usize;
    let num_blocks = read_varint(corr, &mut cpos)?;
    if num_blocks > corr.len() || cpos + 2 > corr.len() {
        return Err("Повреждённый заголовок NS-Preflate".into());
    }
    let eof_pad_nbits = corr[cpos];
    let eof_pad_bits = corr[cpos + 1];
    cpos += 2;

    let mut hdrs = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        if cpos >= corr.len() {
            return Err("Повреждённый блок NS-Preflate".into());
        }
        let tag = corr[cpos];
        cpos += 1;
        let bfinal = (tag & 0x80) != 0;
        let btype = tag & 3;
        match btype {
            0 => {
                if cpos + 4 > corr.len() {
                    return Err("Повреждённый stored-блок NS-Preflate".into());
                }
                let pad_nbits = corr[cpos];
                let pad_bits = corr[cpos + 1];
                let len = u16::from_le_bytes([corr[cpos + 2], corr[cpos + 3]]);
                cpos += 4;
                hdrs.push(DeflateBlockHdr::Stored {
                    bfinal,
                    pad_nbits,
                    pad_bits,
                    len,
                });
            }
            1 => {
                let raw_len = read_varint(corr, &mut cpos)?;
                hdrs.push(DeflateBlockHdr::Fixed { bfinal, raw_len });
            }
            2 => {
                let raw_len = read_varint(corr, &mut cpos)?;
                if cpos + 4 > corr.len() {
                    return Err("Повреждённый dynamic-блок NS-Preflate".into());
                }
                let hlit = u16::from_le_bytes([corr[cpos], corr[cpos + 1]]);
                let hdist = corr[cpos + 2];
                let hclen = corr[cpos + 3];
                cpos += 4;
                if !(257..=286).contains(&hlit)
                    || !(1..=32).contains(&hdist)
                    || !(4..=19).contains(&hclen)
                    || cpos + (hclen as usize) > corr.len()
                {
                    return Err("Повреждённый HLIT/HDIST/HCLEN NS-Preflate".into());
                }
                let mut cl_lens = [0u8; 19];
                for j in 0..(hclen as usize) {
                    cl_lens[CL_ORDER[j]] = corr[cpos];
                    cpos += 1;
                }
                let rle_cnt = read_varint(corr, &mut cpos)?;
                if rle_cnt > 320 {
                    return Err("Некорректное число RLE-символов NS-Preflate".into());
                }
                let mut rle_syms = Vec::with_capacity(rle_cnt);
                for _ in 0..rle_cnt {
                    if cpos >= corr.len() {
                        return Err("Повреждённый RLE NS-Preflate".into());
                    }
                    let s = corr[cpos];
                    cpos += 1;
                    let ex = if s >= 16 {
                        if cpos >= corr.len() {
                            return Err("Повреждённый RLE extra NS-Preflate".into());
                        }
                        let e = corr[cpos];
                        cpos += 1;
                        e
                    } else {
                        0
                    };
                    rle_syms.push((s, ex));
                }
                hdrs.push(DeflateBlockHdr::Dynamic {
                    bfinal,
                    raw_len,
                    hlit,
                    hdist,
                    hclen,
                    cl_lens,
                    rle_syms,
                });
            }
            _ => return Err("Некорректный тип блока NS-Preflate".into()),
        }
    }

    let rc_len = read_varint(corr, &mut cpos)?;
    if cpos + rc_len > corr.len() {
        return Err("Повреждённый RC-поток NS-Preflate".into());
    }
    let mut rc = RcDec::new(&corr[cpos..cpos + rc_len])?;

    let mut head3 = [u32::MAX; 65_536];
    let mut prev = [u32::MAX; 32_768];
    let mut cands = [(0u16, 0u16); CAND_K];
    let mut model = TokenModel::new();
    let mut bw = LsbBitWriter::with_capacity(raw.len() / 2 + 64);
    let mut pos = 0usize;

    for hdr in &hdrs {
        match hdr {
            DeflateBlockHdr::Stored {
                bfinal,
                pad_nbits,
                pad_bits,
                len,
            } => {
                bw.write_bits(if *bfinal { 1 } else { 0 }, 1);
                bw.write_bits(0, 2);
                if *pad_nbits > 0 {
                    bw.write_bits(*pad_bits as u32, *pad_nbits as u32);
                }
                bw.write_bits(*len as u32, 16);
                bw.write_bits((!*len) as u32, 16);
                let l = *len as usize;
                if pos + l > raw.len() {
                    return Err("Выход за границы raw в stored-блоке NS-Preflate".into());
                }
                for k in 0..l {
                    bw.write_bits(raw[pos + k] as u32, 8);
                    insert_h3(raw, pos + k, &mut head3, &mut prev);
                }
                pos += l;
            }
            DeflateBlockHdr::Fixed { bfinal, raw_len } => {
                bw.write_bits(if *bfinal { 1 } else { 0 }, 1);
                bw.write_bits(1, 2);
                let (ll, dl) = fixed_lengths();
                let lit_enc = HuffEncoder::from_lengths(&ll)?;
                let dist_enc = HuffEncoder::from_lengths(&dl)?;
                let block_end = pos + *raw_len;
                reconstruct_block_tokens(
                    raw,
                    &mut pos,
                    block_end,
                    &lit_enc,
                    &dist_enc,
                    &mut bw,
                    &mut rc,
                    &mut model,
                    &mut head3,
                    &mut prev,
                    &mut cands,
                )?;
                lit_enc.write(&mut bw, 256)?;
            }
            DeflateBlockHdr::Dynamic {
                bfinal,
                raw_len,
                hlit,
                hdist,
                hclen,
                cl_lens,
                rle_syms,
            } => {
                bw.write_bits(if *bfinal { 1 } else { 0 }, 1);
                bw.write_bits(2, 2);
                bw.write_bits((*hlit - 257) as u32, 5);
                bw.write_bits((*hdist - 1) as u32, 5);
                bw.write_bits((*hclen - 4) as u32, 4);
                for j in 0..(*hclen as usize) {
                    bw.write_bits(cl_lens[CL_ORDER[j]] as u32, 3);
                }
                let cl_enc = HuffEncoder::from_lengths(cl_lens)?;
                let mut all_lens = Vec::with_capacity((*hlit as usize) + (*hdist as usize));
                for &(s, ex) in rle_syms {
                    cl_enc.write(&mut bw, s as usize)?;
                    match s {
                        0..=15 => all_lens.push(s),
                        16 => {
                            bw.write_bits(ex as u32, 2);
                            let prev_v = *all_lens.last().ok_or("RLE 16 без prev")?;
                            for _ in 0..(3 + ex as usize) {
                                all_lens.push(prev_v);
                            }
                        }
                        17 => {
                            bw.write_bits(ex as u32, 3);
                            for _ in 0..(3 + ex as usize) {
                                all_lens.push(0);
                            }
                        }
                        18 => {
                            bw.write_bits(ex as u32, 7);
                            for _ in 0..(11 + ex as usize) {
                                all_lens.push(0);
                            }
                        }
                        _ => return Err("Некорректный RLE-символ".into()),
                    }
                }
                let hl = *hlit as usize;
                let hd = *hdist as usize;
                if all_lens.len() != hl + hd {
                    return Err("Несовпадение длин Хаффмана NS-Preflate".into());
                }
                let lit_enc = HuffEncoder::from_lengths(&all_lens[..hl])?;
                let dist_enc = HuffEncoder::from_lengths(&all_lens[hl..])?;
                let block_end = pos + *raw_len;
                reconstruct_block_tokens(
                    raw,
                    &mut pos,
                    block_end,
                    &lit_enc,
                    &dist_enc,
                    &mut bw,
                    &mut rc,
                    &mut model,
                    &mut head3,
                    &mut prev,
                    &mut cands,
                )?;
                lit_enc.write(&mut bw, 256)?;
            }
        }
    }

    Ok(bw.finish(eof_pad_nbits, eof_pad_bits))
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_block_tokens(
    raw: &[u8],
    pos: &mut usize,
    block_end: usize,
    lit_enc: &HuffEncoder,
    dist_enc: &HuffEncoder,
    bw: &mut LsbBitWriter,
    rc: &mut RcDec,
    model: &mut TokenModel,
    head3: &mut [u32; 65_536],
    prev: &mut [u32; 32_768],
    cands: &mut [(u16, u16); CAND_K],
) -> Result<(), String> {
    if block_end > raw.len() {
        return Err("Выход за границы raw в NS-Preflate".into());
    }
    while *pos < block_end {
        let p = *pos;
        if p + 3 > block_end {
            lit_enc.write(bw, raw[p] as usize)?;
            insert_h3(raw, p, head3, prev);
            *pos += 1;
            continue;
        }
        let (cnt, best_l) = find_cands(raw, p, block_end, head3, prev, cands);
        let ctx = if cnt == 0 { 0 } else { best_l.clamp(3, 8) - 2 };
        if !rc.dec_bit(&mut model.is_match[ctx]) {
            lit_enc.write(bw, raw[p] as usize)?;
            insert_h3(raw, p, head3, prev);
            *pos += 1;
        } else {
            let dist = if cnt > 0 && rc.dec_bit(&mut model.in_cands) {
                let r = TokenModel::dec_tree(rc, &mut model.rank_tree, 4);
                if r >= cnt {
                    return Err("Некорректный rank кандидата в NS-Preflate".into());
                }
                cands[r].0
            } else {
                (rc.dec_direct(15) + 1) as u16
            };
            if (dist as usize) == 0 || (dist as usize) > p {
                return Err("Некорректная дистанция в NS-Preflate".into());
            }
            let max_len = (block_end - p).min(258);
            let greedy_l = greedy_match_len(raw, p - (dist as usize), p, max_len) as u16;
            let len = if rc.dec_bit(&mut model.is_max_len) {
                greedy_l
            } else if rc.dec_bit(&mut model.diff_is_one) {
                greedy_l.saturating_sub(1)
            } else {
                let diff = TokenModel::dec_tree(rc, &mut model.diff_tree, 8) as u16;
                greedy_l.saturating_sub(diff)
            };
            if len < 3 || p + (len as usize) > block_end {
                return Err("Некорректная длина матча в NS-Preflate".into());
            }
            let use_sym284 = if len == 258 {
                rc.dec_bit(&mut model.use_sym284)
            } else {
                false
            };
            let (lsym, lex, leb) = len_to_sym_extra(len, use_sym284);
            lit_enc.write(bw, lsym)?;
            bw.write_bits(lex, leb);
            let (dsym, dex, deb) = dist_to_sym_extra(dist);
            dist_enc.write(bw, dsym)?;
            bw.write_bits(dex, deb);
            let end = p + (len as usize);
            let mut k = p;
            while k < end {
                insert_h3(raw, k, head3, prev);
                k += 1;
            }
            *pos = end;
        }
    }
    Ok(())
}
