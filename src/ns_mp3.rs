//! NS-MP3: биективный lossless-репакер потоков MPEG-1 Layer III (.mp3).
//! Распаковывает статический Хаффман (ISO/IEC 11172-3) с полным сохранением bit reservoir,
//! заголовков, side_info, ancillary/LAME-данных и пережимает MDCT + scalefactors через
//! контекстный DualProb Range Coder (с точными ограничениями max_abs таблиц, временной
//! и межканальной корреляцией).

use crate::ns_mp3_tables::{HUFFMAN_TABLES, SCALE_FACTOR_BAND_INDICES, SCALE_FACTOR_SIZES};
use std::sync::OnceLock;

const BITRATES_M1L3: [usize; 16] = [
    0, 32000, 40000, 48000, 56000, 64000, 80000, 96000, 112000, 128000, 160000, 192000, 224000,
    256000, 320000, 0,
];
const SAMPLERATES_M1: [usize; 4] = [44100, 48000, 32000, 0];

// --- DualProb Range Coder ---

#[derive(Clone, Copy)]
struct DualProb {
    fast: u16,
    slow: u16,
}

impl DualProb {
    #[inline]
    fn new() -> Self {
        Self { fast: 2048, slow: 2048 }
    }
    #[inline]
    fn prob(&self) -> u32 {
        (((self.fast as u32) + (self.slow as u32)) >> 1).clamp(1, 4095)
    }
    #[inline]
    fn update(&mut self, bit: u32) {
        if bit == 0 {
            self.fast += (4096 - self.fast) >> 4;
            self.slow += (4096 - self.slow) >> 7;
        } else {
            self.fast -= self.fast >> 4;
            self.slow -= self.slow >> 7;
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
    fn new(cap: usize) -> Self {
        Self { low: 0, range: 0xFFFF_FFFF, cache: 0, cache_size: 1, out: Vec::with_capacity(cap) }
    }
    #[inline]
    fn shift_low(&mut self) {
        let low_hi = (self.low >> 32) as u32;
        if (self.low as u32) < 0xFF00_0000 || low_hi != 0 {
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(low_hi as u8));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low as u32) >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }
    #[inline]
    fn enc_bit(&mut self, p: &mut DualProb, bit: u32) {
        let prob = p.prob();
        let bound = (self.range >> 12) * prob;
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        p.update(bit);
        while self.range < 0x0100_0000 {
            self.range <<= 8;
            self.shift_low();
        }
    }
    #[inline]
    fn enc_raw(&mut self, bit: u32) {
        self.range >>= 1;
        if bit != 0 {
            self.low += self.range as u64;
        }
        if self.range < 0x0100_0000 {
            self.range <<= 8;
            self.shift_low();
        }
    }
    #[inline]
    fn enc_bits(&mut self, val: u32, nbits: u32) {
        for i in (0..nbits).rev() {
            self.enc_raw((val >> i) & 1);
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
            return Err("Повреждённый поток NS-MP3 (меньше 5 байт)".into());
        }
        let mut code = 0u32;
        for &b in &data[..5] {
            code = (code << 8) | (b as u32);
        }
        Ok(Self { data, pos: 5, range: 0xFFFF_FFFF, code })
    }
    #[inline]
    fn next_byte(&mut self) -> u32 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos] as u32;
            self.pos += 1;
            b
        } else {
            0
        }
    }
    #[inline]
    fn dec_bit(&mut self, p: &mut DualProb) -> u32 {
        let prob = p.prob();
        let bound = (self.range >> 12) * prob;
        let bit;
        if self.code < bound {
            self.range = bound;
            bit = 0;
        } else {
            self.code -= bound;
            self.range -= bound;
            bit = 1;
        }
        p.update(bit);
        while self.range < 0x0100_0000 {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next_byte();
        }
        bit
    }
    #[inline]
    fn dec_raw(&mut self) -> u32 {
        self.range >>= 1;
        let bit = if self.code >= self.range {
            self.code -= self.range;
            1
        } else {
            0
        };
        if self.range < 0x0100_0000 {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next_byte();
        }
        bit
    }
    #[inline]
    fn dec_bits(&mut self, nbits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..nbits {
            v = (v << 1) | self.dec_raw();
        }
        v
    }
}

// --- MSB-first Bit Reader & Writer ---

struct BitBufReader<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitBufReader<'a> {
    #[inline]
    fn new(buf: &'a [u8], bit_pos: usize) -> Self {
        Self { buf, bit_pos }
    }
    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        let byte_i = self.bit_pos >> 3;
        if byte_i >= self.buf.len() {
            return None;
        }
        let b = ((self.buf[byte_i] >> (7 - (self.bit_pos & 7))) & 1) as u32;
        self.bit_pos += 1;
        Some(b)
    }
    #[inline]
    fn read_bits(&mut self, n: usize) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Some(v)
    }
}

struct BitBufWriter<'a> {
    buf: &'a mut [u8],
    bit_pos: usize,
}

impl<'a> BitBufWriter<'a> {
    #[inline]
    fn new(buf: &'a mut [u8], bit_pos: usize) -> Self {
        Self { buf, bit_pos }
    }
    #[inline]
    fn write_bit(&mut self, b: u32) -> Result<(), String> {
        let byte_i = self.bit_pos >> 3;
        if byte_i >= self.buf.len() {
            return Err("Выход за границы буфера reservoir при декодировании NS-MP3".into());
        }
        if b != 0 {
            self.buf[byte_i] |= 1u8 << (7 - (self.bit_pos & 7));
        }
        self.bit_pos += 1;
        Ok(())
    }
    #[inline]
    fn write_bits(&mut self, val: u32, n: usize) -> Result<(), String> {
        for i in (0..n).rev() {
            self.write_bit((val >> i) & 1)?;
        }
        Ok(())
    }
}

// --- Derived ISO 11172-3 Huffman Encoder Tables (cached once) ---

struct HuffEncTable {
    code: [u32; 256],
    len: [u8; 256],
    linbits: usize,
    max_abs: u32,
}

fn huff_enc_tables() -> &'static [HuffEncTable] {
    static TABLES: OnceLock<Vec<HuffEncTable>> = OnceLock::new();
    TABLES.get_or_init(|| {
        fn walk(
            data: &[u16],
            point: usize,
            code: u32,
            len: u8,
            out_code: &mut [u32; 256],
            out_len: &mut [u8; 256],
            max_sym: &mut u32,
        ) {
            let val = data[point];
            if (val & 0xFF00) == 0 {
                let sym = (val & 0xFF) as usize;
                out_code[sym] = code;
                out_len[sym] = len;
                let x = ((sym >> 4) & 0xF) as u32;
                let y = (sym & 0xF) as u32;
                *max_sym = (*max_sym).max(x).max(y);
                return;
            }
            let mut p0 = point;
            while (data[p0] >> 8) >= 250 {
                p0 += (data[p0] >> 8) as usize;
            }
            p0 += (data[p0] >> 8) as usize;
            walk(data, p0, code << 1, len + 1, out_code, out_len, max_sym);

            let mut p1 = point;
            while (data[p1] & 0xFF) >= 250 {
                p1 += (data[p1] & 0xFF) as usize;
            }
            p1 += (data[p1] & 0xFF) as usize;
            walk(data, p1, (code << 1) | 1, len + 1, out_code, out_len, max_sym);
        }

        let mut res = Vec::with_capacity(34);
        for ht in &HUFFMAN_TABLES {
            let mut code = [0u32; 256];
            let mut len = [0u8; 256];
            let mut max_sym = 0u32;
            if !ht.data.is_empty() {
                walk(ht.data, 0, 0, 0, &mut code, &mut len, &mut max_sym);
            }
            let max_abs = if ht.linbits > 0 {
                15 + ((1u32 << ht.linbits) - 1)
            } else {
                max_sym
            };
            res.push(HuffEncTable { code, len, linbits: ht.linbits, max_abs });
        }
        res
    })
}

#[inline]
fn huff_decode_pair(br: &mut BitBufReader, tbl: usize, limit_bit: usize) -> Option<(i32, i32)> {
    let ht = &HUFFMAN_TABLES[tbl];
    if ht.data.is_empty() {
        return Some((0, 0));
    }
    let mut point = 0usize;
    let mut depth = 0usize;
    loop {
        if point >= ht.data.len() || depth > 32 {
            return None;
        }
        let val = ht.data[point];
        if (val & 0xFF00) == 0 {
            let mut x = ((val >> 4) & 0xF) as i32;
            let mut y = (val & 0xF) as i32;
            if ht.linbits > 0 && x == 15 {
                if br.bit_pos + ht.linbits > limit_bit {
                    return None;
                }
                x += br.read_bits(ht.linbits)? as i32;
            }
            if x > 0 {
                if br.bit_pos + 1 > limit_bit {
                    return None;
                }
                if br.read_bit()? == 1 {
                    x = -x;
                }
            }
            if ht.linbits > 0 && y == 15 {
                if br.bit_pos + ht.linbits > limit_bit {
                    return None;
                }
                y += br.read_bits(ht.linbits)? as i32;
            }
            if y > 0 {
                if br.bit_pos + 1 > limit_bit {
                    return None;
                }
                if br.read_bit()? == 1 {
                    y = -y;
                }
            }
            return Some((x, y));
        }
        if br.bit_pos >= limit_bit {
            return None;
        }
        let bit = br.read_bit()?;
        depth += 1;
        if bit == 1 {
            while (ht.data[point] & 0xFF) >= 250 {
                point += (ht.data[point] & 0xFF) as usize;
                if point >= ht.data.len() {
                    return None;
                }
            }
            point += (ht.data[point] & 0xFF) as usize;
        } else {
            while (ht.data[point] >> 8) >= 250 {
                point += (ht.data[point] >> 8) as usize;
                if point >= ht.data.len() {
                    return None;
                }
            }
            point += (ht.data[point] >> 8) as usize;
        }
    }
}

#[inline]
fn huff_decode_quad(br: &mut BitBufReader, tbl: usize, limit_bit: usize) -> Option<[i32; 4]> {
    let ht = &HUFFMAN_TABLES[tbl];
    let mut point = 0usize;
    let mut depth = 0usize;
    loop {
        if point >= ht.data.len() || depth > 16 {
            return None;
        }
        let val = ht.data[point];
        if (val & 0xFF00) == 0 {
            let y = val & 0xF;
            let mut q = [
                ((y >> 3) & 1) as i32,
                ((y >> 2) & 1) as i32,
                ((y >> 1) & 1) as i32,
                (y & 1) as i32,
            ];
            for e in &mut q {
                if *e > 0 {
                    if br.bit_pos >= limit_bit {
                        return None;
                    }
                    if br.read_bit()? == 1 {
                        *e = -1;
                    }
                }
            }
            return Some(q);
        }
        if br.bit_pos >= limit_bit {
            return None;
        }
        let bit = br.read_bit()?;
        depth += 1;
        if bit == 1 {
            while (ht.data[point] & 0xFF) >= 250 {
                point += (ht.data[point] & 0xFF) as usize;
                if point >= ht.data.len() {
                    return None;
                }
            }
            point += (ht.data[point] & 0xFF) as usize;
        } else {
            while (ht.data[point] >> 8) >= 250 {
                point += (ht.data[point] >> 8) as usize;
                if point >= ht.data.len() {
                    return None;
                }
            }
            point += (ht.data[point] >> 8) as usize;
        }
    }
}

#[inline]
fn huff_encode_pair(
    bw: &mut BitBufWriter,
    enc_tables: &[HuffEncTable],
    tbl: usize,
    x: i32,
    y: i32,
) -> Result<(), String> {
    if tbl == 0 {
        return Ok(());
    }
    let et = &enc_tables[tbl];
    let ax = x.unsigned_abs() as usize;
    let ay = y.unsigned_abs() as usize;
    if ax > et.max_abs as usize || ay > et.max_abs as usize {
        return Err("Значение MDCT превышает предел таблицы Хаффмана NS-MP3".into());
    }
    let hx = ax.min(15);
    let hy = ay.min(15);
    let sym = (hx << 4) | hy;
    let len = et.len[sym] as usize;
    if len == 0 {
        return Err("Некорректная пара MDCT для таблицы Хаффмана NS-MP3".into());
    }
    bw.write_bits(et.code[sym], len)?;
    if et.linbits > 0 && hx == 15 {
        bw.write_bits((ax - 15) as u32, et.linbits)?;
    }
    if ax > 0 {
        bw.write_bit(if x < 0 { 1 } else { 0 })?;
    }
    if et.linbits > 0 && hy == 15 {
        bw.write_bits((ay - 15) as u32, et.linbits)?;
    }
    if ay > 0 {
        bw.write_bit(if y < 0 { 1 } else { 0 })?;
    }
    Ok(())
}

#[inline]
fn huff_encode_quad(
    bw: &mut BitBufWriter,
    enc_tables: &[HuffEncTable],
    tbl: usize,
    q: [i32; 4],
) -> Result<(), String> {
    let et = &enc_tables[tbl];
    let sym = ((if q[0] != 0 { 8 } else { 0 })
        | (if q[1] != 0 { 4 } else { 0 })
        | (if q[2] != 0 { 2 } else { 0 })
        | (if q[3] != 0 { 1 } else { 0 })) as usize;
    bw.write_bits(et.code[sym], et.len[sym] as usize)?;
    for &e in &q {
        if e != 0 {
            bw.write_bit(if e < 0 { 1 } else { 0 })?;
        }
    }
    Ok(())
}

// --- MPEG-1 Layer III Frame & Side Info Parser ---

#[derive(Clone, Default)]
struct GrChInfo {
    part2_3_length: usize,
    big_values: usize,
    scalefac_compress: usize,
    win_switch: bool,
    block_type: u8,
    mixed_block: bool,
    table_select: [usize; 3],
    region0_count: usize,
    region1_count: usize,
    count1table_select: bool,
}

#[derive(Clone)]
struct FrameMeta {
    offset: usize,
    frame_size: usize,
    hdr_and_side_len: usize,
    slot_len: usize,
    slot_start_in_res: usize,
    sr_idx: usize,
    nch: usize,
    main_data_begin: usize,
    scfsi: [[bool; 4]; 2],
    gr: [[GrChInfo; 2]; 2],
}

#[inline]
fn parse_m1l3_header(b: &[u8]) -> Option<(usize, usize, usize, usize)> {
    if b.len() < 4 || b[0] != 0xFF || (b[1] & 0xFE) != 0xFA {
        return None; // sync(11)=0x7FF, ver(2)=3 (MPEG-1), lay(2)=1 (Layer III)
    }
    let no_crc = (b[1] & 1) == 1;
    let br_idx = ((b[2] >> 4) & 0xF) as usize;
    let sr_idx = ((b[2] >> 2) & 0x3) as usize;
    let pad = ((b[2] >> 1) & 1) as usize;
    let mode = (b[3] >> 6) & 3;
    let br = BITRATES_M1L3[br_idx];
    let sr = SAMPLERATES_M1[sr_idx];
    if br == 0 || sr == 0 {
        return None;
    }
    let frame_size = (144 * br) / sr + pad;
    let crc_len = if no_crc { 0 } else { 2 };
    let nch = if mode == 3 { 1 } else { 2 };
    let side_len = if nch == 1 { 17 } else { 32 };
    if frame_size < 4 + crc_len + side_len {
        return None;
    }
    Some((frame_size, 4 + crc_len + side_len, sr_idx, nch))
}

fn parse_side_info(side: &[u8], nch: usize) -> Option<(usize, [[bool; 4]; 2], [[GrChInfo; 2]; 2])> {
    let mut br = BitBufReader::new(side, 0);
    let main_data_begin = br.read_bits(9)? as usize;
    let _priv = br.read_bits(if nch == 1 { 5 } else { 3 })?;
    let mut scfsi = [[false; 4]; 2];
    for ch in 0..nch {
        for band in 0..4 {
            scfsi[ch][band] = br.read_bit()? == 1;
        }
    }
    let mut gr = [
        [GrChInfo::default(), GrChInfo::default()],
        [GrChInfo::default(), GrChInfo::default()],
    ];
    for g in 0..2 {
        for ch in 0..nch {
            let mut info = GrChInfo::default();
            info.part2_3_length = br.read_bits(12)? as usize;
            info.big_values = br.read_bits(9)? as usize;
            if info.big_values > 288 {
                return None;
            }
            let _global_gain = br.read_bits(8)?;
            info.scalefac_compress = br.read_bits(4)? as usize;
            info.win_switch = br.read_bit()? == 1;
            if info.win_switch {
                info.block_type = br.read_bits(2)? as u8;
                if info.block_type == 0 {
                    return None;
                }
                info.mixed_block = br.read_bit()? == 1;
                info.table_select[0] = br.read_bits(5)? as usize;
                info.table_select[1] = br.read_bits(5)? as usize;
                let _subblock_gain = br.read_bits(9)?;
                info.region0_count = if info.block_type == 2 && !info.mixed_block { 8 } else { 7 };
                info.region1_count = 20 - info.region0_count;
            } else {
                info.block_type = 0;
                info.mixed_block = false;
                info.table_select[0] = br.read_bits(5)? as usize;
                info.table_select[1] = br.read_bits(5)? as usize;
                info.table_select[2] = br.read_bits(5)? as usize;
                info.region0_count = br.read_bits(4)? as usize;
                info.region1_count = br.read_bits(3)? as usize;
            }
            let _preflag = br.read_bit()?;
            let _scalefac_scale = br.read_bit()?;
            info.count1table_select = br.read_bit()? == 1;
            gr[g][ch] = info;
        }
    }
    Some((main_data_begin, scfsi, gr))
}

fn part2_bit_count(info: &GrChInfo, g: usize, scfsi_ch: &[bool; 4]) -> usize {
    let (s1, s2) = SCALE_FACTOR_SIZES[info.scalefac_compress];
    let (s1, s2) = (s1 as usize, s2 as usize);
    if info.win_switch && info.block_type == 2 {
        if info.mixed_block { 17 * s1 + 18 * s2 } else { 18 * s1 + 18 * s2 }
    } else {
        let mut bits = 0;
        let band_cnts = [(6, s1), (5, s1), (5, s2), (5, s2)];
        for b in 0..4 {
            if g == 0 || !scfsi_ch[b] {
                bits += band_cnts[b].0 * band_cnts[b].1;
            }
        }
        bits
    }
}

fn part2_elem_lens(info: &GrChInfo, g: usize, scfsi_ch: &[bool; 4], out: &mut Vec<usize>) {
    out.clear();
    let (s1, s2) = SCALE_FACTOR_SIZES[info.scalefac_compress];
    let (s1, s2) = (s1 as usize, s2 as usize);
    if info.win_switch && info.block_type == 2 {
        let n1 = if info.mixed_block { 17 } else { 18 };
        for _ in 0..n1 {
            if s1 > 0 { out.push(s1); }
        }
        for _ in 0..18 {
            if s2 > 0 { out.push(s2); }
        }
    } else {
        let band_cnts = [(6, s1), (5, s1), (5, s2), (5, s2)];
        for b in 0..4 {
            if (g == 0 || !scfsi_ch[b]) && band_cnts[b].1 > 0 {
                for _ in 0..band_cnts[b].0 {
                    out.push(band_cnts[b].1);
                }
            }
        }
    }
}

fn region_bounds(info: &GrChInfo, sr_idx: usize) -> (usize, usize) {
    if info.win_switch && info.block_type == 2 {
        (36, 576)
    } else {
        let sfb_l = &SCALE_FACTOR_BAND_INDICES[sr_idx].0;
        let r1 = sfb_l[(info.region0_count + 1).min(22)] as usize;
        let r2 = sfb_l[(info.region0_count + info.region1_count + 2).min(22)] as usize;
        (r1, r2)
    }
}

/// Быстрый сканер последовательности валидных фреймов MPEG-1 Layer III для precomp_scan_range.
pub fn probe_mp3_stream(data: &[u8], start: usize, max_span: usize) -> Option<usize> {
    let n = data.len();
    let limit = start.saturating_add(max_span).min(n);
    let mut pos = start;
    let mut count = 0usize;
    let mut first_sr = 0usize;

    while pos + 4 <= limit {
        let Some((fsz, hs_len, sr_idx, nch)) = parse_m1l3_header(&data[pos..]) else {
            break;
        };
        if pos + fsz > limit {
            break;
        }
        if count == 0 {
            first_sr = sr_idx;
        } else if sr_idx != first_sr {
            break;
        }
        if count < 8 {
            let crc_len = hs_len - 4 - (if nch == 1 { 17 } else { 32 });
            if parse_side_info(&data[pos + 4 + crc_len..pos + hs_len], nch).is_none() {
                break;
            }
        }
        pos += fsz;
        count += 1;
    }

    if count >= 8 && pos - start >= 4096 {
        Some(pos)
    } else {
        None
    }
}

// --- Statistical Model for MDCT + Scalefactors ---

#[inline]
fn table_class(tbl: usize) -> usize {
    match tbl {
        0 => 0,
        1 => 1,
        2 | 3 => 2,
        5 | 6 => 3,
        7..=9 => 4,
        10..=12 => 5,
        13 => 6,
        15 => 7,
        16..=23 => 8,
        _ => 9,
    }
}

#[inline]
fn band_group(i: usize) -> usize {
    if i < 16 { 0 }
    else if i < 44 { 1 }
    else if i < 90 { 2 }
    else if i < 162 { 3 }
    else if i < 288 { 4 }
    else { 5 }
}

#[inline]
fn mag_q(v: u32) -> usize {
    match v {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=8 => 4,
        9..=16 => 5,
        17..=36 => 6,
        _ => 7,
    }
}

struct ChanModel {
    p_bv_zero: Vec<DualProb>,
    p_bv_sign: Vec<DualProb>,
    p_bv_sm: Vec<DualProb>,
    p_bv_k: Vec<DualProb>,
    p_bv_m0: [DualProb; 16],
    p_bv_m1: [DualProb; 16 * 2],
    p_c1_nz: Vec<DualProb>,
    p_c1_sign: [DualProb; 12],
    p_sf: Vec<DualProb>,
}

impl ChanModel {
    fn new() -> Self {
        Self {
            p_bv_zero: vec![DualProb::new(); 10 * 8 * 6 * 2],
            p_bv_sign: vec![DualProb::new(); 6 * 2 * 3],
            p_bv_sm: vec![DualProb::new(); 10 * 8 * 6],
            p_bv_k: vec![DualProb::new(); 10 * 8 * 16],
            p_bv_m0: [DualProb::new(); 16],
            p_bv_m1: [DualProb::new(); 16 * 2],
            p_c1_nz: vec![DualProb::new(); 2 * 8 * 2 * 6 * 2],
            p_c1_sign: [DualProb::new(); 12],
            p_sf: vec![DualProb::new(); 4 * 8 * 16],
        }
    }

    #[inline]
    fn enc_sf(&mut self, rc: &mut RcEnc, val: u32, slen: usize, prev_sf: u32) {
        let base = (((slen - 1) * 8) + (prev_sf.min(7) as usize)) * 16;
        let mut node = 1usize;
        for b in (0..slen).rev() {
            let bit = (val >> b) & 1;
            rc.enc_bit(&mut self.p_sf[base + node], bit);
            node = (node << 1) | (bit as usize);
        }
    }

    #[inline]
    fn dec_sf(&mut self, rc: &mut RcDec, slen: usize, prev_sf: u32) -> u32 {
        let base = (((slen - 1) * 8) + (prev_sf.min(7) as usize)) * 16;
        let mut node = 1usize;
        let mut val = 0u32;
        for _ in 0..slen {
            let bit = rc.dec_bit(&mut self.p_sf[base + node]);
            val = (val << 1) | bit;
            node = (node << 1) | (bit as usize);
        }
        val
    }

    #[inline]
    fn enc_bv_coeff(
        &mut self,
        rc: &mut RcEnc,
        val: i32,
        tbl_c: usize,
        max_abs: u32,
        nb: usize,
        bg: usize,
        is_short: usize,
        prev_sign: &mut usize,
        prev_gr_val: i32,
    ) {
        let zctx = ((((tbl_c * 8 + nb) * 6) + bg) << 1) | is_short;
        if val == 0 {
            rc.enc_bit(&mut self.p_bv_zero[zctx], 1);
            return;
        }
        rc.enc_bit(&mut self.p_bv_zero[zctx], 0);

        let sign = if val < 0 { 1u32 } else { 0u32 };
        let pgs = if prev_gr_val == 0 { 0 } else if prev_gr_val < 0 { 1 } else { 2 };
        let sctx = ((bg * 2 + *prev_sign) * 3) + pgs;
        rc.enc_bit(&mut self.p_bv_sign[sctx], sign);
        *prev_sign = sign as usize;

        let max_mag = max_abs - 1;
        if max_mag == 0 {
            return;
        }

        let mag = val.unsigned_abs() - 1;
        let sm_base = (tbl_c * 8 + nb) * 6;
        let sm_lim = max_mag.min(6) as usize;
        for step in 0..sm_lim {
            if mag == step as u32 {
                rc.enc_bit(&mut self.p_bv_sm[sm_base + step], 1);
                return;
            }
            rc.enc_bit(&mut self.p_bv_sm[sm_base + step], 0);
            if step as u32 + 1 == max_mag {
                return;
            }
        }

        let rem = mag - 6;
        let max_rem = max_mag - 6;
        let max_k = (32 - max_rem.leading_zeros()) as usize;
        let k = (32 - rem.leading_zeros()) as usize;
        let kbase = (tbl_c * 8 + nb) << 4;
        for j in 0..k {
            rc.enc_bit(&mut self.p_bv_k[kbase + j.min(15)], 1);
        }
        if k < max_k {
            rc.enc_bit(&mut self.p_bv_k[kbase + k.min(15)], 0);
        }
        if k >= 2 {
            let mbits = k - 1;
            let m = rem & ((1u32 << mbits) - 1);
            let b0 = (m >> (mbits - 1)) & 1;
            rc.enc_bit(&mut self.p_bv_m0[k.min(15)], b0);
            if mbits >= 2 {
                let b1 = (m >> (mbits - 2)) & 1;
                rc.enc_bit(&mut self.p_bv_m1[k.min(15) * 2 + (b0 as usize)], b1);
                if mbits > 2 {
                    rc.enc_bits(m & ((1u32 << (mbits - 2)) - 1), (mbits - 2) as u32);
                }
            }
        }
    }

    #[inline]
    fn dec_bv_coeff(
        &mut self,
        rc: &mut RcDec,
        tbl_c: usize,
        max_abs: u32,
        nb: usize,
        bg: usize,
        is_short: usize,
        prev_sign: &mut usize,
        prev_gr_val: i32,
    ) -> i32 {
        let zctx = ((((tbl_c * 8 + nb) * 6) + bg) << 1) | is_short;
        if rc.dec_bit(&mut self.p_bv_zero[zctx]) == 1 {
            return 0;
        }
        let pgs = if prev_gr_val == 0 { 0 } else if prev_gr_val < 0 { 1 } else { 2 };
        let sctx = ((bg * 2 + *prev_sign) * 3) + pgs;
        let sign = rc.dec_bit(&mut self.p_bv_sign[sctx]);
        *prev_sign = sign as usize;

        let max_mag = max_abs - 1;
        let mag = if max_mag == 0 {
            0u32
        } else {
            let sm_base = (tbl_c * 8 + nb) * 6;
            let sm_lim = max_mag.min(6) as usize;
            let mut found = None;
            for step in 0..sm_lim {
                if rc.dec_bit(&mut self.p_bv_sm[sm_base + step]) == 1 {
                    found = Some(step as u32);
                    break;
                }
                if step as u32 + 1 == max_mag {
                    found = Some(max_mag);
                    break;
                }
            }
            if let Some(m) = found {
                m
            } else {
                let max_rem = max_mag - 6;
                let max_k = (32 - max_rem.leading_zeros()) as usize;
                let kbase = (tbl_c * 8 + nb) << 4;
                let mut k = 0usize;
                while k < max_k && rc.dec_bit(&mut self.p_bv_k[kbase + k.min(15)]) == 1 {
                    k += 1;
                }
                let rem = if k == 0 {
                    0u32
                } else if k == 1 {
                    1u32
                } else {
                    let mbits = k - 1;
                    let b0 = rc.dec_bit(&mut self.p_bv_m0[k.min(15)]);
                    let mut m = b0 << (mbits - 1);
                    if mbits >= 2 {
                        let b1 = rc.dec_bit(&mut self.p_bv_m1[k.min(15) * 2 + (b0 as usize)]);
                        m |= b1 << (mbits - 2);
                        if mbits > 2 {
                            m |= rc.dec_bits((mbits - 2) as u32);
                        }
                    }
                    (1u32 << (k - 1)) | m
                };
                rem + 6
            }
        };
        let abs_v = (mag + 1) as i32;
        if sign == 1 { -abs_v } else { abs_v }
    }
}

struct MdctModel {
    ch: [ChanModel; 2],
    p_rem_zero: DualProb,
    p_rem_u: [DualProb; 16],
}

impl MdctModel {
    fn new() -> Self {
        Self {
            ch: [ChanModel::new(), ChanModel::new()],
            p_rem_zero: DualProb::new(),
            p_rem_u: [DualProb::new(); 16],
        }
    }
    fn enc_rem(&mut self, rc: &mut RcEnc, rem: usize) {
        if rem == 0 {
            rc.enc_bit(&mut self.p_rem_zero, 1);
        } else {
            rc.enc_bit(&mut self.p_rem_zero, 0);
            let r = rem - 1;
            if r < 15 {
                for j in 0..r {
                    rc.enc_bit(&mut self.p_rem_u[j], 1);
                }
                rc.enc_bit(&mut self.p_rem_u[r], 0);
            } else {
                for j in 0..15 {
                    rc.enc_bit(&mut self.p_rem_u[j], 1);
                }
                rc.enc_bits(r as u32, 12);
            }
        }
    }
    fn dec_rem(&mut self, rc: &mut RcDec) -> usize {
        if rc.dec_bit(&mut self.p_rem_zero) == 1 {
            0
        } else {
            let mut r = 0usize;
            while r < 15 && rc.dec_bit(&mut self.p_rem_u[r]) == 1 {
                r += 1;
            }
            if r == 15 {
                (rc.dec_bits(12) as usize) + 1
            } else {
                r + 1
            }
        }
    }
}

#[inline]
fn compute_nb(samples: &[i32; 576], prev_gr: &[i32; 576], other_ch: Option<&[i32; 576]>, pos: usize) -> usize {
    let p1 = if pos >= 1 { samples[pos - 1].unsigned_abs() } else { 0 };
    let p2 = if pos >= 2 { samples[pos - 2].unsigned_abs() } else { 0 };
    let pt = prev_gr[pos].unsigned_abs();
    let oc = match other_ch {
        Some(o) => o[pos].unsigned_abs(),
        None => pt,
    };
    mag_q((p1 * 3 + p2 + pt * 2 + oc * 2) >> 3)
}

fn transpose_bytes(src: &[u8], stride: usize) -> Vec<u8> {
    let rows = src.len() / stride;
    let mut out = vec![0u8; src.len()];
    for r in 0..rows {
        for c in 0..stride {
            out[c * rows + r] = src[r * stride + c];
        }
    }
    out
}

fn untranspose_bytes(src: &[u8], stride: usize) -> Vec<u8> {
    let rows = src.len() / stride;
    let mut out = vec![0u8; src.len()];
    for r in 0..rows {
        for c in 0..stride {
            out[r * stride + c] = src[c * rows + r];
        }
    }
    out
}

fn write_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut v = 0usize;
    let mut sh = 0u32;
    loop {
        if *pos >= data.len() || sh >= 63 {
            return Err("Неожиданный конец varint в NS-MP3".into());
        }
        let b = data[*pos];
        *pos += 1;
        v |= ((b & 0x7F) as usize) << sh;
        if (b & 0x80) == 0 {
            return Ok(v);
        }
        sh += 7;
    }
}

fn pack_aux(out: &mut Vec<u8>, raw: &[u8]) {
    write_varint(out, raw.len());
    if raw.is_empty() {
        return;
    }
    if raw.len() >= 64 {
        let comp = crate::codec::encode_lz_dp_payload_fast(raw);
        if comp.len() + 8 < raw.len() {
            out.push(1u8); // LZ-DualProb
            write_varint(out, comp.len());
            out.extend_from_slice(&comp);
            return;
        }
    }
    out.push(0u8); // RAW
    out.extend_from_slice(raw);
}

fn unpack_aux(data: &[u8], pos: &mut usize, max_raw: usize) -> Result<Vec<u8>, String> {
    let raw_len = read_varint(data, pos)?;
    if raw_len > max_raw {
        return Err("Превышен допустимый размер вспомогательного потока NS-MP3".into());
    }
    if raw_len == 0 {
        return Ok(Vec::new());
    }
    if *pos >= data.len() {
        return Err("Неожиданный конец вспомогательного потока NS-MP3".into());
    }
    let mode = data[*pos];
    *pos += 1;
    if mode == 0 {
        if *pos + raw_len > data.len() {
            return Err("Усечённый RAW-поток NS-MP3".into());
        }
        let v = data[*pos..*pos + raw_len].to_vec();
        *pos += raw_len;
        Ok(v)
    } else if mode == 1 {
        let clen = read_varint(data, pos)?;
        if *pos + clen > data.len() {
            return Err("Усечённый LZ-поток NS-MP3".into());
        }
        let slice = &data[*pos..*pos + clen];
        *pos += clen;
        let mut lp = 0usize;
        crate::codec::decompress_block_lz_dp(slice, &mut lp, raw_len)
    } else {
        Err("Неизвестный режим вспомогательного потока NS-MP3".into())
    }
}

/// Сжимает последовательность фреймов MPEG-1 Layer III, начинающуюся с `data[0]`.
/// Возвращает `Some((consumed_bytes, payload))` только при реальной экономии (>= 2%).
pub fn compress_mp3_stream(data: &[u8], max_span: usize) -> Option<(usize, Vec<u8>)> {
    let limit = data.len().min(max_span);
    let mut frames = Vec::new();
    let mut pos = 0usize;
    let mut res_off = 0usize;
    let mut first_sr = 0usize;

    while pos + 4 <= limit {
        let Some((fsz, hs_len, sr_idx, nch)) = parse_m1l3_header(&data[pos..]) else {
            break;
        };
        if pos + fsz > limit {
            break;
        }
        if frames.is_empty() {
            first_sr = sr_idx;
        } else if sr_idx != first_sr {
            break;
        }
        let crc_len = hs_len - 4 - (if nch == 1 { 17 } else { 32 });
        let side = &data[pos + 4 + crc_len..pos + hs_len];
        let Some((mdb, scfsi, gr)) = parse_side_info(side, nch) else {
            break;
        };
        let slot_len = fsz - hs_len;
        frames.push(FrameMeta {
            offset: pos,
            frame_size: fsz,
            hdr_and_side_len: hs_len,
            slot_len,
            slot_start_in_res: res_off,
            sr_idx,
            nch,
            main_data_begin: mdb,
            scfsi,
            gr,
        });
        res_off += slot_len;
        pos += fsz;
    }

    let consumed = pos;
    if frames.len() < 8 || consumed < 4096 {
        return None;
    }

    let enc_tables = huff_enc_tables();
    let total_res_bytes = res_off;
    let mut reservoir = Vec::with_capacity(total_res_bytes);
    let mut headers_raw = Vec::with_capacity(frames.len() * 36);
    let mut frame_hdr_lens = Vec::with_capacity(frames.len());
    let mut frame_slot_lens = Vec::with_capacity(frames.len());

    let uniform_hdr_len = if frames.iter().all(|f| f.hdr_and_side_len == frames[0].hdr_and_side_len) {
        frames[0].hdr_and_side_len
    } else {
        0
    };

    for f in &frames {
        headers_raw.extend_from_slice(&data[f.offset..f.offset + f.hdr_and_side_len]);
        reservoir.extend_from_slice(&data[f.offset + f.hdr_and_side_len..f.offset + f.frame_size]);
        frame_hdr_lens.push(f.hdr_and_side_len as u8);
        frame_slot_lens.push(f.slot_len as u16);
    }

    let headers_to_pack = if uniform_hdr_len > 0 {
        transpose_bytes(&headers_raw, uniform_hdr_len)
    } else {
        headers_raw
    };

    let mut anc_bytes_out: Vec<u8> = Vec::new();
    let mut anc_acc: u8 = 0;
    let mut anc_cnt: u8 = 0;
    let push_bit = |vec: &mut Vec<u8>, acc: &mut u8, cnt: &mut u8, b: u32| {
        *acc = (*acc << 1) | (b as u8 & 1);
        *cnt += 1;
        if *cnt == 8 {
            vec.push(*acc);
            *acc = 0;
            *cnt = 0;
        }
    };

    let mut rc = RcEnc::new(total_res_bytes);
    let mut model = MdctModel::new();
    let mut parsed_flags = vec![0u8; (frames.len() + 7) / 8];
    let mut prev_gr = [[0i32; 576]; 2];
    let mut cursor_bit = 0usize;
    let total_res_bits = total_res_bytes * 8;
    let mut stat_parsed = 0usize;
    let mut sf_lens = Vec::with_capacity(36);

    for (fi, f) in frames.iter().enumerate() {
        let Some(frame_start_byte) = f.slot_start_in_res.checked_sub(f.main_data_begin) else {
            continue;
        };
        let frame_start_bit = frame_start_byte * 8;
        let frame_total_bits: usize = (0..2)
            .flat_map(|g| (0..f.nch).map(move |ch| f.gr[g][ch].part2_3_length))
            .sum();

        if frame_start_bit < cursor_bit || frame_start_bit + frame_total_bits > total_res_bits {
            continue;
        }

        let mut br = BitBufReader::new(&reservoir, frame_start_bit);
        let mut ok = true;
        let mut gr_sf_bits: Vec<(usize, usize)> = Vec::with_capacity(4);
        let mut gr_samples: Vec<([i32; 576], usize, usize, usize)> = Vec::with_capacity(4);

        'check: for g in 0..2 {
            for ch in 0..f.nch {
                let info = &f.gr[g][ch];
                let gc_start = br.bit_pos;
                let gc_end = gc_start + info.part2_3_length;
                let p2_bits = part2_bit_count(info, g, &f.scfsi[ch]);
                if p2_bits > info.part2_3_length {
                    ok = false;
                    break 'check;
                }
                gr_sf_bits.push((gc_start, p2_bits));
                br.bit_pos = gc_start + p2_bits;

                let (r1, r2) = region_bounds(info, f.sr_idx);
                let bv_end = info.big_values * 2;
                let mut samples = [0i32; 576];
                let mut spos = 0usize;
                while spos < bv_end {
                    let tbl = if spos < r1 {
                        info.table_select[0]
                    } else if spos < r2 {
                        info.table_select[1]
                    } else {
                        info.table_select[2]
                    };
                    let Some((x, y)) = huff_decode_pair(&mut br, tbl, gc_end) else {
                        ok = false;
                        break 'check;
                    };
                    samples[spos] = x;
                    samples[spos + 1] = y;
                    spos += 2;
                }

                let c1_tbl = if info.count1table_select { 33 } else { 32 };
                while spos <= 572 && br.bit_pos < gc_end {
                    let save_pos = br.bit_pos;
                    if let Some(q) = huff_decode_quad(&mut br, c1_tbl, gc_end) {
                        samples[spos] = q[0];
                        samples[spos + 1] = q[1];
                        samples[spos + 2] = q[2];
                        samples[spos + 3] = q[3];
                        spos += 4;
                    } else {
                        br.bit_pos = save_pos;
                        break;
                    }
                }
                let rem = gc_end - br.bit_pos;
                let rem_start = br.bit_pos;
                // Быстрая побитовая самопроверка обратной сборки Хаффмана на лету (~3 мс на весь MP3 вместо повторного Range Decoder!)
                let huff_bits = rem_start - (gc_start + p2_bits);
                if huff_bits > 0 {
                    let mut vbuf = [0u8; 520];
                    if (huff_bits + 7) / 8 > vbuf.len() {
                        ok = false;
                        break 'check;
                    }
                    let mut vbw = BitBufWriter::new(&mut vbuf, 0);
                    let mut vpos = 0usize;
                    while vpos < bv_end {
                        let tbl = if vpos < r1 {
                            info.table_select[0]
                        } else if vpos < r2 {
                            info.table_select[1]
                        } else {
                            info.table_select[2]
                        };
                        if huff_encode_pair(&mut vbw, enc_tables, tbl, samples[vpos], samples[vpos + 1]).is_err() {
                            ok = false;
                            break 'check;
                        }
                        vpos += 2;
                    }
                    while vpos < spos {
                        let q = [samples[vpos], samples[vpos + 1], samples[vpos + 2], samples[vpos + 3]];
                        if huff_encode_quad(&mut vbw, enc_tables, c1_tbl, q).is_err() {
                            ok = false;
                            break 'check;
                        }
                        vpos += 4;
                    }
                    if vbw.bit_pos != huff_bits {
                        ok = false;
                        break 'check;
                    }
                    let mut orig_r = BitBufReader::new(&reservoir, gc_start + p2_bits);
                    let mut chk_r = BitBufReader::new(&vbuf, 0);
                    let mut left = huff_bits;
                    while left >= 24 {
                        if orig_r.read_bits(24) != chk_r.read_bits(24) {
                            ok = false;
                            break 'check;
                        }
                        left -= 24;
                    }
                    if left > 0 && orig_r.read_bits(left) != chk_r.read_bits(left) {
                        ok = false;
                        break 'check;
                    }
                }
                br.bit_pos = gc_end;
                gr_samples.push((samples, spos, rem, rem_start));
            }
        }

        if !ok {
            continue;
        }

        parsed_flags[fi >> 3] |= 1u8 << (fi & 7);
        stat_parsed += 1;

        let mut gap_r = BitBufReader::new(&reservoir, cursor_bit);
        while gap_r.bit_pos < frame_start_bit {
            push_bit(&mut anc_bytes_out, &mut anc_acc, &mut anc_cnt, gap_r.read_bit()?);
        }

        let mut idx = 0usize;
        for g in 0..2 {
            let mut ch0_cur = [0i32; 576];
            for ch in 0..f.nch {
                let info = &f.gr[g][ch];
                let (sf_start, _p2_bits) = gr_sf_bits[idx];
                let (ref samples, c1_end, rem, rem_start) = gr_samples[idx];
                idx += 1;

                part2_elem_lens(info, g, &f.scfsi[ch], &mut sf_lens);
                let mut sfr = BitBufReader::new(&reservoir, sf_start);
                let mut prev_sf = 0u32;
                for &slen in &sf_lens {
                    let v = sfr.read_bits(slen)?;
                    model.ch[ch].enc_sf(&mut rc, v, slen, prev_sf);
                    prev_sf = v;
                }

                model.enc_rem(&mut rc, rem);
                if rem > 0 {
                    let mut rr = BitBufReader::new(&reservoir, rem_start);
                    for _ in 0..rem {
                        rc.enc_raw(rr.read_bit()?);
                    }
                }

                let is_short = if info.win_switch && info.block_type == 2 { 1usize } else { 0usize };
                let (r1, r2) = region_bounds(info, f.sr_idx);
                let bv_end = info.big_values * 2;
                let mut prev_sign = 0usize;
                let other_ch = if ch == 1 { Some(&ch0_cur) } else { None };

                for spos in 0..bv_end {
                    let tbl = if spos < r1 {
                        info.table_select[0]
                    } else if spos < r2 {
                        info.table_select[1]
                    } else {
                        info.table_select[2]
                    };
                    if tbl == 0 {
                        continue;
                    }
                    let tbl_c = table_class(tbl);
                    let max_abs = enc_tables[tbl].max_abs;
                    let bg = band_group(spos);
                    let nb = compute_nb(samples, &prev_gr[ch], other_ch, spos);
                    model.ch[ch].enc_bv_coeff(
                        &mut rc,
                        samples[spos],
                        tbl_c,
                        max_abs,
                        nb,
                        bg,
                        is_short,
                        &mut prev_sign,
                        prev_gr[ch][spos],
                    );
                }

                let c1_flag = if info.count1table_select { 1usize } else { 0usize };
                let mut prev_nz = 0usize;
                for spos in bv_end..c1_end {
                    let bg = band_group(spos);
                    let pgr_nz = if prev_gr[ch][spos] != 0 || (ch == 1 && ch0_cur[spos] != 0) { 1usize } else { 0usize };
                    let c1_ctx = ((((c1_flag * 8 + (prev_nz & 7)) * 2 + pgr_nz) * 6 + bg) << 1) | is_short;
                    let v = samples[spos];
                    if v == 0 {
                        rc.enc_bit(&mut model.ch[ch].p_c1_nz[c1_ctx], 0);
                        prev_nz = (prev_nz << 1) & 7;
                    } else {
                        rc.enc_bit(&mut model.ch[ch].p_c1_nz[c1_ctx], 1);
                        let sctx = (bg << 1) | prev_sign;
                        let s = if v < 0 { 1u32 } else { 0u32 };
                        rc.enc_bit(&mut model.ch[ch].p_c1_sign[sctx], s);
                        prev_sign = s as usize;
                        prev_nz = ((prev_nz << 1) | 1) & 7;
                    }
                }

                if ch == 0 {
                    ch0_cur = *samples;
                }
                prev_gr[ch] = *samples;
            }
        }
        cursor_bit = frame_start_bit + frame_total_bits;
    }

    if stat_parsed * 2 < frames.len() {
        return None;
    }

    let mut tr = BitBufReader::new(&reservoir, cursor_bit);
    while tr.bit_pos < total_res_bits {
        push_bit(&mut anc_bytes_out, &mut anc_acc, &mut anc_cnt, tr.read_bit()?);
    }
    if anc_cnt > 0 {
        anc_bytes_out.push(anc_acc << (8 - anc_cnt));
    }

    let mdct_rc = rc.finish();

    let mut meta_small = Vec::with_capacity(parsed_flags.len() + frames.len() * 3);
    meta_small.extend_from_slice(&parsed_flags);
    if uniform_hdr_len == 0 {
        meta_small.extend_from_slice(&frame_hdr_lens);
    }
    for &sl in &frame_slot_lens {
        meta_small.extend_from_slice(&sl.to_le_bytes());
    }

    let mut payload = Vec::with_capacity(mdct_rc.len() + headers_to_pack.len() / 2 + 64);
    payload.push(1u8); // NS-MP3 v1
    write_varint(&mut payload, frames.len());
    write_varint(&mut payload, total_res_bytes);
    payload.push(uniform_hdr_len as u8);
    pack_aux(&mut payload, &headers_to_pack);
    pack_aux(&mut payload, &anc_bytes_out);
    pack_aux(&mut payload, &meta_small);
    write_varint(&mut payload, mdct_rc.len());
    payload.extend_from_slice(&mdct_rc);

    if payload.len() * 100 >= consumed * 98 {
        return None; // меньше 2% экономии — не тратим время
    }

    Some((consumed, payload))
}

/// Восстанавливает поток MPEG-1 Layer III из payload NS-MP3 со 100% побитовой точностью.
pub fn decompress_mp3_stream(payload: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len == 0 || expected_len > 256 * 1024 * 1024 {
        return Err("Некорректная ожидаемая длина потока NS-MP3".into());
    }
    if payload.len() < 8 {
        return Err("Повреждённый заголовок NS-MP3".into());
    }
    let mut p = 0usize;
    let ver = payload[p];
    p += 1;
    if ver != 1 {
        return Err(format!("Неподдерживаемая версия NS-MP3: {}", ver));
    }

    let n_frames = read_varint(payload, &mut p)?;
    let total_res_bytes = read_varint(payload, &mut p)?;
    if n_frames == 0 || n_frames > expected_len / 24 || total_res_bytes > expected_len {
        return Err("Некорректные метаданные фреймов NS-MP3".into());
    }
    if p >= payload.len() {
        return Err("Усечённый заголовок NS-MP3".into());
    }
    let uniform_hdr_len = payload[p] as usize;
    p += 1;
    if uniform_hdr_len != 0 && uniform_hdr_len != 21 && uniform_hdr_len != 23 && uniform_hdr_len != 36 && uniform_hdr_len != 38 {
        return Err("Некорректная длина заголовка фрейма NS-MP3".into());
    }

    let headers_packed = unpack_aux(payload, &mut p, expected_len)?;
    let anc_raw = unpack_aux(payload, &mut p, total_res_bytes.saturating_add(16))?;
    let flag_bytes = (n_frames + 7) / 8;
    let expected_meta_len = flag_bytes + (if uniform_hdr_len == 0 { n_frames } else { 0 }) + n_frames * 2;
    let meta_small = unpack_aux(payload, &mut p, expected_meta_len)?;
    if meta_small.len() != expected_meta_len {
        return Err("Несовпадение длины служебной таблицы NS-MP3".into());
    }
    let mdct_len = read_varint(payload, &mut p)?;
    if p + mdct_len > payload.len() {
        return Err("Усечённый поток MDCT в NS-MP3".into());
    }
    let mdct_rc = &payload[p..p + mdct_len];

    let headers_raw = if uniform_hdr_len > 0 {
        if headers_packed.len() != n_frames * uniform_hdr_len {
            return Err("Несовпадение длины транспонированных заголовков NS-MP3".into());
        }
        untranspose_bytes(&headers_packed, uniform_hdr_len)
    } else {
        headers_packed
    };

    let parsed_flags = &meta_small[..flag_bytes];
    let mut moff = flag_bytes;
    let hdr_lens_slice = if uniform_hdr_len == 0 {
        let s = &meta_small[moff..moff + n_frames];
        moff += n_frames;
        Some(s)
    } else {
        None
    };

    let mut frames = Vec::with_capacity(n_frames);
    let mut hpos = 0usize;
    let mut res_off = 0usize;
    for fi in 0..n_frames {
        let hs_len = match hdr_lens_slice {
            Some(s) => s[fi] as usize,
            None => uniform_hdr_len,
        };
        let slot_len = u16::from_le_bytes([meta_small[moff], meta_small[moff + 1]]) as usize;
        moff += 2;
        if hpos + hs_len > headers_raw.len() || res_off + slot_len > total_res_bytes {
            return Err("Выход за границы заголовков/слотов NS-MP3".into());
        }
        let hdr_slice = &headers_raw[hpos..hpos + hs_len];
        let (fsz, parsed_hs, sr_idx, nch) =
            parse_m1l3_header(hdr_slice).ok_or("Повреждённый заголовок MPEG-фрейма в NS-MP3")?;
        if parsed_hs != hs_len || hs_len + slot_len != fsz {
            return Err("Несогласованные размеры фрейма NS-MP3".into());
        }
        let crc_len = hs_len - 4 - (if nch == 1 { 17 } else { 32 });
        let (mdb, scfsi, gr) = parse_side_info(&hdr_slice[4 + crc_len..hs_len], nch)
            .ok_or("Повреждённый side_info в NS-MP3")?;
        frames.push(FrameMeta {
            offset: hpos,
            frame_size: fsz,
            hdr_and_side_len: hs_len,
            slot_len,
            slot_start_in_res: res_off,
            sr_idx,
            nch,
            main_data_begin: mdb,
            scfsi,
            gr,
        });
        hpos += hs_len;
        res_off += slot_len;
    }
    if hpos != headers_raw.len() || res_off != total_res_bytes {
        return Err("Несовпадение суммарной длины фреймов NS-MP3".into());
    }

    let enc_tables = huff_enc_tables();
    let mut reservoir = vec![0u8; total_res_bytes];
    let mut anc_r = BitBufReader::new(&anc_raw, 0);
    let mut rc = RcDec::new(mdct_rc)?;
    let mut model = MdctModel::new();
    let mut prev_gr = [[0i32; 576]; 2];
    let mut cursor_bit = 0usize;
    let total_res_bits = total_res_bytes * 8;
    let mut sf_lens = Vec::with_capacity(36);

    for (fi, f) in frames.iter().enumerate() {
        if ((parsed_flags[fi >> 3] >> (fi & 7)) & 1) == 0 {
            continue;
        }
        let frame_start_byte = f
            .slot_start_in_res
            .checked_sub(f.main_data_begin)
            .ok_or("Некорректный main_data_begin в NS-MP3")?;
        let frame_start_bit = frame_start_byte * 8;
        if frame_start_bit < cursor_bit || frame_start_bit > total_res_bits {
            return Err("Некорректная позиция фрейма в reservoir NS-MP3".into());
        }

        let mut bw = BitBufWriter::new(&mut reservoir, cursor_bit);
        while bw.bit_pos < frame_start_bit {
            let b = anc_r.read_bit().ok_or("Неожиданный конец ancillary-потока NS-MP3")?;
            bw.write_bit(b)?;
        }

        for g in 0..2 {
            let mut ch0_cur = [0i32; 576];
            for ch in 0..f.nch {
                let info = &f.gr[g][ch];
                let gc_start = bw.bit_pos;
                let gc_end = gc_start + info.part2_3_length;
                if gc_end > total_res_bits {
                    return Err("Переполнение part2_3_length в NS-MP3".into());
                }

                part2_elem_lens(info, g, &f.scfsi[ch], &mut sf_lens);
                let mut prev_sf = 0u32;
                for &slen in &sf_lens {
                    let v = model.ch[ch].dec_sf(&mut rc, slen, prev_sf);
                    bw.write_bits(v, slen)?;
                    prev_sf = v;
                }

                let rem = model.dec_rem(&mut rc);
                if rem > gc_end.saturating_sub(bw.bit_pos) {
                    return Err("Некорректная длина хвостовых бит rem в NS-MP3".into());
                }
                let mut rem_bits = Vec::with_capacity(rem);
                for _ in 0..rem {
                    rem_bits.push(rc.dec_raw());
                }
                let target_end = gc_end - rem;

                let is_short = if info.win_switch && info.block_type == 2 { 1usize } else { 0usize };
                let (r1, r2) = region_bounds(info, f.sr_idx);
                let bv_end = info.big_values * 2;
                let mut samples = [0i32; 576];
                let mut prev_sign = 0usize;
                let other_ch = if ch == 1 { Some(&ch0_cur) } else { None };

                for spos in 0..bv_end {
                    let tbl = if spos < r1 {
                        info.table_select[0]
                    } else if spos < r2 {
                        info.table_select[1]
                    } else {
                        info.table_select[2]
                    };
                    if tbl == 0 {
                        samples[spos] = 0;
                    } else {
                        let tbl_c = table_class(tbl);
                        let max_abs = enc_tables[tbl].max_abs;
                        let bg = band_group(spos);
                        let nb = compute_nb(&samples, &prev_gr[ch], other_ch, spos);
                        samples[spos] = model.ch[ch].dec_bv_coeff(
                            &mut rc,
                            tbl_c,
                            max_abs,
                            nb,
                            bg,
                            is_short,
                            &mut prev_sign,
                            prev_gr[ch][spos],
                        );
                    }
                    if (spos & 1) == 1 {
                        huff_encode_pair(&mut bw, enc_tables, tbl, samples[spos - 1], samples[spos])?;
                    }
                }

                let c1_flag = if info.count1table_select { 1usize } else { 0usize };
                let c1_tbl = if info.count1table_select { 33 } else { 32 };
                let mut prev_nz = 0usize;
                let mut spos = bv_end;
                while spos <= 572 && bw.bit_pos < target_end {
                    let mut q = [0i32; 4];
                    for qi in 0..4 {
                        let bg = band_group(spos + qi);
                        let pgr_nz = if prev_gr[ch][spos + qi] != 0 || (ch == 1 && ch0_cur[spos + qi] != 0) {
                            1usize
                        } else {
                            0usize
                        };
                        let c1_ctx = ((((c1_flag * 8 + (prev_nz & 7)) * 2 + pgr_nz) * 6 + bg) << 1) | is_short;
                        if rc.dec_bit(&mut model.ch[ch].p_c1_nz[c1_ctx]) == 0 {
                            q[qi] = 0;
                            prev_nz = (prev_nz << 1) & 7;
                        } else {
                            let sctx = (bg << 1) | prev_sign;
                            let s = rc.dec_bit(&mut model.ch[ch].p_c1_sign[sctx]);
                            prev_sign = s as usize;
                            q[qi] = if s == 1 { -1 } else { 1 };
                            prev_nz = ((prev_nz << 1) | 1) & 7;
                        }
                        samples[spos + qi] = q[qi];
                    }
                    huff_encode_quad(&mut bw, enc_tables, c1_tbl, q)?;
                    spos += 4;
                }
                if bw.bit_pos != target_end {
                    return Err("Рассинхронизация битов count1 при восстановлении NS-MP3".into());
                }

                for b in rem_bits {
                    bw.write_bit(b)?;
                }
                if ch == 0 {
                    ch0_cur = samples;
                }
                prev_gr[ch] = samples;
            }
        }
        cursor_bit = bw.bit_pos;
    }

    {
        let mut bw = BitBufWriter::new(&mut reservoir, cursor_bit);
        while bw.bit_pos < total_res_bits {
            let b = anc_r.read_bit().ok_or("Неожиданный конец хвостовых ancillary-бит NS-MP3")?;
            bw.write_bit(b)?;
        }
    }

    let mut out = Vec::with_capacity(expected_len);
    for f in &frames {
        out.extend_from_slice(&headers_raw[f.offset..f.offset + f.hdr_and_side_len]);
        out.extend_from_slice(&reservoir[f.slot_start_in_res..f.slot_start_in_res + f.slot_len]);
    }
    if out.len() != expected_len {
        return Err(format!("Ошибка длины восстановления NS-MP3: {} != {}", out.len(), expected_len));
    }
    Ok(out)
}
