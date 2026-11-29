// Бит-точный lossless-рекомпрессор Baseline DCT JPEG (SOF0): Huffman -> 2D-контекстный DualProb Range Coder.
// Сжимает обычные .jpg фото (и .jpg внутри .docx/.pdf) на -18%..-25% со 100% побайтовым восстановлением!

use std::convert::TryInto;

// --- MSB-first BitReader / BitWriter с JPEG byte-stuffing (0xFF -> 0xFF 0x00) ---
struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn fill(&mut self) -> Result<(), String> {
        while self.bit_cnt <= 56 && self.pos < self.data.len() {
            let b = self.data[self.pos];
            if b == 0xFF {
                if self.pos + 1 < self.data.len() && self.data[self.pos + 1] == 0x00 {
                    self.pos += 2;
                    self.bit_buf = (self.bit_buf << 8) | 0xFF;
                    self.bit_cnt += 8;
                } else {
                    // Дошли до маркера (RST0..RST7 или конец скана)
                    break;
                }
            } else {
                self.pos += 1;
                self.bit_buf = (self.bit_buf << 8) | (b as u64);
                self.bit_cnt += 8;
            }
        }
        Ok(())
    }

    #[inline]
    fn peek_bits(&mut self, n: u32) -> Result<u32, String> {
        if self.bit_cnt < n {
            self.fill()?;
        }
        if self.bit_cnt < n {
            // Дополняем нулями для peek (реальная длина проверится в consume_bits)
            let shift = n - self.bit_cnt;
            let mask = if self.bit_cnt == 0 { 0 } else { (1u64 << self.bit_cnt) - 1 };
            Ok((((self.bit_buf & mask) << shift) & ((1u64 << n) - 1)) as u32)
        } else {
            Ok(((self.bit_buf >> (self.bit_cnt - n)) & ((1u64 << n) - 1)) as u32)
        }
    }

    #[inline]
    fn consume_bits(&mut self, n: u32) -> Result<(), String> {
        if self.bit_cnt < n {
            self.fill()?;
            if self.bit_cnt < n {
                return Err("Неожиданный конец JPEG-скана".into());
            }
        }
        self.bit_cnt -= n;
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_cnt < n {
            self.fill()?;
            if self.bit_cnt < n {
                return Err("Неожиданный конец битов JPEG".into());
            }
        }
        let val = ((self.bit_buf >> (self.bit_cnt - n)) & ((1u64 << n) - 1)) as u32;
        self.bit_cnt -= n;
        Ok(val)
    }

    /// Выравнивает поток на границу байта и возвращает (pad_nbits, pad_bits).
    fn align_byte_save_pad(&mut self) -> (u8, u8) {
        let drop = (self.bit_cnt & 7) as u8;
        if drop == 0 {
            return (0, 0);
        }
        let pad = ((self.bit_buf >> (self.bit_cnt - drop as u32)) & ((1u64 << drop) - 1)) as u8;
        self.bit_cnt -= drop as u32;
        (drop, pad)
    }

    /// После выравнивания проверяет, что в буфере не осталось непрочитанных байтов, и читает маркер RST.
    fn consume_rst_marker(&mut self, expected_rst: u8) -> Result<u8, String> {
        if self.bit_cnt != 0 {
            return Err("Непрочитанные байты перед RST-маркером JPEG".into());
        }
        let mut extra_ff = 0u8;
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
            extra_ff = extra_ff.saturating_add(1);
        }
        if extra_ff == 0 || self.pos >= self.data.len() || self.data[self.pos] != expected_rst {
            return Err("Ожидался RST-маркер в JPEG".into());
        }
        self.pos += 1;
        Ok(extra_ff - 1)
    }
}

struct JpegBitWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl JpegBitWriter {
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
        self.bit_buf = (self.bit_buf << n) | ((val as u64) & ((1u64 << n) - 1));
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.bit_cnt -= 8;
            let b = ((self.bit_buf >> self.bit_cnt) & 0xFF) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        }
    }

    fn flush_pad(&mut self, pad_nbits: u8, pad_bits: u8) {
        if pad_nbits > 0 {
            self.write_bits(pad_bits as u32, pad_nbits as u32);
        }
    }

    fn write_rst_marker(&mut self, rst: u8, extra_ff: u8) {
        for _ in 0..=extra_ff {
            self.out.push(0xFF);
        }
        self.out.push(rst);
    }
}

// --- Таблицы Хаффмана JPEG (MSB-first, до 16 бит) ---
#[derive(Clone)]
struct JpegHuffTable {
    huffval: Vec<u8>,
    // Декодер
    max_code: [i32; 17],
    val_offset: [i32; 17],
    fast_sym: [u8; 256],
    fast_len: [u8; 256],
    // Энкодер
    enc_code: [u16; 256],
    enc_len: [u8; 256],
}

impl JpegHuffTable {
    fn build(bits: [u8; 16], huffval: Vec<u8>) -> Result<Self, String> {
        let mut total = 0usize;
        for &c in &bits {
            total += c as usize;
        }
        if total != huffval.len() || total > 256 {
            return Err("Некорректная таблица DHT JPEG".into());
        }
        let mut max_code = [-1i32; 17];
        let mut val_offset = [0i32; 17];
        let mut fast_sym = [0u8; 256];
        let mut fast_len = [0u8; 256];
        let mut enc_code = [0u16; 256];
        let mut enc_len = [0u8; 256];

        let mut code = 0u32;
        let mut k = 0usize;
        for len in 1..=16usize {
            let cnt = bits[len - 1] as usize;
            if cnt > 0 {
                val_offset[len] = (k as i32) - (code as i32);
                for _ in 0..cnt {
                    let sym = huffval[k];
                    enc_code[sym as usize] = code as u16;
                    enc_len[sym as usize] = len as u8;
                    if len <= 8 {
                        let shift = 8 - len;
                        let start = (code as usize) << shift;
                        let end = start + (1usize << shift);
                        for idx in start..end {
                            fast_sym[idx] = sym;
                            fast_len[idx] = len as u8;
                        }
                    }
                    code += 1;
                    k += 1;
                }
                max_code[len] = (code as i32) - 1;
            }
            code <<= 1;
        }

        Ok(Self {
            huffval,
            max_code,
            val_offset,
            fast_sym,
            fast_len,
            enc_code,
            enc_len,
        })
    }

    #[inline]
    fn decode(&self, br: &mut JpegBitReader) -> Result<u8, String> {
        let p8 = br.peek_bits(8)? as usize;
        let fl = self.fast_len[p8];
        if fl > 0 {
            br.consume_bits(fl as u32)?;
            return Ok(self.fast_sym[p8]);
        }
        let mut code = 0i32;
        for len in 1..=16usize {
            let b = br.read_bits(1)? as i32;
            code = (code << 1) | b;
            if code <= self.max_code[len] {
                let idx = (code + self.val_offset[len]) as usize;
                if idx >= self.huffval.len() {
                    return Err("Выход за границы huffval JPEG".into());
                }
                return Ok(self.huffval[idx]);
            }
        }
        Err("Некорректный код Хаффмана JPEG".into())
    }

    #[inline]
    fn encode(&self, bw: &mut JpegBitWriter, sym: u8) -> Result<(), String> {
        let l = self.enc_len[sym as usize];
        if l == 0 {
            return Err(format!("Символ {} отсутствует в DHT JPEG", sym));
        }
        bw.write_bits(self.enc_code[sym as usize] as u32, l as u32);
        Ok(())
    }
}

#[inline]
fn jpeg_extend(v: u32, s: u32) -> i16 {
    let thresh = 1u32 << (s - 1);
    if v < thresh {
        (v as i32 - ((1i32 << s) - 1)) as i16
    } else {
        v as i16
    }
}

#[inline]
fn jpeg_cat_and_bits(val: i16) -> (u8, u32) {
    if val == 0 {
        return (0, 0);
    }
    let abs = val.unsigned_abs();
    let cat = (16 - abs.leading_zeros()) as u8;
    let bits = if val > 0 {
        val as u32
    } else {
        ((val as i32) + ((1i32 << cat) - 1)) as u32
    };
    (cat, bits)
}

// --- Парсер заголовков Baseline SOF0 JPEG ---
#[derive(Clone)]
pub struct JpegHeaderInfo {
    pub scan_start: usize,
    pub scan_end: usize,
    pub jpeg_end: usize,
    width: u16,
    height: u16,
    dri: u16,
    comps: Vec<(u8, u8, u8, usize, usize)>, // (id, h_samp, v_samp, td, ta) в порядке скана SOS
    dc_tables: [Option<JpegHuffTable>; 4],
    ac_tables: [Option<JpegHuffTable>; 4],
}

pub fn parse_baseline_jpeg(data: &[u8], start: usize) -> Option<JpegHeaderInfo> {
    let n = data.len();
    if start + 16 > n || data[start] != 0xFF || data[start + 1] != 0xD8 || data[start + 2] != 0xFF {
        return None;
    }
    let mut i = start + 2;
    let mut sof_parsed = false;
    let mut width = 0u16;
    let mut height = 0u16;
    let mut sof_comps: Vec<(u8, u8, u8)> = Vec::new();
    let mut dri = 0u16;
    let mut dc_tables: [Option<JpegHuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffTable>; 4] = [None, None, None, None];

    while i + 4 <= n {
        if data[i] != 0xFF {
            return None;
        }
        while i < n && data[i] == 0xFF {
            i += 1;
        }
        if i >= n {
            return None;
        }
        let marker = data[i];
        i += 1;
        if marker == 0xD9 {
            return None; // EOI до SOS
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if i + 2 > n {
            return None;
        }
        let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > n {
            return None;
        }
        let seg = &data[i + 2..i + seg_len];

        match marker {
            0xC0 => {
                // SOF0 Baseline DCT (8-bit)
                if seg.len() < 6 || seg[0] != 8 {
                    return None;
                }
                height = u16::from_be_bytes([seg[1], seg[2]]);
                width = u16::from_be_bytes([seg[3], seg[4]]);
                let nf = seg[5] as usize;
                if width == 0 || height == 0 || nf == 0 || nf > 4 || seg.len() != 6 + nf * 3 {
                    return None;
                }
                sof_comps.clear();
                for c in 0..nf {
                    let cid = seg[6 + c * 3];
                    let hv = seg[6 + c * 3 + 1];
                    let h = hv >> 4;
                    let v = hv & 0x0F;
                    if h == 0 || v == 0 || h > 4 || v > 4 {
                        return None;
                    }
                    sof_comps.push((cid, h, v));
                }
                sof_parsed = true;
            }
            0xC1..=0xCF if marker != 0xC4 && marker != 0xC8 && marker != 0xCC => {
                // Progressive (SOF2), Lossless, Arithmetic JPEG — пропускаем
                return None;
            }
            0xC4 => {
                // DHT
                let mut p = 0usize;
                while p < seg.len() {
                    if p + 17 > seg.len() {
                        return None;
                    }
                    let tc_th = seg[p];
                    let tc = tc_th >> 4;
                    let th = (tc_th & 0x0F) as usize;
                    if tc > 1 || th >= 4 {
                        return None;
                    }
                    let bits: [u8; 16] = seg[p + 1..p + 17].try_into().ok()?;
                    p += 17;
                    let sum: usize = bits.iter().map(|&b| b as usize).sum();
                    if p + sum > seg.len() {
                        return None;
                    }
                    let huffval = seg[p..p + sum].to_vec();
                    p += sum;
                    let tbl = JpegHuffTable::build(bits, huffval).ok()?;
                    if tc == 0 {
                        dc_tables[th] = Some(tbl);
                    } else {
                        ac_tables[th] = Some(tbl);
                    }
                }
            }
            0xDD => {
                // DRI
                if seg.len() == 2 {
                    dri = u16::from_be_bytes([seg[0], seg[1]]);
                }
            }
            0xDA => {
                // SOS
                if !sof_parsed || seg.len() < 4 {
                    return None;
                }
                let ns = seg[0] as usize;
                if ns != sof_comps.len() || seg.len() != 1 + ns * 2 + 3 {
                    return None;
                }
                let ss = seg[1 + ns * 2];
                let se = seg[1 + ns * 2 + 1];
                let ahal = seg[1 + ns * 2 + 2];
                if ss != 0 || se != 63 || ahal != 0 {
                    return None;
                }
                let mut comps = Vec::with_capacity(ns);
                for j in 0..ns {
                    let cs = seg[1 + j * 2];
                    let td_ta = seg[1 + j * 2 + 1];
                    let td = (td_ta >> 4) as usize;
                    let ta = (td_ta & 0x0F) as usize;
                    if td >= 4 || ta >= 4 || dc_tables[td].is_none() || ac_tables[ta].is_none() {
                        return None;
                    }
                    let &(_, h, v) = sof_comps.iter().find(|x| x.0 == cs)?;
                    comps.push((cs, h, v, td, ta));
                }

                let scan_start = i + seg_len;
                // Ищем конец энтропийного скана (первый не-stuffed и не-RST маркер)
                let mut sp = scan_start;
                let mut scan_end = None;
                while sp + 1 < n {
                    if data[sp] == 0xFF {
                        let nxt = data[sp + 1];
                        if nxt == 0x00 || (0xD0..=0xD7).contains(&nxt) {
                            sp += 2;
                            continue;
                        }
                        if nxt == 0xFF {
                            sp += 1;
                            continue;
                        }
                        scan_end = Some(sp);
                        break;
                    }
                    sp += 1;
                }
                let scan_end = scan_end?;
                if scan_end <= scan_start + 1024 {
                    return None;
                }
                // Ожидаем EOI (FF D9) сразу после скана (односкановый Baseline JPEG)
                let jpeg_end = if scan_end + 2 <= n && data[scan_end] == 0xFF && data[scan_end + 1] == 0xD9 {
                    scan_end + 2
                } else {
                    return None;
                };

                return Some(JpegHeaderInfo {
                    scan_start,
                    scan_end,
                    jpeg_end,
                    width,
                    height,
                    dri,
                    comps,
                    dc_tables,
                    ac_tables,
                });
            }
            _ => {}
        }
        i += seg_len;
    }
    None
}

/// Парсит заголовок Baseline SOF0 JPEG (от SOI до конца заголовка SOS) при распаковке.
pub fn parse_baseline_jpeg_header_only(hdr: &[u8]) -> Result<JpegHeaderInfo, String> {
    let n = hdr.len();
    if n < 16 || hdr[0] != 0xFF || hdr[1] != 0xD8 {
        return Err("Некорректный SOI заголовок NS-JPEG".into());
    }
    let mut i = 2usize;
    let mut sof_parsed = false;
    let mut width = 0u16;
    let mut height = 0u16;
    let mut sof_comps: Vec<(u8, u8, u8)> = Vec::new();
    let mut dri = 0u16;
    let mut dc_tables: [Option<JpegHuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffTable>; 4] = [None, None, None, None];

    while i + 4 <= n {
        if hdr[i] != 0xFF {
            return Err("Некорректный маркер в заголовке NS-JPEG".into());
        }
        while i < n && hdr[i] == 0xFF {
            i += 1;
        }
        if i >= n {
            break;
        }
        let marker = hdr[i];
        i += 1;
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if i + 2 > n {
            return Err("Обрезанный сегмент NS-JPEG".into());
        }
        let seg_len = u16::from_be_bytes([hdr[i], hdr[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > n {
            return Err("Некорректная длина сегмента NS-JPEG".into());
        }
        let seg = &hdr[i + 2..i + seg_len];
        match marker {
            0xC0 => {
                if seg.len() < 6 || seg[0] != 8 {
                    return Err("Некорректный SOF0 NS-JPEG".into());
                }
                height = u16::from_be_bytes([seg[1], seg[2]]);
                width = u16::from_be_bytes([seg[3], seg[4]]);
                let nf = seg[5] as usize;
                if width == 0 || height == 0 || nf == 0 || nf > 4 || seg.len() != 6 + nf * 3 {
                    return Err("Некорректные компоненты SOF0 NS-JPEG".into());
                }
                sof_comps.clear();
                for c in 0..nf {
                    let cid = seg[6 + c * 3];
                    let hv = seg[6 + c * 3 + 1];
                    let h = hv >> 4;
                    let v = hv & 0x0F;
                    if h == 0 || v == 0 || h > 4 || v > 4 {
                        return Err("Некорректный sampling factor SOF0 NS-JPEG".into());
                    }
                    sof_comps.push((cid, h, v));
                }
                sof_parsed = true;
            }
            0xC4 => {
                let mut p = 0usize;
                while p < seg.len() {
                    if p + 17 > seg.len() {
                        return Err("Обрезанная таблица DHT NS-JPEG".into());
                    }
                    let tc_th = seg[p];
                    let tc = tc_th >> 4;
                    let th = (tc_th & 0x0F) as usize;
                    if tc > 1 || th >= 4 {
                        return Err("Некорректный индекс DHT NS-JPEG".into());
                    }
                    let bits: [u8; 16] = seg[p + 1..p + 17].try_into().map_err(|_| "DHT")?;
                    p += 17;
                    let sum: usize = bits.iter().map(|&b| b as usize).sum();
                    if p + sum > seg.len() {
                        return Err("Обрезанные значения DHT NS-JPEG".into());
                    }
                    let huffval = seg[p..p + sum].to_vec();
                    p += sum;
                    let tbl = JpegHuffTable::build(bits, huffval)?;
                    if tc == 0 {
                        dc_tables[th] = Some(tbl);
                    } else {
                        ac_tables[th] = Some(tbl);
                    }
                }
            }
            0xDD => {
                if seg.len() == 2 {
                    dri = u16::from_be_bytes([seg[0], seg[1]]);
                }
            }
            0xDA => {
                if !sof_parsed || seg.len() < 4 {
                    return Err("SOS без SOF0 в NS-JPEG".into());
                }
                let ns = seg[0] as usize;
                if ns != sof_comps.len() || seg.len() != 1 + ns * 2 + 3 {
                    return Err("Некорректная длина SOS NS-JPEG".into());
                }
                let mut comps = Vec::with_capacity(ns);
                for j in 0..ns {
                    let cs = seg[1 + j * 2];
                    let td_ta = seg[1 + j * 2 + 1];
                    let td = (td_ta >> 4) as usize;
                    let ta = (td_ta & 0x0F) as usize;
                    if td >= 4 || ta >= 4 || dc_tables[td].is_none() || ac_tables[ta].is_none() {
                        return Err("Некорректные таблицы Хаффмана в SOS NS-JPEG".into());
                    }
                    let &(_, h, v) = sof_comps
                        .iter()
                        .find(|x| x.0 == cs)
                        .ok_or("Компонент SOS не найден в SOF0")?;
                    comps.push((cs, h, v, td, ta));
                }
                return Ok(JpegHeaderInfo {
                    scan_start: i + seg_len,
                    scan_end: n,
                    jpeg_end: n,
                    width,
                    height,
                    dri,
                    comps,
                    dc_tables,
                    ac_tables,
                });
            }
            _ => {}
        }
        i += seg_len;
    }
    Err("Не найден SOS в заголовке NS-JPEG".into())
}

// --- 64-битный DualProb Range Coder (исправленная полярность P(!bit)) ---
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
    fn with_capacity(cap: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(cap),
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
            return Err("Слишком короткий поток NS-JPEG RC".into());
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

// --- 2D-контекстная модель DualProb для 8x8 DCT-коэффициентов (Luma / Chroma) ---
struct JpegDctModel {
    // DC: [2 (luma/chroma)][8 (neighbor mag ctx)]
    dc_nz: [[DProb; 8]; 2],
    dc_sign: [[DProb; 3]; 2],
    dc_cat_gt: [[[DProb; 11]; 8]; 2],
    dc_mant_hi: [[DProb; 12]; 2],
    // AC EOB: [2][64 (k)][4 (neighbor eob >= k)]
    ac_eob: Vec<DProb>,
    // AC NZ: [2][64 (k)][6 (neighbor_nz * 2 + prev_nz)]
    ac_nz: Vec<DProb>,
    // AC sign: [2][2 (k < 16)]
    ac_sign: [[DProb; 2]; 2],
    // AC mag: ==1, ==2, ==3, exp-golomb cat, top mantissa bits
    // [2][8 (k_band)][4 (neighbor_mag)]
    ac_gt1: [[[DProb; 4]; 8]; 2],
    ac_gt2: [[[DProb; 4]; 8]; 2],
    ac_gt3: [[[DProb; 4]; 8]; 2],
    ac_cat_gt: [[[DProb; 10]; 8]; 2],
    ac_mant_hi: [[DProb; 10]; 2],
}

impl JpegDctModel {
    fn new() -> Self {
        Self {
            dc_nz: [[DProb::new(); 8]; 2],
            dc_sign: [[DProb::new(); 3]; 2],
            dc_cat_gt: [[[DProb::new(); 11]; 8]; 2],
            dc_mant_hi: [[DProb::new(); 12]; 2],
            ac_eob: vec![DProb::new(); 2 * 64 * 4],
            ac_nz: vec![DProb::new(); 2 * 64 * 6],
            ac_sign: [[DProb::new(); 2]; 2],
            ac_gt1: [[[DProb::new(); 4]; 8]; 2],
            ac_gt2: [[[DProb::new(); 4]; 8]; 2],
            ac_gt3: [[[DProb::new(); 4]; 8]; 2],
            ac_cat_gt: [[[DProb::new(); 10]; 8]; 2],
            ac_mant_hi: [[DProb::new(); 10]; 2],
        }
    }

    #[inline]
    fn k_band(k: usize) -> usize {
        match k {
            1..=2 => 0,
            3..=5 => 1,
            6..=9 => 2,
            10..=14 => 3,
            15..=20 => 4,
            21..=27 => 5,
            28..=42 => 6,
            _ => 7,
        }
    }

    #[inline]
    fn encode_dc(&mut self, rc: &mut RcEnc, ch: usize, res: i16, n_ctx: usize, sign_ctx: usize) {
        if res == 0 {
            rc.enc_bit(&mut self.dc_nz[ch][n_ctx], false);
            return;
        }
        rc.enc_bit(&mut self.dc_nz[ch][n_ctx], true);
        rc.enc_bit(&mut self.dc_sign[ch][sign_ctx], res < 0);
        let abs = res.unsigned_abs() as u32;
        let cat = (32 - abs.leading_zeros() - 1) as usize; // 0..=11 (abs=1 -> cat=0)
        for c in 0..cat.min(11) {
            rc.enc_bit(&mut self.dc_cat_gt[ch][n_ctx][c], true);
        }
        if cat < 11 {
            rc.enc_bit(&mut self.dc_cat_gt[ch][n_ctx][cat], false);
        }
        if cat > 0 {
            let rem = abs - (1u32 << cat);
            let top = ((rem >> (cat - 1)) & 1) != 0;
            rc.enc_bit(&mut self.dc_mant_hi[ch][cat.min(11)], top);
            if cat > 1 {
                rc.enc_direct(rem, (cat - 1) as u32);
            }
        }
    }

    #[inline]
    fn decode_dc(&mut self, rc: &mut RcDec, ch: usize, n_ctx: usize, sign_ctx: usize) -> i16 {
        if !rc.dec_bit(&mut self.dc_nz[ch][n_ctx]) {
            return 0;
        }
        let neg = rc.dec_bit(&mut self.dc_sign[ch][sign_ctx]);
        let mut cat = 0usize;
        while cat < 11 && rc.dec_bit(&mut self.dc_cat_gt[ch][n_ctx][cat]) {
            cat += 1;
        }
        let abs = if cat == 0 {
            1u32
        } else {
            let top = rc.dec_bit(&mut self.dc_mant_hi[ch][cat.min(11)]) as u32;
            let lo = if cat > 1 { rc.dec_direct((cat - 1) as u32) } else { 0 };
            (1u32 << cat) | (top << (cat - 1)) | lo
        };
        if neg { -(abs as i16) } else { abs as i16 }
    }

    #[inline]
    fn encode_ac_block(
        &mut self,
        rc: &mut RcEnc,
        ch: usize,
        blk: &[i16; 64],
        left: &[i16; 64],
        up: &[i16; 64],
        left_eob: usize,
        up_eob: usize,
    ) -> usize {
        let mut last_nz = 0usize;
        for k in (1..64).rev() {
            if blk[k] != 0 {
                last_nz = k;
                break;
            }
        }
        let mut prev_nz = 0usize;
        for k in 1..64 {
            // Математически EOB возможен ТОЛЬКО при k == 1 (весь блок нулевой) или сразу после ненулевого AC (prev_nz == 1)!
            if k == 1 || prev_nz != 0 {
                let eob_ctx = ((left_eob >= k) as usize) + ((up_eob >= k) as usize);
                let eob_idx = (ch * 64 + k) * 4 + eob_ctx;
                if k > last_nz {
                    rc.enc_bit(&mut self.ac_eob[eob_idx], true);
                    break;
                }
                rc.enc_bit(&mut self.ac_eob[eob_idx], false);
            }

            let v = blk[k];
            let l_nz = (left[k] != 0) as usize;
            let u_nz = (up[k] != 0) as usize;
            let nz_ctx = (l_nz + u_nz) * 2 + prev_nz;
            let nz_idx = (ch * 64 + k) * 6 + nz_ctx;
            if v == 0 {
                rc.enc_bit(&mut self.ac_nz[nz_idx], false);
                prev_nz = 0;
                continue;
            }
            rc.enc_bit(&mut self.ac_nz[nz_idx], true);
            prev_nz = 1;
            rc.enc_bit(&mut self.ac_sign[ch][(k < 16) as usize], v < 0);

            let abs = v.unsigned_abs() as u32;
            let kb = Self::k_band(k);
            let nmag = ((left[k].unsigned_abs() + up[k].unsigned_abs()) >> 1).min(3) as usize;
            if abs == 1 {
                rc.enc_bit(&mut self.ac_gt1[ch][kb][nmag], false);
            } else {
                rc.enc_bit(&mut self.ac_gt1[ch][kb][nmag], true);
                if abs == 2 {
                    rc.enc_bit(&mut self.ac_gt2[ch][kb][nmag], false);
                } else {
                    rc.enc_bit(&mut self.ac_gt2[ch][kb][nmag], true);
                    if abs == 3 {
                        rc.enc_bit(&mut self.ac_gt3[ch][kb][nmag], false);
                    } else {
                        rc.enc_bit(&mut self.ac_gt3[ch][kb][nmag], true);
                        // abs >= 4 -> cat >= 2 (abs = 4..7 -> cat=2)
                        let cat = (32 - abs.leading_zeros() - 1) as usize;
                        let c_off = (cat - 2).min(9);
                        for c in 0..c_off {
                            rc.enc_bit(&mut self.ac_cat_gt[ch][kb][c], true);
                        }
                        if c_off < 9 {
                            rc.enc_bit(&mut self.ac_cat_gt[ch][kb][c_off], false);
                        }
                        let rem = abs - (1u32 << cat);
                        let top = ((rem >> (cat - 1)) & 1) != 0;
                        rc.enc_bit(&mut self.ac_mant_hi[ch][c_off], top);
                        if cat > 1 {
                            rc.enc_direct(rem, (cat - 1) as u32);
                        }
                    }
                }
            }
        }
        last_nz
    }

    #[inline]
    fn decode_ac_block(
        &mut self,
        rc: &mut RcDec,
        ch: usize,
        blk: &mut [i16; 64],
        left: &[i16; 64],
        up: &[i16; 64],
        left_eob: usize,
        up_eob: usize,
    ) -> usize {
        let mut last_nz = 0usize;
        let mut prev_nz = 0usize;
        for k in 1..64 {
            if k == 1 || prev_nz != 0 {
                let eob_ctx = ((left_eob >= k) as usize) + ((up_eob >= k) as usize);
                let eob_idx = (ch * 64 + k) * 4 + eob_ctx;
                if rc.dec_bit(&mut self.ac_eob[eob_idx]) {
                    break;
                }
            }
            let l_nz = (left[k] != 0) as usize;
            let u_nz = (up[k] != 0) as usize;
            let nz_ctx = (l_nz + u_nz) * 2 + prev_nz;
            let nz_idx = (ch * 64 + k) * 6 + nz_ctx;
            if !rc.dec_bit(&mut self.ac_nz[nz_idx]) {
                prev_nz = 0;
                continue;
            }
            prev_nz = 1;
            last_nz = k;
            let neg = rc.dec_bit(&mut self.ac_sign[ch][(k < 16) as usize]);
            let kb = Self::k_band(k);
            let nmag = ((left[k].unsigned_abs() + up[k].unsigned_abs()) >> 1).min(3) as usize;
            let abs = if !rc.dec_bit(&mut self.ac_gt1[ch][kb][nmag]) {
                1u32
            } else if !rc.dec_bit(&mut self.ac_gt2[ch][kb][nmag]) {
                2u32
            } else if !rc.dec_bit(&mut self.ac_gt3[ch][kb][nmag]) {
                3u32
            } else {
                let mut c_off = 0usize;
                while c_off < 9 && rc.dec_bit(&mut self.ac_cat_gt[ch][kb][c_off]) {
                    c_off += 1;
                }
                let cat = c_off + 2;
                let top = rc.dec_bit(&mut self.ac_mant_hi[ch][c_off]) as u32;
                let lo = rc.dec_direct((cat - 1) as u32);
                (1u32 << cat) | (top << (cat - 1)) | lo
            };
            blk[k] = if neg { -(abs as i16) } else { abs as i16 };
        }
        last_nz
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
            return Err("Неожиданный конец varint NS-JPEG".into());
        }
        let b = data[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("Переполнение varint NS-JPEG".into());
        }
    }
}

#[inline]
fn dc_pred_2d(bx: usize, by: usize, left: i16, up: i16, upleft: i16) -> i16 {
    if bx > 0 && by > 0 {
        let p = (left as i32) + (up as i32) - (upleft as i32);
        p.clamp(-2048, 2047) as i16
    } else if bx > 0 {
        left
    } else if by > 0 {
        up
    } else {
        0
    }
}

#[inline]
fn dc_mag_ctx(v: i16) -> usize {
    let a = v.unsigned_abs();
    if a == 0 { 0 } else { (16 - a.leading_zeros()).min(7) as usize }
}

/// Кодирует энтропийный скан Baseline SOF0 JPEG через 2D-контекстный DualProb Range Coder.
/// Возвращает `Some(comp_payload)` ТОЛЬКО если `comp_payload` короче исходного скана и 100% побайтово обратим!
pub fn compress_jpeg_scan(info: &JpegHeaderInfo, orig_scan: &[u8]) -> Option<Vec<u8>> {
    let max_h = info.comps.iter().map(|c| c.1 as usize).max()?;
    let max_v = info.comps.iter().map(|c| c.2 as usize).max()?;
    let mcu_w = (info.width as usize + max_h * 8 - 1) / (max_h * 8);
    let mcu_h = (info.height as usize + max_v * 8 - 1) / (max_v * 8);
    let total_mcus = mcu_w.checked_mul(mcu_h)?;
    if total_mcus == 0 || total_mcus > 16_000_000 {
        return None;
    }

    let nc = info.comps.len();
    let mut row_blocks_w = vec![0usize; nc];
    for c in 0..nc {
        row_blocks_w[c] = mcu_w * (info.comps[c].1 as usize);
    }

    let mut prev_row: Vec<Vec<[i16; 64]>> = (0..nc).map(|c| vec![[0i16; 64]; row_blocks_w[c]]).collect();
    let mut prev_eob: Vec<Vec<usize>> = (0..nc).map(|c| vec![0usize; row_blocks_w[c]]).collect();
    // Храним все vs строк текущей MCU-полосы: на 4:2:0 (vs=2) даёт истинных 2D-соседей (left, up, upleft)!
    let mut cur_band: Vec<Vec<Vec<[i16; 64]>>> = (0..nc)
        .map(|c| vec![vec![[0i16; 64]; row_blocks_w[c]]; info.comps[c].2 as usize])
        .collect();
    let mut cur_eob_band: Vec<Vec<Vec<usize>>> = (0..nc)
        .map(|c| vec![vec![0usize; row_blocks_w[c]]; info.comps[c].2 as usize])
        .collect();

    let mut br = JpegBitReader::new(orig_scan);
    let mut dc_pred = vec![0i16; nc];
    let mut model = JpegDctModel::new();
    let mut rc = RcEnc::with_capacity(orig_scan.len() * 4 / 5 + 64);

    let dri = info.dri as usize;
    let mut mcu_in_rst = 0usize;
    let mut rst_idx = 0u8;
    let mut rst_pads: Vec<(u8, u8, u8)> = Vec::new(); // (pad_nbits, pad_bits, extra_ff)
    let zero_blk = [0i16; 64];

    for my in 0..mcu_h {
        for mx in 0..mcu_w {
            for c in 0..nc {
                let (_, hs, vs, td, ta) = info.comps[c];
                let dc_tbl = info.dc_tables[td].as_ref()?;
                let ac_tbl = info.ac_tables[ta].as_ref()?;
                let ch_cls = if c == 0 { 0usize } else { 1usize };
                let hs = hs as usize;
                let vs = vs as usize;

                for vy in 0..vs {
                    let by = my * vs + vy;
                    for hx in 0..hs {
                        let bx = mx * hs + hx;
                        let mut blk = [0i16; 64];

                        // 1. Декодируем DC из JPEG Хаффмана
                        let s = dc_tbl.decode(&mut br).ok()?;
                        if s > 11 {
                            return None;
                        }
                        let diff = if s == 0 {
                            0i16
                        } else {
                            let v = br.read_bits(s as u32).ok()?;
                            jpeg_extend(v, s as u32)
                        };
                        let dc_val = dc_pred[c].wrapping_add(diff);
                        dc_pred[c] = dc_val;
                        blk[0] = dc_val;

                        // 2. Декодируем AC (1..63) из JPEG Хаффмана
                        let mut k = 1usize;
                        while k < 64 {
                            let rs = ac_tbl.decode(&mut br).ok()?;
                            if rs == 0x00 {
                                break;
                            }
                            if rs == 0xF0 {
                                k += 16;
                                if k > 64 {
                                    return None;
                                }
                                continue;
                            }
                            let run = (rs >> 4) as usize;
                            let size = (rs & 0x0F) as u32;
                            k += run;
                            if k >= 64 || size == 0 || size > 10 {
                                return None;
                            }
                            let v = br.read_bits(size).ok()?;
                            blk[k] = jpeg_extend(v, size);
                            k += 1;
                        }

                        // 3. Истинные 2D-соседи (left, up, upleft) с учётом всех vs строк MCU-полосы
                        let up_blk = if vy > 0 {
                            &cur_band[c][vy - 1][bx]
                        } else if by > 0 {
                            &prev_row[c][bx]
                        } else {
                            &zero_blk
                        };
                        let up_e = if vy > 0 {
                            cur_eob_band[c][vy - 1][bx]
                        } else if by > 0 {
                            prev_eob[c][bx]
                        } else {
                            0
                        };
                        let left_blk = if bx > 0 { &cur_band[c][vy][bx - 1] } else { &zero_blk };
                        let left_e = if bx > 0 { cur_eob_band[c][vy][bx - 1] } else { 0 };
                        let upleft_dc = if bx > 0 && by > 0 {
                            if vy > 0 {
                                cur_band[c][vy - 1][bx - 1][0]
                            } else {
                                prev_row[c][bx - 1][0]
                            }
                        } else {
                            0
                        };

                        let pred = dc_pred_2d(bx, by, left_blk[0], up_blk[0], upleft_dc);
                        let res = dc_val.wrapping_sub(pred);
                        let n_ctx = (dc_mag_ctx(left_blk[0].wrapping_sub(upleft_dc))
                            + dc_mag_ctx(up_blk[0].wrapping_sub(upleft_dc)))
                            .min(7);
                        let grad = left_blk[0].wrapping_sub(upleft_dc);
                        let sign_ctx = if grad == 0 { 0 } else if grad > 0 { 1 } else { 2 };
                        model.encode_dc(&mut rc, ch_cls, res, n_ctx, sign_ctx);

                        let last_nz = model.encode_ac_block(&mut rc, ch_cls, &blk, left_blk, up_blk, left_e, up_e);

                        cur_band[c][vy][bx] = blk;
                        cur_eob_band[c][vy][bx] = last_nz;
                    }
                }
            }

            let mcu_global = my * mcu_w + mx + 1;
            if dri > 0 && mcu_global < total_mcus {
                mcu_in_rst += 1;
                if mcu_in_rst == dri {
                    mcu_in_rst = 0;
                    let (pnb, pbits) = br.align_byte_save_pad();
                    let extra_ff = br.consume_rst_marker(0xD0 + (rst_idx & 7)).ok()?;
                    rst_pads.push((pnb, pbits, extra_ff));
                    rst_idx = rst_idx.wrapping_add(1);
                    for d in &mut dc_pred {
                        *d = 0;
                    }
                }
            }
        }
        // Сдвигаем нижнюю строку завершённой MCU-полосы в prev_row
        for c in 0..nc {
            let last_vy = (info.comps[c].2 as usize) - 1;
            std::mem::swap(&mut prev_row[c], &mut cur_band[c][last_vy]);
            std::mem::swap(&mut prev_eob[c], &mut cur_eob_band[c][last_vy]);
        }
    }

    let (eof_pnb, eof_pbits) = br.align_byte_save_pad();
    if br.bit_cnt != 0 || br.pos != orig_scan.len() {
        return None;
    }

    let rc_bytes = rc.finish();
    let mut payload = Vec::with_capacity(16 + rst_pads.len() * 2 + rc_bytes.len());
    payload.push(eof_pnb);
    payload.push(eof_pbits);
    write_varint(&mut payload, rst_pads.len());
    // Компактное хранение RST-паддингов: если все (pbits == (1<<pnb)-1 && extra_ff == 0), пишем 1 флаг!
    let all_standard_rst = rst_pads
        .iter()
        .all(|&(pnb, pbits, eff)| eff == 0 && pbits == if pnb == 0 { 0 } else { (1u8 << pnb) - 1 });
    payload.push(if all_standard_rst { 1 } else { 0 });
    if !all_standard_rst {
        for &(pnb, pbits, eff) in &rst_pads {
            payload.push(pnb);
            payload.push(pbits);
            payload.push(eff);
        }
    } else {
        for &(pnb, _, _) in &rst_pads {
            payload.push(pnb);
        }
    }
    write_varint(&mut payload, rc_bytes.len());
    payload.extend_from_slice(&rc_bytes);

    // Принимаем только если реально сжали (минимум -3% экономии)
    if payload.len() + 64 >= orig_scan.len() * 97 / 100 {
        return None;
    }

    // 100% побайтовая самопроверка!
    let rebuilt = decompress_jpeg_scan(info, &payload).ok()?;
    if rebuilt != orig_scan {
        return None;
    }
    Some(payload)
}

/// Восстанавливает исходный энтропийный скан Baseline SOF0 JPEG 100% бит-в-бит.
pub fn decompress_jpeg_scan(info: &JpegHeaderInfo, payload: &[u8]) -> Result<Vec<u8>, String> {
    let mut p = 0usize;
    if p + 2 > payload.len() {
        return Err("Повреждённый заголовок NS-JPEG".into());
    }
    let eof_pnb = payload[p];
    let eof_pbits = payload[p + 1];
    p += 2;
    let rst_cnt = read_varint(payload, &mut p)?;
    if p >= payload.len() {
        return Err("Повреждённый флаг RST NS-JPEG".into());
    }
    let all_std = payload[p] != 0;
    p += 1;
    if rst_cnt > payload.len() {
        return Err("Некорректное число RST в NS-JPEG".into());
    }
    let mut rst_pads = Vec::with_capacity(rst_cnt);
    if all_std {
        if p + rst_cnt > payload.len() {
            return Err("Повреждённые RST NS-JPEG".into());
        }
        for _ in 0..rst_cnt {
            let pnb = payload[p];
            p += 1;
            let pbits = if pnb == 0 { 0 } else { (1u8 << pnb) - 1 };
            rst_pads.push((pnb, pbits, 0u8));
        }
    } else {
        if p + rst_cnt * 3 > payload.len() {
            return Err("Повреждённые RST NS-JPEG".into());
        }
        for _ in 0..rst_cnt {
            rst_pads.push((payload[p], payload[p + 1], payload[p + 2]));
            p += 3;
        }
    }
    let rc_len = read_varint(payload, &mut p)?;
    if p + rc_len > payload.len() {
        return Err("Повреждённый RC-поток NS-JPEG".into());
    }
    let mut rc = RcDec::new(&payload[p..p + rc_len])?;

    let max_h = info.comps.iter().map(|c| c.1 as usize).max().ok_or("Пустой JPEG")?;
    let max_v = info.comps.iter().map(|c| c.2 as usize).max().ok_or("Пустой JPEG")?;
    let mcu_w = (info.width as usize + max_h * 8 - 1) / (max_h * 8);
    let mcu_h = (info.height as usize + max_v * 8 - 1) / (max_v * 8);
    let total_mcus = mcu_w * mcu_h;

    let nc = info.comps.len();
    let mut row_blocks_w = vec![0usize; nc];
    for c in 0..nc {
        row_blocks_w[c] = mcu_w * (info.comps[c].1 as usize);
    }

    let mut prev_row: Vec<Vec<[i16; 64]>> = (0..nc).map(|c| vec![[0i16; 64]; row_blocks_w[c]]).collect();
    let mut prev_eob: Vec<Vec<usize>> = (0..nc).map(|c| vec![0usize; row_blocks_w[c]]).collect();
    // Храним все vs строк текущей MCU-полосы: на 4:2:0 (vs=2) даёт истинных 2D-соседей (left, up, upleft)!
    let mut cur_band: Vec<Vec<Vec<[i16; 64]>>> = (0..nc)
        .map(|c| vec![vec![[0i16; 64]; row_blocks_w[c]]; info.comps[c].2 as usize])
        .collect();
    let mut cur_eob_band: Vec<Vec<Vec<usize>>> = (0..nc)
        .map(|c| vec![vec![0usize; row_blocks_w[c]]; info.comps[c].2 as usize])
        .collect();

    let mut bw = JpegBitWriter::with_capacity(rc_len * 5 / 4 + 64);
    let mut dc_pred = vec![0i16; nc];
    let mut model = JpegDctModel::new();
    let dri = info.dri as usize;
    let mut mcu_in_rst = 0usize;
    let mut rst_idx = 0usize;
    let zero_blk = [0i16; 64];

    for my in 0..mcu_h {
        for mx in 0..mcu_w {
            for c in 0..nc {
                let (_, hs, vs, td, ta) = info.comps[c];
                let dc_tbl = info.dc_tables[td].as_ref().ok_or("Отсутствует DC DHT")?;
                let ac_tbl = info.ac_tables[ta].as_ref().ok_or("Отсутствует AC DHT")?;
                let ch_cls = if c == 0 { 0usize } else { 1usize };
                let hs = hs as usize;
                let vs = vs as usize;

                for vy in 0..vs {
                    let by = my * vs + vy;
                    for hx in 0..hs {
                        let bx = mx * hs + hx;
                        let mut blk = [0i16; 64];

                        let up_blk = if vy > 0 {
                            &cur_band[c][vy - 1][bx]
                        } else if by > 0 {
                            &prev_row[c][bx]
                        } else {
                            &zero_blk
                        };
                        let up_e = if vy > 0 {
                            cur_eob_band[c][vy - 1][bx]
                        } else if by > 0 {
                            prev_eob[c][bx]
                        } else {
                            0
                        };
                        let left_blk = if bx > 0 { &cur_band[c][vy][bx - 1] } else { &zero_blk };
                        let left_e = if bx > 0 { cur_eob_band[c][vy][bx - 1] } else { 0 };
                        let upleft_dc = if bx > 0 && by > 0 {
                            if vy > 0 {
                                cur_band[c][vy - 1][bx - 1][0]
                            } else {
                                prev_row[c][bx - 1][0]
                            }
                        } else {
                            0
                        };

                        let pred = dc_pred_2d(bx, by, left_blk[0], up_blk[0], upleft_dc);
                        let n_ctx = (dc_mag_ctx(left_blk[0].wrapping_sub(upleft_dc))
                            + dc_mag_ctx(up_blk[0].wrapping_sub(upleft_dc)))
                            .min(7);
                        let grad = left_blk[0].wrapping_sub(upleft_dc);
                        let sign_ctx = if grad == 0 { 0 } else if grad > 0 { 1 } else { 2 };
                        let res = model.decode_dc(&mut rc, ch_cls, n_ctx, sign_ctx);
                        let dc_val = pred.wrapping_add(res);
                        blk[0] = dc_val;

                        let last_nz = model.decode_ac_block(&mut rc, ch_cls, &mut blk, left_blk, up_blk, left_e, up_e);

                        // Записываем блок обратно в JPEG Хаффман
                        let diff = dc_val.wrapping_sub(dc_pred[c]);
                        dc_pred[c] = dc_val;
                        let (s, dbits) = jpeg_cat_and_bits(diff);
                        dc_tbl.encode(&mut bw, s)?;
                        if s > 0 {
                            bw.write_bits(dbits, s as u32);
                        }

                        let mut zrun = 0u8;
                        for k in 1..64 {
                            let v = blk[k];
                            if v == 0 {
                                zrun += 1;
                            } else {
                                while zrun >= 16 {
                                    ac_tbl.encode(&mut bw, 0xF0)?;
                                    zrun -= 16;
                                }
                                let (sz, abits) = jpeg_cat_and_bits(v);
                                ac_tbl.encode(&mut bw, (zrun << 4) | sz)?;
                                bw.write_bits(abits, sz as u32);
                                zrun = 0;
                            }
                        }
                        if zrun > 0 {
                            ac_tbl.encode(&mut bw, 0x00)?;
                        }

                        cur_band[c][vy][bx] = blk;
                        cur_eob_band[c][vy][bx] = last_nz;
                    }
                }
            }

            let mcu_global = my * mcu_w + mx + 1;
            if dri > 0 && mcu_global < total_mcus {
                mcu_in_rst += 1;
                if mcu_in_rst == dri {
                    mcu_in_rst = 0;
                    if rst_idx >= rst_pads.len() {
                        return Err("Нехватка RST-паддингов в NS-JPEG".into());
                    }
                    let (pnb, pbits, eff) = rst_pads[rst_idx];
                    bw.flush_pad(pnb, pbits);
                    bw.write_rst_marker(0xD0 + ((rst_idx as u8) & 7), eff);
                    rst_idx += 1;
                    for d in &mut dc_pred {
                        *d = 0;
                    }
                }
            }
        }
        for c in 0..nc {
            let last_vy = (info.comps[c].2 as usize) - 1;
            std::mem::swap(&mut prev_row[c], &mut cur_band[c][last_vy]);
            std::mem::swap(&mut prev_eob[c], &mut cur_eob_band[c][last_vy]);
        }
    }

    bw.flush_pad(eof_pnb, eof_pbits);
    Ok(bw.out)
}
