//! Общий 64-битный адаптивный бинарный Range Coder (`DualProb`) и varint-кодирование.
//!
//! Поддерживает две исторически совместимые модели вероятностей (`DualProb16` для ядра `NS12`
//! и `DualProb12` для специализированных кодеков `NS-GGUF`, `NS-Preflate`, `NS-JPEG`, `NS-MP3`, `NS-WAV`)
//! с сохранением точной побитовой совместимости существующих потоков.

pub(crate) const RC_TOP: u32 = 1 << 24;

/// Двухскоростная модель вероятности с 16-битным внутренним представлением (`NS12`).
#[derive(Clone, Copy)]
pub(crate) struct DualProb16 {
    fast: u16, // 16-bit (шаг >> 4)
    slow: u16, // 16-bit (шаг >> 7)
}

impl DualProb16 {
    #[inline(always)]
    pub(crate) const fn new(init12: u16) -> Self {
        let v = init12 << 4;
        Self { fast: v, slow: v }
    }

    #[inline(always)]
    pub(crate) fn prob(&self) -> u16 {
        let p = ((self.fast as u32 + self.slow as u32) >> 5) as u16;
        p.max(1)
    }

    #[inline(always)]
    pub(crate) fn update(&mut self, bit: bool) {
        let f = self.fast as u32;
        let s = self.slow as u32;
        let df = (if bit { 65535 - f } else { f }) >> 4;
        let ds = (if bit { 65535 - s } else { s }) >> 7;
        self.fast = (if bit { f + df } else { f - df }) as u16;
        self.slow = (if bit { s + ds } else { s - ds }) as u16;
    }
}

/// Адаптивная двухскоростная модель вероятности со счётчиком наблюдений (`BWT-NS v3.2`, `mode = 10`).
/// На старте контекста обучается быстро (`>> 2..4`), а по мере накопления статистики замедляется (`>> 5..8`),
/// снижая шум в частых контекстах и ускоряя разгон в редких.
#[derive(Clone, Copy)]
pub(crate) struct AdapProb {
    fast: u16,
    slow: u16,
    cnt: u8,
}

const ADAP_SHIFT_LUT: [(u8, u8); 256] = {
    let mut t = [(5u8, 8u8); 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = if i < 4 {
            (2, 3)
        } else if i < 12 {
            (3, 4)
        } else if i < 32 {
            (4, 5)
        } else if i < 80 {
            (4, 6)
        } else if i < 180 {
            (4, 7)
        } else {
            (5, 8)
        };
        i += 1;
    }
    t
};

impl AdapProb {
    #[inline(always)]
    pub(crate) const fn new(init12: u16) -> Self {
        let v = init12 << 4;
        Self {
            fast: v,
            slow: v,
            cnt: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn prob(&self) -> u16 {
        let p = ((self.fast as u32 + self.slow as u32) >> 5) as u16;
        p.max(1)
    }

    #[inline(always)]
    pub(crate) fn update(&mut self, bit: bool) {
        let c = self.cnt;
        let (sf, ss) = ADAP_SHIFT_LUT[c as usize];
        let f = self.fast as u32;
        let s = self.slow as u32;
        let df = (if bit { 65535 - f } else { f }) >> sf;
        let ds = (if bit { 65535 - s } else { s }) >> ss;
        self.fast = (if bit { f + df } else { f - df }) as u16;
        self.slow = (if bit { s + ds } else { s - ds }) as u16;
        self.cnt = c.saturating_add(1);
    }
}

/// Двухскоростная модель вероятности с 12-битным внутренним представлением.
#[derive(Clone, Copy)]
pub(crate) struct DualProb12 {
    p1: u16,
    p2: u16,
}

impl DualProb12 {
    #[inline(always)]
    pub(crate) const fn new(init12: u16) -> Self {
        Self {
            p1: init12,
            p2: init12,
        }
    }

    #[inline(always)]
    pub(crate) fn prob(&self) -> u32 {
        (((self.p1 as u32) + (self.p2 as u32)) >> 1).clamp(1, 4095)
    }

    /// Обновляет оценку вероятности нижней ветви диапазона (`[0, bound)`).
    #[inline(always)]
    pub(crate) fn update_lower(&mut self, is_lower: bool) {
        if is_lower {
            self.p1 += (4096 - self.p1) >> 4;
            self.p2 += (4096 - self.p2) >> 7;
        } else {
            self.p1 -= self.p1 >> 4;
            self.p2 -= self.p2 >> 7;
        }
    }
}

pub(crate) struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl RangeEncoder {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            out: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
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
            self.cache = ((self.low as u32) >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    /// Кодирует событие с вероятностью нижней ветви `prob` (в шкале `1..=4095`).
    #[inline(always)]
    pub(crate) fn encode_lower(&mut self, prob: u32, is_lower: bool) {
        let bound = (self.range >> 12) * prob;
        let r_hi = self.range - bound;
        let low_hi = self.low + bound as u64;
        self.range = if is_lower { bound } else { r_hi };
        self.low = if is_lower { self.low } else { low_hi };
        while self.range < RC_TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    #[inline(always)]
    pub(crate) fn encode_bit(&mut self, bit: bool, prob: u16) {
        self.encode_lower(prob as u32, bit);
    }

    #[inline(always)]
    pub(crate) fn encode_direct(&mut self, val: usize, nbits: usize) {
        for i in (0..nbits).rev() {
            self.range >>= 1;
            if ((val >> i) & 1) != 0 {
                self.low += self.range as u64;
            }
            while self.range < RC_TOP {
                self.range <<= 8;
                self.shift_low();
            }
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn approx_bytes(&self) -> usize {
        self.out.len() + self.cache_size as usize
    }
}

pub(crate) struct RangeDecoder<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) ptr: usize,
    pub(crate) range: u32,
    pub(crate) code: u32,
}

impl<'a> RangeDecoder<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 5 {
            return Err("Повреждённый RangeCoder-поток".into());
        }
        let mut code = 0u32;
        for &b in &data[..5] {
            code = (code << 8) | (b as u32);
        }
        Ok(Self {
            data,
            ptr: 5,
            range: u32::MAX,
            code,
        })
    }

    /// Вариант для `NS-Preflate` / `NS-JPEG`, где при старте пропускается первый байт-заглушка (`cache`).
    pub(crate) fn new_skip_first(data: &'a [u8], err_msg: &str) -> Result<Self, String> {
        if data.len() < 5 {
            return Err(err_msg.into());
        }
        let mut code = 0u32;
        for &b in &data[1..5] {
            code = (code << 8) | (b as u32);
        }
        Ok(Self {
            data,
            ptr: 5,
            range: u32::MAX,
            code,
        })
    }

    /// Вариант для `NS-GGUF` с чтением первых 5 байт (с нулевым добором при коротком буфере).
    pub(crate) fn new_padded(data: &'a [u8]) -> Self {
        let mut d = Self {
            data,
            ptr: 0,
            range: u32::MAX,
            code: 0,
        };
        for _ in 0..5 {
            let b = d.read_byte();
            d.code = (d.code << 8) | (b as u32);
        }
        d
    }

    #[inline(always)]
    fn read_byte(&mut self) -> u8 {
        if self.ptr < self.data.len() {
            let b = self.data[self.ptr];
            self.ptr += 1;
            b
        } else {
            self.ptr = self.ptr.saturating_add(1);
            0
        }
    }

    #[inline(always)]
    pub(crate) fn decode_lower(&mut self, prob: u32) -> bool {
        let bound = (self.range >> 12) * prob;
        let is_lower = self.code < bound;
        let r_hi = self.range - bound;
        let c_hi = self.code.wrapping_sub(bound);
        self.range = if is_lower { bound } else { r_hi };
        self.code = if is_lower { self.code } else { c_hi };
        while self.range < RC_TOP {
            self.range <<= 8;
            self.code = (self.code << 8) | (self.read_byte() as u32);
        }
        is_lower
    }

    #[inline(always)]
    pub(crate) fn decode_bit(&mut self, prob: u16) -> bool {
        self.decode_lower(prob as u32)
    }

    #[inline(always)]
    pub(crate) fn decode_direct(&mut self, nbits: usize) -> usize {
        let mut val = 0usize;
        for _ in 0..nbits {
            self.range >>= 1;
            val <<= 1;
            if self.code >= self.range {
                self.code -= self.range;
                val |= 1;
            }
            while self.range < RC_TOP {
                self.range <<= 8;
                self.code = (self.code << 8) | (self.read_byte() as u32);
            }
        }
        val
    }
}

/// Удобные обёртки для кодеков на базе `DualProb12` с конфигурируемой полярностью нижней ветви:
/// - `ZERO_IS_LOWER = true`: `0` / `false` кодируется в нижнюю часть `[0, bound)` (`NS-Preflate`, `NS-JPEG`, `NS-MP3`, `NS-WAV`).
/// - `ZERO_IS_LOWER = false`: `1` / `true` кодируется в нижнюю часть `[0, bound)` (`NS-GGUF`).
#[inline(always)]
pub(crate) fn enc_dp12<const ZERO_IS_LOWER: bool>(
    rc: &mut RangeEncoder,
    dp: &mut DualProb12,
    bit: bool,
) {
    let is_lower = if ZERO_IS_LOWER { !bit } else { bit };
    rc.encode_lower(dp.prob(), is_lower);
    dp.update_lower(is_lower);
}

#[inline(always)]
pub(crate) fn dec_dp12<const ZERO_IS_LOWER: bool>(
    rc: &mut RangeDecoder,
    dp: &mut DualProb12,
) -> bool {
    let is_lower = rc.decode_lower(dp.prob());
    dp.update_lower(is_lower);
    if ZERO_IS_LOWER {
        !is_lower
    } else {
        is_lower
    }
}

pub(crate) fn write_varint(out: &mut Vec<u8>, mut val: usize) {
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

pub(crate) fn read_varint(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("Неожиданный конец файла при чтении varint".into());
        }
        let b = data[*pos];
        *pos += 1;
        let digit = usize::from(b & 0x7F);
        if digit > usize::MAX >> shift {
            return Err("Слишком большой varint".into());
        }
        val |= digit << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= usize::BITS {
            return Err("Слишком большой varint".into());
        }
    }
}
