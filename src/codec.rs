use crate::bwt::*;
pub(crate) use crate::bwt_ns::*;
#[cfg(test)]
use crate::entropy::{AdapProb, DualProb16 as DualProb, RangeDecoder};
use crate::entropy::{read_varint, write_varint};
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

#[cfg(target_os = "linux")]
pub fn total_system_ram_bytes() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        if kb > 0 {
                            return kb.saturating_mul(1024);
                        }
                    }
                }
            }
        }
    }
    16 * 1024 * 1024 * 1024
}

#[cfg(target_os = "macos")]
pub fn total_system_ram_bytes() -> u64 {
    extern "C" {
        fn sysctl(
            name: *const i32,
            namelen: u32,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const core::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mib: [i32; 2] = [6, 24]; // CTL_HW = 6, HW_MEMSIZE = 24
    let mut mem: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let rc = unsafe {
        sysctl(
            mib.as_ptr(),
            2,
            (&mut mem as *mut u64).cast(),
            &mut len,
            core::ptr::null(),
            0,
        )
    };
    if rc == 0 && mem > 0 {
        mem
    } else {
        16 * 1024 * 1024 * 1024
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
pub fn total_system_ram_bytes() -> u64 {
    16 * 1024 * 1024 * 1024
}

pub const MAGIC_V11: &[u8; 4] = b"NS11";
pub const MAGIC: &[u8; 4] = b"NS12";
pub const MAGIC_FRAMED: &[u8; 4] = b"NS1F";
pub const NUM_CAP: usize = 3;
pub(crate) const CANCEL_CHECK_INTERVAL: usize = 64 * 1024;
#[allow(dead_code)]
const SEG_SIZE_O0: usize = 65_536;
const SEG_SIZE_O1: usize = 131_072;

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
    encode_bwt_ns_v3_wrapped_cap(flags, esc, filtered_len, bwt, primary, anchors, num_rays, false)
}

#[inline]
fn encode_bwt_ns_v3_wrapped_cap(
    flags: u8,
    esc: u8,
    filtered_len: usize,
    bwt: &[u8],
    primary: u32,
    anchors: &[u32],
    num_rays: usize,
    prefer_cap5: bool,
) -> (u8, Vec<u8>) {
    // BWT-NS v4 + AdapProb: mode = 13 (1-Way) или mode = 14 (Multi-Ray 2T/4T)
    let (full_flags, num_cap) = if (flags & 0x38) == 0 {
        if (flags & 2) != 0 {
            ((flags & 0x07) | (6 << 3) | 0xC0, 0usize)
        } else if prefer_cap5 {
            ((flags & 0x07) | 0x40, 5usize)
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

#[inline]
fn sample_part_len(n: usize, is_ultra: bool) -> Option<usize> {
    if is_ultra {
        if n >= LZ_SAMPLE_MIN_BLOCK { Some(LZ_SAMPLE_PART) } else { None }
    } else if n >= LZ_SAMPLE_MIN_BLOCK {
        Some(128 * 1024)
    } else if n >= 512 * 1024 {
        Some(64 * 1024)
    } else {
        None
    }
}

fn build_two_slice_sample(data: &[u8], part: usize, align_mask: usize) -> Vec<u8> {
    let n = data.len();
    let mut sample = Vec::with_capacity(2 * part);
    for k in [1usize, 2] {
        let start = (((n / 3) * k).saturating_sub(part / 2).min(n - part)) & !align_mask;
        sample.extend_from_slice(&data[start..start + part]);
    }
    sample
}

fn bcj_planar_candidate_promising(
    data: &[u8],
    is_arm64: bool,
    lz_level: u8,
    margin_pct: usize,
    allow_inner_par: bool,
) -> bool {
    let is_ultra = lz_level >= 2;
    let Some(part) = sample_part_len(data.len(), is_ultra) else {
        return true;
    };
    if is_cancelled() {
        return false;
    }
    let sample = build_two_slice_sample(data, part, 3);
    let (lz_len, bcj_len) = if allow_inner_par {
        std::thread::scope(|sc| {
            let s_ref = sample.as_slice();
            let h_bcj = sc.spawn(move || {
                if is_arm64 {
                    encode_arm64_bcj_planar_payload(s_ref).len()
                } else {
                    encode_bcj_planar_bwt_ns_payload(s_ref).len()
                }
            });
            let lz_l = encode_lz_dp_payload_level(s_ref, lz_level).len();
            let bcj_l = h_bcj.join().unwrap_or(usize::MAX);
            (lz_l, bcj_l)
        })
    } else {
        let lz_l = encode_lz_dp_payload_level(&sample, lz_level).len();
        if is_cancelled() {
            return false;
        }
        let bcj_l = if is_arm64 {
            encode_arm64_bcj_planar_payload(&sample).len()
        } else {
            encode_bcj_planar_bwt_ns_payload(&sample).len()
        };
        (lz_l, bcj_l)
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

const CM_SAMPLE_LEN: usize = 256 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CmPlan {
    Skip,
    Raw(u8),
    RawAndPref(u8),
    NsText,
    BothRawAndNsText,
}

struct EarlyCmProbe {
    chosen_pref: u8,
    cm_raw_len: usize,
    cm_txt_len: Option<usize>,
    ref_len: usize,
    sample_len: usize,
}

/// Единая 2-срезовая проба 256 КиБ (`1/3` и `2/3` блока) в `Ultra` для крупных блоков (`>= 2 МиБ`).
/// Позволяет:
/// 1) при явном доминировании `NS-CM` (`<= 95%` от лучшего не-CM кандидата) сразу уйти в `NS-CM` без
///    холостых полных проходов `LZ-DP` / `BCJ-Planar` / `BWT-NS`;
/// 2) при явном проигрыше (`> 106%`) не тратить время на повторную пробу в конце;
/// 3) в пограничном случае переиспользовать результат без повторного прогона пробы.
fn run_ultra_early_cm_probe(
    data: &[u8],
    is_bin: bool,
    is_x64: bool,
    is_arm64: bool,
    can_ns_text: bool,
    lz_level: u8,
    allow_inner_par: bool,
) -> Option<EarlyCmProbe> {
    let n = data.len();
    if n < 2 * 1024 * 1024 || is_cancelled() {
        return None;
    }
    let part = CM_SAMPLE_LEN / 2; // 128 KiB × 2 = 256 KiB
    let mut sample = Vec::with_capacity(CM_SAMPLE_LEN);
    for k in [1usize, 2] {
        let start = ((n / 3) * k).saturating_sub(part / 2).min(n - part);
        sample.extend_from_slice(&data[start..start + part]);
    }
    let pref = if is_x64 {
        crate::cm::CM_PREF_X64
    } else if is_arm64 {
        crate::cm::CM_PREF_ARM64
    } else {
        crate::cm::CM_PREF_NONE
    };

    let eval_cm = |s: &[u8]| -> Option<(u8, usize, Option<usize>)> {
        let cm_none = crate::cm::cm_sample_size_pref(s, crate::cm::CM_PREF_NONE, true)?;
        if is_cancelled() {
            return None;
        }
        let (chosen_pref, cm_raw) = if pref != crate::cm::CM_PREF_NONE {
            match crate::cm::cm_sample_size_pref(s, pref, true) {
                Some(pl) if pl < cm_none => (pref, pl),
                _ => (crate::cm::CM_PREF_NONE, cm_none),
            }
        } else {
            (crate::cm::CM_PREF_NONE, cm_none)
        };
        if is_cancelled() {
            return None;
        }
        let cm_txt = if can_ns_text {
            crate::ns_text::encode_ns_text_with_order(s, false).and_then(|enc_s| {
                if is_cancelled() {
                    return None;
                }
                let inner = crate::cm::cm_sample_size_pref(&enc_s.data, crate::cm::CM_PREF_NONE, false)?;
                let dict_est = (enc_s.dict_bytes.len() / 3).saturating_mul(s.len()) / n.max(1);
                Some(inner.saturating_add(dict_est))
            })
        } else {
            None
        };
        Some((chosen_pref, cm_raw, cm_txt))
    };

    let eval_ref = |s: &[u8]| -> Option<usize> {
        if is_cancelled() {
            return None;
        }
        if is_bin {
            let mut best = encode_lz_dp_payload_level(s, lz_level).len();
            if is_cancelled() {
                return None;
            }
            let (filtered, flags, _) = apply_bwt_prefilters(s);
            let (bwt, primary) = bwt_encode(&filtered);
            if is_cancelled() {
                return None;
            }
            let num_cap = if (flags & 0x38) == 0 {
                if (flags & 2) != 0 { 0usize } else { 2usize }
            } else {
                3usize
            };
            let bwt_len = encode_bwt_ns_v32_payload(&bwt, primary, &[], num_cap).len();
            if bwt_len < best {
                best = bwt_len;
            }
            Some(best)
        } else {
            let (filtered, flags, _) = apply_bwt_prefilters(s);
            let (bwt, primary) = bwt_encode(&filtered);
            if is_cancelled() {
                return None;
            }
            let num_cap = if (flags & 0x38) == 0 {
                if (flags & 2) != 0 { 0usize } else { 2usize }
            } else {
                3usize
            };
            let mut best = encode_bwt_ns_v32_payload(&bwt, primary, &[], num_cap).len();
            if (flags & 2) != 0 && (flags & 0x38) == 0 {
                let (bwt0, prim0) = bwt_encode(s);
                if is_cancelled() {
                    return None;
                }
                let r0 = encode_bwt_ns_v32_payload(&bwt0, prim0, &[], 2).len();
                if r0 < best {
                    best = r0;
                }
            }
            if can_ns_text {
                if let Some(enc_s) = crate::ns_text::encode_ns_text_with_order(s, false) {
                    if is_cancelled() {
                        return None;
                    }
                    let (ft, flt, _) = apply_bwt_prefilters(&enc_s.data);
                    let (bt, pt) = bwt_encode(&ft);
                    let ct = if (flt & 0x38) == 0 { if (flt & 2) != 0 { 0 } else { 2 } } else { 3 };
                    let dict_est = (enc_s.dict_bytes.len() / 3).saturating_mul(s.len()) / n.max(1);
                    let nst = encode_bwt_ns_v32_payload(&bt, pt, &[], ct).len().saturating_add(dict_est);
                    if nst < best {
                        best = nst;
                    }
                }
            }
            Some(best)
        }
    };

    let (cm_res, ref_res) = if allow_inner_par {
        std::thread::scope(|sc| {
            let s_ref = sample.as_slice();
            let h_cm = sc.spawn(move || eval_cm(s_ref));
            let r = eval_ref(s_ref);
            let c = h_cm.join().ok().flatten();
            (c, r)
        })
    } else {
        (eval_cm(&sample), eval_ref(&sample))
    };

    let (chosen_pref, cm_raw_len, cm_txt_len) = cm_res?;
    let ref_len = ref_res?;
    Some(EarlyCmProbe {
        chosen_pref,
        cm_raw_len,
        cm_txt_len,
        ref_len,
        sample_len: sample.len(),
    })
}

fn decide_cm_plan_from_probe(
    probe: &EarlyCmProbe,
    n: usize,
    best_len: usize,
    best_mode: u8,
) -> CmPlan {
    let best_cm_len = probe.cm_txt_len.map_or(probe.cm_raw_len, |t| probe.cm_raw_len.min(t));
    let promising = if matches!(best_mode, 4 | 5 | 6) {
        let expected_best = ((best_len as u128) * (probe.sample_len as u128) / (n as u128)) as usize;
        let ref_len = probe.ref_len.min(expected_best.saturating_mul(110) / 100);
        best_cm_len.saturating_mul(100) <= ref_len.saturating_mul(104)
    } else {
        best_cm_len.saturating_mul(100) <= probe.ref_len.saturating_mul(106)
    };
    if !promising {
        return CmPlan::Skip;
    }
    match probe.cm_txt_len {
        Some(txt_len) => {
            if txt_len.saturating_mul(100) < probe.cm_raw_len.saturating_mul(99) {
                CmPlan::NsText
            } else if probe.cm_raw_len.saturating_mul(100) < txt_len.saturating_mul(99) {
                CmPlan::Raw(probe.chosen_pref)
            } else if n <= 4 * 1024 * 1024 {
                CmPlan::BothRawAndNsText
            } else if txt_len <= probe.cm_raw_len {
                CmPlan::NsText
            } else {
                CmPlan::Raw(probe.chosen_pref)
            }
        }
        None => CmPlan::Raw(probe.chosen_pref),
    }
}

/// Быстрая проверка на выборке 256 КиБ, перспективен ли `NS-CM v2` (`mode = 15`,
/// с опциональным BCJ-префильтром или поверх `NS-Text` `mode = 12`) в `Ultra`.
fn cm_candidate_plan(
    data: &[u8],
    best_len: usize,
    best_mode: u8,
    is_x64: bool,
    is_arm64: bool,
    can_ns_text: bool,
    suffix_sort: bool,
) -> CmPlan {
    if best_mode == 16 {
        return CmPlan::Skip;
    }
    if is_cancelled() {
        return CmPlan::Skip;
    }
    let pref = if is_x64 {
        crate::cm::CM_PREF_X64
    } else if is_arm64 {
        crate::cm::CM_PREF_ARM64
    } else {
        crate::cm::CM_PREF_NONE
    };
    let n = data.len();
    if n <= 512 * 1024 {
        return if can_ns_text {
            CmPlan::BothRawAndNsText
        } else if pref != crate::cm::CM_PREF_NONE {
            CmPlan::RawAndPref(pref)
        } else {
            CmPlan::Raw(crate::cm::CM_PREF_NONE)
        };
    }

    let start = (n - CM_SAMPLE_LEN) / 2;
    let sample = &data[start..start + CM_SAMPLE_LEN];
    let Some(cm_none_len) = crate::cm::cm_sample_size_pref(sample, crate::cm::CM_PREF_NONE, true) else {
        return CmPlan::Skip;
    };
    if is_cancelled() {
        return CmPlan::Skip;
    }
    let (chosen_pref, cm_raw_len) = if pref != crate::cm::CM_PREF_NONE {
        match crate::cm::cm_sample_size_pref(sample, pref, true) {
            Some(pl) if pl < cm_none_len => (pref, pl),
            _ => (crate::cm::CM_PREF_NONE, cm_none_len),
        }
    } else {
        (crate::cm::CM_PREF_NONE, cm_none_len)
    };
    if is_cancelled() {
        return CmPlan::Skip;
    }

    let cm_txt_len = if can_ns_text {
        crate::ns_text::encode_ns_text_with_order(sample, suffix_sort).and_then(|enc_s| {
            if is_cancelled() {
                return None;
            }
            let inner = crate::cm::cm_sample_size_pref(&enc_s.data, crate::cm::CM_PREF_NONE, false)?;
            let dict_est = (enc_s.dict_bytes.len() / 3).saturating_mul(sample.len()) / n.max(1);
            Some(inner.saturating_add(dict_est))
        })
    } else {
        None
    };
    if is_cancelled() {
        return CmPlan::Skip;
    }

    let best_cm_len = cm_txt_len.map_or(cm_raw_len, |t| cm_raw_len.min(t));
    let (filtered, flags, _) = apply_bwt_prefilters(sample);
    let (bwt, primary) = bwt_encode(&filtered);
    if is_cancelled() {
        return CmPlan::Skip;
    }
    let num_cap = if (flags & 0x38) == 0 {
        if (flags & 2) != 0 { 0usize } else { 2usize }
    } else {
        3usize
    };
    let bwt_len = encode_bwt_ns_v32_payload(&bwt, primary, &[], num_cap).len();

    let promising = if matches!(best_mode, 4 | 5 | 6) {
        let expected_best = ((best_len as u128) * (sample.len() as u128) / (n as u128)) as usize;
        let ref_len = bwt_len.min(expected_best.saturating_mul(110) / 100);
        best_cm_len.saturating_mul(100) <= ref_len.saturating_mul(104)
    } else {
        best_cm_len.saturating_mul(100) <= bwt_len.saturating_mul(106)
    };
    if !promising {
        return CmPlan::Skip;
    }

    match cm_txt_len {
        Some(txt_len) => {
            if txt_len.saturating_mul(100) < cm_raw_len.saturating_mul(99) {
                CmPlan::NsText
            } else if cm_raw_len.saturating_mul(100) < txt_len.saturating_mul(99) {
                CmPlan::Raw(chosen_pref)
            } else if n <= 4 * 1024 * 1024 {
                CmPlan::BothRawAndNsText
            } else if txt_len <= cm_raw_len {
                CmPlan::NsText
            } else {
                CmPlan::Raw(chosen_pref)
            }
        }
        None => CmPlan::Raw(chosen_pref),
    }
}

const LZ_SAMPLE_MIN_BLOCK: usize = 2 * 1024 * 1024;
const LZ_SAMPLE_PART: usize = 256 * 1024;
const LZ_SAMPLE_MARGIN_AUTO_PCT: usize = 107;
const LZ_SAMPLE_MARGIN_ULTRA_PCT: usize = 112;
const LZ_SAMPLE_MARGIN_ULTRA_NSTEXT_PCT: usize = 108;

fn lz_dp_candidate_promising(
    data: &[u8],
    lz_level: u8,
    margin_pct: usize,
    check_ns_text: bool,
    cached_sample_ns: Option<(usize, usize)>,
) -> bool {
    let is_ultra = lz_level >= 2;
    let Some(part) = sample_part_len(data.len(), is_ultra) else {
        return true;
    };
    if is_cancelled() {
        return false;
    }
    let sample = build_two_slice_sample(data, part, 0);
    let ns_len = if let Some((c_part, c_len)) = cached_sample_ns.filter(|&(cp, _)| cp == part) {
        let _ = c_part;
        c_len
    } else {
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
        let mut best_ns = encode_bwt_ns_v32_payload(&bwt, primary, &[], num_cap).len();
        if (flags & 2) != 0 && (flags & 0x38) == 0 {
            let (bwt0, prim0) = bwt_encode(&sample);
            if is_cancelled() {
                return false;
            }
            let ns0 = encode_bwt_ns_v32_payload(&bwt0, prim0, &[], 2).len();
            if ns0 < best_ns {
                best_ns = ns0;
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
                if nst < best_ns {
                    best_ns = nst;
                }
            }
        }
        best_ns
    };
    if is_cancelled() {
        return false;
    }
    let lz_len = encode_lz_dp_payload_level(&sample, lz_level).len();
    if is_cancelled() {
        return false;
    }
    lz_len.saturating_mul(100) <= ns_len.saturating_mul(margin_pct)
}

/// Результат быстрой оценки NS-Text на 2-срезовой выборке:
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
    prefer_cap5: bool,
    /// Кэшированный лучший размер BWT-NS / NS-Text на выборке `(part, bytes)` для повторного использования в `lz_dp_candidate_promising`.
    sample_ns_len: Option<(usize, usize)>,
}

fn ns_text_sample_decision(data: &[u8], is_ultra: bool, allow_inner_par: bool) -> NsTextPlan {
    let skip = NsTextPlan {
        decision: NsTextDecision::Skip,
        try_pre_lzp: true,
        try_no_pre_lzp: true,
        suffix_sort: false,
        prefer_cap5: false,
        sample_ns_len: None,
    };
    if !crate::ns_text::is_text_dict_candidate(data) {
        return skip;
    }
    let Some(part) = sample_part_len(data.len(), is_ultra) else {
        return NsTextPlan {
            decision: NsTextDecision::TryBoth,
            try_pre_lzp: true,
            try_no_pre_lzp: true,
            suffix_sort: false,
            prefer_cap5: false,
            sample_ns_len: None,
        };
    };
    if is_cancelled() {
        return skip;
    }
    let sample = build_two_slice_sample(data, part, 0);

    // Оцениваем порядок Tier-2 (префиксный vs суффиксный) и сырой BWT-NS на выборке (параллельно при allow_inner_par).
    // Для сравнения двух порядков смотрим на чистый BWT-NS поток без dict_est; проверку cap5 делаем только для победителя.
    let eval_enc_order = |s: &[u8], suf: bool| -> Option<(usize, usize, bool, bool, Vec<u8>, u32, bool)> {
        let enc = crate::ns_text::encode_ns_text_with_order(s, suf)?;
        if is_cancelled() {
            return None;
        }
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
                Some((best_bwt + dict_est, best_bwt, close || bwt_lzp <= bwt_raw, close || bwt_raw < bwt_lzp, bwt_t0, prim_t0, true))
            } else if bwt_raw <= bwt_lzp {
                Some((bwt_raw + dict_est, bwt_raw, false, true, bwt_t0, prim_t0, true))
            } else {
                Some((bwt_lzp + dict_est, bwt_lzp, true, false, bwt_t0, prim_t0, false))
            }
        } else {
            Some((bwt_lzp + dict_est, bwt_lzp, true, false, bwt_t, prim_t, cap_t == 2))
        }
    };

    let eval_raw = |s: &[u8]| -> usize {
        if is_cancelled() {
            return usize::MAX;
        }
        let (filt_r, flags_r, _) = apply_bwt_prefilters(s);
        let (bwt_r, prim_r) = bwt_encode(&filt_r);
        let cap_r = if (flags_r & 0x38) == 0 { if (flags_r & 2) != 0 { 0 } else { 2 } } else { 3 };
        let mut raw_l = encode_bwt_ns_v32_payload(&bwt_r, prim_r, &[], cap_r).len();
        if (flags_r & 2) != 0 && (flags_r & 0x38) == 0 {
            let (bwt0, prim0) = bwt_encode(s);
            let r0 = encode_bwt_ns_v32_payload(&bwt0, prim0, &[], 2).len();
            if r0 < raw_l {
                raw_l = r0;
            }
        }
        raw_l
    };

    let (alpha_res, suf_res, raw_len) = if allow_inner_par {
        std::thread::scope(|sc| {
            let s_ref = sample.as_slice();
            let h_suf = sc.spawn(move || eval_enc_order(s_ref, true));
            let h_raw = sc.spawn(move || eval_raw(s_ref));
            let a = eval_enc_order(s_ref, false);
            let s = h_suf.join().ok().flatten();
            let r = h_raw.join().unwrap_or(usize::MAX);
            (a, s, r)
        })
    } else {
        let a = eval_enc_order(&sample, false);
        if a.is_none() || is_cancelled() {
            return skip;
        }
        let s = eval_enc_order(&sample, true);
        let r = eval_raw(&sample);
        (a, s, r)
    };

    let Some(a_tuple) = alpha_res else {
        return skip;
    };
    if is_cancelled() {
        return skip;
    }
    let (text_best, win_bwt_sz, try_pre_lzp, try_no_pre_lzp, suffix_sort, win_bwt, win_prim, can_cap5) =
        if let Some(s_tuple) = suf_res {
            if s_tuple.1 < a_tuple.1 {
                (s_tuple.0, s_tuple.1, s_tuple.2, s_tuple.3, true, s_tuple.4, s_tuple.5, s_tuple.6)
            } else {
                (a_tuple.0, a_tuple.1, a_tuple.2, a_tuple.3, false, a_tuple.4, a_tuple.5, a_tuple.6)
            }
        } else {
            (a_tuple.0, a_tuple.1, a_tuple.2, a_tuple.3, false, a_tuple.4, a_tuple.5, a_tuple.6)
        };

    let prefer_cap5 = can_cap5
        && !is_cancelled()
        && encode_bwt_ns_v32_payload(&win_bwt, win_prim, &[], 5).len() < win_bwt_sz;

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
    let best_sample_ns = raw_len.min(text_best);
    NsTextPlan {
        decision,
        try_pre_lzp,
        try_no_pre_lzp,
        suffix_sort,
        prefer_cap5,
        sample_ns_len: if best_sample_ns < usize::MAX { Some((part, best_sample_ns)) } else { None },
    }
}

fn wrap_ns_text_dict(dict_bytes: &[u8]) -> Vec<u8> {
    let (dbwt, dprim) = bwt_encode(dict_bytes);
    let dp = wrap_filtered_payload((6 << 3) | 0x40, 0, dict_bytes.len(), &encode_bwt_ns_v32_payload(&dbwt, dprim, &[], 2));
    if dp.len() < dict_bytes.len() {
        wrap_block(dict_bytes.len(), 10, &dp)
    } else {
        wrap_block(dict_bytes.len(), 0, dict_bytes)
    }
}

fn encode_ns_text_cm_payload(data: &[u8], suffix_sort: bool, parallel: bool) -> Option<Vec<u8>> {
    let enc = crate::ns_text::encode_ns_text_with_order(data, suffix_sort)?;
    if is_cancelled() {
        return None;
    }
    let p_cm = crate::cm::encode_cm_payload_pref_par(&enc.data, crate::cm::CM_PREF_NONE, false, parallel)?;
    let inner_block = wrap_block(enc.data.len(), 15, &p_cm);
    let dict_block = wrap_ns_text_dict(&enc.dict_bytes);
    let mut payload = Vec::with_capacity(dict_block.len() + inner_block.len());
    payload.extend_from_slice(&dict_block);
    payload.extend_from_slice(&inner_block);
    Some(payload)
}

fn encode_ns_text_bwt_payload(data: &[u8], num_rays: usize, plan: NsTextPlan) -> Option<Vec<u8>> {
    let enc = crate::ns_text::encode_ns_text_with_order(data, plan.suffix_sort)?;
    if is_cancelled() {
        return None;
    }
    let use_cap5 = matches!(enc.dict_bytes.first().copied(), Some(2 | 3)) && plan.prefer_cap5;
    let (mut inner_mode, mut inner_p) = if plan.try_pre_lzp {
        let (filtered, flags, esc) = apply_bwt_prefilters(&enc.data);
        let (bwt, primary, anchors) = bwt_encode_anchors(&filtered);
        let (mut m, mut p) =
            encode_bwt_ns_v3_wrapped_cap(flags, esc, filtered.len(), &bwt, primary, &anchors, num_rays, use_cap5);
        if plan.try_no_pre_lzp && (flags & 2) != 0 && (flags & 0x38) == 0 && filtered.len() * 100 >= enc.data.len() * 20 {
            let (bwt0, prim0, anc0) = bwt_encode_anchors(&enc.data);
            let (m0, p0) = encode_bwt_ns_v3_wrapped_cap(0, 0, enc.data.len(), &bwt0, prim0, &anc0, num_rays, use_cap5);
            if p0.len() < p.len() {
                m = m0;
                p = p0;
            }
        }
        (m, p)
    } else {
        let (bwt0, prim0, anc0) = bwt_encode_anchors(&enc.data);
        encode_bwt_ns_v3_wrapped_cap(0, 0, enc.data.len(), &bwt0, prim0, &anc0, num_rays, use_cap5)
    };
    let _ = (&mut inner_mode, &mut inner_p);
    let inner_block = wrap_block(enc.data.len(), inner_mode, &inner_p);
    // Сжимаем сам словарь (15–20 КБ -> ~6–7 КБ, экономит ~35–40 КБ на enwik8 за <3 мс)
    let dict_block = wrap_ns_text_dict(&enc.dict_bytes);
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

/// Выбор лучшего 2D-кодека (`NS-Img2D v2` 2D-контекстный Range Coder или `v1` BWT-NS),
/// предиктора (`ADAP`/`AVG`/`MED`/`W`) и ширины `width` для 16-битного изображения
/// по 3 равномерным срезам кадра (`1/4`, `1/2`, `3/4`).
fn choose_img16_2d_plan(data: &[u8]) -> Option<(Img16Candidate, Option<Img16Candidate>)> {
    let cands = detect_img16_2d_candidates(data);
    if cands.is_empty() || is_cancelled() {
        return None;
    }
    let n = data.len();
    let mut slices: Vec<&[u8]> = Vec::with_capacity(3);
    if n >= 524_288 {
        let sl = 131_072usize; // 64K пикселей >= 32 строки даже при w = 2048
        for frac in [1usize, 2, 3] {
            let off = ((n * frac / 4).saturating_sub(sl / 2).min(n - sl)) & !1;
            slices.push(&data[off..off + sl]);
        }
    } else if n >= 262_144 {
        let sl = 65_536usize;
        for frac in [1usize, 2, 3] {
            let off = ((n * frac / 4).saturating_sub(sl / 2).min(n - sl)) & !1;
            slices.push(&data[off..off + sl]);
        }
    } else {
        let sl = n.min(131_072) & !1;
        let off = ((n - sl) / 2) & !1;
        slices.push(&data[off..off + sl]);
    }

    let score_cand = |cand: Img16Candidate| -> Option<usize> {
        let mut total_sz = 0usize;
        for &sample in &slices {
            if is_cancelled() {
                return None;
            }
            if cand.is_v2 {
                let p = crate::ns_img2d::encode_img16_v2_payload(
                    sample,
                    cand.is_be,
                    cand.predictor,
                    cand.width,
                    cand.phase_shift,
                )?;
                total_sz += p.len();
            } else {
                let enc = img16_2d_planar_encode(sample, cand.is_be, cand.predictor, cand.width);
                let (bwt, primary) = bwt_encode(&enc);
                if is_cancelled() {
                    return None;
                }
                total_sz += encode_bwt_ns_v32_payload(&bwt, primary, &[], 2).len();
            }
        }
        Some(total_sz)
    };

    // 1. Быстро оцениваем все v2-кандидаты (10–15 мс каждый) и находим лучшую ширину
    let mut scored: Vec<(usize, Img16Candidate)> = Vec::with_capacity(cands.len());
    for &cand in &cands {
        if cand.is_v2 {
            let sz = score_cand(cand)?;
            scored.push((sz, cand));
        }
    }
    scored.sort_by_key(|&(sz, _)| sz);
    let best_v2_width = scored.first().map(|&(_, c)| c.width).unwrap_or(1);

    // 2. Оцениваем v1 (BWT-NS) только для лучшей ширины (и 1D W) как страховку от регрессий на таблицах
    for &cand in &cands {
        if !cand.is_v2 && (cand.width == best_v2_width || cand.width == 1) {
            let sz = score_cand(cand)?;
            scored.push((sz, cand));
        }
    }
    if scored.is_empty() {
        return None;
    }
    scored.sort_by_key(|&(sz, _)| sz);
    let (best_sz, best_cand) = scored[0];
    let runner_up = if scored.len() >= 2
        && n <= 16 * 1024 * 1024
        && scored[1].0.saturating_mul(1000) <= best_sz.saturating_mul(1025)
    {
        Some(scored[1].1)
    } else {
        None
    };
    Some((best_cand, runner_up))
}

/// Кодирует блок 16-битного изображения (`mode = 16`, `NS-Img2D` v1 или v2):
/// - v1 (`flags & 0x08 == 0`): `[flags: u8] [width: u16 LE] [вложенный BWT-NS блок]`.
/// - v2 (`flags & 0x08 != 0`): `[flags: u8] [width: u16 LE] [opt phase/tail] [2D RangeCoder]`.
fn encode_img16_2d_payload(data: &[u8], cand: Img16Candidate, num_rays: usize) -> Option<Vec<u8>> {
    if is_cancelled() {
        return None;
    }
    if cand.is_v2 {
        return crate::ns_img2d::encode_img16_v2_payload(
            data,
            cand.is_be,
            cand.predictor,
            cand.width,
            cand.phase_shift,
        );
    }
    let transformed = img16_2d_planar_encode(data, cand.is_be, cand.predictor, cand.width);
    let (bwt, primary, anchors) = bwt_encode_anchors(&transformed);
    if is_cancelled() {
        return None;
    }
    let (inner_mode, inner_p) =
        encode_bwt_ns_v3_wrapped(0, 0, transformed.len(), &bwt, primary, &anchors, num_rays);
    let inner_block = wrap_block(transformed.len(), inner_mode, &inner_p);

    let flags: u8 = (if cand.is_be { 1 } else { 0 }) | ((cand.predictor & 3) << 1);
    let mut payload = Vec::with_capacity(3 + inner_block.len());
    payload.push(flags);
    payload.extend_from_slice(&cand.width.to_le_bytes());
    payload.extend_from_slice(&inner_block);
    Some(payload)
}

fn decompress_block_img16_2d(data: &[u8], pos: &mut usize, orig_n: usize) -> Result<Vec<u8>, String> {
    if *pos + 3 > data.len() {
        return Err("Повреждённый заголовок NS-Img2D".into());
    }
    let flags = data[*pos];
    let width = u16::from_le_bytes([data[*pos + 1], data[*pos + 2]]);
    *pos += 3;
    if (flags & crate::ns_img2d::IMG16_V2_FLAG) != 0 {
        return crate::ns_img2d::decode_img16_v2_payload(flags, width, data, pos, orig_n);
    }
    if (flags & !0x07) != 0 {
        return Err(format!("Неизвестные флаги NS-Img2D: 0x{:02x}", flags));
    }
    let is_be = (flags & 1) != 0;
    let predictor = (flags >> 1) & 3;
    if predictor > IMG16_PRED_W {
        return Err(format!("Неизвестный предиктор NS-Img2D: {}", predictor));
    }
    if width == 0 || width > 8192 {
        return Err(format!("Некорректная ширина NS-Img2D: {}", width));
    }
    if *pos + 9 > data.len() {
        return Err("Повреждённый вложенный заголовок NS-Img2D".into());
    }
    let inner_mode = data[*pos + 8];
    if inner_mode == 16 || inner_mode == 12 {
        return Err("Рекурсивный блок NS-Img2D запрещён".into());
    }
    let transformed = decompress_block(data, pos)?;
    if transformed.len() != orig_n {
        return Err(format!(
            "Несовпадение длины NS-Img2D: ожидалось {}, получено {}",
            orig_n,
            transformed.len()
        ));
    }
    Ok(img16_2d_planar_decode(&transformed, is_be, predictor, width))
}

fn compress_block_mode(
    data: &[u8],
    mode: CompressMode,
    has_precomp: bool,
    num_rays: usize,
    allow_inner_par: bool,
) -> Vec<u8> {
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
            let is_arch = is_x64 || is_arm64;
            let is_pdf = n >= 8 && data[..n.min(64)].windows(5).any(|w| w == b"%PDF-");
            let is_f32 = is_bin && !is_arch && is_float32_block(data);
            let img16_plan = if is_bin && !is_arch && !is_f32 {
                choose_img16_2d_plan(data)
            } else {
                None
            };
            let ns_text_eligible = !is_bin && crate::ns_text::is_text_dict_candidate(data);

            // В Ultra на крупных блоках (>= 2 МиБ) делаем единую быструю 2-срезовую пробу 256 КиБ ДО тяжёлых
            // полных проходов LZ-DP / BCJ-Planar / BWT-NS: если NS-CM уверенно доминирует (<= 95% от эталона),
            // сразу кодируем в NS-CM v2 (в 2 полосы параллельно на >= 8 МиБ), экономя десятки секунд!
            let early_cm_probe = if mode == CompressMode::Ultra
                && n >= 2 * 1024 * 1024
                && gguf_cand.is_none()
                && img16_plan.is_none()
            {
                run_ultra_early_cm_probe(data, is_bin, is_x64, is_arm64, ns_text_eligible, lz_level, allow_inner_par)
            } else {
                None
            };
            if let Some(ref probe) = early_cm_probe {
                let best_cm_sample = probe.cm_txt_len.map_or(probe.cm_raw_len, |t| probe.cm_raw_len.min(t));
                let early_cm_pct = if n <= 16 * 1024 * 1024 { 90 } else { 95 };
                if best_cm_sample * 100 >= probe.sample_len * 5
                    && best_cm_sample * 100 <= probe.sample_len * 92
                    && best_cm_sample.saturating_mul(100) <= probe.ref_len.saturating_mul(early_cm_pct)
                {
                    let use_nstext = probe
                        .cm_txt_len
                        .map_or(false, |t| t <= probe.cm_raw_len);
                    let cm_fast_res = if use_nstext {
                        encode_ns_text_cm_payload(data, false, allow_inner_par).map(|p| (12u8, p))
                    } else {
                        crate::cm::encode_cm_payload_pref_par(data, probe.chosen_pref, true, allow_inner_par)
                            .map(|p| (15u8, p))
                    };
                    if let Some((cm_mode, cm_buf)) = cm_fast_res {
                        if cm_buf.len() < n {
                            return wrap_block(n, cm_mode, &cm_buf);
                        }
                    }
                    if is_cancelled() {
                        return Vec::new();
                    }
                }
            }

            // На бинарных блоках (exe/dll/pdb/таблицы) запускаем LZ-DualProb (Normal: cl=48; Ultra: cl=96 + head8 + Rep0-мостики)
            // и при необходимости BCJ-Planar — на свободных ядрах выполняем обе ветки параллельно!
            let bcj_margin = if mode == CompressMode::Ultra {
                BCJ_SAMPLE_MARGIN_ULTRA_PCT
            } else {
                BCJ_SAMPLE_MARGIN_AUTO_PCT
            };
            let run_bcj_x64 = is_x64 && bcj_planar_candidate_promising(data, false, lz_level, bcj_margin, allow_inner_par);
            let run_bcj_arm = !run_bcj_x64 && is_arm64 && bcj_planar_candidate_promising(data, true, lz_level, bcj_margin, allow_inner_par);
            let (p_lz_dp, p_bcj_ns) = if is_bin && (run_bcj_x64 || run_bcj_arm) && allow_inner_par {
                std::thread::scope(|sc| {
                    let h_bcj = sc.spawn(move || {
                        if run_bcj_x64 {
                            Some((5u8, encode_bcj_planar_bwt_ns_payload(data)))
                        } else {
                            Some((6u8, encode_arm64_bcj_planar_payload(data)))
                        }
                    });
                    let p_lz = Some(encode_lz_dp_payload_level(data, lz_level));
                    let p_bcj = h_bcj.join().ok().flatten();
                    (p_lz, p_bcj)
                })
            } else {
                let p_lz = if is_bin {
                    Some(encode_lz_dp_payload_level(data, lz_level))
                } else {
                    None
                };
                let p_bcj = if run_bcj_x64 {
                    Some((5u8, encode_bcj_planar_bwt_ns_payload(data)))
                } else if run_bcj_arm {
                    Some((6u8, encode_arm64_bcj_planar_payload(data)))
                } else {
                    None
                };
                (p_lz, p_bcj)
            };

            // На обычных бинарных блоках (> 512 КБ) без x64/ARM64/Precomp/PDF/Float32/Byte-Shuffle сразу берём LZ-DualProb без траты времени на BWT!
            let run_bwt = !is_bin
                || (n <= 524_288 && !is_arch)
                || (has_precomp && !is_arch)
                || (is_pdf && !is_arch)
                || (!is_arch
                    && (is_f32
                        || img16_plan.is_some()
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

            let mut ns_text_suffix_sort = false;
            if run_bwt && best_mode != 9 {
                let p_lzp = encode_lzp_payload(data);
                if p_lzp.len() < best_len {
                    best_mode = 2;
                    best_len = p_lzp.len();
                    best_owned = Some(p_lzp);
                }

                // NS-Text (mode = 12): обратимый словарный префильтр для натурального текста/XML перед BWT
                let ns_text_plan = if !is_bin {
                    ns_text_sample_decision(data, mode == CompressMode::Ultra, allow_inner_par)
                } else {
                    NsTextPlan { decision: NsTextDecision::Skip, try_pre_lzp: true, try_no_pre_lzp: true, suffix_sort: false, prefer_cap5: false, sample_ns_len: None }
                };
                ns_text_suffix_sort = ns_text_plan.suffix_sort;
                if ns_text_plan.decision != NsTextDecision::Skip {
                    if let Some(p_txt) = encode_ns_text_bwt_payload(data, num_rays, ns_text_plan) {
                        if p_txt.len() < best_len {
                            best_mode = 12;
                            best_len = p_txt.len();
                            best_owned = Some(p_txt);
                        }
                    }
                }

                // NS-Img2D (mode = 16): v2 2D-контекстный кодер (ADAP/AVG/MED) или v1 BWT-NS fallback
                let mut skip_regular_bwt = false;
                if let Some((img_primary, img_alt)) = img16_plan {
                    let is_2d_pred = |c: Img16Candidate| -> bool {
                        if c.is_v2 {
                            c.predictor != crate::ns_img2d::IMG16_V2_PRED_W
                        } else {
                            c.predictor != IMG16_PRED_W
                        }
                    };
                    let results: Vec<(Img16Candidate, Option<Vec<u8>>)> = match (img_alt, allow_inner_par) {
                        (Some(alt), true) => {
                            let par_rays = (num_rays / 2).max(1);
                            std::thread::scope(|sc| {
                                let h_alt = sc.spawn(move || encode_img16_2d_payload(data, alt, par_rays));
                                let r_prim = encode_img16_2d_payload(data, img_primary, par_rays);
                                let r_alt = h_alt.join().unwrap_or(None);
                                vec![(img_primary, r_prim), (alt, r_alt)]
                            })
                        }
                        _ => [Some(img_primary), img_alt]
                            .into_iter()
                            .flatten()
                            .map(|c| (c, encode_img16_2d_payload(data, c, num_rays)))
                            .collect(),
                    };
                    for (img_cand, p_opt) in results {
                        if let Some(p_img) = p_opt {
                            if p_img.len() < best_len {
                                best_mode = 16;
                                best_len = p_img.len();
                                best_owned = Some(p_img);
                                if is_2d_pred(img_cand) {
                                    skip_regular_bwt = true;
                                }
                            }
                        }
                    }
                }

                // Префильтры (x86-64 / Byte-Shuffle + Pre-LZP(12)) + SA-IS BWT + BWT-NS v4 (AdapProb + Anchors)
                let allow_prefer_only_skip = mode != CompressMode::Ultra || n > 16 * 1024 * 1024;
                if !skip_regular_bwt
                    && (!allow_prefer_only_skip || ns_text_plan.decision != NsTextDecision::PreferOnly || best_mode != 12)
                {
                    let (filtered, flags, esc) = apply_bwt_prefilters(data);
                    let also_no_pre_lzp = (flags & 2) != 0
                        && (flags & 0x38) == 0
                        && (n <= 262_144
                            || ((mode == CompressMode::Ultra || n <= 20 * 1024 * 1024)
                                && filtered.len() * 100 >= n * 15)
                            || (n > 20 * 1024 * 1024
                                && filtered.len() * 100 >= n * 15
                                && no_pre_lzp_promising(data)));

                    let (ns_mode, p_ns) = if also_no_pre_lzp && allow_inner_par {
                        let raw_flags = flags & 5;
                        let par_rays = (num_rays / 2).max(1);
                        std::thread::scope(|sc| {
                            let filt_ref = filtered.as_slice();
                            let h_raw = sc.spawn(move || {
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
                                encode_bwt_ns_v3_wrapped(raw_flags, 0, base_buf.len(), &bwt0, prim0, &anc0, par_rays)
                            });
                            let (bwt, primary, anchors) = bwt_encode_anchors(filt_ref);
                            let (m1, p1) = encode_bwt_ns_v3_wrapped(flags, esc, filt_ref.len(), &bwt, primary, &anchors, par_rays);
                            let (m0, p0) = h_raw.join().unwrap();
                            if p0.len() < p1.len() { (m0, p0) } else { (m1, p1) }
                        })
                    } else {
                        let (bwt, primary, anchors) = bwt_encode_anchors(&filtered);
                        let (mut m, mut p) = encode_bwt_ns_v3_wrapped(flags, esc, filtered.len(), &bwt, primary, &anchors, num_rays);
                        if also_no_pre_lzp {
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
                            if p_ns0.len() < p.len() {
                                m = m_ns0;
                                p = p_ns0;
                            }
                        }
                        (m, p)
                    };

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
                    && lz_dp_candidate_promising(data, lz_level, lz_margin, best_mode == 12, ns_text_plan.sample_ns_len)
                {
                    let p_lz = encode_lz_dp_payload_level(data, lz_level);
                    if p_lz.len() < best_len {
                        best_mode = 4;
                        best_len = p_lz.len();
                        best_owned = Some(p_lz);
                    }
                }
            }

            // NS-CM v2 (mode = 15, с опциональным BCJ-префильтром или поверх NS-Text mode = 12):
            // переиспользуем early_cm_probe (без повторного прогона пробы!) или делаем пробу для < 2 МиБ.
            if mode == CompressMode::Ultra
                && n >= 4096
                && best_len * 100 >= n * 5
                && best_len * 100 <= n * 92
            {
                let cm_plan = if let Some(ref probe) = early_cm_probe {
                    decide_cm_plan_from_probe(probe, n, best_len, best_mode)
                } else {
                    cm_candidate_plan(
                        data,
                        best_len,
                        best_mode,
                        is_x64,
                        is_arm64,
                        ns_text_eligible,
                        ns_text_suffix_sort,
                    )
                };
                match cm_plan {
                    CmPlan::Skip => {}
                    CmPlan::Raw(pref) => {
                        if let Some(p_cm) = crate::cm::encode_cm_payload_pref_par(data, pref, true, allow_inner_par) {
                            if p_cm.len() < best_len {
                                best_mode = 15;
                                best_len = p_cm.len();
                                best_owned = Some(p_cm);
                            }
                        }
                    }
                    CmPlan::RawAndPref(pref) => {
                        let (r_pref, r_none) = if allow_inner_par {
                            std::thread::scope(|sc| {
                                let h = sc.spawn(move || {
                                    crate::cm::encode_cm_payload_pref_par(data, pref, true, false)
                                });
                                let none = crate::cm::encode_cm_payload_pref_par(data, crate::cm::CM_PREF_NONE, true, false);
                                (h.join().ok().flatten(), none)
                            })
                        } else {
                            (
                                crate::cm::encode_cm_payload_pref_par(data, pref, true, false),
                                crate::cm::encode_cm_payload_pref_par(data, crate::cm::CM_PREF_NONE, true, false),
                            )
                        };
                        for cand in [r_pref, r_none].into_iter().flatten() {
                            if cand.len() < best_len {
                                best_mode = 15;
                                best_len = cand.len();
                                best_owned = Some(cand);
                            }
                        }
                    }
                    CmPlan::NsText => {
                        if let Some(p_txt_cm) = encode_ns_text_cm_payload(data, false, allow_inner_par) {
                            if p_txt_cm.len() < best_len {
                                best_mode = 12;
                                best_len = p_txt_cm.len();
                                best_owned = Some(p_txt_cm);
                            }
                        }
                    }
                    CmPlan::BothRawAndNsText => {
                        let (r_txt, r_raw) = if allow_inner_par {
                            std::thread::scope(|sc| {
                                let h = sc.spawn(move || encode_ns_text_cm_payload(data, false, false));
                                let raw = crate::cm::encode_cm_payload_pref_par(data, crate::cm::CM_PREF_NONE, true, false);
                                (h.join().ok().flatten(), raw)
                            })
                        } else {
                            (
                                encode_ns_text_cm_payload(data, false, false),
                                crate::cm::encode_cm_payload_pref_par(data, crate::cm::CM_PREF_NONE, true, false),
                            )
                        };
                        if let Some(p_txt_cm) = r_txt {
                            if p_txt_cm.len() < best_len {
                                best_mode = 12;
                                best_len = p_txt_cm.len();
                                best_owned = Some(p_txt_cm);
                            }
                        }
                        if let Some(p_cm) = r_raw {
                            if p_cm.len() < best_len {
                                best_mode = 15;
                                best_len = p_cm.len();
                                best_owned = Some(p_cm);
                            }
                        }
                    }
                }
            }
            let _ = best_len;

            match best_owned {
                Some(ref buf) => wrap_block(n, best_mode, buf),
                None => wrap_block(n, 0, data),
            }
        }
    }
}

pub(crate) fn undo_bwt_prefilters(mut buf: Vec<u8>, flags: u8, esc: u8, orig_n: usize) -> Result<Vec<u8>, String> {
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
        15 => crate::cm::decode_cm_payload(payload, &mut inner_pos, n)?,
        16 => decompress_block_img16_2d(payload, &mut inner_pos, n)?,
        1 => decompress_block_bwt_ns_v1(payload, &mut inner_pos, n)?,
        _ => return Err(format!("Неизвестный режим блока: {}", mode)),
    };
    if inner_pos != payload.len() {
        return Err(format!("Лишние байты в хвосте блока (mode={})", mode));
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
                          variant_mode: CompressMode,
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
        let rays_per_block = if variant_mode == CompressMode::Ultra && total_bytes > 16 * 1024 * 1024 {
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
            let b = compress_block_mode(c, variant_mode, block_has_precomp(b_start, c.len()), rays_per_block, max_threads >= 2);
            if is_cancelled() {
                return finish(Vec::new(), stats, false);
            }
            progress_cb(1, 1, c.len(), total_bytes);
            blocks.push(b);
        } else {
            let ram_gb = total_system_ram_bytes() / (1024 * 1024 * 1024);
            let ram_worker_cap = if eff_block_size >= 16 * 1024 * 1024 {
                if ram_gb <= 4 {
                    1
                } else if ram_gb <= 8 {
                    2
                } else if ram_gb < 12 {
                    4
                } else if ram_gb < 20 {
                    8
                } else {
                    max_threads
                }
            } else if ram_gb <= 4 {
                max_threads.min(2)
            } else {
                max_threads
            };
            let workers = max_threads.min(ram_worker_cap).min(total_blocks).max(1);
            let inner_par_per_block = workers < max_threads;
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
                            let res = compress_block_mode(
                                c,
                                variant_mode,
                                block_has_precomp_ref(b_start, c.len()),
                                r,
                                inner_par_per_block,
                            );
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
                1 | 3 | 5 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 15 | 16 => stats.bwt_ns += 1,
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

    // В Ultra на крупных потоках (>= 16 МиБ) не гоняем тяжёлый NS-CM v3 2–3 раза подряд ради выбора
    // между lrm_xor / lrm_exact / plain: сначала дёшево выбираем лучший вариант LRM через Fast,
    // а затем делаем один-единственный полный проход Ultra на победителе!
    let best = if mode == CompressMode::Ultra
        && (has_xor || possible_plain)
        && after_precomp.len() >= 16 * 1024 * 1024
    {
        let noop_progress = |_: usize, _: usize, _: usize, _: usize| {};
        let mut best_fast_len = encode_variant(lrm_prepared.as_ref(), CompressMode::Fast, &noop_progress)
            .bytes
            .len();
        if is_cancelled() {
            return (Vec::new(), BlockStats::default());
        }
        let mut chosen_lrm = lrm_prepared;

        if has_xor {
            let exact = lrm_encode(after_precomp, None, is_cancelled).and_then(prepare_lrm);
            if is_cancelled() {
                return (Vec::new(), BlockStats::default());
            }
            if exact.is_some() {
                let exact_len = encode_variant(exact.as_ref(), CompressMode::Fast, &noop_progress)
                    .bytes
                    .len();
                if is_cancelled() {
                    return (Vec::new(), BlockStats::default());
                }
                if exact_len <= best_fast_len {
                    best_fast_len = exact_len;
                    chosen_lrm = exact;
                }
            }
        }
        if possible_plain {
            let plain_len = encode_variant(None, CompressMode::Fast, &noop_progress)
                .bytes
                .len();
            if is_cancelled() {
                return (Vec::new(), BlockStats::default());
            }
            if plain_len <= best_fast_len {
                chosen_lrm = None;
            }
        }
        let res = encode_variant(chosen_lrm.as_ref(), CompressMode::Ultra, &on_progress);
        if is_cancelled() {
            return (Vec::new(), res.stats);
        }
        res
    } else {
        let total_passes = 1 + usize::from(has_xor) + usize::from(possible_plain);
        let encode_pass = |lrm: Option<&LrmEncoding>, completed: usize| {
            if total_passes == 1 {
                return encode_variant(lrm, mode, &on_progress);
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
            encode_variant(lrm, mode, &progress)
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
        best
    };
    let EncodedStream { bytes: out, stats, flags: stream_flags, .. } = best;
    if is_cancelled() {
        return (Vec::new(), stats);
    }

    // Страховка на смешанных архивах с дубликатами JPEG/PNG: если после Precomp сжатие оказалось
    // хуже 35%, пробуем быстрый проход без Precomp (сохраняет дедупликацию дубликатов).
    if has_precomp_global
        && out.len().saturating_mul(100) > input.len().saturating_mul(35)
    {
        fn noop_progress(_: usize, _: usize, _: usize, _: usize) {}
        let (no_pre_out, no_pre_stats) = compress_bytes_with_progress(
            input,
            CompressMode::Fast,
            block_size,
            noop_progress as fn(usize, usize, usize, usize),
        );
        if is_cancelled() {
            return (Vec::new(), stats);
        }
        if !no_pre_out.is_empty() && no_pre_out.len() < out.len() {
            return (no_pre_out, no_pre_stats);
        }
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

/// Читает ровно до `buf.len()` байт из `reader` (корректно склеивает частичные `read` из pipe/stdin).
fn read_chunk_full<R: std::io::Read + ?Sized>(reader: &mut R, buf: &mut [u8]) -> Result<usize, String> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("Ошибка чтения потока: {}", e)),
        }
    }
    Ok(filled)
}

/// Потоковое фреймированное сжатие (`NS1F`): читает вход кусками по `chunk_size`,
/// не загружая многогигабайтные одиночные файлы целиком в ОЗУ.
/// Формат: `"NS1F"` + `[frame_len: u64 LE][NS12 frame]`... + `[0u64 LE]`.
pub fn compress_stream_framed<R: std::io::Read + ?Sized, W: std::io::Write + ?Sized>(
    reader: &mut R,
    writer: &mut W,
    mode: CompressMode,
    block_size: usize,
    chunk_size: usize,
) -> Result<(u64, u64, BlockStats), String> {
    let cap = chunk_size.max(64 * 1024);
    let mut buf = vec![0u8; cap];
    let mut total_in = 0u64;
    let mut total_out = 4u64;
    let mut total_stats = BlockStats::default();

    writer
        .write_all(MAGIC_FRAMED)
        .map_err(|e| format!("Ошибка записи заголовка NS1F: {}", e))?;

    loop {
        if is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        let n = read_chunk_full(reader, &mut buf)?;
        if n == 0 {
            break;
        }
        total_in += n as u64;
        let (comp, st) = compress_bytes_with_progress(&buf[..n], mode, block_size, |_, _, _, _| {});
        if is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        total_stats.raw += st.raw;
        total_stats.bwt_ns += st.bwt_ns;
        total_stats.lzp += st.lzp;
        total_stats.lz += st.lz;
        total_stats.precomp += st.precomp;

        let flen = comp.len() as u64;
        writer
            .write_all(&flen.to_le_bytes())
            .and_then(|_| writer.write_all(&comp))
            .map_err(|e| format!("Ошибка записи фрейма NS1F: {}", e))?;
        total_out += 8 + flen;
    }

    writer
        .write_all(&0u64.to_le_bytes())
        .and_then(|_| writer.flush())
        .map_err(|e| format!("Ошибка завершения потока NS1F: {}", e))?;
    total_out += 8;
    Ok((total_in, total_out, total_stats))
}

/// Потоковая распаковка `NS1F` (кусок за куском с ограниченным ОЗУ) и обычных `NS12`/`NS11`.
pub fn decompress_stream_auto<R: std::io::Read + ?Sized, W: std::io::Write + ?Sized>(
    reader: &mut R,
    writer: &mut W,
) -> Result<(u64, u64), String> {
    let mut magic = [0u8; 4];
    let got = read_chunk_full(reader, &mut magic)?;
    if got < 4 {
        return Err("Слишком короткий сжатый поток (меньше 4 байт)".into());
    }
    if &magic == MAGIC_FRAMED {
        const MAX_FRAME_LEN: usize = 1024 * 1024 * 1024;
        let mut total_in = 4u64;
        let mut total_out = 0u64;
        let mut len_buf = [0u8; 8];
        loop {
            if is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            let r = read_chunk_full(reader, &mut len_buf)?;
            if r < 8 {
                return Err("Неожиданный конец заголовка фрейма NS1F".into());
            }
            total_in += 8;
            let flen_u64 = u64::from_le_bytes(len_buf);
            if flen_u64 == 0 {
                let mut trailing = [0u8; 1];
                if read_chunk_full(reader, &mut trailing)? != 0 {
                    return Err("Лишние байты после завершающего маркера NS1F".into());
                }
                writer
                    .flush()
                    .map_err(|e| format!("Ошибка записи выходного потока: {}", e))?;
                return Ok((total_in, total_out));
            }
            if flen_u64 > MAX_FRAME_LEN as u64 {
                return Err(format!("Некорректный размер фрейма NS1F: {}", flen_u64));
            }
            let flen = flen_u64 as usize;
            // Читаем фрейм порциями без предварительной аллокации flen байт (защита от OOM на битых заголовках)
            let mut frame = Vec::with_capacity(flen.min(64 * 1024));
            let mut tmp = [0u8; 64 * 1024];
            let mut remaining = flen;
            while remaining > 0 {
                if is_cancelled() {
                    return Err("Операция отменена пользователем".into());
                }
                let want = remaining.min(tmp.len());
                let got_n = read_chunk_full(reader, &mut tmp[..want])?;
                if got_n < want {
                    return Err("Неожиданный конец сжатого фрейма NS1F".into());
                }
                frame
                    .try_reserve(got_n)
                    .map_err(|_| "Недостаточно памяти для чтения фрейма NS1F".to_string())?;
                frame.extend_from_slice(&tmp[..got_n]);
                remaining -= got_n;
            }
            total_in += flen_u64;
            let dec = decompress_bytes_with_progress(&frame, |_, _, _, _| {})?;
            writer
                .write_all(&dec)
                .map_err(|e| format!("Ошибка записи распакованных данных: {}", e))?;
            total_out += dec.len() as u64;
        }
    }

    // Обычный однофреймовый поток NS12 / NS11
    let mut all = Vec::with_capacity(64 * 1024);
    all.extend_from_slice(&magic);
    reader
        .read_to_end(&mut all)
        .map_err(|e| format!("Ошибка чтения сжатого потока: {}", e))?;
    let total_in = all.len() as u64;
    let dec = decompress_bytes_with_progress(&all, |_, _, _, _| {})?;
    let total_out = dec.len() as u64;
    writer
        .write_all(&dec)
        .and_then(|_| writer.flush())
        .map_err(|e| format!("Ошибка записи распакованных данных: {}", e))?;
    Ok((total_in, total_out))
}

#[cfg(test)]
mod bwt_ns_v3_tests {
    use super::*;

    #[test]
    fn test_framed_stream_roundtrip_and_guards() {
        use std::io::Cursor;

        // 1. Многофреймовый поток (chunk_size = 64 КиБ -> 4 фрейма)
        let mut src = Vec::with_capacity(230_000);
        for i in 0..4500usize {
            src.extend_from_slice(format!("NS1F streaming frame test line {:05} — кириллица и JSON!\n", i).as_bytes());
        }
        let mut encoded = Vec::new();
        let (in_b, out_b, _st) = compress_stream_framed(
            &mut Cursor::new(&src),
            &mut encoded,
            CompressMode::Fast,
            64 * 1024,
            64 * 1024,
        )
        .expect("framed compress failed");
        assert_eq!(in_b, src.len() as u64);
        assert_eq!(out_b, encoded.len() as u64);
        assert_eq!(&encoded[..4], MAGIC_FRAMED);
        assert!(encoded.len() < src.len() / 2);

        let mut decoded = Vec::new();
        let (din, dout) = decompress_stream_auto(&mut Cursor::new(&encoded), &mut decoded).expect("framed decompress failed");
        assert_eq!(din, encoded.len() as u64);
        assert_eq!(dout, src.len() as u64);
        assert_eq!(decoded, src);

        // 2. Пустой поток
        let mut empty_enc = Vec::new();
        let (ei, _, _) = compress_stream_framed(&mut Cursor::new(&b""[..]), &mut empty_enc, CompressMode::Fast, 64 * 1024, 64 * 1024).unwrap();
        assert_eq!(ei, 0);
        let mut empty_dec = Vec::new();
        let (_, edo) = decompress_stream_auto(&mut Cursor::new(&empty_enc), &mut empty_dec).unwrap();
        assert_eq!(edo, 0);
        assert!(empty_dec.is_empty());

        // 3. Обычный NS12 тоже прозрачно распаковывается через decompress_stream_auto
        let (ns12, _) = compress_bytes_with_progress(&src, CompressMode::Fast, 64 * 1024, |_, _, _, _| {});
        let mut ns12_dec = Vec::new();
        decompress_stream_auto(&mut Cursor::new(&ns12), &mut ns12_dec).unwrap();
        assert_eq!(ns12_dec, src);

        // 4. Защита от лишнего хвоста и обрыва
        let mut bad_trail = encoded.clone();
        bad_trail.push(0x99);
        assert!(decompress_stream_auto(&mut Cursor::new(&bad_trail), &mut Vec::new()).is_err());
        assert!(decompress_stream_auto(&mut Cursor::new(&encoded[..10]), &mut Vec::new()).is_err());
    }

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
            lz_dp_candidate_promising(&json_tbl, 1, LZ_SAMPLE_MARGIN_AUTO_PCT, false, None),
            lz_dp_candidate_promising(&json_tbl, 2, LZ_SAMPLE_MARGIN_ULTRA_PCT, false, None),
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
                bcj_planar_candidate_promising(&exe, false, 1, BCJ_SAMPLE_MARGIN_AUTO_PCT, true),
                p_lz.len(), p_lz.len() as f64 / exe.len() as f64 * 100.0, dt_lz,
                p_bcj.len(), p_bcj.len() as f64 / exe.len() as f64 * 100.0, dt_bcj,
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_enwik8_breakdown() {
        use std::time::Instant;
        let path = std::env::var("NSCOMP_BENCH_ENWIK8")
            .expect("Задайте путь к enwik8 через переменную окружения NSCOMP_BENCH_ENWIK8");
        let full = std::fs::read(&path).expect("enwik8 not found");
        let blk = &full[..32 * 1024 * 1024];

        let t = Instant::now();
        let _ = precomp_encode(blk);
        println!("precomp_encode(32M): {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let dec_nst = ns_text_sample_decision(blk, false, true);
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

    #[test]
    fn test_img16_2d_roundtrip_autodetect_and_guards() {
        // 1. Точный битовый roundtrip всех комбинаций (LE/BE) x (MED/AVG/W) на нечётной длине с переполнениями
        let mut edge = Vec::with_capacity(4097);
        for i in 0..2048usize {
            let v: u16 = match i % 5 {
                0 => 0,
                1 => 65535,
                2 => 32768,
                3 => (i as u16).wrapping_mul(257),
                _ => 65535u16.wrapping_sub(i as u16 * 13),
            };
            edge.extend_from_slice(&v.to_le_bytes());
        }
        edge.push(0xA7); // нечётный хвост
        for &is_be in &[false, true] {
            for &pred in &[IMG16_PRED_MED, IMG16_PRED_AVG, IMG16_PRED_W] {
                for &w in &[1u16, 64, 127, 512] {
                    let enc = img16_2d_planar_encode(&edge, is_be, pred, w);
                    let dec = img16_2d_planar_decode(&enc, is_be, pred, w);
                    assert_eq!(dec, edge, "roundtrip mismatch is_be={is_be} pred={pred} w={w}");
                }
            }
        }

        // 2. Синтетическое 16-битное 2D-изображение 512x160 (BE, как mr):
        // автодетект должен найти is_be=true, width=512, и mode=16 должен сжать лучше 1D delta16
        let w_mr = 512usize;
        let h_mr = 160usize;
        let mut mr_sim = Vec::with_capacity(w_mr * h_mr * 2);
        let mut st = 0x1234_5678u32;
        for y in 0..h_mr {
            for x in 0..w_mr {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = ((st >> 24) as i32 % 17) - 8;
                // Плавный 2D-рельеф с резким вертикальным ребром (MED идеален!)
                let base = if x > 180 && x < 340 && y > 30 && y < 130 {
                    18000i32 + (x as i32) * 14 + (y as i32) * 22
                } else {
                    2000i32 + (x as i32) * 7 + (y as i32) * 9
                };
                let val = (base + noise).clamp(0, 65535) as u16;
                mr_sim.extend_from_slice(&val.to_be_bytes());
            }
        }
        let (plan, _) = choose_img16_2d_plan(&mr_sim).expect("should detect 16-bit 2D BE image");
        assert!(plan.is_be, "expected BE detection");
        assert_eq!(plan.width as usize, w_mr, "expected width=512, got {}", plan.width);
        let is_2d = if plan.is_v2 {
            plan.predictor != crate::ns_img2d::IMG16_V2_PRED_W
        } else {
            plan.predictor != IMG16_PRED_W
        };
        assert!(is_2d, "expected 2D predictor (ADAP/MED/AVG), got {:?}", plan);

        let (comp_norm, _) = compress_bytes_with_progress(&mr_sim, CompressMode::Auto, 4 * 1024 * 1024, |_, _, _, _| {});
        let dec_norm = decompress_bytes_with_progress(&comp_norm, |_, _, _, _| {}).expect("normal decompress failed");
        assert_eq!(dec_norm, mr_sim);

        // Проверяем, что mode=16 реально использован и сильно лучше 1D W-дельты (v1)
        let p_1d = encode_img16_2d_payload(
            &mr_sim,
            Img16Candidate {
                is_be: true,
                predictor: IMG16_PRED_W,
                width: 1,
                is_v2: false,
                phase_shift: false,
            },
            1,
        )
        .unwrap();
        assert!(
            comp_norm.len() < p_1d.len(),
            "2D NS-Img2D ({}) should beat 1D W-delta ({})",
            comp_norm.len(),
            p_1d.len()
        );

        // 2b. Широкое плавное 16-битное изображение 1900x120 (LE, имитация x-ray с сильным 1D-трендом + шумом):
        // детектор ширины не должен промахиваться в малые w (64), а обязан найти ровно width=1900!
        let w_xr = 1900usize;
        let h_xr = 120usize;
        let mut xr_sim = Vec::with_capacity(w_xr * h_xr * 2);
        for y in 0..h_xr {
            for x in 0..w_xr {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = ((st >> 24) as i32 % 41) - 20;
                // Плавный широкий горизонтальный профиль + вертикальные «рёбра»
                let ridge = if (x / 75) % 2 == 0 { 1200i32 } else { 0 };
                let base = 10000i32 + (x as i32) * 8 + (y as i32) * 60 + ridge;
                let val = (base + noise).clamp(0, 65535) as u16;
                xr_sim.extend_from_slice(&val.to_le_bytes());
            }
        }
        let cands_xr = detect_img16_2d_candidates(&xr_sim);
        assert!(
            cands_xr.iter().any(|c| !c.is_be && c.width as usize == w_xr && c.predictor == IMG16_PRED_AVG),
            "expected width=1900 AVG candidate on x-ray-like image, got {:?}",
            cands_xr
        );

        // 3. Защита декодера от битых заголовков
        let mut p = 0usize;
        assert!(decompress_block_img16_2d(&[], &mut p, 10).is_err());
        let mut p = 0usize;
        assert!(decompress_block_img16_2d(&[0x80, 0x00, 0x02], &mut p, 10).is_err()); // неизвестные флаги
        let mut p = 0usize;
        assert!(decompress_block_img16_2d(&[0x06, 0x00, 0x02], &mut p, 10).is_err()); // predictor=3
        let mut p = 0usize;
        assert!(decompress_block_img16_2d(&[0x00, 0x00, 0x00], &mut p, 10).is_err()); // width=0
        let mut p = 0usize;
        assert!(decompress_block_img16_2d(&[0x00, 0x01, 0x20], &mut p, 10).is_err()); // width=8193
        // Рекурсивный mode=16 внутри mode=16
        let mut bad_rec = vec![0x00, 0x40, 0x00];
        bad_rec.extend_from_slice(&wrap_block(4, 16, &[0, 0, 0, 0]));
        let mut p = 0usize;
        assert!(decompress_block_img16_2d(&bad_rec, &mut p, 4).is_err());
    }
}
