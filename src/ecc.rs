//! Помехоустойчивая запись восстановления `NSRR` (Recovery Record) для контейнера `NSCA`.
//!
//! Использует систематические коды Рида–Соломона над полем `GF(2^8)` (примитивный полином `0x11D`)
//! с матрицей Коши `C[r][c] = 1 / (r ^ (m + c))` (любая квадратная подматрица обратима без исключений),
//! посекторным обнаружением стираний по `CRC32` и чередованием полос (interleaving до 64 полос в группе)
//! для защиты как от случайных битовых ошибок, так и от протяжённых повреждений подряд (включая заголовок и TOC).

use crc32fast::Hasher as Crc32;
use std::convert::TryInto;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

pub const NSRR_MAGIC: &[u8; 4] = b"NSRR";
pub const NSRR_VERSION: u8 = 1;
pub const NSRR_HEADER_LEN: usize = 48;
pub const NSRR_MIN_PCT: u8 = 1;
pub const NSRR_MAX_PCT: u8 = 10;
const MAX_GROUP_STRIPES: usize = 64;
const MAX_PARITY_PER_STRIPE: usize = 32;

struct GfTables {
    exp: [u8; 512],
    log: [u8; 256],
    mul: Box<[[u8; 256]; 256]>,
}

fn gf_tables() -> &'static GfTables {
    static TABLES: OnceLock<GfTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x = 1u16;
        for i in 0..255usize {
            exp[i] = x as u8;
            exp[i + 255] = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if (x & 0x100) != 0 {
                x ^= 0x11D;
            }
        }
        exp[510] = exp[0];
        exp[511] = exp[1];

        let mul = vec![[0u8; 256]; 256].into_boxed_slice();
        let mul_arr: Box<[[u8; 256]; 256]> = mul.try_into().unwrap();
        let mut mul = mul_arr;
        for a in 1..256usize {
            let la = log[a] as usize;
            for b in 1..256usize {
                mul[a][b] = exp[la + log[b] as usize];
            }
        }
        GfTables { exp, log, mul }
    })
}

#[inline(always)]
fn gf_mul(t: &GfTables, a: u8, b: u8) -> u8 {
    t.mul[a as usize][b as usize]
}

#[inline(always)]
fn gf_inv(t: &GfTables, a: u8) -> u8 {
    debug_assert_ne!(a, 0);
    t.exp[255 - t.log[a as usize] as usize]
}

#[inline(always)]
fn cauchy_coeff(t: &GfTables, row: usize, col: usize, m: usize) -> u8 {
    debug_assert!(row < m && m + col < 256);
    gf_inv(t, (row as u8) ^ ((m + col) as u8))
}

/// `dst[i] ^= gf_mul(coeff, src[i])` для всех `i` с кэш-дружелюбной 256-байтной строкой таблицы.
#[inline]
fn gf_mul_add_slice(t: &GfTables, dst: &mut [u8], src: &[u8], coeff: u8) {
    debug_assert_eq!(dst.len(), src.len());
    if coeff == 0 {
        return;
    }
    if coeff == 1 {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d ^= s;
        }
        return;
    }
    let row = &t.mul[coeff as usize];
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d ^= row[s as usize];
    }
}

/// Обращает невырожденную квадратную матрицу `n × n` над `GF(2^8)` методом Гаусса–Жордана.
fn invert_gf_matrix(t: &GfTables, mat: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, String> {
    let n = mat.len();
    let mut a: Vec<Vec<u8>> = mat.to_vec();
    let mut inv: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            let mut row = vec![0u8; n];
            row[i] = 1;
            row
        })
        .collect();

    for col in 0..n {
        let mut pivot = col;
        while pivot < n && a[pivot][col] == 0 {
            pivot += 1;
        }
        if pivot == n {
            return Err("Вырожденная матрица Рида–Соломона".into());
        }
        if pivot != col {
            a.swap(pivot, col);
            inv.swap(pivot, col);
        }
        let piv_inv = gf_inv(t, a[col][col]);
        if piv_inv != 1 {
            for j in 0..n {
                a[col][j] = gf_mul(t, a[col][j], piv_inv);
                inv[col][j] = gf_mul(t, inv[col][j], piv_inv);
            }
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            if factor != 0 {
                let row_a = a[col].clone();
                let row_inv = inv[col].clone();
                gf_mul_add_slice(t, &mut a[r], &row_a, factor);
                gf_mul_add_slice(t, &mut inv[r], &row_inv, factor);
            }
        }
    }
    Ok(inv)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryHeader {
    pub version: u8,
    pub rr_pct: u8,
    pub sector_size: u16,
    pub protected_len: u64,
    pub total_rr_len: u64,
    pub num_data: u32,
    pub num_stripes: u32,
    pub parity_per_stripe: u32,
    pub protected_crc: u32,
}

#[derive(Clone, Debug)]
pub struct RepairReport {
    pub had_journal_recovery: bool,
    pub had_recovery_record: bool,
    pub rr_pct: u8,
    pub total_data_sectors: u32,
    pub damaged_data_sectors: usize,
    pub repaired_data_sectors: usize,
    pub repaired_parity_sectors: usize,
    pub repaired_metadata: bool,
    pub verified_ok: bool,
}

impl RecoveryHeader {
    pub fn to_bytes(&self) -> [u8; NSRR_HEADER_LEN] {
        let mut buf = [0u8; NSRR_HEADER_LEN];
        buf[0..4].copy_from_slice(NSRR_MAGIC);
        buf[4] = self.version;
        buf[5] = self.rr_pct;
        buf[6..8].copy_from_slice(&self.sector_size.to_le_bytes());
        buf[8..16].copy_from_slice(&self.protected_len.to_le_bytes());
        buf[16..24].copy_from_slice(&self.total_rr_len.to_le_bytes());
        buf[24..28].copy_from_slice(&self.num_data.to_le_bytes());
        buf[28..32].copy_from_slice(&self.num_stripes.to_le_bytes());
        buf[32..36].copy_from_slice(&self.parity_per_stripe.to_le_bytes());
        buf[36..40].copy_from_slice(&self.protected_crc.to_le_bytes());
        // [40..44] reserved = 0
        let mut h = Crc32::new();
        h.update(&buf[0..44]);
        buf[44..48].copy_from_slice(&h.finalize().to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() != NSRR_HEADER_LEN || &buf[0..4] != NSRR_MAGIC {
            return Err("Некорректная сигнатура записи восстановления NSRR".into());
        }
        let mut h = Crc32::new();
        h.update(&buf[0..44]);
        let stored_crc = u32::from_le_bytes(buf[44..48].try_into().unwrap());
        if h.finalize() != stored_crc {
            return Err("Повреждена контрольная сумма заголовка NSRR".into());
        }
        let version = buf[4];
        if version != NSRR_VERSION {
            return Err(format!("Неподдерживаемая версия NSRR: {}", version));
        }
        let rr_pct = buf[5];
        if !(NSRR_MIN_PCT..=NSRR_MAX_PCT).contains(&rr_pct) {
            return Err(format!("Некорректный процент восстановления NSRR: {}", rr_pct));
        }
        let sector_size = u16::from_le_bytes(buf[6..8].try_into().unwrap());
        if !matches!(sector_size, 256 | 1024 | 4096) {
            return Err(format!("Некорректный размер сектора NSRR: {}", sector_size));
        }
        let protected_len = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let total_rr_len = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let num_data = u32::from_le_bytes(buf[24..28].try_into().unwrap());
        let num_stripes = u32::from_le_bytes(buf[28..32].try_into().unwrap());
        let parity_per_stripe = u32::from_le_bytes(buf[32..36].try_into().unwrap());
        let protected_crc = u32::from_le_bytes(buf[36..40].try_into().unwrap());
        let reserved = u32::from_le_bytes(buf[40..44].try_into().unwrap());
        if reserved != 0 {
            return Err("Некорректное зарезервированное поле NSRR".into());
        }
        let expected_data = if protected_len == 0 {
            0u64
        } else {
            protected_len.div_ceil(u64::from(sector_size))
        };
        if protected_len == 0
            || u64::from(num_data) != expected_data
            || parity_per_stripe < 2
            || parity_per_stripe as usize > MAX_PARITY_PER_STRIPE
        {
            return Err("Несогласованные параметры геометрии NSRR".into());
        }
        let expected_stripes = compute_total_stripes(num_data as usize, parity_per_stripe as usize);
        if num_stripes as usize != expected_stripes {
            return Err("Некорректное число полос NSRR".into());
        }
        let expected_rr_len = compute_rr_total_len(num_data as usize, expected_stripes, parity_per_stripe as usize, sector_size as usize)
            .ok_or("Переполнение длины NSRR")?;
        if total_rr_len != expected_rr_len {
            return Err("Некорректный размер блока восстановления NSRR".into());
        }
        Ok(Self {
            version,
            rr_pct,
            sector_size,
            protected_len,
            total_rr_len,
            num_data,
            num_stripes,
            parity_per_stripe,
            protected_crc,
        })
    }
}

fn choose_geometry(protected_len: u64, rr_pct: u8) -> Result<(usize, usize, usize, usize), String> {
    if !(NSRR_MIN_PCT..=NSRR_MAX_PCT).contains(&rr_pct) {
        return Err(format!(
            "Процент Recovery Record (-rr) должен быть от {} до {}",
            NSRR_MIN_PCT, NSRR_MAX_PCT
        ));
    }
    if protected_len == 0 {
        return Err("Нельзя создать запись восстановления для пустого архива".into());
    }
    let sector_size: usize = if protected_len <= 16 * 1024 {
        256
    } else if protected_len <= 128 * 1024 {
        1024
    } else {
        4096
    };
    let num_data_u64 = protected_len.div_ceil(sector_size as u64);
    let num_data = usize::try_from(num_data_u64)
        .ok()
        .filter(|&v| v <= u32::MAX as usize)
        .ok_or("Архив слишком велик для записи восстановления NSRR")?;
    let m = ((223usize * (rr_pct as usize) + 99) / 100).clamp(2, MAX_PARITY_PER_STRIPE);
    let num_stripes = compute_total_stripes(num_data, m);
    Ok((sector_size, num_data, num_stripes, m))
}

/// Разбиение `num_data` секторов на супер-группы по ≤ 64 чередующихся полос (ограничивает ОЗУ ≤ 8 МиБ).
fn group_ranges(num_data: usize, m: usize) -> Vec<(usize, usize, usize)> {
    let k_max = 255 - m;
    let group_max_data = MAX_GROUP_STRIPES * k_max;
    let mut groups = Vec::new();
    let mut start = 0usize;
    while start < num_data {
        let len = (num_data - start).min(group_max_data);
        let stripes = len.div_ceil(k_max);
        groups.push((start, len, stripes));
        start += len;
    }
    groups
}

fn compute_total_stripes(num_data: usize, m: usize) -> usize {
    group_ranges(num_data, m).into_iter().map(|(_, _, s)| s).sum()
}

fn compute_rr_total_len(num_data: usize, num_stripes: usize, m: usize, sector_size: usize) -> Option<u64> {
    let num_parity = (num_stripes as u64).checked_mul(m as u64)?;
    let total_sectors = (num_data as u64).checked_add(num_parity)?;
    let crc_table_bytes = total_sectors.checked_mul(4)?.checked_add(4)?; // entries + table_crc
    let parity_bytes = num_parity.checked_mul(sector_size as u64)?;
    (NSRR_HEADER_LEN as u64)
        .checked_add(crc_table_bytes)?
        .checked_add(parity_bytes)?
        .checked_add(crc_table_bytes)?
        .checked_add(NSRR_HEADER_LEN as u64)
}

fn read_padded_sector<R: Read + Seek>(
    reader: &mut R,
    protected_len: u64,
    sector_idx: usize,
    sector_size: usize,
    buf: &mut [u8],
) -> Result<(), String> {
    let off = (sector_idx as u64) * (sector_size as u64);
    let avail = protected_len.saturating_sub(off).min(sector_size as u64) as usize;
    reader
        .seek(SeekFrom::Start(off))
        .map_err(|e| format!("Ошибка seek при чтении сектора {}: {}", sector_idx, e))?;
    if avail > 0 {
        reader
            .read_exact(&mut buf[..avail])
            .map_err(|e| format!("Ошибка чтения сектора {}: {}", sector_idx, e))?;
    }
    if avail < sector_size {
        buf[avail..sector_size].fill(0);
    }
    Ok(())
}

/// Читает и проверяет заголовок `NSRR` по указанному смещению `offset` (обычно `toc_end` для `header_copy_1`).
pub fn read_recovery_header_at<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    archive_size: u64,
) -> Result<RecoveryHeader, String> {
    if offset.checked_add(NSRR_HEADER_LEN as u64).map_or(true, |e| e > archive_size) {
        return Err("Архив слишком мал для заголовка NSRR".into());
    }
    reader
        .seek(SeekFrom::Start(offset))
        .map_err(|e| e.to_string())?;
    let mut buf = [0u8; NSRR_HEADER_LEN];
    reader
        .read_exact(&mut buf)
        .map_err(|_| "Не удалось прочитать заголовок NSRR".to_string())?;
    let hdr = RecoveryHeader::from_bytes(&buf)?;
    if hdr.protected_len != offset || hdr.protected_len.checked_add(hdr.total_rr_len) != Some(archive_size) {
        return Err("Несоответствие размера архива и заголовка NSRR".into());
    }
    Ok(hdr)
}

/// Читает валидный заголовок `NSRR`: сначала футер в конце файла (`header_copy_2`),
/// а при его повреждении — основную копию `header_copy_1` в позиции `toc_end`.
pub fn read_recovery_header_either<R: Read + Seek>(
    reader: &mut R,
    toc_end: u64,
    archive_size: u64,
) -> Result<(RecoveryHeader, bool), String> {
    if let Ok(hdr) = read_recovery_footer(reader, archive_size) {
        if hdr.protected_len == toc_end {
            return Ok((hdr, false));
        }
    }
    let hdr = read_recovery_header_at(reader, toc_end, archive_size)?;
    Ok((hdr, true))
}

/// Читает и проверяет футер `NSRR` в конце потока (используется `ChunkedNsca::read` для проверки границ).
pub fn read_recovery_footer<R: Read + Seek>(
    reader: &mut R,
    archive_size: u64,
) -> Result<RecoveryHeader, String> {
    if archive_size < (NSRR_HEADER_LEN as u64) * 2 {
        return Err("Архив слишком мал для записи восстановления NSRR".into());
    }
    reader
        .seek(SeekFrom::Start(archive_size - NSRR_HEADER_LEN as u64))
        .map_err(|e| e.to_string())?;
    let mut buf = [0u8; NSRR_HEADER_LEN];
    reader
        .read_exact(&mut buf)
        .map_err(|_| "Не удалось прочитать футер NSRR".to_string())?;
    let hdr = RecoveryHeader::from_bytes(&buf)?;
    if hdr.protected_len.checked_add(hdr.total_rr_len) != Some(archive_size) {
        return Err("Несоответствие размера архива и футера NSRR".into());
    }
    Ok(hdr)
}

/// Потоково вычисляет запись восстановления `NSRR` для префикса `[0..protected_len]` файла `file`
/// и дописывает её непосредственно после `protected_len` (пиковое ОЗУ ≤ 8–10 МиБ даже для многогигабайтных архивов).
pub fn append_recovery_record_to_file(
    file: &mut File,
    protected_len: u64,
    rr_pct: u8,
) -> Result<RecoveryHeader, String> {
    let t = gf_tables();
    let (sector_size, num_data, num_stripes, m) = choose_geometry(protected_len, rr_pct)?;
    let num_parity = num_stripes
        .checked_mul(m)
        .ok_or("Переполнение числа секторов чётности NSRR")?;
    let total_sectors = num_data
        .checked_add(num_parity)
        .ok_or("Переполнение числа секторов NSRR")?;
    let total_rr_len = compute_rr_total_len(num_data, num_stripes, m, sector_size)
        .ok_or("Переполнение длины записи NSRR")?;

    let groups = group_ranges(num_data, m);
    let mut sector_crcs: Vec<u32> = vec![0u32; total_sectors];
    let mut whole_hasher = Crc32::new();

    // Сначала резервируем место под header_copy_1 и crc_table_1, пишем parity_sectors потоково по группам,
    // а затем заполняем оба заголовка и обе копии таблицы CRC32.
    let crc_table_section_len = (total_sectors as u64) * 4 + 4;
    let parity_start_off = protected_len + (NSRR_HEADER_LEN as u64) + crc_table_section_len;

    let mut sec_buf = vec![0u8; sector_size];
    let mut parity_idx_global = 0usize;
    let mut parity_write_off = parity_start_off;

    for (g_start, g_len, g_stripes) in groups {
        let mut parity_group = vec![0u8; g_stripes * m * sector_size];
        for local_i in 0..g_len {
            let sec_idx = g_start + local_i;
            read_padded_sector(file, protected_len, sec_idx, sector_size, &mut sec_buf)?;

            // Обновляем общий CRC32 по реальным байтам [0..protected_len]
            let off = (sec_idx as u64) * (sector_size as u64);
            let real_len = protected_len.saturating_sub(off).min(sector_size as u64) as usize;
            whole_hasher.update(&sec_buf[..real_len]);

            // CRC32 сектора (всегда по полному sector_size с нулевым хвостом для единообразия)
            let mut sh = Crc32::new();
            sh.update(&sec_buf);
            sector_crcs[sec_idx] = sh.finalize();

            let s = local_i % g_stripes;
            let col = local_i / g_stripes;
            for r in 0..m {
                let coeff = cauchy_coeff(t, r, col, m);
                let p_off = (s * m + r) * sector_size;
                gf_mul_add_slice(
                    t,
                    &mut parity_group[p_off..p_off + sector_size],
                    &sec_buf,
                    coeff,
                );
            }
        }

        // Вычисляем CRC32 для каждого сектора чётности группы и пишем группу на диск
        for p in 0..(g_stripes * m) {
            let mut ph = Crc32::new();
            ph.update(&parity_group[p * sector_size..(p + 1) * sector_size]);
            sector_crcs[num_data + parity_idx_global] = ph.finalize();
            parity_idx_global += 1;
        }
        file.seek(SeekFrom::Start(parity_write_off))
            .map_err(|e| format!("Ошибка seek при записи parity NSRR: {}", e))?;
        file.write_all(&parity_group)
            .map_err(|e| format!("Ошибка записи parity NSRR: {}", e))?;
        parity_write_off += parity_group.len() as u64;
    }

    let hdr = RecoveryHeader {
        version: NSRR_VERSION,
        rr_pct,
        sector_size: sector_size as u16,
        protected_len,
        total_rr_len,
        num_data: num_data as u32,
        num_stripes: num_stripes as u32,
        parity_per_stripe: m as u32,
        protected_crc: whole_hasher.finalize(),
    };
    let hdr_bytes = hdr.to_bytes();

    // Сериализуем таблицу CRC32 + её собственный CRC32
    let mut crc_tbl_bytes = Vec::with_capacity(crc_table_section_len as usize);
    for &c in &sector_crcs {
        crc_tbl_bytes.extend_from_slice(&c.to_le_bytes());
    }
    let mut tbl_h = Crc32::new();
    tbl_h.update(&crc_tbl_bytes);
    crc_tbl_bytes.extend_from_slice(&tbl_h.finalize().to_le_bytes());

    // Пишем [header_1][crc_table_1] в начало NSRR
    file.seek(SeekFrom::Start(protected_len))
        .map_err(|e| format!("Ошибка seek при записи заголовка NSRR: {}", e))?;
    file.write_all(&hdr_bytes)
        .map_err(|e| format!("Ошибка записи заголовка NSRR: {}", e))?;
    file.write_all(&crc_tbl_bytes)
        .map_err(|e| format!("Ошибка записи таблицы CRC NSRR: {}", e))?;

    // Пишем [crc_table_2][header_2] в конец NSRR
    file.seek(SeekFrom::Start(parity_write_off))
        .map_err(|e| format!("Ошибка seek при записи футера NSRR: {}", e))?;
    file.write_all(&crc_tbl_bytes)
        .map_err(|e| format!("Ошибка записи резервной таблицы CRC NSRR: {}", e))?;
    file.write_all(&hdr_bytes)
        .map_err(|e| format!("Ошибка записи футера NSRR: {}", e))?;
    file.flush()
        .map_err(|e| format!("Ошибка flush NSRR: {}", e))?;

    Ok(hdr)
}

/// Ищет валидный 48-байтный заголовок `NSRR`: сначала в футере `EOF - 48`,
/// а при его повреждении — сканированием последних `min(file_len, 25% + 1 МиБ)` байт в поисках `header_copy_1`.
fn locate_valid_recovery_header<S: Read + Seek>(file: &mut S, file_len: u64) -> Result<RecoveryHeader, String> {
    if file_len < (NSRR_HEADER_LEN as u64) * 2 {
        return Err("Файл слишком мал и не содержит записи восстановления NSRR".into());
    }
    // 1. Быстрый путь: футер в конце файла (header_copy_2)
    if let Ok(hdr) = read_recovery_footer(file, file_len) {
        return Ok(hdr);
    }
    // 2. Резервный путь: ищем header_copy_1 (на случай, если были повреждены последние 48 байт файла)
    let scan_window = (file_len / 4).saturating_add(1024 * 1024).min(file_len);
    let scan_start = file_len - scan_window;
    let mut buf = vec![0u8; 256 * 1024];
    let mut pos = scan_start;
    let mut carry = Vec::<u8>::new();
    while pos < file_len {
        let to_read = (file_len - pos).min(buf.len() as u64) as usize;
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        file.read_exact(&mut buf[..to_read]).map_err(|e| e.to_string())?;
        let base_off = pos - carry.len() as u64;
        carry.extend_from_slice(&buf[..to_read]);
        if carry.len() >= NSRR_HEADER_LEN {
            for i in 0..=(carry.len() - NSRR_HEADER_LEN) {
                if &carry[i..i + 4] == NSRR_MAGIC {
                    if let Ok(hdr) = RecoveryHeader::from_bytes(&carry[i..i + NSRR_HEADER_LEN]) {
                        let cand_off = base_off + i as u64;
                        if cand_off == hdr.protected_len
                            && hdr.protected_len.checked_add(hdr.total_rr_len) == Some(file_len)
                        {
                            return Ok(hdr);
                        }
                    }
                }
            }
            let keep = NSRR_HEADER_LEN - 1;
            let drain_n = carry.len() - keep;
            carry.drain(0..drain_n);
        }
        pos += to_read as u64;
    }
    Err("Запись восстановления NSRR не найдена или оба её заголовка повреждены".into())
}

fn read_crc_table_copy<S: Read + Seek>(
    file: &mut S,
    offset: u64,
    total_sectors: usize,
) -> Result<Vec<u32>, String> {
    let raw_len = total_sectors
        .checked_mul(4)
        .and_then(|v| v.checked_add(4))
        .ok_or("Переполнение размера таблицы CRC NSRR")?;
    let mut raw = vec![0u8; raw_len];
    file.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    file.read_exact(&mut raw)
        .map_err(|_| "Не удалось прочитать таблицу CRC NSRR".to_string())?;
    let body_len = total_sectors * 4;
    let mut h = Crc32::new();
    h.update(&raw[..body_len]);
    let stored = u32::from_le_bytes(raw[body_len..].try_into().unwrap());
    if h.finalize() != stored {
        return Err("Повреждена таблица CRC32 в NSRR".into());
    }
    let mut out = Vec::with_capacity(total_sectors);
    for chunk in raw[..body_len].chunks_exact(4) {
        out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

/// Строгая проверка целостности архива и всей записи восстановления `NSRR` (без модификации):
/// проверяет обе копии заголовка NSRR, обе копии таблиц CRC32, посекторный CRC32 всех секторов данных
/// и ВСЕХ секторов чётности, а также полный `protected_crc`.
pub fn verify_recovery_record_stream_strict<S: Read + Seek>(
    file: &mut S,
    file_len: u64,
    expected_protected_len: u64,
) -> Result<(), String> {
    if crate::codec::is_cancelled() {
        return Err("Операция отменена пользователем".into());
    }
    if expected_protected_len
        .checked_add(NSRR_HEADER_LEN as u64)
        .is_none_or(|e| e > file_len)
    {
        return Err("Некорректная длина защищённой области NSRR".into());
    }
    let mut hdr1_bytes = [0u8; NSRR_HEADER_LEN];
    file.seek(SeekFrom::Start(expected_protected_len))
        .map_err(|e| e.to_string())?;
    file.read_exact(&mut hdr1_bytes)
        .map_err(|_| "Не удалось прочитать заголовок NSRR".to_string())?;
    let hdr = RecoveryHeader::from_bytes(&hdr1_bytes)?;
    if hdr.protected_len != expected_protected_len {
        return Err("Несовпадение protected_len в заголовке NSRR".into());
    }
    if expected_protected_len.checked_add(hdr.total_rr_len) != Some(file_len) {
        return Err("Размер потока не совпадает с total_rr_len в NSRR".into());
    }

    let footer_pos = file_len
        .checked_sub(NSRR_HEADER_LEN as u64)
        .ok_or("Некорректный размер потока NSRR")?;
    let mut hdr2_bytes = [0u8; NSRR_HEADER_LEN];
    file.seek(SeekFrom::Start(footer_pos))
        .map_err(|e| e.to_string())?;
    file.read_exact(&mut hdr2_bytes)
        .map_err(|_| "Не удалось прочитать хвост NSRR".to_string())?;
    if hdr2_bytes != hdr1_bytes {
        return Err("Хвост NSRR не совпадает с заголовком NSRR".into());
    }

    let sector_size = hdr.sector_size as usize;
    let num_data = hdr.num_data as usize;
    let num_stripes = hdr.num_stripes as usize;
    let m = hdr.parity_per_stripe as usize;
    let num_parity = num_stripes
        .checked_mul(m)
        .ok_or("Переполнение числа секторов чётности NSRR")?;
    let total_sectors = num_data
        .checked_add(num_parity)
        .ok_or("Переполнение числа секторов NSRR")?;
    let crc_section_len = (total_sectors as u64)
        .checked_mul(4)
        .and_then(|v| v.checked_add(4))
        .ok_or("Переполнение размера таблицы CRC NSRR")?;
    let crc1_off = hdr.protected_len + NSRR_HEADER_LEN as u64;
    let parity_off = crc1_off + crc_section_len;
    let parity_bytes = (num_parity as u64)
        .checked_mul(sector_size as u64)
        .ok_or("Переполнение размера области чётности NSRR")?;
    let crc2_off = parity_off + parity_bytes;

    let crc1 = read_crc_table_copy(file, crc1_off, total_sectors)?;
    let crc2 = read_crc_table_copy(file, crc2_off, total_sectors)?;
    if crc1 != crc2 {
        return Err("Копии таблиц CRC32 в NSRR не совпадают".into());
    }

    // Проверяем каждый сектор данных и одновременно считаем общий protected_crc
    let mut sec_buf = vec![0u8; sector_size];
    let mut full_crc = Crc32::new();
    for sec_idx in 0..num_data {
        if crate::codec::is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        read_padded_sector(file, hdr.protected_len, sec_idx, sector_size, &mut sec_buf)?;
        let mut h = Crc32::new();
        h.update(&sec_buf);
        if h.finalize() != crc1[sec_idx] {
            return Err(format!("Повреждён сектор данных #{} в NSRR", sec_idx));
        }
        let off = (sec_idx as u64) * (sector_size as u64);
        let valid_len = ((hdr.protected_len - off).min(sector_size as u64)) as usize;
        full_crc.update(&sec_buf[..valid_len]);
    }
    if full_crc.finalize() != hdr.protected_crc {
        return Err("Несовпадение общего CRC32 защищённой области NSRR".into());
    }

    // Проверяем КАЖДЫЙ сектор чётности против таблицы CRC32 (ловит подмену тома, содержащего только чётность!)
    file.seek(SeekFrom::Start(parity_off))
        .map_err(|e| e.to_string())?;
    for p_idx in 0..num_parity {
        if crate::codec::is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        file.read_exact(&mut sec_buf)
            .map_err(|_| format!("Не удалось прочитать сектор чётности #{} NSRR", p_idx))?;
        let mut h = Crc32::new();
        h.update(&sec_buf);
        if h.finalize() != crc1[num_data + p_idx] {
            return Err(format!("Повреждён или подменён сектор чётности #{} в NSRR", p_idx));
        }
    }

    Ok(())
}

/// Проверяет и при необходимости восстанавливает файл архива на месте по его записи восстановления `NSRR`.
/// Исправляет повреждённые сектора данных (заголовок NSCA, чанки, TOC), а также повреждённые
/// копии заголовка/CRC-таблиц/чётности внутри самой `NSRR`.
pub fn repair_file_with_recovery_record(path: &Path) -> Result<RepairReport, String> {
    repair_file_with_recovery_record_progress(path, |_, _, _, _| {})
}

pub fn repair_file_with_recovery_record_progress<F>(
    path: &Path,
    on_progress: F,
) -> Result<RepairReport, String>
where
    F: Fn(usize, usize, usize, usize),
{
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("Не удалось открыть архив для восстановления {}: {}", path.display(), e))?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    let rep = repair_stream_with_recovery_record_progress(&mut file, file_len, on_progress)?;
    let _ = file.sync_all();
    Ok(rep)
}

/// Обобщённый ремонт произвольного `Read + Write + Seek` потока (одиночный `.nsc` или многотомный `.001/.002/...`).
pub fn repair_stream_with_recovery_record<S: Read + Write + Seek>(
    file: &mut S,
    file_len: u64,
) -> Result<RepairReport, String> {
    repair_stream_with_recovery_record_progress(file, file_len, |_, _, _, _| {})
}

/// Обобщённый ремонт потока с отчётом о прогрессе `(done_groups, total_groups, done_bytes, total_bytes)`.
pub fn repair_stream_with_recovery_record_progress<S, F>(
    file: &mut S,
    file_len: u64,
    on_progress: F,
) -> Result<RepairReport, String>
where
    S: Read + Write + Seek,
    F: Fn(usize, usize, usize, usize),
{
    let hdr = locate_valid_recovery_header(file, file_len)?;

    let t = gf_tables();
    let sector_size = hdr.sector_size as usize;
    let num_data = hdr.num_data as usize;
    let num_stripes = hdr.num_stripes as usize;
    let m = hdr.parity_per_stripe as usize;
    let num_parity = num_stripes * m;
    let total_sectors = num_data + num_parity;
    let crc_section_len = (total_sectors as u64) * 4 + 4;
    let crc1_off = hdr.protected_len + NSRR_HEADER_LEN as u64;
    let parity_off = crc1_off + crc_section_len;
    let parity_bytes = (num_parity as u64) * (sector_size as u64);
    let crc2_off = parity_off + parity_bytes;

    let (sector_crcs, crc1_ok, crc2_ok) = match read_crc_table_copy(file, crc1_off, total_sectors) {
        Ok(tbl) => {
            let c2 = read_crc_table_copy(file, crc2_off, total_sectors).is_ok();
            (tbl, true, c2)
        }
        Err(_) => {
            let tbl = read_crc_table_copy(file, crc2_off, total_sectors)
                .map_err(|_| "Обе копии таблицы CRC32 в NSRR повреждены — восстановление невозможно".to_string())?;
            (tbl, false, true)
        }
    };

    let groups = group_ranges(num_data, m);
    let total_groups = groups.len().max(1);
    let total_bytes_usize = hdr.protected_len.min(usize::MAX as u64) as usize;
    let mut sec_buf = vec![0u8; sector_size];
    let mut damaged_data_sectors = 0usize;
    let mut repaired_data_sectors = 0usize;
    let mut repaired_parity_sectors = 0usize;
    let mut stripe_base = 0usize;
    let mut done_data_sectors = 0usize;

    for (g_idx, (g_start, g_len, g_stripes)) in groups.into_iter().enumerate() {
        // 1. Классифицируем сектора данных группы по их посекторным CRC32
        let mut bad_data_per_stripe: Vec<Vec<usize>> = vec![Vec::new(); g_stripes];
        for local_i in 0..g_len {
            let sec_idx = g_start + local_i;
            read_padded_sector(file, hdr.protected_len, sec_idx, sector_size, &mut sec_buf)?;
            let mut h = Crc32::new();
            h.update(&sec_buf);
            if h.finalize() != sector_crcs[sec_idx] {
                damaged_data_sectors += 1;
                bad_data_per_stripe[local_i % g_stripes].push(local_i / g_stripes);
            }
        }

        // 2. Проверяем сектора чётности группы
        let mut good_parity_per_stripe: Vec<Vec<usize>> = vec![Vec::new(); g_stripes];
        let mut bad_parity_per_stripe: Vec<Vec<usize>> = vec![Vec::new(); g_stripes];
        for s in 0..g_stripes {
            for r in 0..m {
                let p_idx = (stripe_base + s) * m + r;
                let off = parity_off + (p_idx as u64) * (sector_size as u64);
                file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                file.read_exact(&mut sec_buf).map_err(|e| e.to_string())?;
                let mut h = Crc32::new();
                h.update(&sec_buf);
                if h.finalize() == sector_crcs[num_data + p_idx] {
                    good_parity_per_stripe[s].push(r);
                } else {
                    bad_parity_per_stripe[s].push(r);
                }
            }
        }

        // 3. Восстанавливаем повреждённые полосы данных методом стираний Рида–Соломона
        for s in 0..g_stripes {
            let bad_cols = &bad_data_per_stripe[s];
            let k_s = (g_len - 1 - s) / g_stripes + 1;
            if !bad_cols.is_empty() {
                let e = bad_cols.len();
                if good_parity_per_stripe[s].len() < e {
                    return Err(format!(
                        "Слишком много повреждений в полосе #{} ({} повреждено, доступно {} исправных секторов чётности)",
                        stripe_base + s,
                        e,
                        good_parity_per_stripe[s].len()
                    ));
                }
                let chosen_parities = &good_parity_per_stripe[s][..e];
                let mut rhs = vec![vec![0u8; sector_size]; e];
                for (i, &r) in chosen_parities.iter().enumerate() {
                    let p_idx = (stripe_base + s) * m + r;
                    let off = parity_off + (p_idx as u64) * (sector_size as u64);
                    file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                    file.read_exact(&mut rhs[i]).map_err(|e| e.to_string())?;
                }

                // Вычитаем вклад всех исправных секторов данных этой полосы
                for col in 0..k_s {
                    if bad_cols.contains(&col) {
                        continue;
                    }
                    let sec_idx = g_start + col * g_stripes + s;
                    read_padded_sector(file, hdr.protected_len, sec_idx, sector_size, &mut sec_buf)?;
                    for (i, &r) in chosen_parities.iter().enumerate() {
                        let coeff = cauchy_coeff(t, r, col, m);
                        gf_mul_add_slice(t, &mut rhs[i], &sec_buf, coeff);
                    }
                }

                // Строим и обращаем подматрицу Коши e × e (гарантированно невырожденную в GF(2^8))
                let mut mat = vec![vec![0u8; e]; e];
                for i in 0..e {
                    for j in 0..e {
                        mat[i][j] = cauchy_coeff(t, chosen_parities[i], bad_cols[j], m);
                    }
                }
                let inv = invert_gf_matrix(t, &mat)?;

                // Восстанавливаем каждый повреждённый сектор данных и записываем обратно
                for (j, &col) in bad_cols.iter().enumerate() {
                    let mut rec = vec![0u8; sector_size];
                    for i in 0..e {
                        gf_mul_add_slice(t, &mut rec, &rhs[i], inv[j][i]);
                    }
                    let sec_idx = g_start + col * g_stripes + s;
                    let mut vh = Crc32::new();
                    vh.update(&rec);
                    if vh.finalize() != sector_crcs[sec_idx] {
                        return Err(format!(
                            "Восстановленный сектор #{} не прошёл проверку CRC32 (вероятно повреждено больше секторов или смещён размер файла)",
                            sec_idx
                        ));
                    }
                    let off = (sec_idx as u64) * (sector_size as u64);
                    let real_len = hdr.protected_len.saturating_sub(off).min(sector_size as u64) as usize;
                    file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                    file.write_all(&rec[..real_len]).map_err(|e| e.to_string())?;
                    repaired_data_sectors += 1;
                }
            }

            // 4. Восстанавливаем повреждённые сектора чётности этой полосы (теперь все данные полосы целы!)
            if !bad_parity_per_stripe[s].is_empty() {
                for &r in &bad_parity_per_stripe[s] {
                    let mut p_rec = vec![0u8; sector_size];
                    for col in 0..k_s {
                        let sec_idx = g_start + col * g_stripes + s;
                        read_padded_sector(file, hdr.protected_len, sec_idx, sector_size, &mut sec_buf)?;
                        let coeff = cauchy_coeff(t, r, col, m);
                        gf_mul_add_slice(t, &mut p_rec, &sec_buf, coeff);
                    }
                    let p_idx = (stripe_base + s) * m + r;
                    let off = parity_off + (p_idx as u64) * (sector_size as u64);
                    file.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                    file.write_all(&p_rec).map_err(|e| e.to_string())?;
                    repaired_parity_sectors += 1;
                }
            }
        }
        stripe_base += g_stripes;
        done_data_sectors += g_len;
        // Фаза проверки/ремонта групп занимает 0..90%, оставшиеся 10% — метаданные NSRR и итоговый CRC32
        let raw_done = (done_data_sectors as u64)
            .saturating_mul(sector_size as u64)
            .min(hdr.protected_len)
            .min(usize::MAX as u64) as usize;
        let scaled_done = ((raw_done as u128 * 9) / 10) as usize;
        on_progress(g_idx + 1, total_groups + 1, scaled_done, total_bytes_usize.max(1));
    }

    // 5. Проверяем и восстанавливаем повреждённые копии заголовка и таблиц CRC32 (если пострадала одна из копий)
    let hdr_bytes = hdr.to_bytes();
    let mut cur_h1 = [0u8; NSRR_HEADER_LEN];
    file.seek(SeekFrom::Start(hdr.protected_len)).map_err(|e| e.to_string())?;
    file.read_exact(&mut cur_h1).map_err(|e| e.to_string())?;
    let hdr1_ok = cur_h1 == hdr_bytes;
    if !hdr1_ok {
        file.seek(SeekFrom::Start(hdr.protected_len)).map_err(|e| e.to_string())?;
        file.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
    }

    let mut cur_h2 = [0u8; NSRR_HEADER_LEN];
    file.seek(SeekFrom::Start(file_len - NSRR_HEADER_LEN as u64)).map_err(|e| e.to_string())?;
    file.read_exact(&mut cur_h2).map_err(|e| e.to_string())?;
    let hdr2_ok = cur_h2 == hdr_bytes;
    if !hdr2_ok {
        file.seek(SeekFrom::Start(file_len - NSRR_HEADER_LEN as u64)).map_err(|e| e.to_string())?;
        file.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
    }

    if !crc1_ok || !crc2_ok {
        let mut crc_tbl_bytes = Vec::with_capacity(crc_section_len as usize);
        for &c in &sector_crcs {
            crc_tbl_bytes.extend_from_slice(&c.to_le_bytes());
        }
        let mut tbl_h = Crc32::new();
        tbl_h.update(&crc_tbl_bytes);
        crc_tbl_bytes.extend_from_slice(&tbl_h.finalize().to_le_bytes());
        if !crc1_ok {
            file.seek(SeekFrom::Start(crc1_off)).map_err(|e| e.to_string())?;
            file.write_all(&crc_tbl_bytes).map_err(|e| e.to_string())?;
        }
        if !crc2_ok {
            file.seek(SeekFrom::Start(crc2_off)).map_err(|e| e.to_string())?;
            file.write_all(&crc_tbl_bytes).map_err(|e| e.to_string())?;
        }
    }
    let repaired_metadata = !hdr1_ok || !hdr2_ok || !crc1_ok || !crc2_ok;

    // 6. Финальная сквозная проверка CRC32 всего защищённого диапазона [0..protected_len]
    file.flush().map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut final_h = Crc32::new();
    let mut io_buf = vec![0u8; 256 * 1024];
    let mut rem = hdr.protected_len;
    while rem > 0 {
        let want = rem.min(io_buf.len() as u64) as usize;
        file.read_exact(&mut io_buf[..want]).map_err(|e| e.to_string())?;
        final_h.update(&io_buf[..want]);
        rem -= want as u64;
    }
    let actual_crc = final_h.finalize();
    if actual_crc != hdr.protected_crc {
        return Err(format!(
            "Итоговый CRC32 архива не совпал после восстановления (ожидалось {:08X}, получено {:08X})",
            hdr.protected_crc, actual_crc
        ));
    }
    on_progress(total_groups + 1, total_groups + 1, total_bytes_usize, total_bytes_usize.max(1));

    Ok(RepairReport {
        had_journal_recovery: false,
        had_recovery_record: true,
        rr_pct: hdr.rr_pct,
        total_data_sectors: hdr.num_data,
        damaged_data_sectors,
        repaired_data_sectors,
        repaired_parity_sectors,
        repaired_metadata,
        verified_ok: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn gf256_field_and_cauchy_matrix_invertibility() {
        let t = gf_tables();
        for a in 1u8..=255 {
            let inv = gf_inv(t, a);
            assert_eq!(gf_mul(t, a, inv), 1, "a * inv(a) != 1 for {}", a);
        }
        // Проверяем обратимость произвольной 8×8 подматрицы Коши для m = 12, k = 240
        let m = 12usize;
        let rows = [0, 1, 3, 5, 6, 8, 10, 11];
        let cols = [0, 7, 19, 44, 100, 155, 200, 239];
        let mut mat = vec![vec![0u8; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                mat[i][j] = cauchy_coeff(t, rows[i], cols[j], m);
            }
        }
        let inv = invert_gf_matrix(t, &mat).expect("Cauchy submatrix must be invertible");
        for i in 0..8 {
            for j in 0..8 {
                let mut sum = 0u8;
                for k in 0..8 {
                    sum ^= gf_mul(t, mat[i][k], inv[k][j]);
                }
                assert_eq!(sum, if i == j { 1 } else { 0 });
            }
        }
    }

    #[test]
    fn recovery_record_repairs_header_burst_and_parity_damage() {
        let dir = std::env::temp_dir().join(format!("nscomp_ecc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.nsc");

        // 1.5 МБ псевдослучайных данных (~384 сектора по 4 КиБ -> 2 полосы при rr=5, m=12)
        let mut orig = vec![0u8; 1_500_123];
        let mut s = 0x1234_5678u32;
        for b in &mut orig {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }
        {
            let mut f = OpenOptions::new().create(true).truncate(true).read(true).write(true).open(&path).unwrap();
            f.write_all(&orig).unwrap();
            let hdr = append_recovery_record_to_file(&mut f, orig.len() as u64, 5).unwrap();
            assert_eq!(hdr.protected_len, orig.len() as u64);
            assert_eq!(hdr.sector_size, 4096);
        }

        // Повреждаем:
        // - заголовок (первые 64 байта зануляем полностью!)
        // - сплошной burst 40 КиБ (10 подряд идущих секторов по 4 КиБ в середине!)
        // - последние 48 байт файла (футер NSRR!)
        // - 2 сектора чётности внутри NSRR
        {
            let mut raw = fs::read(&path).unwrap();
            for b in &mut raw[0..64] {
                *b = 0;
            }
            for b in &mut raw[500_000..540_000] {
                *b ^= 0xA5;
            }
            let len = raw.len();
            for b in &mut raw[len - 48..len] {
                *b = 0xFF;
            }
            // Повреждаем также 1 сектор чётности и 1 байт в crc_table_1
            let rr_start = orig.len();
            raw[rr_start + NSRR_HEADER_LEN + 10] ^= 0xFF;
            raw[rr_start + NSRR_HEADER_LEN + 4096] ^= 0x55;
            fs::write(&path, &raw).unwrap();
        }

        let rep = repair_file_with_recovery_record(&path).expect("ECC repair must succeed");
        assert!(rep.verified_ok);
        assert!(rep.repaired_data_sectors >= 11);

        let restored = fs::read(&path).unwrap();
        assert_eq!(&restored[..orig.len()], orig.as_slice(), "repaired data must match original byte-for-byte");

        // Повторная проверка уже здорового архива должна вернуть 0 повреждений
        let rep2 = repair_file_with_recovery_record(&path).expect("second verify must succeed");
        assert_eq!(rep2.damaged_data_sectors, 0);
        assert_eq!(rep2.repaired_data_sectors, 0);
        assert_eq!(rep2.repaired_parity_sectors, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
