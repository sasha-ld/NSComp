use crate::codec::{self, BlockStats, CompressMode};
use argon2::{Algorithm, Argon2, Params, Version};
use chacha20poly1305::{
    aead::{Aead, KeyInit},
    ChaCha20Poly1305, Nonce,
};
use crc32fast::Hasher as Crc32;
use flate2::read::GzDecoder;
use std::convert::TryInto;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};
use walkdir::WalkDir;

#[cfg(windows)]
fn win_long_path(p: &Path) -> PathBuf {
    let s = p.as_os_str().to_string_lossy();
    if s.len() < 240 || s.starts_with(r"\\?\") {
        return p.to_path_buf();
    }
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().map(|c| c.join(p)).unwrap_or_else(|_| p.to_path_buf())
    };
    // Лексически нормализуем '.' и '..', т.к. префикс \\?\ в ядре Windows отключает их разбор (иначе os error 123)
    let mut clean = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    let norm = clean.to_string_lossy().replace('/', r"\");
    if let Some(rest) = norm.strip_prefix(r"\\") {
        PathBuf::from(format!(r"\\?\UNC\{}", rest))
    } else {
        PathBuf::from(format!(r"\\?\{}", norm))
    }
}

#[cfg(not(windows))]
fn win_long_path(p: &Path) -> PathBuf {
    p.to_path_buf()
}

fn open_input_file(p: &Path) -> io::Result<File> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE — позволяет читать открытые логи и файлы IDE
        OpenOptions::new()
            .read(true)
            .share_mode(0x0000_0001 | 0x0000_0002 | 0x0000_0004)
            .open(win_long_path(p))
    }
    #[cfg(not(windows))]
    {
        File::open(p)
    }
}

fn create_output_file(p: &Path) -> io::Result<File> {
    let lp = win_long_path(p);
    File::create(lp)
}

#[inline]
fn apply_mtime(file: &File, mtime: u64) {
    if mtime > 0 {
        let _ = file.set_modified(UNIX_EPOCH + Duration::from_secs(mtime));
    }
}

pub const ARCHIVE_MAGIC: &[u8; 4] = b"NSCA";
const FLAG_ENCRYPTED: u8 = 1;
const FLAG_CHUNKED: u8 = 2;
const STREAM_BUF_SIZE: usize = 1_048_576; // 1 МБ буфер чтения/записи файлов

#[inline]
fn derive_chunk_nonce(base: &[u8; 12], idx: u64) -> [u8; 12] {
    let mut n = *base;
    let ib = idx.to_le_bytes();
    for i in 0..8 {
        n[i] ^= ib[i];
    }
    n
}

#[derive(Clone, Debug)]
pub struct ArchiveEntry {
    pub path: String,
    pub is_dir: bool,
    pub size: u64,
    pub compressed_size: Option<u64>,
    pub mtime: u64,
    pub crc32: u32,
}

#[derive(Clone, Debug)]
pub struct ArchiveInfo {
    pub format: String,
    pub encrypted: bool,
    pub archive_size: u64,
    pub total_uncompressed: u64,
    pub entries: Vec<ArchiveEntry>,
}

#[derive(Clone, Debug)]
pub struct PackSummary {
    pub files_count: usize,
    pub dirs_count: usize,
    pub total_input_bytes: u64,
    pub archive_bytes: u64,
    pub encrypted: bool,
    pub stats: BlockStats,
}

fn write_varint(out: &mut Vec<u8>, mut val: u64) {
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

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("Неожиданный конец оглавления архива".into());
        }
        let b = data[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("Слишком большой varint в оглавлении".into());
        }
    }
}

fn derive_key(password: &str, salt: &[u8; 16]) -> Result<[u8; 32], String> {
    // Argon2id (16 МБ RAM, 2 итерации — быстро для UX, стойко к перебору)
    let params = Params::new(16 * 1024, 2, 1, Some(32))
        .map_err(|e| format!("Ошибка параметров Argon2: {}", e))?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
    let mut key = [0u8; 32];
    argon2
        .hash_password_into(password.as_bytes(), salt, &mut key)
        .map_err(|e| format!("Ошибка генерации ключа: {}", e))?;
    Ok(key)
}

fn is_windows_reserved_name(seg: &str) -> bool {
    let stem = seg.split('.').next().unwrap_or(seg);
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn sanitize_rel_path(raw: &str) -> Result<PathBuf, String> {
    let normalized = raw.replace('\\', "/");
    let mut out = PathBuf::new();
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s.contains(':') || s.contains('\0') {
                    return Err(format!("Небезопасный символ в пути архива: {}", raw));
                }
                if s.ends_with('.') || s.ends_with(' ') || is_windows_reserved_name(&s) {
                    return Err(format!("Недопустимое имя файла в архиве: {}", raw));
                }
                out.push(seg);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Небезопасный путь в архиве: {}", raw));
            }
        }
    }
    if out.as_os_str().is_empty() {
        return Err("Пустой путь файла в архиве".into());
    }
    Ok(out)
}

fn serialize_toc(entries: &[ArchiveEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(entries.len() * 48 + 8);
    write_varint(&mut out, entries.len() as u64);
    for e in entries {
        let pbytes = e.path.as_bytes();
        write_varint(&mut out, pbytes.len() as u64);
        out.extend_from_slice(pbytes);
        out.push(if e.is_dir { 1 } else { 0 });
        write_varint(&mut out, e.size);
        write_varint(&mut out, e.mtime);
        out.extend_from_slice(&e.crc32.to_le_bytes());
    }
    out
}

fn deserialize_toc(data: &[u8]) -> Result<Vec<ArchiveEntry>, String> {
    let mut pos = 0usize;
    let count = read_varint(data, &mut pos)? as usize;
    // Одна запись TOC физически занимает >= 7 байт — защита от OOM на повреждённом varint
    let mut entries = Vec::with_capacity(count.min(data.len() / 7));
    for _ in 0..count {
        let plen = read_varint(data, &mut pos)? as usize;
        if pos + plen + 1 > data.len() {
            return Err("Повреждённая запись оглавления".into());
        }
        let path = String::from_utf8(data[pos..pos + plen].to_vec())
            .map_err(|_| "Некорректная UTF-8 строка пути в оглавлении".to_string())?;
        pos += plen;
        let is_dir = data[pos] != 0;
        pos += 1;
        let size = read_varint(data, &mut pos)?;
        let mtime = read_varint(data, &mut pos)?;
        if pos + 4 > data.len() {
            return Err("Повреждённый CRC32 в оглавлении".into());
        }
        let crc32 = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        entries.push(ArchiveEntry {
            path,
            is_dir,
            size,
            compressed_size: None,
            mtime,
            crc32,
        });
    }
    Ok(entries)
}

fn file_mtime(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Потоково упаковывает произвольный список файлов и папок в solid-архив `.nsc` (формат NSCA Chunked + NS12).
/// Пиковое потребление ОЗУ ограничено размером solid-чанка (~128 МБ), даже для многогигабайтных папок.
/// Если передан `password`, шифрует каждый чанк и оглавление (имена файлов скрыты!) с помощью ChaCha20-Poly1305.
fn canonical_compare_key(p: &Path) -> String {
    let abs = if p.exists() {
        fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
    } else if let Some(fname) = p.file_name() {
        let parent = p.parent().filter(|par| !par.as_os_str().is_empty());
        let base = match parent {
            Some(par) => fs::canonicalize(par).unwrap_or_else(|_| {
                std::env::current_dir().map(|c| c.join(par)).unwrap_or_else(|_| par.to_path_buf())
            }),
            None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        };
        base.join(fname)
    } else {
        p.to_path_buf()
    };
    let s = abs.to_string_lossy().replace('\\', "/");
    let trimmed = s.strip_prefix("//?/").unwrap_or(&s);
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

pub fn create_nsc_archive<F>(
    inputs: &[PathBuf],
    output_path: &Path,
    mode: CompressMode,
    block_size: usize,
    password: Option<&str>,
    on_progress: F,
) -> Result<PackSummary, String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    if inputs.is_empty() {
        return Err("Не выбраны файлы или папки для архивации".into());
    }

    let out_key = canonical_compare_key(output_path);
    let mut seen_rel: std::collections::HashSet<String> = std::collections::HashSet::new();

    let mut entries: Vec<ArchiveEntry> = Vec::new();
    let mut files_count = 0usize;
    let mut dirs_count = 0usize;

    // Сортируем файлы по расширению и имени внутри папок — в solid-архиве это дополнительно улучшает сжатие!
    let mut collected: Vec<(String, PathBuf, bool, u64, u64)> = Vec::new();
    for inp in inputs {
        if !inp.exists() {
            return Err(format!("Путь не найден: {}", inp.display()));
        }
        if canonical_compare_key(inp) == out_key {
            return Err(format!(
                "Выходной архив совпадает с исходным путём: {}",
                output_path.display()
            ));
        }
        let base_name = inp
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "file".into());

        if inp.is_file() {
            let rel_key = if cfg!(windows) {
                base_name.to_ascii_lowercase()
            } else {
                base_name.clone()
            };
            if !seen_rel.insert(rel_key) {
                return Err(format!(
                    "Конфликт имён в архиве: '{}' встречается более одного раза",
                    base_name
                ));
            }
            let meta = fs::metadata(inp).map_err(|e| format!("Ошибка метаданных: {}", e))?;
            collected.push((base_name, inp.clone(), false, file_mtime(&meta), meta.len()));
        } else if inp.is_dir() {
            let dir_key = if cfg!(windows) {
                base_name.to_ascii_lowercase()
            } else {
                base_name.clone()
            };
            if !seen_rel.insert(dir_key) {
                return Err(format!(
                    "Конфликт имён в архиве: папка '{}' встречается более одного раза",
                    base_name
                ));
            }
            let inp_key = canonical_compare_key(inp);
            let inp_prefix = format!("{}/", inp_key.trim_end_matches('/'));
            let out_inside_inp = out_key.starts_with(&inp_prefix);
            let meta = fs::metadata(inp).map_err(|e| format!("Ошибка метаданных: {}", e))?;
            collected.push((base_name.clone(), inp.clone(), true, file_mtime(&meta), 0));
            for entry in WalkDir::new(inp).min_depth(1) {
                let entry = entry.map_err(|e| format!("Ошибка обхода папки: {}", e))?;
                if out_inside_inp && canonical_compare_key(entry.path()) == out_key {
                    return Err(format!(
                        "Выходной архив совпадает с исходным файлом внутри папки: {}",
                        output_path.display()
                    ));
                }
                let rel = entry
                    .path()
                    .strip_prefix(inp)
                    .map_err(|e| e.to_string())?;
                let rel_str = format!(
                    "{}/{}",
                    base_name,
                    rel.to_string_lossy().replace('\\', "/")
                );
                let rel_key = if cfg!(windows) {
                    rel_str.to_ascii_lowercase()
                } else {
                    rel_str.clone()
                };
                if !seen_rel.insert(rel_key) {
                    return Err(format!(
                        "Конфликт имён в архиве: '{}' встречается более одного раза",
                        rel_str
                    ));
                }
                let m = entry.metadata().map_err(|e| e.to_string())?;
                let is_d = entry.file_type().is_dir();
                collected.push((
                    rel_str,
                    entry.path().to_path_buf(),
                    is_d,
                    file_mtime(&m),
                    if is_d { 0 } else { m.len() },
                ));
            }
        }
    }

    // Сначала директории, потом обычные сжимаемые файлы (0), затем Precomp-расширяемые контейнеры (1: docx/xlsx/pdf/zip/png),
    // затем медиа-прекомпрессоры (2: jpg/mp3/wav/bmp), а действительно несжимаемые видео/архивы (3: mp4/mkv/7z/zst/flac) — в самый конец!
    let is_opaque_incompressible_ext = |ext: &str| -> bool {
        matches!(
            ext,
            "mp4" | "mkv" | "avi" | "webm" | "mov" | "ogg" | "opus" | "aac" | "flac" | "7z"
                | "rar" | "xz" | "zst" | "avif" | "heic" | "webp" | "nsc"
        )
    };
    let is_precomp_expandable_ext = |ext: &str| -> bool {
        matches!(
            ext,
            "docx" | "xlsx" | "pptx" | "odt" | "ods" | "epub" | "jar" | "apk" | "zip" | "gz"
                | "pdf" | "png"
        )
    };
    let ext_tier = |ext: &str| -> u8 {
        if is_opaque_incompressible_ext(ext) {
            3
        } else if matches!(ext, "jpg" | "jpeg" | "mp3" | "wav" | "bmp" | "gif") {
            2
        } else if is_precomp_expandable_ext(ext) {
            1
        } else {
            0
        }
    };
    fn strip_cargo_hash(stem: &str) -> &str {
        if let Some(pos) = stem.rfind('-') {
            let suf = &stem[pos + 1..];
            if suf.len() >= 8 && suf.len() <= 24 && suf.bytes().all(|b| b.is_ascii_hexdigit()) {
                return &stem[..pos];
            }
        }
        stem
    }
    fn file_group_and_base(rel_path: &str) -> (String, String, String) {
        let p = Path::new(rel_path);
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_cgu_obj = (ext == "o" || ext == "obj")
            && (stem.ends_with(".rcgu")
                || (stem.len() >= 16
                    && stem.len() <= 32
                    && stem.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())));
        let grp = if is_cgu_obj {
            "_1_coff_cgu".to_string()
        } else {
            match ext.as_str() {
                "rlib" | "lib" | "o" | "obj" => "_1_coff".to_string(),
                "rmeta" => "_2_rmeta".to_string(),
                _ => ext.clone(),
            }
        };
        let base = if is_cgu_obj {
            String::new()
        } else {
            let mut b = strip_cargo_hash(&stem);
            if matches!(grp.as_str(), "_1_coff" | "_2_rmeta" | "pdb" | "dll" | "so" | "dylib") {
                b = b.strip_prefix("lib").unwrap_or(b);
            }
            b.replace('-', "_")
        };
        (ext, grp, base)
    }
    collected.sort_by(|a, b| {
        b.2.cmp(&a.2).then_with(|| {
            let (ext_a, grp_a, base_a) = file_group_and_base(&a.0);
            let (ext_b, grp_b, base_b) = file_group_and_base(&b.0);
            let parent_a = Path::new(&a.0).parent().and_then(|s| s.to_str()).unwrap_or("");
            let parent_b = Path::new(&b.0).parent().and_then(|s| s.to_str()).unwrap_or("");
            ext_tier(&ext_a)
                .cmp(&ext_tier(&ext_b))
                .then_with(|| grp_a.cmp(&grp_b))
                .then_with(|| base_a.cmp(&base_b))
                .then_with(|| b.4.cmp(&a.4))
                .then_with(|| parent_a.cmp(parent_b))
                .then_with(|| ext_a.cmp(&ext_b))
                .then_with(|| a.0.cmp(&b.0))
        })
    });

    let total_input_bytes: u64 = collected.iter().filter(|x| !x.2).map(|x| x.4).sum();
    let total_bytes_usize = total_input_bytes.min(usize::MAX as u64) as usize;

    let pass = password.filter(|p| !p.is_empty());
    let (cipher_opt, nonce_base, salt_opt) = if let Some(pwd) = pass {
        let mut salt = [0u8; 16];
        let mut nbase = [0u8; 12];
        getrandom::getrandom(&mut salt).map_err(|e| format!("Ошибка RNG: {}", e))?;
        getrandom::getrandom(&mut nbase).map_err(|e| format!("Ошибка RNG: {}", e))?;
        let key = derive_key(pwd, &salt)?;
        let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
        (Some(cipher), nbase, Some(salt))
    } else {
        (None, [0u8; 12], None)
    };
    let encrypted = cipher_opt.is_some();

    let out_file = create_output_file(output_path)
        .map_err(|e| format!("Не удалось создать архив {}: {}", output_path.display(), e))?;
    let mut writer = BufWriter::with_capacity(STREAM_BUF_SIZE, out_file);

    let flags = FLAG_CHUNKED | if encrypted { FLAG_ENCRYPTED } else { 0 };
    writer.write_all(ARCHIVE_MAGIC).map_err(|e| e.to_string())?;
    writer.write_all(&[flags]).map_err(|e| e.to_string())?;
    if let Some(salt) = salt_opt {
        writer.write_all(&salt).map_err(|e| e.to_string())?;
        writer.write_all(&nonce_base).map_err(|e| e.to_string())?;
    }
    let toc_meta_pos = writer.stream_position().map_err(|e| e.to_string())?;
    writer.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?; // placeholder toc_offset
    writer.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?; // placeholder chunk_count

    // Адаптируем потолок solid-чанка под объём физической ОЗУ, чтобы не уходить в своп на 8–16 ГБ ноутбуках,
    // сохраняя полные 1.5–2.25 ГиБ на машинах >= 24 ГБ ОЗУ!
    let (solid_soft_target, solid_hard_target): (usize, usize) = if usize::BITS >= 64 {
        let ram_gb = codec::total_system_ram_bytes() / (1024 * 1024 * 1024);
        if ram_gb < 12 {
            (512 * 1024 * 1024, 768 * 1024 * 1024)
        } else if ram_gb < 24 {
            (1024 * 1024 * 1024, 1536 * 1024 * 1024)
        } else {
            (1536 * 1024 * 1024, 2304 * 1024 * 1024)
        }
    } else {
        (256 * 1024 * 1024, 384 * 1024 * 1024)
    };
    let mut solid_buf: Vec<u8> = Vec::with_capacity(solid_soft_target.min(total_bytes_usize.max(4096)));
    let mut read_buf = vec![0u8; STREAM_BUF_SIZE];
    let mut chunk_count = 0u32;
    let mut processed_bytes = 0usize;
    let mut total_stats = BlockStats::default();
    let mut prev_gkey: Option<(String, String)> = None;
    let mut prev_file_len = 0u64;

    // Конвейерная запись: фоновый поток пишет готовый чанк на диск, пока основной читает и сжимает следующий!
    let (write_tx, write_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(1);
    let writer_handle = std::thread::spawn(move || -> Result<BufWriter<File>, String> {
        while let Ok(payload) = write_rx.recv() {
            writer
                .write_all(&(payload.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            writer.write_all(&payload).map_err(|e| e.to_string())?;
        }
        Ok(writer)
    });
    let mut write_tx_opt = Some(write_tx);
    let mut writer_handle_opt = Some(writer_handle);

    let flush_chunk = |buf: &mut Vec<u8>,
                           chunk_is_opaque: bool,
                           tx: &std::sync::mpsc::SyncSender<Vec<u8>>,
                           chunk_count: &mut u32,
                           processed_bytes: &mut usize,
                           total_stats: &mut BlockStats|
     -> Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        if codec::is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        let base_done = *processed_bytes;
        let chunk_len_uncomp = buf.len();
        let (comp, st) = if chunk_is_opaque {
            let raw_stream = codec::wrap_raw_stream(buf, block_size);
            let blocks_cnt = (chunk_len_uncomp + block_size - 1) / block_size;
            let cur = (base_done + chunk_len_uncomp).min(total_bytes_usize);
            on_progress(blocks_cnt, blocks_cnt, cur, total_bytes_usize.max(1));
            (raw_stream, BlockStats { raw: blocks_cnt, ..BlockStats::default() })
        } else {
            codec::compress_bytes_with_progress(buf, mode, block_size, |db, tb, dbytes, tbytes| {
                // Масштабируем прогресс пропорционально исходному чанку (до LRM), чтобы % и МБ/с не занижались при сильной дедупликации
                let scaled = if tbytes > 0 {
                    ((chunk_len_uncomp as u128 * dbytes as u128) / tbytes as u128) as usize
                } else {
                    0
                };
                let cur = (base_done + scaled).min(total_bytes_usize);
                on_progress(db, tb, cur, total_bytes_usize.max(1));
            })
        };
        if codec::is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        total_stats.raw += st.raw;
        total_stats.bwt_ns += st.bwt_ns;
        total_stats.lzp += st.lzp;
        total_stats.lz += st.lz;
        total_stats.precomp += st.precomp;

        let payload = if let Some(ref cipher) = cipher_opt {
            let nonce = derive_chunk_nonce(&nonce_base, *chunk_count as u64);
            cipher
                .encrypt(Nonce::from_slice(&nonce), comp.as_ref())
                .map_err(|_| "Ошибка шифрования чанка данных".to_string())?
        } else {
            comp
        };

        tx.send(payload)
            .map_err(|_| "Ошибка записи чанка в фоновый поток".to_string())?;

        *chunk_count += 1;
        *processed_bytes = (base_done + chunk_len_uncomp).min(total_bytes_usize);
        buf.clear();
        Ok(())
    };

    let mut chunk_is_opaque = false;
    let mut chunk_has_expandable = false;

    let run_res: Result<PackSummary, String> = (|| {
        for (rel_path, full_path, is_dir, mtime, est_len) in collected {
            if codec::is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            if is_dir {
                dirs_count += 1;
                entries.push(ArchiveEntry {
                    path: rel_path,
                    is_dir: true,
                    size: 0,
                    compressed_size: None,
                    mtime,
                    crc32: 0,
                });
            } else {
                let (ext, grp, base) = file_group_and_base(&rel_path);
                let file_is_opaque = is_opaque_incompressible_ext(&ext);
                let file_is_expandable = is_precomp_expandable_ext(&ext);
                let gkey = (grp, base);
                let est_usize = est_len.min(usize::MAX as u64) as usize;
                let group_changed = prev_gkey.as_ref().map(|p| p != &gkey).unwrap_or(false);
                // Для Precomp-расширяемых контейнеров (docx/xlsx/pdf/zip/png) держим потолок 96-128 МиБ,
                // чтобы их распакованные XML не упирались в 512 МиБ лимит precomp_encode!
                let cur_soft = if chunk_has_expandable || file_is_expandable {
                    solid_soft_target.min(96 * 1024 * 1024)
                } else {
                    solid_soft_target
                };
                let cur_hard = if chunk_has_expandable || file_is_expandable {
                    solid_hard_target.min(128 * 1024 * 1024)
                } else if file_is_opaque {
                    solid_hard_target.min(256 * 1024 * 1024)
                } else {
                    solid_hard_target
                };
                if !solid_buf.is_empty()
                    && (file_is_opaque != chunk_is_opaque
                        || (solid_buf.len() >= cur_soft && group_changed && est_len != prev_file_len)
                        || solid_buf.len().saturating_add(est_usize) > cur_hard)
                {
                    flush_chunk(
                        &mut solid_buf,
                        chunk_is_opaque,
                        write_tx_opt.as_ref().unwrap(),
                        &mut chunk_count,
                        &mut processed_bytes,
                        &mut total_stats,
                    )?;
                    chunk_has_expandable = false;
                }
                if solid_buf.is_empty() {
                    chunk_is_opaque = file_is_opaque;
                }
                if file_is_expandable {
                    chunk_has_expandable = true;
                }
                prev_gkey = Some(gkey);
                prev_file_len = est_len;

                let f = open_input_file(&full_path)
                    .map_err(|e| format!("Не удалось открыть {}: {}", full_path.display(), e))?;
                let mut reader = BufReader::with_capacity(STREAM_BUF_SIZE, f);
                let mut hasher = Crc32::new();
                let mut file_sz = 0u64;

                loop {
                    if codec::is_cancelled() {
                        return Err("Операция отменена пользователем".into());
                    }
                    let n = reader
                        .read(&mut read_buf)
                        .map_err(|e| format!("Ошибка чтения {}: {}", full_path.display(), e))?;
                    if n == 0 {
                        break;
                    }
                    let slice = &read_buf[..n];
                    hasher.update(slice);
                    file_sz += n as u64;

                    let mut off = 0usize;
                    while off < n {
                        let space = cur_hard.saturating_sub(solid_buf.len()).max(1);
                        let take = space.min(n - off);
                        solid_buf.extend_from_slice(&slice[off..off + take]);
                        off += take;
                        if solid_buf.len() >= cur_hard {
                            flush_chunk(
                                &mut solid_buf,
                                chunk_is_opaque,
                                write_tx_opt.as_ref().unwrap(),
                                &mut chunk_count,
                                &mut processed_bytes,
                                &mut total_stats,
                            )?;
                            chunk_has_expandable = file_is_expandable;
                        }
                    }
                }

                files_count += 1;
                entries.push(ArchiveEntry {
                    path: rel_path,
                    is_dir: false,
                    size: file_sz,
                    compressed_size: None,
                    mtime,
                    crc32: hasher.finalize(),
                });
            }
        }

        flush_chunk(
            &mut solid_buf,
            chunk_is_opaque,
            write_tx_opt.as_ref().unwrap(),
            &mut chunk_count,
            &mut processed_bytes,
            &mut total_stats,
        )?;

        drop(write_tx_opt.take());
        let mut writer = writer_handle_opt
            .take()
            .unwrap()
            .join()
            .map_err(|_| "Паника фонового потока записи архива".to_string())??;

        let toc_offset = writer.stream_position().map_err(|e| e.to_string())?;
        let toc_raw = serialize_toc(&entries);
        let (toc_comp, _) = codec::compress_bytes_with_progress(&toc_raw, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        let toc_payload = if let Some(ref cipher) = cipher_opt {
            let nonce_toc = derive_chunk_nonce(&nonce_base, u64::MAX);
            cipher
                .encrypt(Nonce::from_slice(&nonce_toc), toc_comp.as_ref())
                .map_err(|_| "Ошибка шифрования оглавления".to_string())?
        } else {
            toc_comp
        };

        writer
            .write_all(&(toc_payload.len() as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer.write_all(&toc_payload).map_err(|e| e.to_string())?;
        let archive_bytes = writer.stream_position().map_err(|e| e.to_string())?;

        writer
            .seek(SeekFrom::Start(toc_meta_pos))
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&toc_offset.to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&chunk_count.to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;

        on_progress(1, 1, total_bytes_usize, total_bytes_usize.max(1));

        Ok(PackSummary {
            files_count,
            dirs_count,
            total_input_bytes,
            archive_bytes,
            encrypted,
            stats: total_stats,
        })
    })();

    if run_res.is_err() {
        drop(write_tx_opt);
        if let Some(h) = writer_handle_opt {
            let _ = h.join();
        }
        let _ = fs::remove_file(win_long_path(output_path));
    }
    run_res
}

fn parse_nsca_parts<'a>(
    raw: &'a [u8],
    password: Option<&str>,
) -> Result<(Vec<ArchiveEntry>, Vec<u8>, bool), String> {
    if raw.len() < 9 || &raw[0..4] != ARCHIVE_MAGIC {
        return Err("Некорректный формат архива NSCA".into());
    }
    let flags = raw[4];
    let encrypted = (flags & FLAG_ENCRYPTED) != 0;

    if encrypted {
        if raw.len() < 49 {
            return Err("Повреждённый зашифрованный архив NSCA".into());
        }
        let pwd = password
            .filter(|p| !p.is_empty())
            .ok_or_else(|| "PASSWORD_REQUIRED".to_string())?;
        let salt: [u8; 16] = raw[5..21].try_into().unwrap();
        let nonce_toc: [u8; 12] = raw[21..33].try_into().unwrap();
        let nonce_data: [u8; 12] = raw[33..45].try_into().unwrap();
        let enc_toc_len = u32::from_le_bytes(raw[45..49].try_into().unwrap()) as usize;
        if 49 + enc_toc_len > raw.len() {
            return Err("Повреждённое зашифрованное оглавление".into());
        }
        let key = derive_key(pwd, &salt)?;
        let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
        let toc_comp = cipher
            .decrypt(Nonce::from_slice(&nonce_toc), &raw[49..49 + enc_toc_len])
            .map_err(|_| "Неверный пароль или повреждённый архив".to_string())?;
        let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
        let entries = deserialize_toc(&toc_raw)?;
        let data_comp = cipher
            .decrypt(Nonce::from_slice(&nonce_data), &raw[49 + enc_toc_len..])
            .map_err(|_| "Неверный пароль или повреждённые данные архива".to_string())?;
        Ok((entries, data_comp, true))
    } else {
        let toc_len = u32::from_le_bytes(raw[5..9].try_into().unwrap()) as usize;
        if 9 + toc_len > raw.len() {
            return Err("Повреждённое оглавление NSCA".into());
        }
        let toc_raw = codec::decompress_bytes_with_progress(&raw[9..9 + toc_len], |_, _, _, _| {})?;
        let entries = deserialize_toc(&toc_raw)?;
        Ok((entries, raw[9 + toc_len..].to_vec(), false))
    }
}

/// Читает оглавление любого поддерживаемого архива (`.nsc` NSCA/NS11, `.zip`, `.7z`, `.tar`, `.tar.gz`/`.tgz`).
pub fn list_any_archive(path: &Path, password: Option<&str>) -> Result<ArchiveInfo, String> {
    let meta = fs::metadata(path).map_err(|e| format!("Файл не найден: {}", e))?;
    let archive_size = meta.len();

    let mut head = [0u8; 8];
    let mut f = File::open(path).map_err(|e| format!("Ошибка открытия файла: {}", e))?;
    let nread = f.read(&mut head).map_err(|e| e.to_string())?;

    // 1. Наш контейнер NSCA (читаем ТОЛЬКО заголовок + оглавление без загрузки всего архива в RAM!)
    if nread >= 5 && &head[0..4] == ARCHIVE_MAGIC {
        let flags = head[4];
        let encrypted = (flags & FLAG_ENCRYPTED) != 0;
        let chunked = (flags & FLAG_CHUNKED) != 0;
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let mut hdr5 = [0u8; 5];
        f.read_exact(&mut hdr5).map_err(|e| e.to_string())?;

        if chunked {
            let (cipher_opt, nonce_base) = if encrypted {
                let pwd = password
                    .filter(|p| !p.is_empty())
                    .ok_or_else(|| "PASSWORD_REQUIRED".to_string())?;
                let mut salt = [0u8; 16];
                let mut nbase = [0u8; 12];
                f.read_exact(&mut salt)
                    .map_err(|_| "Повреждённый зашифрованный заголовок NSCA".to_string())?;
                f.read_exact(&mut nbase)
                    .map_err(|_| "Повреждённый зашифрованный заголовок NSCA".to_string())?;
                let key = derive_key(pwd, &salt)?;
                let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
                (Some(cipher), nbase)
            } else {
                (None, [0u8; 12])
            };

            let mut meta12 = [0u8; 12]; // toc_offset(8) + chunk_count(4)
            f.read_exact(&mut meta12)
                .map_err(|_| "Повреждённый заголовок NSCA Chunked".to_string())?;
            let toc_offset = u64::from_le_bytes(meta12[0..8].try_into().unwrap());
            if toc_offset + 4 > archive_size {
                return Err("Некорректное смещение оглавления NSCA".into());
            }
            f.seek(SeekFrom::Start(toc_offset)).map_err(|e| e.to_string())?;
            let mut len_buf = [0u8; 4];
            f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
            let toc_len = u32::from_le_bytes(len_buf) as usize;
            if toc_offset + 4 + (toc_len as u64) > archive_size {
                return Err("Повреждённое оглавление NSCA".into());
            }
            let mut toc_buf = vec![0u8; toc_len];
            f.read_exact(&mut toc_buf).map_err(|e| e.to_string())?;

            let toc_comp = if let Some(ref cipher) = cipher_opt {
                let nonce_toc = derive_chunk_nonce(&nonce_base, u64::MAX);
                cipher
                    .decrypt(Nonce::from_slice(&nonce_toc), toc_buf.as_ref())
                    .map_err(|_| "Неверный пароль или повреждённый архив".to_string())?
            } else {
                toc_buf
            };
            let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
            let entries = deserialize_toc(&toc_raw)?;
            let total_uncompressed = entries.iter().map(|e| e.size).sum();
            return Ok(ArchiveInfo {
                format: if encrypted {
                    "NSC (NSCA Stream + ChaCha20)".into()
                } else {
                    "NSC (NSCA Stream Solid)".into()
                },
                encrypted,
                archive_size,
                total_uncompressed,
                entries,
            });
        }

        if encrypted {
            let pwd = password
                .filter(|p| !p.is_empty())
                .ok_or_else(|| "PASSWORD_REQUIRED".to_string())?;
            let mut enc_hdr = [0u8; 44]; // salt(16) + nonce_toc(12) + nonce_data(12) + enc_toc_len(4)
            f.read_exact(&mut enc_hdr)
                .map_err(|_| "Повреждённый зашифрованный заголовок NSCA".to_string())?;
            let salt: [u8; 16] = enc_hdr[0..16].try_into().unwrap();
            let nonce_toc: [u8; 12] = enc_hdr[16..28].try_into().unwrap();
            let enc_toc_len = u32::from_le_bytes(enc_hdr[40..44].try_into().unwrap()) as usize;
            if 49u64 + (enc_toc_len as u64) > archive_size {
                return Err("Повреждённое оглавление".into());
            }
            let mut enc_toc = vec![0u8; enc_toc_len];
            f.read_exact(&mut enc_toc).map_err(|e| e.to_string())?;

            let key = derive_key(pwd, &salt)?;
            let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
            let toc_comp = cipher
                .decrypt(Nonce::from_slice(&nonce_toc), enc_toc.as_ref())
                .map_err(|_| "Неверный пароль или повреждённый архив".to_string())?;
            let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
            let entries = deserialize_toc(&toc_raw)?;
            let total_uncompressed = entries.iter().map(|e| e.size).sum();
            return Ok(ArchiveInfo {
                format: "NSC (NSCA + ChaCha20)".into(),
                encrypted: true,
                archive_size,
                total_uncompressed,
                entries,
            });
        } else {
            let mut len_buf = [0u8; 4];
            f.read_exact(&mut len_buf)
                .map_err(|_| "Повреждённый заголовок NSCA".to_string())?;
            let toc_len = u32::from_le_bytes(len_buf) as usize;
            if 9u64 + (toc_len as u64) > archive_size {
                return Err("Повреждённое оглавление NSCA".into());
            }
            let mut toc_comp = vec![0u8; toc_len];
            f.read_exact(&mut toc_comp).map_err(|e| e.to_string())?;
            let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
            let entries = deserialize_toc(&toc_raw)?;
            let total_uncompressed = entries.iter().map(|e| e.size).sum();
            return Ok(ArchiveInfo {
                format: "NSC (NSCA Solid)".into(),
                encrypted: false,
                archive_size,
                total_uncompressed,
                entries,
            });
        }
    }

    // 2. Однофайловый NS12 / NS11 (читаем только 12 байт заголовка!)
    if nread >= 4 && (&head[0..4] == codec::MAGIC || &head[0..4] == codec::MAGIC_V11) {
        let ver_str = if &head[0..4] == codec::MAGIC { "NS12" } else { "NS11" };
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let mut hdr12 = [0u8; 12];
        let orig_len = if f.read_exact(&mut hdr12).is_ok() {
            u64::from_le_bytes(hdr12[4..12].try_into().unwrap())
        } else {
            0
        };
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "file".into());
        let inner_name = fname.strip_suffix(".nsc").unwrap_or(&fname).to_string();
        return Ok(ArchiveInfo {
            format: format!("NSC ({} Single)", ver_str),
            encrypted: false,
            archive_size,
            total_uncompressed: orig_len,
            entries: vec![ArchiveEntry {
                path: inner_name,
                is_dir: false,
                size: orig_len,
                compressed_size: Some(archive_size),
                mtime: file_mtime(&meta),
                crc32: 0,
            }],
        });
    }

    // 3. ZIP
    if nread >= 4 && &head[0..2] == b"PK" {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("Ошибка чтения ZIP: {}", e))?;
        let mut entries = Vec::with_capacity(zip.len());
        let mut total_uncompressed = 0u64;
        let mut encrypted = false;
        for i in 0..zip.len() {
            let zf = zip.by_index_raw(i).map_err(|e| e.to_string())?;
            if zf.encrypted() {
                encrypted = true;
            }
            let sz = zf.size();
            total_uncompressed += sz;
            entries.push(ArchiveEntry {
                path: zf.name().to_string(),
                is_dir: zf.is_dir(),
                size: sz,
                compressed_size: Some(zf.compressed_size()),
                mtime: 0,
                crc32: zf.crc32(),
            });
        }
        return Ok(ArchiveInfo {
            format: "ZIP".into(),
            encrypted,
            archive_size,
            total_uncompressed,
            entries,
        });
    }

    // 4. 7Z
    if nread >= 6 && &head[0..6] == b"7z\xBC\xAF\x27\x1C" {
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let pass_obj = match password.filter(|p| !p.is_empty()) {
            Some(p) => sevenz_rust::Password::from(p),
            None => sevenz_rust::Password::empty(),
        };
        let sz_arch = sevenz_rust::Archive::read(&mut file, archive_size, pass_obj.as_slice())
            .map_err(|e| {
                let s = e.to_string();
                if s.to_lowercase().contains("password") || s.to_lowercase().contains("decrypt") {
                    "PASSWORD_REQUIRED".into()
                } else {
                    format!("Ошибка чтения 7Z: {}", s)
                }
            })?;
        let mut entries = Vec::new();
        let mut total_uncompressed = 0u64;
        for f in &sz_arch.files {
            total_uncompressed += f.size;
            entries.push(ArchiveEntry {
                path: f.name.clone(),
                is_dir: f.is_directory,
                size: f.size,
                compressed_size: None,
                mtime: 0,
                crc32: f.crc as u32,
            });
        }
        return Ok(ArchiveInfo {
            format: "7-Zip (.7z)".into(),
            encrypted: password.filter(|p| !p.is_empty()).is_some(),
            archive_size,
            total_uncompressed,
            entries,
        });
    }

    // 5. TAR.GZ / TGZ
    let lower = path.to_string_lossy().to_lowercase();
    if (nread >= 2 && head[0] == 0x1F && head[1] == 0x8B) || lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let gz = GzDecoder::new(file);
        let mut tar = tar::Archive::new(gz);
        let mut entries = Vec::new();
        let mut total_uncompressed = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка чтения TAR.GZ: {}", e))? {
            let entry = entry.map_err(|e| e.to_string())?;
            let p = entry.path().map_err(|e| e.to_string())?.to_string_lossy().to_string();
            let sz = entry.size();
            total_uncompressed += sz;
            entries.push(ArchiveEntry {
                path: p,
                is_dir: entry.header().entry_type().is_dir(),
                size: sz,
                compressed_size: None,
                mtime: entry.header().mtime().unwrap_or(0),
                crc32: 0,
            });
        }
        return Ok(ArchiveInfo {
            format: "TAR.GZ".into(),
            encrypted: false,
            archive_size,
            total_uncompressed,
            entries,
        });
    }

    // 6. TAR
    if lower.ends_with(".tar") {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut tar = tar::Archive::new(file);
        let mut entries = Vec::new();
        let mut total_uncompressed = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка чтения TAR: {}", e))? {
            let entry = entry.map_err(|e| e.to_string())?;
            let p = entry.path().map_err(|e| e.to_string())?.to_string_lossy().to_string();
            let sz = entry.size();
            total_uncompressed += sz;
            entries.push(ArchiveEntry {
                path: p,
                is_dir: entry.header().entry_type().is_dir(),
                size: sz,
                compressed_size: None,
                mtime: entry.header().mtime().unwrap_or(0),
                crc32: 0,
            });
        }
        return Ok(ArchiveInfo {
            format: "TAR".into(),
            encrypted: false,
            archive_size,
            total_uncompressed,
            entries,
        });
    }

    Err("Неподдерживаемый формат архива (поддерживаются .nsc, .zip, .7z, .tar, .tar.gz)".into())
}

/// Извлекает архив (`.nsc` NSCA/NS11, `.zip`, `.7z`, `.tar`, `.tar.gz`) в `dest_dir`.
/// Проверяет CRC32 каждого файла в NSCA и защищает от path-traversal (`..`).
pub fn extract_any_archive<F>(
    path: &Path,
    dest_dir: &Path,
    password: Option<&str>,
    on_progress: F,
) -> Result<(usize, u64), String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    fs::create_dir_all(dest_dir).map_err(|e| format!("Не удалось создать папку: {}", e))?;

    let mut head = [0u8; 8];
    let mut f = File::open(path).map_err(|e| format!("Ошибка открытия архива: {}", e))?;
    let nread = f.read(&mut head).map_err(|e| e.to_string())?;

    // 1. NSCA (наш многофайловый контейнер — потоковый Chunked или классический)
    if nread >= 5 && &head[0..4] == ARCHIVE_MAGIC {
        let flags = head[4];
        let encrypted = (flags & FLAG_ENCRYPTED) != 0;
        let chunked = (flags & FLAG_CHUNKED) != 0;

        if chunked {
            let meta = fs::metadata(path).map_err(|e| e.to_string())?;
            let archive_size = meta.len();
            let mut f = File::open(path).map_err(|e| e.to_string())?;
            let mut hdr5 = [0u8; 5];
            f.read_exact(&mut hdr5).map_err(|e| e.to_string())?;

            let (cipher_opt, nonce_base) = if encrypted {
                let pwd = password
                    .filter(|p| !p.is_empty())
                    .ok_or_else(|| "PASSWORD_REQUIRED".to_string())?;
                let mut salt = [0u8; 16];
                let mut nbase = [0u8; 12];
                f.read_exact(&mut salt)
                    .map_err(|_| "Повреждённый зашифрованный заголовок NSCA".to_string())?;
                f.read_exact(&mut nbase)
                    .map_err(|_| "Повреждённый зашифрованный заголовок NSCA".to_string())?;
                let key = derive_key(pwd, &salt)?;
                let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
                (Some(cipher), nbase)
            } else {
                (None, [0u8; 12])
            };

            let mut meta12 = [0u8; 12];
            f.read_exact(&mut meta12)
                .map_err(|_| "Повреждённый заголовок NSCA Chunked".to_string())?;
            let toc_offset = u64::from_le_bytes(meta12[0..8].try_into().unwrap());
            let chunk_count = u32::from_le_bytes(meta12[8..12].try_into().unwrap());
            let chunks_start = f.stream_position().map_err(|e| e.to_string())?;

            if toc_offset + 4 > archive_size {
                return Err("Некорректное смещение оглавления NSCA".into());
            }
            f.seek(SeekFrom::Start(toc_offset)).map_err(|e| e.to_string())?;
            let mut len_buf = [0u8; 4];
            f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
            let toc_len = u32::from_le_bytes(len_buf) as usize;
            if toc_offset + 4 + (toc_len as u64) > archive_size {
                return Err("Повреждённое оглавление NSCA".into());
            }
            let mut toc_buf = vec![0u8; toc_len];
            f.read_exact(&mut toc_buf).map_err(|e| e.to_string())?;

            let toc_comp = if let Some(ref cipher) = cipher_opt {
                let nonce_toc = derive_chunk_nonce(&nonce_base, u64::MAX);
                cipher
                    .decrypt(Nonce::from_slice(&nonce_toc), toc_buf.as_ref())
                    .map_err(|_| "Неверный пароль или повреждённый архив".to_string())?
            } else {
                toc_buf
            };
            let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
            let entries = deserialize_toc(&toc_raw)?;
            let total_uncomp: usize = entries
                .iter()
                .map(|e| e.size)
                .sum::<u64>()
                .min(usize::MAX as u64) as usize;

            f.seek(SeekFrom::Start(chunks_start)).map_err(|e| e.to_string())?;
            let mut reader = BufReader::with_capacity(STREAM_BUF_SIZE, f);

            let mut entry_idx = 0usize;
            let mut extracted_files = 0usize;
            let mut extracted_bytes = 0u64;
            let mut cur_file: Option<(BufWriter<File>, Crc32, u64, u32, u64, String)> = None;

            let advance_trivial = |entry_idx: &mut usize,
                                   extracted_files: &mut usize|
             -> Result<(), String> {
                while *entry_idx < entries.len() {
                    let e = &entries[*entry_idx];
                    let rel = sanitize_rel_path(&e.path)?;
                    let target = dest_dir.join(rel);
                    if e.is_dir {
                        fs::create_dir_all(win_long_path(&target))
                            .map_err(|err| format!("Ошибка создания папки: {}", err))?;
                        *entry_idx += 1;
                    } else if e.size == 0 {
                        if let Some(parent) = target.parent() {
                            fs::create_dir_all(win_long_path(parent)).map_err(|err| err.to_string())?;
                        }
                        let out_f = create_output_file(&target)
                            .map_err(|err| format!("Ошибка создания {}: {}", target.display(), err))?;
                        apply_mtime(&out_f, e.mtime);
                        if e.crc32 != 0 {
                            return Err(format!("Ошибка CRC32 для пустого файла {}", e.path));
                        }
                        *extracted_files += 1;
                        *entry_idx += 1;
                    } else {
                        break;
                    }
                }
                Ok(())
            };

            let mut done_bytes = 0usize;
            for c_idx in 0..chunk_count {
                if codec::is_cancelled() {
                    return Err("Операция отменена пользователем".into());
                }
                let mut clen_buf = [0u8; 4];
                reader
                    .read_exact(&mut clen_buf)
                    .map_err(|_| "Неожиданный конец чанка NSCA".to_string())?;
                let clen = u32::from_le_bytes(clen_buf) as usize;
                if (clen as u64) > archive_size {
                    return Err("Некорректный размер чанка NSCA (повреждённый архив)".into());
                }
                let mut cbuf = vec![0u8; clen];
                reader
                    .read_exact(&mut cbuf)
                    .map_err(|_| "Неожиданный конец данных чанка NSCA".to_string())?;

                let comp = if let Some(ref cipher) = cipher_opt {
                    let nonce = derive_chunk_nonce(&nonce_base, c_idx as u64);
                    cipher
                        .decrypt(Nonce::from_slice(&nonce), cbuf.as_ref())
                        .map_err(|_| "Неверный пароль или повреждённый чанк данных".to_string())?
                } else {
                    cbuf
                };

                let base_done = done_bytes;
                let solid = codec::decompress_bytes_with_progress(&comp, |db, tb, dbytes, _| {
                    let cur = (base_done + dbytes).min(total_uncomp);
                    on_progress(db, tb, cur, total_uncomp.max(1));
                })?;
                done_bytes = (base_done + solid.len()).min(total_uncomp);

                let mut off = 0usize;
                while off < solid.len() {
                    if cur_file.is_none() {
                        advance_trivial(&mut entry_idx, &mut extracted_files)?;
                        if entry_idx >= entries.len() {
                            return Err("Лишние данные в solid-потоке NSCA".into());
                        }
                        let e = &entries[entry_idx];
                        let rel = sanitize_rel_path(&e.path)?;
                        let target = dest_dir.join(rel);
                        if let Some(parent) = target.parent() {
                            fs::create_dir_all(win_long_path(parent)).map_err(|err| err.to_string())?;
                        }
                        let out_f = create_output_file(&target)
                            .map_err(|err| format!("Ошибка создания {}: {}", target.display(), err))?;
                        cur_file = Some((
                            BufWriter::with_capacity(STREAM_BUF_SIZE, out_f),
                            Crc32::new(),
                            e.size,
                            e.crc32,
                            e.mtime,
                            e.path.clone(),
                        ));
                        entry_idx += 1;
                    }

                    let finished = if let Some((ref mut w, ref mut hasher, ref mut rem, expected_crc, mtime, ref epath)) = cur_file {
                        let avail = solid.len() - off;
                        let take = (*rem).min(avail as u64) as usize;
                        let slice = &solid[off..off + take];
                        w.write_all(slice)
                            .map_err(|err| format!("Ошибка записи {}: {}", epath, err))?;
                        hasher.update(slice);
                        off += take;
                        *rem -= take as u64;
                        extracted_bytes += take as u64;
                        if *rem == 0 {
                            w.flush().map_err(|err| err.to_string())?;
                            apply_mtime(w.get_ref(), mtime);
                            let actual_crc = hasher.clone().finalize();
                            if actual_crc != expected_crc {
                                return Err(format!(
                                    "Ошибка контрольной суммы CRC32 для файла {} (ожидалось {:08X}, получено {:08X})",
                                    epath, expected_crc, actual_crc
                                ));
                            }
                            extracted_files += 1;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if finished {
                        cur_file = None;
                    }
                }
            }

            if cur_file.is_some() {
                return Err("Неожиданный конец solid-потока при извлечении".into());
            }
            advance_trivial(&mut entry_idx, &mut extracted_files)?;
            if entry_idx < entries.len() {
                return Err("Неожиданный конец solid-потока при извлечении".into());
            }

            on_progress(1, 1, total_uncomp, total_uncomp.max(1));
            return Ok((extracted_files, extracted_bytes));
        }

        let raw = fs::read(path).map_err(|e| e.to_string())?;
        let (entries, data_comp, _) = parse_nsca_parts(&raw, password)?;
        let solid = codec::decompress_bytes_with_progress(&data_comp, on_progress)?;

        let mut offset = 0usize;
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;

        for e in &entries {
            let rel = sanitize_rel_path(&e.path)?;
            let target = dest_dir.join(rel);
            if e.is_dir {
                fs::create_dir_all(&target).map_err(|err| format!("Ошибка создания папки: {}", err))?;
            } else {
                let sz = e.size as usize;
                if offset + sz > solid.len() {
                    return Err("Неожиданный конец solid-потока при извлечении".into());
                }
                let slice = &solid[offset..offset + sz];
                offset += sz;

                // Проверка CRC32 каждого файла!
                let mut hasher = Crc32::new();
                hasher.update(slice);
                let actual_crc = hasher.finalize();
                if actual_crc != e.crc32 {
                    return Err(format!(
                        "Ошибка контрольной суммы CRC32 для файла {} (ожидалось {:08X}, получено {:08X})",
                        e.path, e.crc32, actual_crc
                    ));
                }

                if let Some(parent) = target.parent() {
                    fs::create_dir_all(win_long_path(parent)).map_err(|err| err.to_string())?;
                }
                let mut out_f = create_output_file(&target)
                    .map_err(|err| format!("Ошибка записи {}: {}", target.display(), err))?;
                out_f
                    .write_all(slice)
                    .map_err(|err| format!("Ошибка записи {}: {}", target.display(), err))?;
                apply_mtime(&out_f, e.mtime);
                extracted_files += 1;
                extracted_bytes += e.size;
            }
        }
        return Ok((extracted_files, extracted_bytes));
    }

    // 2. Однофайловый NS12 / NS11
    if nread >= 4 && (&head[0..4] == codec::MAGIC || &head[0..4] == codec::MAGIC_V11) {
        let raw = fs::read(path).map_err(|e| e.to_string())?;
        let dec = codec::decompress_bytes_with_progress(&raw, on_progress)?;
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "restored.bin".into());
        let out_name = fname.strip_suffix(".nsc").unwrap_or(&fname);
        let target = dest_dir.join(out_name);
        fs::write(&target, &dec).map_err(|e| e.to_string())?;
        return Ok((1, dec.len() as u64));
    }

    // 3. ZIP
    if nread >= 4 && &head[0..2] == b"PK" {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("Ошибка ZIP: {}", e))?;
        let total = zip.len();
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        for i in 0..total {
            let mut zf = match password.filter(|p| !p.is_empty()) {
                Some(pwd) => zip.by_index_decrypt(i, pwd.as_bytes()).map_err(|e| format!("Ошибка пароля ZIP: {}", e))?,
                None => zip.by_index(i).map_err(|e| {
                    let s = e.to_string();
                    if s.to_lowercase().contains("password") { "PASSWORD_REQUIRED".into() } else { format!("Ошибка ZIP: {}", s) }
                })?,
            };
            let rel = sanitize_rel_path(zf.name())?;
            let target = dest_dir.join(rel);
            if zf.is_dir() {
                fs::create_dir_all(&target).map_err(|e| e.to_string())?;
            } else {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                let mut out_f = File::create(&target).map_err(|e| e.to_string())?;
                let copied = io::copy(&mut zf, &mut out_f).map_err(|e| e.to_string())?;
                extracted_files += 1;
                extracted_bytes += copied;
            }
            on_progress(i + 1, total, i + 1, total);
        }
        return Ok((extracted_files, extracted_bytes));
    }

    // 4. 7Z (потоково: sanitize_rel_path + win_long_path + is_cancelled, без двойного чтения!)
    if nread >= 6 && &head[0..6] == b"7z\xBC\xAF\x27\x1C" {
        let pass_obj = match password.filter(|p| !p.is_empty()) {
            Some(p) => sevenz_rust::Password::from(p),
            None => sevenz_rust::Password::empty(),
        };
        let mut sz = sevenz_rust::SevenZReader::open(path, pass_obj).map_err(|e| {
            let s = e.to_string();
            if s.to_lowercase().contains("password") || s.to_lowercase().contains("decrypt") {
                "PASSWORD_REQUIRED".into()
            } else {
                format!("Ошибка открытия 7Z: {}", s)
            }
        })?;
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        on_progress(0, 1, 0, 1);
        sz.for_each_entries(|entry, reader| {
            if codec::is_cancelled() {
                return Err(sevenz_rust::Error::Other("Операция отменена пользователем".into()));
            }
            let rel = sanitize_rel_path(entry.name())
                .map_err(|e| sevenz_rust::Error::Other(e.into()))?;
            let target = dest_dir.join(rel);
            if entry.is_directory() {
                fs::create_dir_all(win_long_path(&target))?;
            } else {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(win_long_path(p))?;
                }
                let mut out_f = create_output_file(&target)?;
                let copied = io::copy(reader, &mut out_f)?;
                extracted_files += 1;
                extracted_bytes += copied;
            }
            Ok(true)
        })
        .map_err(|e| format!("Ошибка распаковки 7Z: {}", e))?;
        on_progress(1, 1, 1, 1);
        return Ok((extracted_files, extracted_bytes));
    }

    // 5. TAR.GZ / TGZ или одиночный GZ
    let lower = path.to_string_lossy().to_lowercase();
    if (nread >= 2 && head[0] == 0x1F && head[1] == 0x8B) || lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let is_tar_gz = lower.ends_with(".tar.gz") || lower.ends_with(".tgz") || {
            // Проверяем наличие TAR-сигнатуры "ustar" по смещению 257 в распакованном потоке
            let probe_f = open_input_file(path).map_err(|e| e.to_string())?;
            let mut gz_probe = GzDecoder::new(probe_f);
            let mut hdr512 = [0u8; 512];
            let mut got = 0usize;
            while got < 512 {
                match gz_probe.read(&mut hdr512[got..]) {
                    Ok(0) => break,
                    Ok(k) => got += k,
                    Err(_) => break,
                }
            }
            got >= 263 && &hdr512[257..262] == b"ustar"
        };

        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut gz = GzDecoder::new(file);
        if !is_tar_gz {
            // Одиночный .gz файл (например, dump.sql.gz -> dump.sql)
            let raw_stem = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("output")
                .strip_suffix(".gz")
                .or_else(|| path.file_name().and_then(|s| s.to_str()).and_then(|s| s.strip_suffix(".GZ")))
                .unwrap_or("output.bin");
            let rel = sanitize_rel_path(raw_stem)?;
            let target = dest_dir.join(rel);
            if let Some(p) = target.parent() {
                fs::create_dir_all(win_long_path(p)).map_err(|e| e.to_string())?;
            }
            let mut out_f = create_output_file(&target).map_err(|e| e.to_string())?;
            let copied = io::copy(&mut gz, &mut out_f).map_err(|e| format!("Ошибка GZ: {}", e))?;
            on_progress(1, 1, 1, 1);
            return Ok((1, copied));
        }

        let mut tar = tar::Archive::new(gz);
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка TAR.GZ: {}", e))? {
            if codec::is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            let mut entry = entry.map_err(|e| e.to_string())?;
            let etype = entry.header().entry_type();
            if etype.is_symlink() || etype.is_hard_link() {
                return Err("Небезопасная ссылка (symlink/hardlink) в TAR.GZ архиве".into());
            }
            let rel = sanitize_rel_path(&entry.path().map_err(|e| e.to_string())?.to_string_lossy())?;
            let target = dest_dir.join(rel);
            if etype.is_dir() {
                fs::create_dir_all(win_long_path(&target)).map_err(|e| e.to_string())?;
            } else if etype.is_file() {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(win_long_path(p)).map_err(|e| e.to_string())?;
                }
                let mut out_f = create_output_file(&target).map_err(|e| e.to_string())?;
                let copied = io::copy(&mut entry, &mut out_f).map_err(|e| e.to_string())?;
                extracted_files += 1;
                extracted_bytes += copied;
            }
        }
        on_progress(1, 1, 1, 1);
        return Ok((extracted_files, extracted_bytes));
    }

    // 6. TAR
    if lower.ends_with(".tar") {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut tar = tar::Archive::new(file);
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка TAR: {}", e))? {
            if codec::is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            let mut entry = entry.map_err(|e| e.to_string())?;
            let etype = entry.header().entry_type();
            if etype.is_symlink() || etype.is_hard_link() {
                return Err("Небезопасная ссылка (symlink/hardlink) в TAR архиве".into());
            }
            let rel = sanitize_rel_path(&entry.path().map_err(|e| e.to_string())?.to_string_lossy())?;
            let target = dest_dir.join(rel);
            if etype.is_dir() {
                fs::create_dir_all(win_long_path(&target)).map_err(|e| e.to_string())?;
            } else if etype.is_file() {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(win_long_path(p)).map_err(|e| e.to_string())?;
                }
                let mut out_f = create_output_file(&target).map_err(|e| e.to_string())?;
                let copied = io::copy(&mut entry, &mut out_f).map_err(|e| e.to_string())?;
                extracted_files += 1;
                extracted_bytes += copied;
            }
        }
        on_progress(1, 1, 1, 1);
        return Ok((extracted_files, extracted_bytes));
    }

    Err("Неподдерживаемый формат архива".into())
}

fn normalize_filter_path(s: &str) -> String {
    s.replace('\\', "/").trim_matches('/').to_string()
}

fn matches_any_filter(entry_path: &str, filters: &[String]) -> bool {
    if filters.is_empty() {
        return true;
    }
    let ep = normalize_filter_path(entry_path);
    filters.iter().any(|f| {
        ep == *f || (ep.len() > f.len() && ep.starts_with(f.as_str()) && ep.as_bytes()[f.len()] == b'/')
    })
}

/// Выборочное извлечение конкретных файлов/папок из архива.
/// Для незашифрованного NSCA Chunked пропускает ненужные 1.5–2.25 ГиБ чанки за < 1 мс через seek по 12-байтному заголовку NS12!
pub fn extract_selected_from_archive<F>(
    path: &Path,
    dest_dir: &Path,
    password: Option<&str>,
    selected_paths: &[String],
    on_progress: F,
) -> Result<(usize, u64), String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    let filters: Vec<String> = selected_paths
        .iter()
        .map(|s| normalize_filter_path(s))
        .filter(|s| !s.is_empty())
        .collect();
    if filters.is_empty() {
        return extract_any_archive(path, dest_dir, password, on_progress);
    }

    fs::create_dir_all(win_long_path(dest_dir))
        .map_err(|e| format!("Не удалось создать папку {}: {}", dest_dir.display(), e))?;

    let mut head = [0u8; 8];
    let nread = {
        let mut f = open_input_file(path)
            .map_err(|e| format!("Не удалось открыть {}: {}", path.display(), e))?;
        f.read(&mut head).unwrap_or(0)
    };

    // 1. NSCA (Chunked с быстрым seek по чанкам + legacy)
    if nread >= 5 && &head[0..4] == ARCHIVE_MAGIC {
        let flags = head[4];
        if (flags & FLAG_CHUNKED) != 0 {
            let mut f = open_input_file(path).map_err(|e| e.to_string())?;
            let archive_size = f.metadata().map(|m| m.len()).unwrap_or(0);
            let encrypted = (flags & FLAG_ENCRYPTED) != 0;
            f.seek(SeekFrom::Start(5)).map_err(|e| e.to_string())?;

            let (cipher_opt, nonce_base) = if encrypted {
                let mut salt = [0u8; 16];
                let mut nbase = [0u8; 12];
                f.read_exact(&mut salt)
                    .map_err(|_| "Повреждённый заголовок шифрования NSCA".to_string())?;
                f.read_exact(&mut nbase)
                    .map_err(|_| "Повреждённый заголовок шифрования NSCA".to_string())?;
                let pwd = password.filter(|p| !p.is_empty()).ok_or("PASSWORD_REQUIRED")?;
                let key = derive_key(pwd, &salt)?;
                let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
                (Some(cipher), nbase)
            } else {
                (None, [0u8; 12])
            };

            let mut meta12 = [0u8; 12];
            f.read_exact(&mut meta12)
                .map_err(|_| "Повреждённый заголовок чанков NSCA".to_string())?;
            let toc_offset = u64::from_le_bytes(meta12[0..8].try_into().unwrap());
            let chunk_count = u32::from_le_bytes(meta12[8..12].try_into().unwrap());
            let chunks_start = f.stream_position().map_err(|e| e.to_string())?;

            f.seek(SeekFrom::Start(toc_offset))
                .map_err(|_| "Повреждённое смещение оглавления NSCA".to_string())?;
            let mut tlen_buf = [0u8; 4];
            f.read_exact(&mut tlen_buf)
                .map_err(|_| "Повреждённый размер оглавления NSCA".to_string())?;
            let toc_len = u32::from_le_bytes(tlen_buf) as usize;
            if toc_offset
                .checked_add(4 + toc_len as u64)
                .map(|end| end > archive_size)
                .unwrap_or(true)
            {
                return Err("Некорректный размер оглавления NSCA".into());
            }
            let mut toc_buf = vec![0u8; toc_len];
            f.read_exact(&mut toc_buf)
                .map_err(|_| "Неожиданный конец оглавления NSCA".to_string())?;
            let toc_comp = if let Some(ref cipher) = cipher_opt {
                let nonce_toc = derive_chunk_nonce(&nonce_base, u64::MAX);
                cipher
                    .decrypt(Nonce::from_slice(&nonce_toc), toc_buf.as_ref())
                    .map_err(|_| "Неверный пароль или повреждённый архив".to_string())?
            } else {
                toc_buf
            };
            let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
            let entries = deserialize_toc(&toc_raw)?;

            let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(entries.len());
            let mut wanted_indices: Vec<usize> = Vec::new();
            let mut solid_cursor = 0u64;
            let mut extracted_files = 0usize;
            let mut extracted_bytes = 0u64;
            let mut matched_any = false;
            let mut max_wanted_end = 0u64;
            let mut wanted_total_bytes = 0u64;

            for (idx, e) in entries.iter().enumerate() {
                let want = matches_any_filter(&e.path, &filters);
                if want {
                    matched_any = true;
                }
                if e.is_dir {
                    ranges.push((solid_cursor, solid_cursor));
                    if want {
                        let rel = sanitize_rel_path(&e.path)?;
                        fs::create_dir_all(win_long_path(&dest_dir.join(rel)))
                            .map_err(|err| format!("Ошибка создания папки: {}", err))?;
                    }
                } else if e.size == 0 {
                    ranges.push((solid_cursor, solid_cursor));
                    if want {
                        let rel = sanitize_rel_path(&e.path)?;
                        let target = dest_dir.join(rel);
                        if let Some(parent) = target.parent() {
                            fs::create_dir_all(win_long_path(parent)).map_err(|err| err.to_string())?;
                        }
                        let out_f = create_output_file(&target)
                            .map_err(|err| format!("Ошибка создания {}: {}", target.display(), err))?;
                        apply_mtime(&out_f, e.mtime);
                        if e.crc32 != 0 {
                            return Err(format!("Ошибка CRC32 для пустого файла {}", e.path));
                        }
                        extracted_files += 1;
                    }
                } else {
                    let start = solid_cursor;
                    let end = solid_cursor + e.size;
                    ranges.push((start, end));
                    solid_cursor = end;
                    if want {
                        wanted_indices.push(idx);
                        wanted_total_bytes += e.size;
                        if end > max_wanted_end {
                            max_wanted_end = end;
                        }
                    }
                }
            }

            if wanted_indices.is_empty() {
                if !matched_any {
                    return Err("Указанный путь не найден в архиве".into());
                }
                on_progress(1, 1, 1, 1);
                return Ok((extracted_files, 0));
            }

            f.seek(SeekFrom::Start(chunks_start)).map_err(|e| e.to_string())?;
            let mut reader = BufReader::with_capacity(STREAM_BUF_SIZE, f);
            let mut chunk_solid_off = 0u64;
            let mut active_file: Option<(usize, BufWriter<File>, Crc32)> = None;
            let total_prog = wanted_total_bytes.min(usize::MAX as u64).max(1) as usize;

            for c_idx in 0..chunk_count {
                if chunk_solid_off >= max_wanted_end {
                    break;
                }
                if codec::is_cancelled() {
                    return Err("Операция отменена пользователем".into());
                }
                let mut clen_buf = [0u8; 4];
                reader
                    .read_exact(&mut clen_buf)
                    .map_err(|_| "Неожиданный конец чанка NSCA".to_string())?;
                let clen = u32::from_le_bytes(clen_buf) as usize;
                if (clen as u64) > archive_size {
                    return Err("Некорректный размер чанка NSCA (повреждённый архив)".into());
                }

                // Быстрый пропуск ненужного чанка через 12-байтный заголовок NS12 (0 мс распаковки!)
                let comp = if cipher_opt.is_none() && clen >= 12 {
                    let mut hdr = [0u8; 12];
                    reader
                        .read_exact(&mut hdr)
                        .map_err(|_| "Неожиданный конец заголовка чанка NSCA".to_string())?;
                    if &hdr[0..4] == codec::MAGIC || &hdr[0..4] == codec::MAGIC_V11 {
                        let chunk_orig = u64::from_le_bytes(hdr[4..12].try_into().unwrap());
                        let chunk_end = chunk_solid_off + chunk_orig;
                        let needed = wanted_indices
                            .iter()
                            .any(|&idx| ranges[idx].0 < chunk_end && ranges[idx].1 > chunk_solid_off);
                        if !needed {
                            reader
                                .seek_relative((clen - 12) as i64)
                                .map_err(|e| format!("Ошибка seek по чанку NSCA: {}", e))?;
                            chunk_solid_off = chunk_end;
                            continue;
                        }
                    }
                    let mut cbuf = vec![0u8; clen];
                    cbuf[0..12].copy_from_slice(&hdr);
                    reader
                        .read_exact(&mut cbuf[12..])
                        .map_err(|_| "Неожиданный конец данных чанка NSCA".to_string())?;
                    cbuf
                } else {
                    let mut cbuf = vec![0u8; clen];
                    reader
                        .read_exact(&mut cbuf)
                        .map_err(|_| "Неожиданный конец данных чанка NSCA".to_string())?;
                    if let Some(ref cipher) = cipher_opt {
                        let nonce = derive_chunk_nonce(&nonce_base, c_idx as u64);
                        cipher
                            .decrypt(Nonce::from_slice(&nonce), cbuf.as_ref())
                            .map_err(|_| "Неверный пароль или повреждённый чанк данных".to_string())?
                    } else {
                        cbuf
                    }
                };

                let solid = codec::decompress_bytes_with_progress(&comp, |db, tb, _, _| {
                    let cur = (extracted_bytes as usize).min(total_prog);
                    on_progress(db, tb, cur, total_prog);
                })?;
                let chunk_end = chunk_solid_off + solid.len() as u64;

                for &idx in &wanted_indices {
                    let (f_start, f_end) = ranges[idx];
                    if f_end <= chunk_solid_off || f_start >= chunk_end {
                        continue;
                    }
                    let s_from = f_start.saturating_sub(chunk_solid_off) as usize;
                    let s_to = (f_end.min(chunk_end) - chunk_solid_off) as usize;
                    let slice = &solid[s_from..s_to];
                    let e = &entries[idx];

                    let is_same_active = active_file.as_ref().map(|a| a.0 == idx).unwrap_or(false);
                    if !is_same_active {
                        if active_file.is_some() {
                            return Err("Внутренняя ошибка порядка файлов при выборочном извлечении".into());
                        }
                        let rel = sanitize_rel_path(&e.path)?;
                        let target = dest_dir.join(rel);
                        if let Some(parent) = target.parent() {
                            fs::create_dir_all(win_long_path(parent)).map_err(|err| err.to_string())?;
                        }
                        let out_f = create_output_file(&target)
                            .map_err(|err| format!("Ошибка создания {}: {}", target.display(), err))?;
                        active_file = Some((idx, BufWriter::with_capacity(STREAM_BUF_SIZE, out_f), Crc32::new()));
                    }

                    if let Some((_, ref mut w, ref mut hasher)) = active_file {
                        w.write_all(slice)
                            .map_err(|err| format!("Ошибка записи {}: {}", e.path, err))?;
                        hasher.update(slice);
                        extracted_bytes += slice.len() as u64;
                    }

                    if f_end <= chunk_end {
                        if let Some((_, mut w, hasher)) = active_file.take() {
                            w.flush().map_err(|err| err.to_string())?;
                            apply_mtime(w.get_ref(), e.mtime);
                            let actual_crc = hasher.finalize();
                            if actual_crc != e.crc32 {
                                return Err(format!(
                                    "Ошибка контрольной суммы CRC32 для файла {} (ожидалось {:08X}, получено {:08X})",
                                    e.path, e.crc32, actual_crc
                                ));
                            }
                            extracted_files += 1;
                        }
                    }
                }

                chunk_solid_off = chunk_end;
                on_progress(1, 1, (extracted_bytes as usize).min(total_prog), total_prog);
            }

            if active_file.is_some() {
                return Err("Неожиданный конец solid-потока при выборочном извлечении".into());
            }
            on_progress(1, 1, total_prog, total_prog);
            return Ok((extracted_files, extracted_bytes));
        }

        // Legacy single-chunk NSCA
        let raw = fs::read(path).map_err(|e| e.to_string())?;
        let (entries, data_comp, _) = parse_nsca_parts(&raw, password)?;
        let solid = codec::decompress_bytes_with_progress(&data_comp, on_progress)?;
        let mut offset = 0usize;
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        for e in &entries {
            let want = matches_any_filter(&e.path, &filters);
            if e.is_dir {
                if want {
                    let rel = sanitize_rel_path(&e.path)?;
                    fs::create_dir_all(win_long_path(&dest_dir.join(rel)))
                        .map_err(|err| format!("Ошибка создания папки: {}", err))?;
                }
            } else {
                let sz = e.size as usize;
                if offset + sz > solid.len() {
                    return Err("Неожиданный конец solid-потока при извлечении".into());
                }
                let slice = &solid[offset..offset + sz];
                offset += sz;
                if !want {
                    continue;
                }
                let mut hasher = Crc32::new();
                hasher.update(slice);
                let actual_crc = hasher.finalize();
                if actual_crc != e.crc32 {
                    return Err(format!(
                        "Ошибка контрольной суммы CRC32 для файла {} (ожидалось {:08X}, получено {:08X})",
                        e.path, e.crc32, actual_crc
                    ));
                }
                let rel = sanitize_rel_path(&e.path)?;
                let target = dest_dir.join(rel);
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(win_long_path(parent)).map_err(|err| err.to_string())?;
                }
                let mut out_f = create_output_file(&target)
                    .map_err(|err| format!("Ошибка записи {}: {}", target.display(), err))?;
                out_f
                    .write_all(slice)
                    .map_err(|err| format!("Ошибка записи {}: {}", target.display(), err))?;
                apply_mtime(&out_f, e.mtime);
                extracted_files += 1;
                extracted_bytes += e.size;
            }
        }
        return Ok((extracted_files, extracted_bytes));
    }

    // 2. ZIP selective
    if nread >= 4 && &head[0..2] == b"PK" {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("Ошибка ZIP: {}", e))?;
        let total = zip.len();
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        for i in 0..total {
            if codec::is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            let mut zf = match password.filter(|p| !p.is_empty()) {
                Some(pwd) => zip.by_index_decrypt(i, pwd.as_bytes()).map_err(|e| format!("Ошибка пароля ZIP: {}", e))?,
                None => zip.by_index(i).map_err(|e| {
                    let s = e.to_string();
                    if s.to_lowercase().contains("password") { "PASSWORD_REQUIRED".into() } else { format!("Ошибка ZIP: {}", s) }
                })?,
            };
            if !matches_any_filter(zf.name(), &filters) {
                continue;
            }
            let rel = sanitize_rel_path(zf.name())?;
            let target = dest_dir.join(rel);
            if zf.is_dir() {
                fs::create_dir_all(win_long_path(&target)).map_err(|e| e.to_string())?;
            } else {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(win_long_path(p)).map_err(|e| e.to_string())?;
                }
                let mut out_f = create_output_file(&target).map_err(|e| e.to_string())?;
                let copied = io::copy(&mut zf, &mut out_f).map_err(|e| e.to_string())?;
                extracted_files += 1;
                extracted_bytes += copied;
            }
            on_progress(i + 1, total, i + 1, total);
        }
        return Ok((extracted_files, extracted_bytes));
    }

    // 3. TAR.GZ / TGZ / TAR selective (с защитой от TarSlip и поддержкой отмены)
    let lower = path.to_string_lossy().to_lowercase();
    if (nread >= 2 && head[0] == 0x1F && head[1] == 0x8B) || lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let gz = GzDecoder::new(file);
        let mut tar = tar::Archive::new(gz);
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка TAR.GZ: {}", e))? {
            if codec::is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            let mut entry = entry.map_err(|e| e.to_string())?;
            let raw_name = entry.path().map_err(|e| e.to_string())?.to_string_lossy().to_string();
            if !matches_any_filter(&raw_name, &filters) {
                continue;
            }
            let etype = entry.header().entry_type();
            if etype.is_symlink() || etype.is_hard_link() {
                return Err("Небезопасная ссылка (symlink/hardlink) в TAR.GZ архиве".into());
            }
            let rel = sanitize_rel_path(&raw_name)?;
            let target = dest_dir.join(rel);
            if etype.is_dir() {
                fs::create_dir_all(win_long_path(&target)).map_err(|e| e.to_string())?;
            } else if etype.is_file() {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(win_long_path(p)).map_err(|e| e.to_string())?;
                }
                let mut out_f = create_output_file(&target).map_err(|e| e.to_string())?;
                let copied = io::copy(&mut entry, &mut out_f).map_err(|e| e.to_string())?;
                extracted_files += 1;
                extracted_bytes += copied;
            }
        }
        on_progress(1, 1, 1, 1);
        return Ok((extracted_files, extracted_bytes));
    }

    if lower.ends_with(".tar") {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut tar = tar::Archive::new(file);
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка TAR: {}", e))? {
            if codec::is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            let mut entry = entry.map_err(|e| e.to_string())?;
            let raw_name = entry.path().map_err(|e| e.to_string())?.to_string_lossy().to_string();
            if !matches_any_filter(&raw_name, &filters) {
                continue;
            }
            let etype = entry.header().entry_type();
            if etype.is_symlink() || etype.is_hard_link() {
                return Err("Небезопасная ссылка (symlink/hardlink) в TAR архиве".into());
            }
            let rel = sanitize_rel_path(&raw_name)?;
            let target = dest_dir.join(rel);
            if etype.is_dir() {
                fs::create_dir_all(win_long_path(&target)).map_err(|e| e.to_string())?;
            } else if etype.is_file() {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(win_long_path(p)).map_err(|e| e.to_string())?;
                }
                let mut out_f = create_output_file(&target).map_err(|e| e.to_string())?;
                let copied = io::copy(&mut entry, &mut out_f).map_err(|e| e.to_string())?;
                extracted_files += 1;
                extracted_bytes += copied;
            }
        }
        on_progress(1, 1, 1, 1);
        return Ok((extracted_files, extracted_bytes));
    }

    // 4. 7Z selective (не распаковывает весь архив целиком!)
    if nread >= 6 && &head[0..6] == b"7z\xBC\xAF\x27\x1C" {
        let pass_obj = match password.filter(|p| !p.is_empty()) {
            Some(p) => sevenz_rust::Password::from(p),
            None => sevenz_rust::Password::empty(),
        };
        let mut sz = sevenz_rust::SevenZReader::open(path, pass_obj).map_err(|e| {
            let s = e.to_string();
            if s.to_lowercase().contains("password") || s.to_lowercase().contains("decrypt") {
                "PASSWORD_REQUIRED".into()
            } else {
                format!("Ошибка открытия 7Z: {}", s)
            }
        })?;
        let mut extracted_files = 0usize;
        let mut extracted_bytes = 0u64;
        let mut matched_any = false;
        on_progress(0, 1, 0, 1);
        sz.for_each_entries(|entry, reader| {
            if codec::is_cancelled() {
                return Err(sevenz_rust::Error::Other("Операция отменена пользователем".into()));
            }
            if !matches_any_filter(entry.name(), &filters) {
                if !entry.is_directory() {
                    let _ = io::copy(reader, &mut io::sink())?;
                }
                return Ok(true);
            }
            matched_any = true;
            let rel = sanitize_rel_path(entry.name())
                .map_err(|e| sevenz_rust::Error::Other(e.into()))?;
            let target = dest_dir.join(rel);
            if entry.is_directory() {
                fs::create_dir_all(win_long_path(&target))?;
            } else {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(win_long_path(p))?;
                }
                let mut out_f = create_output_file(&target)?;
                let copied = io::copy(reader, &mut out_f)?;
                extracted_files += 1;
                extracted_bytes += copied;
            }
            Ok(true)
        })
        .map_err(|e| format!("Ошибка выборочной распаковки 7Z: {}", e))?;
        if !matched_any {
            return Err("Указанный путь не найден в архиве 7Z".into());
        }
        on_progress(1, 1, 1, 1);
        return Ok((extracted_files, extracted_bytes));
    }

    // Fallback (однофайловый NS12)
    extract_any_archive(path, dest_dir, password, on_progress)
}

/// Проверяет целостность архива (распаковка всех блоков и сверка CRC32 каждого файла в памяти без записи на диск).
pub fn test_any_archive<F>(
    path: &Path,
    password: Option<&str>,
    on_progress: F,
) -> Result<(usize, u64), String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    let mut head = [0u8; 8];
    let mut f = File::open(path).map_err(|e| format!("Ошибка открытия архива: {}", e))?;
    let nread = f.read(&mut head).map_err(|e| e.to_string())?;

    // 1. NSCA (Chunked или классический)
    if nread >= 5 && &head[0..4] == ARCHIVE_MAGIC {
        let flags = head[4];
        let encrypted = (flags & FLAG_ENCRYPTED) != 0;
        let chunked = (flags & FLAG_CHUNKED) != 0;

        if chunked {
            let meta = fs::metadata(path).map_err(|e| e.to_string())?;
            let archive_size = meta.len();
            let mut f = File::open(path).map_err(|e| e.to_string())?;
            let mut hdr5 = [0u8; 5];
            f.read_exact(&mut hdr5).map_err(|e| e.to_string())?;

            let (cipher_opt, nonce_base) = if encrypted {
                let pwd = password
                    .filter(|p| !p.is_empty())
                    .ok_or_else(|| "PASSWORD_REQUIRED".to_string())?;
                let mut salt = [0u8; 16];
                let mut nbase = [0u8; 12];
                f.read_exact(&mut salt)
                    .map_err(|_| "Повреждённый зашифрованный заголовок NSCA".to_string())?;
                f.read_exact(&mut nbase)
                    .map_err(|_| "Повреждённый зашифрованный заголовок NSCA".to_string())?;
                let key = derive_key(pwd, &salt)?;
                let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
                (Some(cipher), nbase)
            } else {
                (None, [0u8; 12])
            };

            let mut meta12 = [0u8; 12];
            f.read_exact(&mut meta12)
                .map_err(|_| "Повреждённый заголовок NSCA Chunked".to_string())?;
            let toc_offset = u64::from_le_bytes(meta12[0..8].try_into().unwrap());
            let chunk_count = u32::from_le_bytes(meta12[8..12].try_into().unwrap());
            let chunks_start = f.stream_position().map_err(|e| e.to_string())?;

            if toc_offset + 4 > archive_size {
                return Err("Некорректное смещение оглавления NSCA".into());
            }
            f.seek(SeekFrom::Start(toc_offset)).map_err(|e| e.to_string())?;
            let mut len_buf = [0u8; 4];
            f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
            let toc_len = u32::from_le_bytes(len_buf) as usize;
            if toc_offset + 4 + (toc_len as u64) > archive_size {
                return Err("Повреждённое оглавление NSCA".into());
            }
            let mut toc_buf = vec![0u8; toc_len];
            f.read_exact(&mut toc_buf).map_err(|e| e.to_string())?;

            let toc_comp = if let Some(ref cipher) = cipher_opt {
                let nonce_toc = derive_chunk_nonce(&nonce_base, u64::MAX);
                cipher
                    .decrypt(Nonce::from_slice(&nonce_toc), toc_buf.as_ref())
                    .map_err(|_| "Неверный пароль или повреждённый архив".to_string())?
            } else {
                toc_buf
            };
            let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
            let entries = deserialize_toc(&toc_raw)?;
            let total_uncomp: usize = entries
                .iter()
                .map(|e| e.size)
                .sum::<u64>()
                .min(usize::MAX as u64) as usize;

            f.seek(SeekFrom::Start(chunks_start)).map_err(|e| e.to_string())?;
            let mut reader = BufReader::with_capacity(STREAM_BUF_SIZE, f);

            let mut entry_idx = 0usize;
            let mut cur_rem = 0u64;
            let mut cur_hasher = Crc32::new();
            let mut cur_expected_crc = 0u32;
            let mut cur_path = String::new();
            let mut verified_files = 0usize;
            let mut verified_bytes = 0u64;
            let mut done_so_far = 0usize;

            let advance_dirs_and_empty = |entry_idx: &mut usize, verified_files: &mut usize| {
                while *entry_idx < entries.len() {
                    let e = &entries[*entry_idx];
                    if e.is_dir {
                        *entry_idx += 1;
                    } else if e.size == 0 {
                        *verified_files += 1;
                        *entry_idx += 1;
                    } else {
                        break;
                    }
                }
            };

            advance_dirs_and_empty(&mut entry_idx, &mut verified_files);

            for cidx in 0..chunk_count {
                if codec::is_cancelled() {
                    return Err("Операция отменена пользователем".into());
                }
                let mut clen_buf = [0u8; 4];
                reader
                    .read_exact(&mut clen_buf)
                    .map_err(|_| format!("Обрезанный чанк #{} в архиве NSCA", cidx))?;
                let clen = u32::from_le_bytes(clen_buf) as usize;
                let mut cbuf = vec![0u8; clen];
                reader
                    .read_exact(&mut cbuf)
                    .map_err(|_| format!("Обрезанный чанк #{} в архиве NSCA", cidx))?;

                let comp = if let Some(ref cipher) = cipher_opt {
                    let nonce = derive_chunk_nonce(&nonce_base, cidx as u64);
                    cipher
                        .decrypt(Nonce::from_slice(&nonce), cbuf.as_ref())
                        .map_err(|_| format!("Ошибка расшифровки чанка #{}", cidx))?
                } else {
                    cbuf
                };

                let base_done = done_so_far;
                let plain = codec::decompress_bytes_with_progress(&comp, |db, tb, dbytes, _| {
                    let cur = (base_done + dbytes).min(total_uncomp);
                    on_progress(db, tb, cur, total_uncomp.max(1));
                })?;
                done_so_far = (base_done + plain.len()).min(total_uncomp);

                let mut off = 0usize;
                while off < plain.len() {
                    if cur_rem == 0 {
                        advance_dirs_and_empty(&mut entry_idx, &mut verified_files);
                        if entry_idx >= entries.len() {
                            return Err("Лишние байты в потоке данных NSCA".into());
                        }
                        let e = &entries[entry_idx];
                        cur_rem = e.size;
                        cur_expected_crc = e.crc32;
                        cur_path = e.path.clone();
                        cur_hasher = Crc32::new();
                        entry_idx += 1;
                    }
                    let take = (cur_rem as usize).min(plain.len() - off);
                    cur_hasher.update(&plain[off..off + take]);
                    cur_rem -= take as u64;
                    verified_bytes += take as u64;
                    off += take;

                    if cur_rem == 0 {
                        let calc = cur_hasher.clone().finalize();
                        if calc != cur_expected_crc {
                            return Err(format!(
                                "Ошибка CRC32 для {}: ожидалось {:08X}, получено {:08X}",
                                cur_path, cur_expected_crc, calc
                            ));
                        }
                        verified_files += 1;
                    }
                }
            }
            advance_dirs_and_empty(&mut entry_idx, &mut verified_files);
            if cur_rem != 0 || entry_idx != entries.len() {
                return Err("Неожиданный конец архива NSCA при проверке".into());
            }
            on_progress(1, 1, total_uncomp, total_uncomp.max(1));
            return Ok((verified_files, verified_bytes));
        }

        // Классический (одночанковый) NSCA
        let raw = fs::read(path).map_err(|e| e.to_string())?;
        let (entries, data_comp, _) = parse_nsca_parts(&raw, password)?;
        let solid = codec::decompress_bytes_with_progress(&data_comp, on_progress)?;
        let mut off = 0usize;
        let mut verified_files = 0usize;
        let mut verified_bytes = 0u64;
        for e in &entries {
            if e.is_dir {
                continue;
            }
            let sz = e.size as usize;
            if off + sz > solid.len() {
                return Err(format!("Повреждён поток данных для {}", e.path));
            }
            let mut h = Crc32::new();
            h.update(&solid[off..off + sz]);
            let calc = h.finalize();
            if calc != e.crc32 {
                return Err(format!(
                    "Ошибка CRC32 для {}: ожидалось {:08X}, получено {:08X}",
                    e.path, e.crc32, calc
                ));
            }
            off += sz;
            verified_files += 1;
            verified_bytes += e.size;
        }
        return Ok((verified_files, verified_bytes));
    }

    // 2. Сырой одиночный поток NS12 / NS11
    if nread >= 4 && (&head[0..4] == codec::MAGIC || &head[0..4] == codec::MAGIC_V11) {
        let raw = fs::read(path).map_err(|e| e.to_string())?;
        let plain = codec::decompress_bytes_with_progress(&raw, on_progress)?;
        return Ok((1, plain.len() as u64));
    }

    // 3. ZIP
    if nread >= 4 && &head[0..4] == b"PK\x03\x04" {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("Ошибка ZIP: {}", e))?;
        let total = archive.len();
        let mut verified_files = 0usize;
        let mut verified_bytes = 0u64;
        for i in 0..total {
            let mut entry = match password.filter(|p| !p.is_empty()) {
                Some(pwd) => archive
                    .by_index_decrypt(i, pwd.as_bytes())
                    .map_err(|e| format!("Ошибка расшифровки ZIP: {}", e))?,
                None => archive.by_index(i).map_err(|e| {
                    let s = e.to_string();
                    if s.contains("Password") || s.contains("encrypted") {
                        "PASSWORD_REQUIRED".into()
                    } else {
                        format!("Ошибка ZIP: {}", s)
                    }
                })?,
            };
            if !entry.is_dir() {
                let sz = io::copy(&mut entry, &mut io::sink())
                    .map_err(|e| format!("Ошибка проверки ZIP {}: {}", entry.name(), e))?;
                verified_files += 1;
                verified_bytes += sz;
            }
            on_progress(i + 1, total, i + 1, total);
        }
        return Ok((verified_files, verified_bytes));
    }

    // 4. 7Z
    if nread >= 6 && &head[0..6] == b"7z\xBC\xAF\x27\x1C" {
        let pass_obj = match password.filter(|p| !p.is_empty()) {
            Some(p) => sevenz_rust::Password::from(p),
            None => sevenz_rust::Password::empty(),
        };
        let mut sz = sevenz_rust::SevenZReader::open(path, pass_obj).map_err(|e| {
            let s = e.to_string();
            if s.to_lowercase().contains("password") || s.to_lowercase().contains("decrypt") {
                "PASSWORD_REQUIRED".into()
            } else {
                format!("Ошибка открытия 7Z: {}", s)
            }
        })?;
        let mut verified_files = 0usize;
        let mut verified_bytes = 0u64;
        on_progress(0, 1, 0, 1);
        sz.for_each_entries(|entry, reader| {
            if !entry.is_directory() {
                let n = io::copy(reader, &mut io::sink())?;
                verified_files += 1;
                verified_bytes += n;
            }
            Ok(true)
        })
        .map_err(|e| format!("Ошибка проверки 7Z: {}", e))?;
        on_progress(1, 1, 1, 1);
        return Ok((verified_files, verified_bytes));
    }

    // 5. TAR.GZ / TGZ / TAR
    let lower = path.to_string_lossy().to_lowercase();
    if (nread >= 2 && head[0] == 0x1F && head[1] == 0x8B) || lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let gz = GzDecoder::new(file);
        let mut tar = tar::Archive::new(gz);
        let mut verified_files = 0usize;
        let mut verified_bytes = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка TAR.GZ: {}", e))? {
            let mut entry = entry.map_err(|e| e.to_string())?;
            if !entry.header().entry_type().is_dir() {
                let sz = io::copy(&mut entry, &mut io::sink()).map_err(|e| e.to_string())?;
                verified_files += 1;
                verified_bytes += sz;
            }
        }
        on_progress(1, 1, 1, 1);
        return Ok((verified_files, verified_bytes));
    }
    if lower.ends_with(".tar") {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut tar = tar::Archive::new(file);
        let mut verified_files = 0usize;
        let mut verified_bytes = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка TAR: {}", e))? {
            let mut entry = entry.map_err(|e| e.to_string())?;
            if !entry.header().entry_type().is_dir() {
                let sz = io::copy(&mut entry, &mut io::sink()).map_err(|e| e.to_string())?;
                verified_files += 1;
                verified_bytes += sz;
            }
        }
        on_progress(1, 1, 1, 1);
        return Ok((verified_files, verified_bytes));
    }

    Err("Проверка целостности не поддерживается для этого формата".into())
}
