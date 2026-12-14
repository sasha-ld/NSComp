use crate::codec::{self, BlockStats, CompressMode};
use argon2::{Algorithm, Argon2, Params, Version};
use chacha20poly1305::{
    aead::{Aead, KeyInit},
    ChaCha20Poly1305, Nonce,
};
use crc32fast::Hasher as Crc32;
use flate2::read::MultiGzDecoder;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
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

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn make_temp_sibling(target: &Path) -> PathBuf {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_name = format!(".nscomp_tmp_{}_{}", pid, seq);
    match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

fn create_exclusive_temp_sibling(target: &Path) -> io::Result<(PathBuf, File)> {
    for _ in 0..128 {
        let p = make_temp_sibling(target);
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(win_long_path(&p))
        {
            Ok(f) => return Ok((p, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "Не удалось создать уникальный временный файл",
    ))
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    /// Эксклюзивно создаёт новый временный файл рядом с `target` (`create_new(true)`).
    /// Гард возвращается и ставится на автоочистку в `Drop` только после успешного создания файла.
    fn create(target: &Path) -> io::Result<(Self, File)> {
        let (path, file) = create_exclusive_temp_sibling(target)?;
        Ok((Self { path, armed: true }, file))
    }

    fn commit(mut self, dst: &Path) -> io::Result<()> {
        let res = replace_file_atomic(&self.path, dst);
        if res.is_ok() {
            self.armed = false;
        }
        res
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(win_long_path(&self.path));
        }
    }
}

fn check_cancelled() -> Result<(), String> {
    if codec::is_cancelled() {
        return Err("Операция отменена пользователем".into());
    }
    Ok(())
}

struct CancelReader<R>(R);

impl<R: Read> Read for CancelReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        check_cancelled().map_err(io::Error::other)?;
        self.0.read(buf)
    }
}

impl<R: Seek> Seek for CancelReader<R> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        check_cancelled().map_err(io::Error::other)?;
        self.0.seek(pos)
    }
}

fn read_archive_to_end(path: &Path) -> Result<Vec<u8>, String> {
    let file = open_input_file(path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    CancelReader(file).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn copy_with_cancel<R: Read + ?Sized, W: Write>(reader: &mut R, writer: &mut W) -> Result<u64, String> {
    let mut buf = vec![0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        check_cancelled()?;
        let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        total += n as u64;
    }
    Ok(total)
}

fn ns12_output_name(path: &Path) -> String {
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "restored.bin".into());
    let bytes = fname.as_bytes();
    if bytes.len() > 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".nsc") {
        fname[..fname.len() - 4].to_string()
    } else {
        format!("{}.out", fname)
    }
}

#[cfg(windows)]
fn move_file_no_replace(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    extern "system" {
        fn MoveFileExW(
            lp_existing_file_name: *const u16,
            lp_new_file_name: *const u16,
            dw_flags: u32,
        ) -> i32;
    }
    let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // dw_flags = 0 (без MOVEFILE_REPLACE_EXISTING): ядро Windows атомарно отказывает,
    // если целевой путь уже занят другим процессом!
    let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), 0) };
    if ok != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn delete_readonly_file_preserve_attr(path_lp: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    const DELETE: u32 = 0x0001_0000;
    const FILE_SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_DISPOSITION_INFO_EX: u32 = 21;
    const FILE_DISPOSITION_FLAG_DELETE: u32 = 0x0000_0001;
    const FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE: u32 = 0x0000_0010;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[repr(C)]
    struct FileDispositionInfoEx {
        flags: u32,
    }

    unsafe extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const std::ffi::c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: isize,
        ) -> isize;
        fn SetFileInformationByHandle(
            h_file: isize,
            file_information_class: u32,
            lp_file_information: *const std::ffi::c_void,
            dw_buffer_size: u32,
        ) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    let wide: Vec<u16> = path_lp
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            DELETE,
            FILE_SHARE_ALL,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_OPEN_REPARSE_POINT,
            0,
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    let info = FileDispositionInfoEx {
        flags: FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE,
    };
    let ok = unsafe {
        SetFileInformationByHandle(
            handle,
            FILE_DISPOSITION_INFO_EX,
            (&info as *const FileDispositionInfoEx).cast(),
            std::mem::size_of::<FileDispositionInfoEx>() as u32,
        )
    };
    let err = if ok == 0 {
        Some(io::Error::last_os_error())
    } else {
        None
    };
    unsafe {
        CloseHandle(handle);
    }
    match err {
        None => Ok(()),
        Some(e) => Err(e),
    }
}

#[cfg(windows)]
fn is_disposition_ex_unsupported(err: &io::Error) -> bool {
    // ERROR_INVALID_FUNCTION (1), ERROR_NOT_SUPPORTED (50),
    // ERROR_INVALID_PARAMETER (87), ERROR_CALL_NOT_IMPLEMENTED (120).
    matches!(err.raw_os_error(), Some(1) | Some(50) | Some(87) | Some(120))
}

fn remove_readonly_fallback<FSet, FRem>(
    mut set_readonly: FSet,
    mut remove_file: FRem,
) -> io::Result<()>
where
    FSet: FnMut(bool) -> io::Result<()>,
    FRem: FnMut() -> io::Result<()>,
{
    set_readonly(false)?;
    match remove_file() {
        Ok(()) => Ok(()),
        Err(e2) if e2.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e2) => {
            if let Err(restore_err) = set_readonly(true) {
                return Err(io::Error::new(
                    e2.kind(),
                    format!(
                        "{}; не удалось восстановить атрибут «только чтение» ({})",
                        e2, restore_err
                    ),
                ));
            }
            Err(e2)
        }
    }
}

fn remove_backup_file(path: &Path) -> io::Result<()> {
    let lp = win_long_path(path);
    match fs::remove_file(&lp) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => {
            // На Windows `DeleteFileW` отказывает для файлов с атрибутом «только чтение».
            if let Ok(meta) = fs::symlink_metadata(&lp) {
                let base_perms = meta.permissions();
                if base_perms.readonly() {
                    // Сначала пытаемся удалить через FileDispositionInfoEx (IGNORE_READONLY_ATTRIBUTE),
                    // чтобы не трогать атрибут «только чтение» у самого файла и его жёстких ссылок.
                    #[cfg(windows)]
                    match delete_readonly_file_preserve_attr(&lp) {
                        Ok(()) => return Ok(()),
                        Err(e_ex) if e_ex.kind() == io::ErrorKind::NotFound => return Ok(()),
                        Err(e_ex) if !is_disposition_ex_unsupported(&e_ex) => {
                            // При отказе в доступе, блокировке и любых других не-«не поддерживается»
                            // ошибках не снимаем read-only, чтобы не повредить атрибуты файла/жёстких ссылок.
                            return Err(e_ex);
                        }
                        Err(_) => {}
                    }

                    // Фолбэк только для ФС/ОС без FileDispositionInfoEx (например, FAT32):
                    // временно снимаем read-only, а при неудаче удаления возвращаем атрибут обратно
                    // и явно сообщаем, если восстановить атрибут не удалось.
                    return remove_readonly_fallback(
                        |ro| {
                            let mut p = base_perms.clone();
                            p.set_readonly(ro);
                            fs::set_permissions(&lp, p)
                        },
                        || fs::remove_file(&lp),
                    );
                }
            }
            Err(e)
        }
    }
}

fn replace_file_atomic(tmp: &Path, dst: &Path) -> io::Result<()> {
    let tmp_lp = win_long_path(tmp);
    let dst_lp = win_long_path(dst);
    if let Ok(meta) = fs::symlink_metadata(&dst_lp) {
        if meta.is_dir() || is_symlink_or_reparse(&meta) {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "Нельзя заменить каталог или ссылку файлом: {}",
                    dst.display()
                ),
            ));
        }
    }
    match fs::rename(&tmp_lp, &dst_lp) {
        Ok(()) => Ok(()),
        Err(e) => {
            #[cfg(windows)]
            {
                if let Ok(meta) = fs::symlink_metadata(&dst_lp) {
                    if meta.is_dir() || is_symlink_or_reparse(&meta) {
                        return Err(io::Error::new(
                            io::ErrorKind::AlreadyExists,
                            format!(
                                "Нельзя заменить каталог или ссылку файлом: {}",
                                dst.display()
                            ),
                        ));
                    }
                    let mut moved_bak = None;
                    for _ in 0..128 {
                        let cand = make_temp_sibling(dst);
                        let cand_lp = win_long_path(&cand);
                        match move_file_no_replace(&dst_lp, &cand_lp) {
                            Ok(()) => {
                                moved_bak = Some((cand, cand_lp));
                                break;
                            }
                            Err(me) if me.kind() == io::ErrorKind::AlreadyExists => continue,
                            Err(_) => break,
                        }
                    }
                    if let Some((bak, bak_lp)) = moved_bak {
                        match fs::rename(&tmp_lp, &dst_lp) {
                            Ok(()) => {
                                if let Err(rm_err) = remove_backup_file(&bak) {
                                    return Err(io::Error::new(
                                        rm_err.kind(),
                                        format!(
                                            "Файл {} заменён, но не удалось удалить временную резервную копию {} ({})",
                                            dst.display(),
                                            bak.display(),
                                            rm_err
                                        ),
                                    ));
                                }
                                return Ok(());
                            }
                            Err(e2) => {
                                if let Err(rb_err) = fs::rename(&bak_lp, &dst_lp) {
                                    return Err(io::Error::new(
                                        e2.kind(),
                                        format!(
                                            "Ошибка замены {}: {}; ошибка отката ({}): резервная копия осталась в {}",
                                            dst.display(),
                                            e2,
                                            rb_err,
                                            bak.display()
                                        ),
                                    ));
                                }
                                return Err(e2);
                            }
                        }
                    }
                }
            }
            Err(e)
        }
    }
}

fn is_symlink_or_reparse(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if (meta.file_attributes() & 0x0400) != 0 {
            return true;
        }
    }
    false
}

fn ensure_dir_chain_no_symlinks(dir: &Path) -> Result<(), String> {
    let abs = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|c| c.join(dir))
            .unwrap_or_else(|_| dir.to_path_buf())
    };
    let mut cur = PathBuf::new();
    for comp in abs.components() {
        cur.push(comp);
        match comp {
            Component::Prefix(_) | Component::RootDir => continue,
            _ => {}
        }
        if let Ok(meta) = fs::symlink_metadata(win_long_path(&cur)) {
            if is_symlink_or_reparse(&meta) {
                return Err(format!(
                    "Обнаружена небезопасная символическая ссылка или junction в папке назначения: {}",
                    cur.display()
                ));
            }
        }
    }
    Ok(())
}

fn ensure_no_symlink_components(dest_dir: &Path, rel: &Path) -> Result<(), String> {
    ensure_dir_chain_no_symlinks(dest_dir)?;
    let mut cur = dest_dir.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        if let Ok(meta) = fs::symlink_metadata(win_long_path(&cur)) {
            if is_symlink_or_reparse(&meta) {
                return Err(format!(
                    "Обнаружена небезопасная символическая ссылка или junction по пути: {}",
                    cur.display()
                ));
            }
        }
    }
    Ok(())
}

fn zip_extra_has_aes_ae2(extra: Option<&[u8]>) -> bool {
    let Some(mut data) = extra else {
        return false;
    };
    while data.len() >= 4 {
        let header_id = u16::from_le_bytes([data[0], data[1]]);
        let field_len = u16::from_le_bytes([data[2], data[3]]) as usize;
        data = &data[4..];
        if field_len > data.len() {
            break;
        }
        let payload = &data[..field_len];
        data = &data[field_len..];
        // WinZip AES Extra Data Field (0x9901):
        // [0..2] = версия AE (1 = AE-1, 2 = AE-2), [2..4] = "AE", [4] = strength, [5..7] = method
        if header_id == 0x9901 && payload.len() >= 7 && &payload[2..4] == b"AE" {
            let ae_ver = u16::from_le_bytes([payload[0], payload[1]]);
            return ae_ver == 2;
        }
    }
    false
}

#[inline]
fn is_zip_magic(head: &[u8], nread: usize) -> bool {
    nread >= 4
        && (head[0..4] == *b"PK\x03\x04"
            || head[0..4] == *b"PK\x05\x06"
            || head[0..4] == *b"PK\x07\x08")
}

fn is_tar_gz_file(path: &Path) -> bool {
    let lower = path.to_string_lossy().to_lowercase();
    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        return true;
    }
    let Ok(probe_file) = open_input_file(path) else {
        return false;
    };
    let mut bytes = [0u8; 512];
    if MultiGzDecoder::new(CancelReader(probe_file)).read_exact(&mut bytes).is_err() || &bytes[257..262] != b"ustar" {
        return false;
    }
    // TAR считает байты поля контрольной суммы как восемь пробелов.
    let checksum = bytes[..148]
        .iter()
        .chain(&bytes[156..])
        .map(|&b| u32::from(b))
        .sum::<u32>()
        + 8 * u32::from(b' ');
    tar::Header::from_byte_slice(&bytes).cksum().is_ok_and(|stored| stored == checksum)
}

fn verify_gzip_tail(reader: &mut impl Read) -> Result<(), String> {
    copy_with_cancel(reader, &mut io::sink())
        .map_err(|e| format!("Ошибка контрольной суммы GZIP в TAR.GZ: {}", e))?;
    Ok(())
}

fn plain_gz_output_name(path: &Path) -> String {
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("output.bin");
    if let Some(stem) = fname.get(..fname.len().saturating_sub(3)) {
        if !stem.is_empty() && fname[stem.len()..].eq_ignore_ascii_case(".gz") {
            return stem.to_string();
        }
    }
    format!("{}.out", fname)
}

fn read_chunk_len<R: Read + Seek>(reader: &mut BufReader<R>, toc_offset: u64, cidx: u32) -> Result<usize, String> {
    let start = reader.stream_position().map_err(|e| e.to_string())?;
    let available = toc_offset.saturating_sub(start);
    if available < 4 {
        return Err(format!("Обрезанный заголовок чанка #{} в архиве NSCA", cidx));
    }
    let mut clen_buf = [0u8; 4];
    reader
        .read_exact(&mut clen_buf)
        .map_err(|_| format!("Обрезанный заголовок чанка #{} в архиве NSCA", cidx))?;
    let clen = u32::from_le_bytes(clen_buf) as usize;
    let rem = available - 4;
    if (clen as u64) > rem {
        return Err(format!(
            "Некорректный размер чанка #{} в архиве NSCA ({} > остатка секции данных {})",
            cidx, clen, rem
        ));
    }
    Ok(clen)
}

fn read_nsca_bytes(reader: &mut impl Read, len: usize) -> Result<Vec<u8>, String> {
    check_cancelled()?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|e| format!("Недостаточно памяти для чтения NSCA: {}", e))?;
    data.resize(len, 0);
    for block in data.chunks_mut(64 * 1024) {
        check_cancelled()?;
        reader.read_exact(block).map_err(|e| format!("Не удалось прочитать данные NSCA: {}", e))?;
    }
    Ok(data)
}

fn read_bounded_chunk<R: Read + Seek>(reader: &mut BufReader<R>, toc_offset: u64, cidx: u32) -> Result<Vec<u8>, String> {
    let clen = read_chunk_len(reader, toc_offset, cidx)?;
    read_nsca_bytes(reader, clen)
}

fn ensure_chunks_end<R: Read + Seek>(reader: &mut BufReader<R>, toc_offset: u64) -> Result<(), String> {
    if reader.stream_position().map_err(|e| e.to_string())? != toc_offset {
        return Err("Лишние байты между чанками и оглавлением NSCA".into());
    }
    Ok(())
}

#[inline]
fn apply_mtime(file: &File, mtime: u64) {
    if mtime > 0 {
        if let Some(ts) = UNIX_EPOCH.checked_add(Duration::from_secs(mtime)) {
            let _ = file.set_modified(ts);
        }
    }
}

pub const ARCHIVE_MAGIC: &[u8; 4] = b"NSCA";
const FLAG_ENCRYPTED: u8 = 1;
const FLAG_CHUNKED: u8 = 2;
const FLAG_RECOVERY: u8 = 4;
const JOURNAL_MAGIC: &[u8; 4] = b"NSCJ";
const JOURNAL_VERSION: u8 = 1;
const STREAM_BUF_SIZE: usize = 1_048_576; // 1 МБ буфер чтения/записи файлов

pub fn archive_journal_path(archive_path: &Path) -> PathBuf {
    let mut os = archive_path.as_os_str().to_os_string();
    os.push(".nscomp-journal");
    PathBuf::from(os)
}

fn write_append_journal(
    archive_path: &Path,
    old_flags: u8,
    old_archive_size: u64,
    old_toc_offset: u64,
    old_chunk_count: u32,
    old_tail_bytes: &[u8],
) -> Result<PathBuf, String> {
    let tail_len = u32::try_from(old_tail_bytes.len())
        .map_err(|_| "Хвост архива (TOC/NSRR) слишком велик для журнала отката")?;
    let mut buf = Vec::with_capacity(32 + old_tail_bytes.len() + 4);
    buf.extend_from_slice(JOURNAL_MAGIC);
    buf.push(JOURNAL_VERSION);
    buf.push(old_flags);
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&old_archive_size.to_le_bytes());
    buf.extend_from_slice(&old_toc_offset.to_le_bytes());
    buf.extend_from_slice(&old_chunk_count.to_le_bytes());
    buf.extend_from_slice(&tail_len.to_le_bytes());
    buf.extend_from_slice(old_tail_bytes);
    let mut h = Crc32::new();
    h.update(&buf);
    buf.extend_from_slice(&h.finalize().to_le_bytes());

    let jpath = archive_journal_path(archive_path);
    let jlp = win_long_path(&jpath);
    let mut jf = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&jlp)
        .map_err(|e| {
            if e.kind() == io::ErrorKind::AlreadyExists {
                format!(
                    "Путь журнала отката {} уже занят (удалите чужой файл или выполните 'nscomp r')",
                    jpath.display()
                )
            } else {
                format!("Не удалось создать журнал отката {}: {}", jpath.display(), e)
            }
        })?;
    let write_ok = jf
        .write_all(&buf)
        .and_then(|_| jf.flush())
        .and_then(|_| jf.sync_all());
    drop(jf);
    if let Err(e) = write_ok {
        let _ = fs::remove_file(&jlp);
        return Err(format!("Ошибка записи журнала отката: {}", e));
    }
    Ok(jpath)
}

fn parse_append_journal(raw: &[u8]) -> Result<(u8, u64, u64, u32, &[u8]), String> {
    if raw.len() < 36 || &raw[0..4] != JOURNAL_MAGIC {
        return Err("Некорректная сигнатура журнала отката NSCJ".into());
    }
    let body_len = raw.len() - 4;
    let mut h = Crc32::new();
    h.update(&raw[..body_len]);
    let stored_crc = u32::from_le_bytes(raw[body_len..].try_into().unwrap());
    if h.finalize() != stored_crc {
        return Err("Повреждённый журнал отката NSCJ (CRC32)".into());
    }
    if raw[4] != JOURNAL_VERSION {
        return Err(format!("Неподдерживаемая версия журнала отката NSCJ: {}", raw[4]));
    }
    let old_flags = checked_nsca_flags(raw[5])?;
    let old_archive_size = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    let old_toc_offset = u64::from_le_bytes(raw[16..24].try_into().unwrap());
    let old_chunk_count = u32::from_le_bytes(raw[24..28].try_into().unwrap());
    let tail_len = u32::from_le_bytes(raw[28..32].try_into().unwrap()) as usize;
    if 32 + tail_len != body_len
        || old_toc_offset.checked_add(tail_len as u64) != Some(old_archive_size)
    {
        return Err("Несогласованные размеры в журнале отката NSCJ".into());
    }
    Ok((old_flags, old_archive_size, old_toc_offset, old_chunk_count, &raw[32..32 + tail_len]))
}

/// Откатывает прерванную операцию `nscomp u` по файлу-журналу `<archive>.nscomp-journal`,
/// побайтово восстанавливая исходный заголовок, TOC (и NSRR, если он был) и длину файла.
pub fn recover_nsc_journal(archive_path: &Path) -> Result<bool, String> {
    let jpath = archive_journal_path(archive_path);
    let jlp = win_long_path(&jpath);
    if !jlp.exists() {
        return Ok(false);
    }
    if !jlp.is_file() {
        return Err(format!(
            "Путь журнала отката {} занят не файлом — операция прервана",
            jpath.display()
        ));
    }
    let raw = fs::read(&jlp)
        .map_err(|e| format!("Не удалось прочитать журнал отката {}: {}", jpath.display(), e))?;
    let (old_flags, old_archive_size, old_toc_offset, old_chunk_count, old_tail) =
        match parse_append_journal(&raw) {
            Ok(v) => v,
            Err(e) => {
                // Не удаляем и не перезаписываем существующий файл, если он не распознан как валидный NSCJ!
                return Err(format!(
                    "Файл {} уже существует, но не является валидным журналом отката NSCJ ({}) — удалите его вручную перед дозаписью",
                    jpath.display(),
                    e
                ));
            }
        };

    let mut rw = OpenOptions::new()
        .read(true)
        .write(true)
        .open(win_long_path(archive_path))
        .map_err(|e| format!("Не удалось открыть архив для отката {}: {}", archive_path.display(), e))?;
    rw.seek(SeekFrom::Start(4)).map_err(|e| e.to_string())?;
    rw.write_all(&[old_flags]).map_err(|e| e.to_string())?;
    rw.write_all(&old_toc_offset.to_le_bytes()).map_err(|e| e.to_string())?;
    rw.write_all(&old_chunk_count.to_le_bytes()).map_err(|e| e.to_string())?;
    rw.seek(SeekFrom::Start(old_toc_offset)).map_err(|e| e.to_string())?;
    rw.write_all(old_tail).map_err(|e| e.to_string())?;
    rw.set_len(old_archive_size).map_err(|e| e.to_string())?;
    rw.flush().map_err(|e| e.to_string())?;
    rw.sync_all().map_err(|e| e.to_string())?;
    drop(rw);
    let _ = fs::remove_file(&jlp);
    Ok(true)
}

fn has_valid_append_journal(archive_path: &Path) -> bool {
    let jpath = archive_journal_path(archive_path);
    fs::read(win_long_path(&jpath))
        .ok()
        .is_some_and(|raw| parse_append_journal(&raw).is_ok())
}

/// Восстанавливает повреждённый `.nsc`-архив (включая многотомный `.nsc.001/.002/...`):
/// 1) для одиночного архива при наличии журнала прерванной дозаписи `.nscomp-journal` откатывает его к исходному состоянию;
/// 2) при наличии записи восстановления `NSRR` (созданной с `-rr`) исправляет повреждённые сектора
///    кодом Рида–Соломона над `GF(2^8)` прямо на месте (в том числе по всем томам) и проверяет итоговый CRC32.
pub fn repair_nsc_archive(archive_path: &Path) -> Result<crate::ecc::RepairReport, String> {
    repair_nsc_archive_with_progress(archive_path, |_, _, _, _| {})
}

pub fn repair_nsc_archive_with_progress<F>(
    archive_path: &Path,
    on_progress: F,
) -> Result<crate::ecc::RepairReport, String>
where
    F: Fn(usize, usize, usize, usize),
{
    if let Some(vols) = detect_split_volumes(archive_path).filter(|v| v.len() > 1) {
        let mut mv = MultiVolumeRw::open(&vols)?;
        let total_len = mv.total_len;
        let rep = crate::ecc::repair_stream_with_recovery_record_progress(&mut mv, total_len, on_progress)?;
        mv.sync_all();
        return Ok(rep);
    }
    let had_journal = recover_nsc_journal(archive_path)?;
    let lp = win_long_path(archive_path);
    match crate::ecc::repair_file_with_recovery_record_progress(&lp, on_progress) {
        Ok(mut rep) => {
            rep.had_journal_recovery = had_journal;
            Ok(rep)
        }
        Err(rr_err) => {
            if had_journal {
                // Архив не имел NSRR, но был успешно откачен по журналу прерванной дозаписи
                let mut f = open_input_file(archive_path).map_err(|e| e.to_string())?;
                let mut head = [0u8; 5];
                f.read_exact(&mut head).map_err(|_| "Повреждённый заголовок после отката журнала".to_string())?;
                if &head[0..4] != ARCHIVE_MAGIC {
                    return Err("Некорректный заголовок NSCA после отката журнала".into());
                }
                let flags = checked_nsca_flags(head[4])?;
                if (flags & FLAG_RECOVERY) != 0 {
                    return Err(format!("Журнал откачен, но проверка NSRR не удалась: {}", rr_err));
                }
                return Ok(crate::ecc::RepairReport {
                    had_journal_recovery: true,
                    had_recovery_record: false,
                    rr_pct: 0,
                    total_data_sectors: 0,
                    damaged_data_sectors: 0,
                    repaired_data_sectors: 0,
                    repaired_parity_sectors: 0,
                    repaired_metadata: false,
                    verified_ok: true,
                });
            }
            Err(rr_err)
        }
    }
}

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
    pub uses_aes_mac: bool,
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
        let digit = u64::from(b & 0x7F);
        if digit > u64::MAX >> shift {
            return Err("Слишком большой varint в оглавлении".into());
        }
        val |= digit << shift;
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

fn checked_entries_total_size(entries: &[ArchiveEntry]) -> Result<u64, String> {
    entries.iter().try_fold(0u64, |acc, e| {
        acc.checked_add(e.size)
            .ok_or_else(|| "Переполнение суммарного размера записей в архиве".to_string())
    })
}

fn deserialize_toc(data: &[u8]) -> Result<Vec<ArchiveEntry>, String> {
    let mut pos = 0usize;
    let count = usize::try_from(read_varint(data, &mut pos)?)
        .map_err(|_| "Некорректное число записей в оглавлении NSCA")?;
    // Одна запись занимает не менее восьми байт, включая длину пути и CRC32.
    if count > (data.len() - pos) / 8 {
        return Err("Некорректное число записей в оглавлении NSCA".into());
    }
    let mut entries = Vec::new();
    entries.try_reserve_exact(count).map_err(|e| e.to_string())?;
    for _ in 0..count {
        check_cancelled()?;
        let plen = usize::try_from(read_varint(data, &mut pos)?)
            .map_err(|_| "Некорректная длина пути в оглавлении NSCA")?;
        let path_end = pos
            .checked_add(plen)
            .ok_or_else(|| "Переполнение длины пути в оглавлении".to_string())?;
        if path_end.checked_add(1).map_or(true, |e| e > data.len()) {
            return Err("Повреждённая запись оглавления".into());
        }
        let path = String::from_utf8(data[pos..path_end].to_vec())
            .map_err(|_| "Некорректная UTF-8 строка пути в оглавлении".to_string())?;
        pos = path_end;
        let is_dir = match data[pos] {
            0 => false,
            1 => true,
            _ => return Err("Некорректный тип записи в оглавлении NSCA".into()),
        };
        pos += 1;
        let size = read_varint(data, &mut pos)?;
        if is_dir && size != 0 {
            return Err("Некорректный размер каталога в оглавлении NSCA".into());
        }
        let mtime = read_varint(data, &mut pos)?;
        let crc_end = pos
            .checked_add(4)
            .ok_or_else(|| "Повреждённый CRC32 в оглавлении".to_string())?;
        if crc_end > data.len() {
            return Err("Повреждённый CRC32 в оглавлении".into());
        }
        let crc32 = u32::from_le_bytes(data[pos..crc_end].try_into().unwrap());
        pos = crc_end;
        entries.push(ArchiveEntry {
            path,
            is_dir,
            size,
            compressed_size: None,
            mtime,
            crc32,
            uses_aes_mac: false,
        });
    }
    if pos != data.len() {
        return Err("Лишние байты в оглавлении NSCA".into());
    }
    checked_entries_total_size(&entries)?;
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
#[cfg(windows)]
mod win_fs_cmp {
    use std::cmp::Ordering;
    use std::collections::BTreeSet;
    use std::fs::File;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;

    #[repr(C)]
    struct FileTime {
        lo: u32,
        hi: u32,
    }

    #[repr(C)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    extern "system" {
        fn CompareStringOrdinal(
            lp_string1: *const u16,
            cch_count1: i32,
            lp_string2: *const u16,
            cch_count2: i32,
            b_ignore_case: i32,
        ) -> i32;
        fn GetFileInformationByHandle(
            h_file: *mut core::ffi::c_void,
            lp_file_information: *mut ByHandleFileInformation,
        ) -> i32;
    }

    const CSTR_LESS_THAN: i32 = 1;
    const CSTR_EQUAL: i32 = 2;
    const CSTR_GREATER_THAN: i32 = 3;

    pub fn ordinal_cmp_ignore_case(a: &[u16], b: &[u16]) -> Ordering {
        if a.is_empty() || b.is_empty() {
            return a.len().cmp(&b.len());
        }
        let (la, lb) = match (i32::try_from(a.len()), i32::try_from(b.len())) {
            (Ok(x), Ok(y)) => (x, y),
            _ => return a.cmp(b),
        };
        match unsafe { CompareStringOrdinal(a.as_ptr(), la, b.as_ptr(), lb, 1) } {
            CSTR_LESS_THAN => Ordering::Less,
            CSTR_EQUAL => Ordering::Equal,
            CSTR_GREATER_THAN => Ordering::Greater,
            _ => a.cmp(b),
        }
    }

    pub fn ordinal_eq_ignore_case(a: &[u16], b: &[u16]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        ordinal_cmp_ignore_case(a, b) == Ordering::Equal
    }

    pub fn existing_file_id(p: &Path) -> Option<(u32, u64)> {
        let f = File::open(super::win_long_path(p)).ok()?;
        let mut info = std::mem::MaybeUninit::<ByHandleFileInformation>::zeroed();
        let ok = unsafe { GetFileInformationByHandle(f.as_raw_handle(), info.as_mut_ptr()) };
        if ok == 0 {
            return None;
        }
        let info = unsafe { info.assume_init() };
        let idx = ((info.file_index_high as u64) << 32) | (info.file_index_low as u64);
        Some((info.volume_serial_number, idx))
    }

    struct OrdWinPath(Vec<u16>);

    impl PartialEq for OrdWinPath {
        fn eq(&self, other: &Self) -> bool {
            ordinal_eq_ignore_case(&self.0, &other.0)
        }
    }

    impl Eq for OrdWinPath {}

    impl PartialOrd for OrdWinPath {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for OrdWinPath {
        fn cmp(&self, other: &Self) -> Ordering {
            ordinal_cmp_ignore_case(&self.0, &other.0)
        }
    }

    /// Множество имён с точным сравнением по правилам NTFS (`CompareStringOrdinal(..., TRUE)`)
    /// и гарантированной сложностью O(log N) в худшем случае для любых Unicode-имён.
    pub struct WinPathSet {
        set: BTreeSet<OrdWinPath>,
    }

    impl WinPathSet {
        pub fn new() -> Self {
            Self {
                set: BTreeSet::new(),
            }
        }

        pub fn is_empty(&self) -> bool {
            self.set.is_empty()
        }

        pub fn contains(&self, s: &str) -> bool {
            let key = OrdWinPath(std::ffi::OsStr::new(s).encode_wide().collect());
            self.set.contains(&key)
        }

        pub fn insert(&mut self, s: &str) -> bool {
            let key = OrdWinPath(std::ffi::OsStr::new(s).encode_wide().collect());
            self.set.insert(key)
        }
    }
}

struct PackPathSet {
    #[cfg(windows)]
    inner: win_fs_cmp::WinPathSet,
    #[cfg(not(windows))]
    inner: std::collections::HashSet<String>,
}

impl PackPathSet {
    fn new() -> Self {
        Self {
            #[cfg(windows)]
            inner: win_fs_cmp::WinPathSet::new(),
            #[cfg(not(windows))]
            inner: std::collections::HashSet::new(),
        }
    }

    fn insert(&mut self, s: &str) -> bool {
        #[cfg(windows)]
        {
            self.inner.insert(s)
        }
        #[cfg(not(windows))]
        {
            self.inner.insert(s.to_string())
        }
    }

    fn contains(&self, s: &str) -> bool {
        self.inner.contains(s)
    }
}

fn canonical_paths_equal(a: &str, b: &str) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let ua: Vec<u16> = std::ffi::OsStr::new(a).encode_wide().collect();
        let ub: Vec<u16> = std::ffi::OsStr::new(b).encode_wide().collect();
        win_fs_cmp::ordinal_eq_ignore_case(&ua, &ub)
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

fn canonical_path_inside_dir(file_key: &str, dir_key: &str) -> bool {
    let prefix = format!("{}/", dir_key.trim_end_matches('/'));
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let uf: Vec<u16> = std::ffi::OsStr::new(file_key).encode_wide().collect();
        let up: Vec<u16> = std::ffi::OsStr::new(&prefix).encode_wide().collect();
        uf.len() >= up.len() && win_fs_cmp::ordinal_eq_ignore_case(&uf[..up.len()], &up)
    }
    #[cfg(not(windows))]
    {
        file_key.starts_with(&prefix)
    }
}

fn is_curdir_only(raw: &str) -> bool {
    let normalized = raw.replace('\\', "/");
    let mut saw_cur = false;
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::CurDir => saw_cur = true,
            _ => return false,
        }
    }
    saw_cur
}

/// Отслеживает реально созданные в текущей операции распаковки файлы по их системному идентификатору на диске
/// (`(VolumeSerial, FileIndex)` на Windows, `(dev, ino)` на Unix), поэтому 100% точно совпадает с правилами
/// целевого тома без ложных коллизий (`İ`/`i̇`, `I`/`ı`, `σ`/`ς`) и без пропуска реальных коллизий (`A`/`a`, `А`/`а`).
struct ExtractedFileTracker {
    #[cfg(windows)]
    seen_ids: std::collections::HashSet<(u32, u64)>,
    /// Все извлечённые пути — для перехода «ID был -> ID пропал» / «ID нет» на сетевых томах.
    #[cfg(windows)]
    fallback_paths: win_fs_cmp::WinPathSet,
    /// Пути, у которых при записи не удалось получить FileId — для обратного перехода «ID не было -> ID появился».
    #[cfg(windows)]
    untracked_id_paths: win_fs_cmp::WinPathSet,
    #[cfg(unix)]
    seen_ids: std::collections::HashSet<(u64, u64)>,
    #[cfg(not(any(windows, unix)))]
    seen_rel: std::collections::HashSet<String>,
}

impl ExtractedFileTracker {
    fn new() -> Self {
        Self {
            #[cfg(windows)]
            seen_ids: std::collections::HashSet::new(),
            #[cfg(windows)]
            fallback_paths: win_fs_cmp::WinPathSet::new(),
            #[cfg(windows)]
            untracked_id_paths: win_fs_cmp::WinPathSet::new(),
            #[cfg(unix)]
            seen_ids: std::collections::HashSet::new(),
            #[cfg(not(any(windows, unix)))]
            seen_rel: std::collections::HashSet::new(),
        }
    }

    fn check_before_write(&self, target: &Path, rel: &Path) -> Result<(), String> {
        #[cfg(windows)]
        {
            if let Some(id) = win_fs_cmp::existing_file_id(target) {
                if self.seen_ids.contains(&id) {
                    let norm = rel.to_string_lossy().replace('\\', "/");
                    return Err(format!(
                        "Конфликт имён при распаковке: '{}' пересекается с уже извлечённым файлом на текущей ФС",
                        norm
                    ));
                }
                if !self.untracked_id_paths.is_empty() {
                    let norm = rel.to_string_lossy().replace('\\', "/");
                    if self.untracked_id_paths.contains(&norm) {
                        return Err(format!(
                            "Конфликт имён при распаковке: '{}' пересекается с уже извлечённым файлом на текущей ФС",
                            norm
                        ));
                    }
                }
            } else if fs::symlink_metadata(win_long_path(target)).is_ok() {
                let norm = rel.to_string_lossy().replace('\\', "/");
                if self.fallback_paths.contains(&norm) {
                    return Err(format!(
                        "Конфликт имён при распаковке: '{}' пересекается с уже извлечённым файлом на текущей ФС",
                        norm
                    ));
                }
            }
            Ok(())
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if let Ok(meta) = fs::metadata(target) {
                if self.seen_ids.contains(&(meta.dev(), meta.ino())) {
                    let norm = rel.to_string_lossy().replace('\\', "/");
                    return Err(format!(
                        "Конфликт имён при распаковке: '{}' пересекается с уже извлечённым файлом на текущей ФС",
                        norm
                    ));
                }
            }
            Ok(())
        }
        #[cfg(not(any(windows, unix)))]
        {
            let norm = rel.to_string_lossy().replace('\\', "/");
            if self.seen_rel.contains(&norm) {
                return Err(format!(
                    "Конфликт имён при распаковке: '{}' пересекается с уже извлечённым файлом на текущей ФС",
                    norm
                ));
            }
            Ok(())
        }
    }

    fn record_after_write(&mut self, target: &Path, rel: &Path) {
        #[cfg(windows)]
        {
            let norm = rel.to_string_lossy().replace('\\', "/");
            if let Some(id) = win_fs_cmp::existing_file_id(target) {
                self.seen_ids.insert(id);
            } else {
                self.untracked_id_paths.insert(&norm);
            }
            // Всегда сохраняем имя в fallback_paths, чтобы коллизия была поймана при любом
            // переходе доступности FileId на сетевых томах (Some->None и None->Some).
            self.fallback_paths.insert(&norm);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let _ = rel;
            if let Ok(meta) = fs::metadata(target) {
                self.seen_ids.insert((meta.dev(), meta.ino()));
            }
        }
        #[cfg(not(any(windows, unix)))]
        {
            self.seen_rel.insert(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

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
    s.strip_prefix("//?/").unwrap_or(&s).to_string()
}

#[cfg(windows)]
type FileIdentity = (u32, u64);
#[cfg(unix)]
type FileIdentity = (u64, u64);
#[cfg(not(any(windows, unix)))]
type FileIdentity = ();

fn extraction_file_id(path: &Path) -> Option<FileIdentity> {
    #[cfg(windows)]
    {
        win_fs_cmp::existing_file_id(path)
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        None
    }
}

struct StagedExtraction {
    rel: PathBuf,
    temp: TempFileGuard,
}

/// Проверяет, что входной и выходной пути не указывают на один и тот же файл (включая регистр и жёсткие ссылки).
pub fn ensure_distinct_paths(input_path: &Path, output_path: &Path) -> Result<(), String> {
    let long_in = win_long_path(input_path);
    let long_out = win_long_path(output_path);
    let in_key = canonical_compare_key(&long_in);
    let out_key = canonical_compare_key(&long_out);
    let in_id = extraction_file_id(&long_in);
    let out_id = extraction_file_id(&long_out);
    let same = canonical_paths_equal(&in_key, &out_key)
        || matches!((in_id, out_id), (Some(a), Some(b)) if a == b);
    if same {
        return Err(format!(
            "Выходной файл совпадает с исходным: {}",
            output_path.display()
        ));
    }
    Ok(())
}

/// Атомарно записывает байты в `output_path`, гарантируя отсутствие совпадения с `input_path`,
/// отсутствие ссылок/junction в родительской папке и сохранность существующего файла при ошибке.
pub fn write_atomic_distinct_file(input_path: &Path, output_path: &Path, data: &[u8]) -> Result<(), String> {
    write_atomic_distinct_with(Some(input_path), output_path, |w| {
        w.write_all(data)
            .map_err(|e| format!("Ошибка записи {}: {}", output_path.display(), e))
    })
}

pub fn write_atomic_distinct_with<F, T>(
    input_path: Option<&Path>,
    output_path: &Path,
    write_fn: F,
) -> Result<T, String>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<T, String>,
{
    if let Some(inp) = input_path {
        ensure_distinct_paths(inp, output_path)?;
    }
    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        ensure_dir_chain_no_symlinks(parent)?;
        fs::create_dir_all(win_long_path(parent))
            .map_err(|e| format!("Не удалось создать папку {}: {}", parent.display(), e))?;
    }
    let (tmp, out_f) = TempFileGuard::create(output_path)
        .map_err(|e| format!("Не удалось создать временный файл для {}: {}", output_path.display(), e))?;
    let mut bw = BufWriter::with_capacity(256 * 1024, out_f);
    let val = write_fn(&mut bw)?;
    bw.flush()
        .map_err(|e| format!("Ошибка записи {}: {}", output_path.display(), e))?;
    drop(bw);
    tmp.commit(output_path)
        .map_err(|e| format!("Не удалось сохранить {}: {}", output_path.display(), e))?;
    Ok(val)
}

fn move_existing_to_backup(target: &Path, backup_anchor: &Path) -> io::Result<Option<PathBuf>> {
    let target_lp = win_long_path(target);
    match fs::symlink_metadata(&target_lp) {
        Ok(meta) => {
            if meta.is_dir() || is_symlink_or_reparse(&meta) {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!(
                        "Нельзя заменить каталог или ссылку файлом: {}",
                        target.display()
                    ),
                ));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }

    for _ in 0..128 {
        let cand = make_temp_sibling(backup_anchor);
        let cand_lp = win_long_path(&cand);
        #[cfg(windows)]
        let res = move_file_no_replace(&target_lp, &cand_lp);
        #[cfg(not(windows))]
        let res = if cand_lp.exists() {
            Err(io::Error::new(io::ErrorKind::AlreadyExists, "backup exists"))
        } else {
            fs::rename(&target_lp, &cand_lp)
        };
        match res {
            Ok(()) => return Ok(Some(cand)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("Не удалось создать резервный путь для {}", target.display()),
    ))
}

fn create_dir_all_tracked(
    base: &Path,
    rel_dir: &Path,
    created: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let mut cur = base.to_path_buf();
    for comp in rel_dir.components() {
        check_cancelled()?;
        cur.push(comp.as_os_str());
        let cur_lp = win_long_path(&cur);
        match fs::symlink_metadata(&cur_lp) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) {
                    return Err(format!(
                        "Запрещена распаковка через символическую ссылку или junction: {}",
                        cur.display()
                    ));
                }
                if !meta.is_dir() {
                    return Err(format!(
                        "Родительский путь занят файлом: {}",
                        cur.display()
                    ));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(&cur_lp).map_err(|err| {
                    format!("Ошибка создания папки {}: {}", cur.display(), err)
                })?;
                created.push(cur.clone());
            }
            Err(e) => {
                return Err(format!("Ошибка проверки папки {}: {}", cur.display(), e));
            }
        }
    }
    Ok(())
}

fn rollback_batch_changes(
    committed: Vec<(PathBuf, PathBuf, Option<PathBuf>)>,
    created_dirs: Vec<PathBuf>,
) -> Vec<String> {
    let mut errors = Vec::new();
    for (target, _, backup) in committed.into_iter().rev() {
        let target_lp = win_long_path(&target);
        let remove_err = match fs::remove_file(&target_lp) {
            Ok(()) => None,
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => Some(e),
        };
        if let Some(bak) = backup {
            let bak_lp = win_long_path(&bak);
            if let Err(rb_err) = fs::rename(&bak_lp, &target_lp) {
                let reason = match remove_err {
                    Some(rm_err) => format!("{}; {}", rm_err, rb_err),
                    None => rb_err.to_string(),
                };
                errors.push(format!(
                    "не удалось восстановить {} ({}); резервная копия сохранена в {}",
                    target.display(),
                    reason,
                    bak.display()
                ));
            }
        } else if let Some(rm_err) = remove_err {
            errors.push(format!(
                "не удалось удалить частично извлечённый файл {} ({})",
                target.display(),
                rm_err
            ));
        }
    }
    for dir in created_dirs.into_iter().rev() {
        if let Err(e) = fs::remove_dir(win_long_path(&dir)) {
            if e.kind() != io::ErrorKind::NotFound {
                errors.push(format!(
                    "не удалось удалить созданный каталог {} ({})",
                    dir.display(),
                    e
                ));
            }
        }
    }
    errors
}

fn append_rollback_errors(orig_err: String, rollback_errors: Vec<String>) -> String {
    if rollback_errors.is_empty() {
        orig_err
    } else {
        format!("{}; ошибки отката: {}", orig_err, rollback_errors.join("; "))
    }
}

fn create_dir_all_tracked_path(path: &Path, created: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut cur = PathBuf::new();
    for comp in path.components() {
        cur.push(comp.as_os_str());
        match comp {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => continue,
            _ => {}
        }
        let cur_lp = win_long_path(&cur);
        match fs::symlink_metadata(&cur_lp) {
            Ok(meta) => {
                if is_symlink_or_reparse(&meta) {
                    return Err(format!(
                        "Обнаружена небезопасная символическая ссылка или junction в папке назначения: {}",
                        cur.display()
                    ));
                }
                if !meta.is_dir() {
                    return Err(format!("Путь назначения занят файлом: {}", cur.display()));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(&cur_lp)
                    .map_err(|err| format!("Не удалось создать папку {}: {}", cur.display(), err))?;
                created.push(cur.clone());
            }
            Err(e) => {
                return Err(format!("Не удалось проверить папку {}: {}", cur.display(), e));
            }
        }
    }
    Ok(())
}

struct Extraction<'a> {
    dest_dir: &'a Path,
    protected_sources: Vec<(String, Option<FileIdentity>)>,
    seen_files: ExtractedFileTracker,
    created_dest_dirs: Vec<PathBuf>,
    committed_any: bool,
}

impl Drop for Extraction<'_> {
    fn drop(&mut self) {
        let _ = self.cleanup_created_dest_dirs();
    }
}

impl<'a> Extraction<'a> {
    fn cleanup_created_dest_dirs(&mut self) -> Vec<String> {
        let mut errors = Vec::new();
        if self.committed_any {
            return errors;
        }
        for dir in self.created_dest_dirs.drain(..).rev() {
            if let Err(e) = fs::remove_dir(win_long_path(&dir)) {
                if e.kind() != io::ErrorKind::NotFound {
                    errors.push(format!(
                        "не удалось удалить созданный каталог {} ({})",
                        dir.display(),
                        e
                    ));
                }
            }
        }
        errors
    }

    fn new(archive_path: &Path, dest_dir: &'a Path) -> Result<Self, String> {
        check_cancelled()?;
        ensure_dir_chain_no_symlinks(dest_dir)?;
        let mut created_dest_dirs = Vec::new();
        if let Err(e) = create_dir_all_tracked_path(dest_dir, &mut created_dest_dirs) {
            let mut cleanup_errs = Vec::new();
            for dir in created_dest_dirs.iter().rev() {
                if let Err(rm_err) = fs::remove_dir(win_long_path(dir)) {
                    if rm_err.kind() != io::ErrorKind::NotFound {
                        cleanup_errs.push(format!(
                            "не удалось удалить созданный каталог {} ({})",
                            dir.display(),
                            rm_err
                        ));
                    }
                }
            }
            return Err(append_rollback_errors(e, cleanup_errs));
        }
        let mut protected_sources = Vec::new();
        let mut add_source = |p: &Path| {
            let key = canonical_compare_key(&win_long_path(p));
            if !protected_sources.iter().any(|(k, _): &(String, Option<FileIdentity>)| canonical_paths_equal(k, &key)) {
                protected_sources.push((key, extraction_file_id(p)));
            }
        };
        add_source(archive_path);
        if let Some(vols) = detect_split_volumes(archive_path) {
            for v in &vols {
                add_source(v);
            }
        }
        Ok(Self {
            dest_dir,
            protected_sources,
            seen_files: ExtractedFileTracker::new(),
            created_dest_dirs,
            committed_any: false,
        })
    }

    fn check_ancestor_dirs(&self, rel: &Path, include_self: bool) -> Result<(), String> {
        let mut cur = self.dest_dir.to_path_buf();
        let comps: Vec<_> = rel.components().collect();
        let limit = if include_self { comps.len() } else { comps.len().saturating_sub(1) };
        for comp in comps.into_iter().take(limit) {
            cur.push(comp.as_os_str());
            let cur_lp = win_long_path(&cur);
            if let Ok(meta) = fs::symlink_metadata(&cur_lp) {
                if is_symlink_or_reparse(&meta) {
                    return Err(format!(
                        "Запрещена распаковка через символическую ссылку или junction: {}",
                        cur.display()
                    ));
                }
                if !meta.is_dir() {
                    return Err(format!(
                        "Родительский путь занят файлом: {}",
                        cur.display()
                    ));
                }
            }
        }
        Ok(())
    }

    fn checked_target(&self, rel: &Path) -> Result<PathBuf, String> {
        check_cancelled()?;
        ensure_no_symlink_components(self.dest_dir, rel)?;
        self.check_ancestor_dirs(rel, false)?;
        let target = self.dest_dir.join(rel);
        let long_target = win_long_path(&target);
        if let Ok(meta) = fs::symlink_metadata(&long_target) {
            if meta.is_dir() || is_symlink_or_reparse(&meta) {
                return Err(format!(
                    "Нельзя заменить каталог или ссылку файлом: {}",
                    target.display()
                ));
            }
        }
        let candidate = extraction_file_id(&long_target);
        if candidate.is_some() || long_target.exists() {
            let key = canonical_compare_key(&long_target);
            let is_source = self.protected_sources.iter().any(|(src_key, src_id)| {
                key == *src_key
                    || match (src_id, candidate) {
                        (Some(source), Some(cand)) => *source == cand,
                        _ => canonical_paths_equal(src_key, &key),
                    }
            });
            if is_source {
                return Err(format!("Целевой файл совпадает с исходным архивом: {}", target.display()));
            }
        }
        self.seen_files.check_before_write(&target, rel)?;
        Ok(target)
    }

    fn begin_file(&self, name: &str) -> Result<(File, StagedExtraction), String> {
        let rel = sanitize_rel_path(name)?;
        let target = self.checked_target(&rel)?;
        // Создаём временный файл в корне dest_dir (на том же томе), чтобы при ошибке
        // до commit не оставалось лишних пустых родительских папок.
        let stage_anchor = self.dest_dir.join("staged");
        let (temp, file) = TempFileGuard::create(&stage_anchor)
            .map_err(|e| format!("Ошибка создания {}: {}", target.display(), e))?;
        Ok((file, StagedExtraction { rel, temp }))
    }

    fn stage_reader(
        &self,
        name: &str,
        reader: &mut (impl Read + ?Sized),
        mtime: Option<u64>,
    ) -> Result<(StagedExtraction, u64), String> {
        let (file, staged) = self.begin_file(name)?;
        // Закрываем дескриптор до очистки временного пути при любой ошибке.
        let copied = {
            let mut file = file;
            let copied = copy_with_cancel(reader, &mut file)?;
            file.flush().map_err(|e| e.to_string())?;
            if let Some(mtime) = mtime {
                apply_mtime(&file, mtime);
            }
            copied
        };
        Ok((staged, copied))
    }

    fn commit(&mut self, staged: StagedExtraction) -> Result<(), String> {
        let target = self.checked_target(&staged.rel)?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(win_long_path(parent)).map_err(|e| e.to_string())?;
        }
        staged.temp.commit(&target)
            .map_err(|e| format!("Ошибка записи {}: {}", target.display(), e))?;
        self.seen_files.record_after_write(&target, &staged.rel);
        self.committed_any = true;
        Ok(())
    }

    /// Транзакционно публикует пакет отложенных папок и файлов.
    /// При любой ошибке (конфликт пути, занятый/заблокированный файл) откатывает
    /// уже заменённые файлы из резервных копий и удаляет созданные в этом пакете папки.
    fn commit_batch(
        &mut self,
        staged_dirs: Vec<String>,
        staged_files: Vec<StagedExtraction>,
    ) -> Result<(), String> {
        // Фаза 0: полная предварительная проверка путей без изменений на диске.
        let mut dir_rels = Vec::with_capacity(staged_dirs.len());
        for dir in &staged_dirs {
            check_cancelled()?;
            let rel = sanitize_rel_path(dir)?;
            ensure_no_symlink_components(self.dest_dir, &rel)?;
            self.check_ancestor_dirs(&rel, true)?;
            dir_rels.push(rel);
        }

        let mut batch_files = PackPathSet::new();
        let mut batch_dirs = PackPathSet::new();
        for rel in &dir_rels {
            let mut prefix = PathBuf::new();
            for comp in rel.components() {
                prefix.push(comp.as_os_str());
                batch_dirs.insert(&prefix.to_string_lossy().replace('\\', "/"));
            }
        }
        for staged in &staged_files {
            self.checked_target(&staged.rel)?;
            let norm = staged.rel.to_string_lossy().replace('\\', "/");
            if !batch_files.insert(&norm) {
                return Err(format!(
                    "Конфликт имён при распаковке: '{}' дублируется в выборке",
                    norm
                ));
            }
            let mut prefix = PathBuf::new();
            let comps: Vec<_> = staged.rel.components().collect();
            for comp in comps.into_iter().take(staged.rel.components().count().saturating_sub(1)) {
                prefix.push(comp.as_os_str());
                batch_dirs.insert(&prefix.to_string_lossy().replace('\\', "/"));
            }
        }
        for staged in &staged_files {
            let norm = staged.rel.to_string_lossy().replace('\\', "/");
            if batch_dirs.contains(&norm) {
                return Err(format!(
                    "Конфликт путей в выборке: '{}' используется и как файл, и как папка",
                    norm
                ));
            }
        }

        // Фаза 1: создание недостающих каталогов с отслеживанием для отката.
        let mut created_dirs: Vec<PathBuf> = Vec::new();
        for rel in &dir_rels {
            if let Err(e) = create_dir_all_tracked(self.dest_dir, rel, &mut created_dirs) {
                let rollback_errors = rollback_batch_changes(Vec::new(), created_dirs);
                return Err(append_rollback_errors(e, rollback_errors));
            }
        }
        for staged in &staged_files {
            if let Some(parent_rel) = staged.rel.parent().filter(|p| !p.as_os_str().is_empty()) {
                if let Err(e) = create_dir_all_tracked(self.dest_dir, parent_rel, &mut created_dirs) {
                    let rollback_errors = rollback_batch_changes(Vec::new(), created_dirs);
                    return Err(append_rollback_errors(e, rollback_errors));
                }
            }
        }

        // Фаза 2: перенос существующих целей во временные резервные копии и публикация новых файлов.
        let backup_anchor = self.dest_dir.join("backup");
        let mut committed: Vec<(PathBuf, PathBuf, Option<PathBuf>)> = Vec::with_capacity(staged_files.len());
        for staged in staged_files {
            if let Err(e) = check_cancelled() {
                let rollback_errors = rollback_batch_changes(committed, created_dirs);
                return Err(append_rollback_errors(e, rollback_errors));
            }
            let target = match self.checked_target(&staged.rel) {
                Ok(t) => t,
                Err(e) => {
                    let rollback_errors = rollback_batch_changes(committed, created_dirs);
                    return Err(append_rollback_errors(e, rollback_errors));
                }
            };
            let backup = match move_existing_to_backup(&target, &backup_anchor) {
                Ok(b) => b,
                Err(e) => {
                    let rollback_errors = rollback_batch_changes(committed, created_dirs);
                    return Err(append_rollback_errors(
                        format!("Ошибка записи {}: {}", target.display(), e),
                        rollback_errors,
                    ));
                }
            };
            if let Err(e) = staged.temp.commit(&target) {
                let mut rollback_errors = Vec::new();
                if let Some(bak) = backup {
                    if let Err(rb_err) = fs::rename(win_long_path(&bak), win_long_path(&target)) {
                        rollback_errors.push(format!(
                            "не удалось восстановить {} ({}); резервная копия сохранена в {}",
                            target.display(),
                            rb_err,
                            bak.display()
                        ));
                    }
                }
                rollback_errors.extend(rollback_batch_changes(committed, created_dirs));
                return Err(append_rollback_errors(
                    format!("Ошибка записи {}: {}", target.display(), e),
                    rollback_errors,
                ));
            }
            self.seen_files.record_after_write(&target, &staged.rel);
            committed.push((target, staged.rel, backup));
        }

        // Пока резервные копии на месте, отмена ещё может откатить весь пакет.
        if let Err(e) = check_cancelled() {
            let rollback_errors = rollback_batch_changes(committed, created_dirs);
            return Err(append_rollback_errors(e, rollback_errors));
        }

        // Фаза 3: все файлы успешно опубликованы — удаляем резервные копии.
        self.committed_any = true;
        let mut cleanup_errors = Vec::new();
        for (_, _, backup) in committed {
            if let Some(bak) = backup {
                if let Err(e) = remove_backup_file(&bak) {
                    cleanup_errors.push(format!(
                        "не удалось удалить временную резервную копию {} ({})",
                        bak.display(),
                        e
                    ));
                }
            }
        }
        if !cleanup_errors.is_empty() {
            return Err(format!(
                "Файлы распакованы, но не удалось очистить временные резервные копии: {}",
                cleanup_errors.join("; ")
            ));
        }
        Ok(())
    }

    fn write_file(&mut self, name: &str, reader: &mut (impl Read + ?Sized), mtime: Option<u64>) -> Result<u64, String> {
        let (staged, copied) = self.stage_reader(name, reader, mtime)?;
        self.commit(staged)?;
        Ok(copied)
    }
}

fn check_nsca_crc(entry: &ArchiveEntry, actual: u32) -> Result<(), String> {
    if actual != entry.crc32 {
        if entry.size == 0 {
            return Err(format!("Ошибка CRC32 для пустого файла {}", entry.path));
        }
        return Err(format!(
            "Ошибка контрольной суммы CRC32 для файла {} (ожидалось {:08X}, получено {:08X})",
            entry.path, entry.crc32, actual
        ));
    }
    Ok(())
}

type CollectedEntry = (String, PathBuf, bool, u64, u64);

fn solid_minhash(path: &Path, len: u64) -> io::Result<[u64; 32]> {
    const WINDOW: usize = 4096;
    const WINDOWS: usize = 4;
    let mut bins = [u64::MAX; 32];
    if len < 8 {
        return Ok(bins);
    }

    let mut file = open_input_file(path)?;
    let mut sample = [0; WINDOWS * WINDOW];
    let sample_size = sample.len() as u64;
    let (windows, width) = if len <= sample_size {
        (1, len as usize)
    } else {
        (WINDOWS, WINDOW)
    };
    for (i, bytes) in sample[..windows * width].chunks_exact_mut(width).enumerate() {
        if i > 0 {
            let last_offset = len - width as u64;
            let offset = if i == WINDOWS - 1 {
                last_offset
            } else {
                last_offset / (WINDOWS - 1) as u64 * i as u64
            };
            file.seek(SeekFrom::Start(offset))?;
        }
        file.read_exact(bytes)?;
        for shingle in bytes.windows(8) {
            let mut hash = u64::from_le_bytes(shingle.try_into().unwrap());
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
            // One permutation: the upper five bits select the bin, the rest rank the shingle.
            let bin = (hash >> 59) as usize;
            bins[bin] = bins[bin].min(hash & ((1 << 59) - 1));
        }
    }
    Ok(bins)
}

fn sort_solid_group(files: &mut [CollectedEntry], min_score: usize) -> Result<(), String> {
    if files.len() < 3 {
        return Ok(());
    }

    let mut signatures = Vec::with_capacity(files.len());
    for entry in files.iter() {
        check_cancelled()?;
        signatures.push(solid_minhash(&entry.1, entry.4).unwrap_or([u64::MAX; 32]));
    }

    let search_limit = if files.len() <= 2048 { files.len() } else { 128 };
    let mut remaining: VecDeque<_> = (1..files.len()).collect();
    let mut destinations = vec![0; files.len()];
    let mut previous = 0;
    for destination in 1..files.len() {
        check_cancelled()?;
        let mut best = (0, 0);
        for (index, &candidate) in remaining.iter().take(search_limit).enumerate() {
            let score = signatures[previous]
                .iter()
                .zip(&signatures[candidate])
                .filter(|&(&a, &b)| a == b && a != u64::MAX)
                .count();
            if score >= min_score && score > best.1 {
                best = (index, score);
            }
        }
        // The queue retains the original sorted order for ties and unrelated files.
        previous = remaining.remove(best.0).unwrap();
        destinations[previous] = destination;
    }

    for index in 0..files.len() {
        while destinations[index] != index {
            let destination = destinations[index];
            files.swap(index, destination);
            destinations.swap(index, destination);
        }
    }
    Ok(())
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
    create_nsc_archive_with_recovery(inputs, output_path, mode, block_size, password, None, on_progress)
}

pub fn create_nsc_archive_with_recovery<F>(
    inputs: &[PathBuf],
    output_path: &Path,
    mode: CompressMode,
    block_size: usize,
    password: Option<&str>,
    recovery_pct: Option<u8>,
    on_progress: F,
) -> Result<PackSummary, String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    check_cancelled()?;
    if let Some(pct) = recovery_pct {
        if !(crate::ecc::NSRR_MIN_PCT..=crate::ecc::NSRR_MAX_PCT).contains(&pct) {
            return Err(format!(
                "Процент Recovery Record (-rr) должен быть от {} до {}",
                crate::ecc::NSRR_MIN_PCT,
                crate::ecc::NSRR_MAX_PCT
            ));
        }
    }
    if inputs.is_empty() {
        return Err("Не выбраны файлы или папки для архивации".into());
    }
    // Используем тот же минимальный размер, что и кодек NS12.
    let block_size = block_size.max(65_536);

    let out_key = canonical_compare_key(output_path);
    let mut seen_rel = PackPathSet::new();

    let mut entries: Vec<ArchiveEntry> = Vec::new();
    let mut files_count = 0usize;
    let mut dirs_count = 0usize;

    // Сортируем файлы по расширению и имени внутри папок — в solid-архиве это дополнительно улучшает сжатие!
    let mut collected: Vec<CollectedEntry> = Vec::new();
    for inp in inputs {
        check_cancelled()?;
        let meta = fs::symlink_metadata(win_long_path(inp))
            .map_err(|e| format!("Не удалось прочитать метаданные {}: {}", inp.display(), e))?;
        if meta.file_type().is_symlink() {
            return Err(format!("Архивация ссылок не поддерживается: {}", inp.display()));
        }
        if canonical_paths_equal(&canonical_compare_key(inp), &out_key) {
            return Err(format!(
                "Выходной архив совпадает с исходным путём: {}",
                output_path.display()
            ));
        }
        let base_name = inp
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "file".into());

        if meta.is_file() {
            if !seen_rel.insert(&base_name) {
                return Err(format!(
                    "Конфликт имён в архиве: '{}' встречается более одного раза",
                    base_name
                ));
            }
            collected.push((base_name, inp.clone(), false, file_mtime(&meta), meta.len()));
        } else if meta.is_dir() {
            if !seen_rel.insert(&base_name) {
                return Err(format!(
                    "Конфликт имён в архиве: папка '{}' встречается более одного раза",
                    base_name
                ));
            }
            let inp_key = canonical_compare_key(inp);
            let out_inside_inp = canonical_path_inside_dir(&out_key, &inp_key);
            collected.push((base_name.clone(), inp.clone(), true, file_mtime(&meta), 0));
            for entry in WalkDir::new(inp).min_depth(1) {
                check_cancelled()?;
                let entry = entry.map_err(|e| format!("Ошибка обхода папки: {}", e))?;
                let m = entry.metadata().map_err(|e| e.to_string())?;
                if m.file_type().is_symlink() || !(m.is_dir() || m.is_file()) {
                    return Err(format!("Неподдерживаемый тип исходного файла: {}", entry.path().display()));
                }
                if out_inside_inp && canonical_paths_equal(&canonical_compare_key(entry.path()), &out_key) {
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
                if !seen_rel.insert(&rel_str) {
                    return Err(format!(
                        "Конфликт имён в архиве: '{}' встречается более одного раза",
                        rel_str
                    ));
                }
                let is_d = m.is_dir();
                collected.push((
                    rel_str,
                    entry.path().to_path_buf(),
                    is_d,
                    file_mtime(&m),
                    if is_d { 0 } else { m.len() },
                ));
            }
        } else {
            return Err(format!("Неподдерживаемый тип исходного файла: {}", inp.display()));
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

    let first_file = collected.partition_point(|entry| entry.2);
    for group in collected[first_file..].chunk_by_mut(|a, b| {
        let (ext_a, grp_a, _) = file_group_and_base(&a.0);
        let (ext_b, grp_b, _) = file_group_and_base(&b.0);
        ext_tier(&ext_a) == ext_tier(&ext_b) && grp_a == grp_b
    }) {
        let (ext, _, _) = file_group_and_base(&group[0].0);
        if is_opaque_incompressible_ext(&ext) {
            break;
        }
        // Keep the baseline layout for DLLs: even strong sketch matches increased the
        // packed size on the System32 corpus with the production solid chunking.
        if ext == "dll" || group.len() < 3 {
            continue;
        }
        // Keep versions already grouped by their canonical base name together.
        let protected_families: Vec<_> = group
            .chunk_by(|a, b| {
                let (_, _, base_a) = file_group_and_base(&a.0);
                let (_, _, base_b) = file_group_and_base(&b.0);
                !base_a.is_empty() && base_a == base_b
            })
            .scan(0, |offset, family| {
                let start = *offset;
                *offset += family.len();
                Some(start..*offset)
            })
            .filter(|family| family.len() > 1)
            .collect();
        // A single matching bin can come from shared headers or padding in a build tree.
        let min_score = if protected_families.is_empty() { 1 } else { 4 };
        let mut start = 0;
        for family in protected_families {
            sort_solid_group(&mut group[start..family.start], min_score)?;
            start = family.end;
        }
        sort_solid_group(&mut group[start..], min_score)?;
    }

    let total_input_bytes = collected.iter().try_fold(0u64, |total, entry| {
        total.checked_add(entry.4).ok_or("Переполнение суммарного размера исходных файлов")
    })?;
    let total_bytes_usize = total_input_bytes.min(usize::MAX as u64) as usize;

    let pass = match password {
        Some("") => {
            return Err("Пароль не может быть пустым (укажите непустой пароль или уберите флаг -p)".into());
        }
        Some(p) => Some(p),
        None => None,
    };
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

    // Пишем в эксклюзивно созданный атомарный временный файл рядом с output_path:
    // при отмене или ошибке существующий архив output_path останется абсолютно нетронутым!
    let (tmp_output_path, out_file) = create_exclusive_temp_sibling(output_path)
        .map_err(|e| format!("Не удалось создать временный архив рядом с {}: {}", output_path.display(), e))?;
    let mut writer = BufWriter::with_capacity(STREAM_BUF_SIZE, out_file);

    let flags = FLAG_CHUNKED
        | if encrypted { FLAG_ENCRYPTED } else { 0 }
        | if recovery_pct.is_some() { FLAG_RECOVERY } else { 0 };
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
        if ram_gb <= 4 {
            (128 * 1024 * 1024, 192 * 1024 * 1024)
        } else if ram_gb <= 8 {
            (256 * 1024 * 1024, 384 * 1024 * 1024)
        } else if ram_gb < 12 {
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
            let len = u32::try_from(payload.len()).map_err(|_| "Чанк слишком велик для формата NSCA")?;
            writer
                .write_all(&len.to_le_bytes())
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
        check_cancelled()?;
        let next_chunk_count = chunk_count.checked_add(1).ok_or("Слишком много чанков NSCA")?;
        let base_done = *processed_bytes;
        let chunk_len_uncomp = buf.len();
        let (comp, st) = if chunk_is_opaque {
            let raw_stream = codec::wrap_raw_stream(buf, block_size);
            let blocks_cnt = chunk_len_uncomp.div_ceil(block_size);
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

        *chunk_count = next_chunk_count;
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
                    uses_aes_mac: false,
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
                    uses_aes_mac: false,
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
        check_cancelled()?;
        if toc_comp.is_empty() {
            return Err("Не удалось сжать оглавление NSCA".into());
        }
        let toc_payload = if let Some(ref cipher) = cipher_opt {
            let nonce_toc = derive_chunk_nonce(&nonce_base, u64::MAX);
            cipher
                .encrypt(Nonce::from_slice(&nonce_toc), toc_comp.as_ref())
                .map_err(|_| "Ошибка шифрования оглавления".to_string())?
        } else {
            toc_comp
        };

        let toc_len = u32::try_from(toc_payload.len()).map_err(|_| "Оглавление слишком велико для формата NSCA")?;
        writer
            .write_all(&toc_len.to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer.write_all(&toc_payload).map_err(|e| e.to_string())?;
        let payload_end = writer.stream_position().map_err(|e| e.to_string())?;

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
        let mut out_file = writer
            .into_inner()
            .map_err(|e| format!("Ошибка сброса буфера архива: {}", e.error()))?;
        let archive_bytes = if let Some(rr_pct) = recovery_pct {
            check_cancelled()?;
            let rr_hdr = crate::ecc::append_recovery_record_to_file(&mut out_file, payload_end, rr_pct)?;
            payload_end + rr_hdr.total_rr_len
        } else {
            payload_end
        };
        drop(out_file);
        check_cancelled()?;
        replace_file_atomic(&tmp_output_path, output_path)
            .map_err(|e| format!("Не удалось сохранить итоговый архив {}: {}", output_path.display(), e))?;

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
        let _ = fs::remove_file(win_long_path(&tmp_output_path));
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
    let flags = checked_nsca_flags(raw[4])?;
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
        let enc_toc_end = 49usize
            .checked_add(enc_toc_len)
            .ok_or_else(|| "Повреждённое зашифрованное оглавление".to_string())?;
        if enc_toc_end > raw.len() {
            return Err("Повреждённое зашифрованное оглавление".into());
        }
        let key = derive_key(pwd, &salt)?;
        let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
        let toc_comp = cipher
            .decrypt(Nonce::from_slice(&nonce_toc), &raw[49..enc_toc_end])
            .map_err(|_| "Неверный пароль или повреждённый архив".to_string())?;
        let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
        let entries = deserialize_toc(&toc_raw)?;
        let data_comp = cipher
            .decrypt(Nonce::from_slice(&nonce_data), &raw[enc_toc_end..])
            .map_err(|_| "Неверный пароль или повреждённые данные архива".to_string())?;
        Ok((entries, data_comp, true))
    } else {
        let toc_len = u32::from_le_bytes(raw[5..9].try_into().unwrap()) as usize;
        let toc_end = 9usize
            .checked_add(toc_len)
            .ok_or_else(|| "Повреждённое оглавление NSCA".to_string())?;
        if toc_end > raw.len() {
            return Err("Повреждённое оглавление NSCA".into());
        }
        let toc_raw = codec::decompress_bytes_with_progress(&raw[9..toc_end], |_, _, _, _| {})?;
        let entries = deserialize_toc(&toc_raw)?;
        Ok((entries, raw[toc_end..].to_vec(), false))
    }
}

/// Читатель многотомных архивов (`.nsc.001`, `.nsc.002`, ...) с прозрачной поддержкой `Read + Seek`.
struct MultiVolumeReader {
    parts: Vec<(File, u64, u64)>, // (file, start_offset, len)
    total_len: u64,
    pos: u64,
}

impl MultiVolumeReader {
    fn open(paths: &[PathBuf]) -> Result<Self, String> {
        let mut parts = Vec::with_capacity(paths.len());
        let mut total_len = 0u64;
        for p in paths {
            let f = open_input_file(p)
                .map_err(|e| format!("Ошибка открытия тома {}: {}", p.display(), e))?;
            let len = f.metadata().map_err(|e| e.to_string())?.len();
            parts.push((f, total_len, len));
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "Переполнение суммарного размера многотомного архива".to_string())?;
        }
        Ok(Self { parts, total_len, pos: 0 })
    }
}

impl Read for MultiVolumeReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.pos >= self.total_len {
            return Ok(0);
        }
        let idx = self
            .parts
            .partition_point(|&(_, start, len)| start + len <= self.pos);
        if idx >= self.parts.len() {
            return Ok(0);
        }
        let (ref mut file, start, len) = self.parts[idx];
        let local_off = self.pos - start;
        let rem = (len - local_off).min(buf.len() as u64) as usize;
        file.seek(SeekFrom::Start(local_off))?;
        let n = file.read(&mut buf[..rem])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for MultiVolumeReader {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let target: i128 = match style {
            SeekFrom::Start(o) => o as i128,
            SeekFrom::End(d) => self.total_len as i128 + d as i128,
            SeekFrom::Current(d) => self.pos as i128 + d as i128,
        };
        if target < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Отрицательное смещение при seek по многотомному архиву",
            ));
        }
        self.pos = (target as u64).min(self.total_len);
        Ok(self.pos)
    }
}

/// Читатель/писатель многотомных архивов (`.nsc.001`, `.nsc.002`, ...) для ремонта на месте командой `r`.
struct MultiVolumeRw {
    parts: Vec<(File, u64, u64)>,
    total_len: u64,
    pos: u64,
}

impl MultiVolumeRw {
    fn open(paths: &[PathBuf]) -> Result<Self, String> {
        let mut parts = Vec::with_capacity(paths.len());
        let mut total_len = 0u64;
        for p in paths {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(win_long_path(p))
                .map_err(|e| format!("Ошибка открытия тома {} для записи: {}", p.display(), e))?;
            let len = f.metadata().map_err(|e| e.to_string())?.len();
            parts.push((f, total_len, len));
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "Переполнение суммарного размера многотомного архива".to_string())?;
        }
        Ok(Self { parts, total_len, pos: 0 })
    }

    fn sync_all(&mut self) {
        for (f, _, _) in &mut self.parts {
            let _ = f.flush();
            let _ = f.sync_all();
        }
    }
}

impl Read for MultiVolumeRw {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.pos >= self.total_len {
            return Ok(0);
        }
        let idx = self.parts.partition_point(|&(_, start, len)| start + len <= self.pos);
        if idx >= self.parts.len() {
            return Ok(0);
        }
        let (ref mut file, start, len) = self.parts[idx];
        let local_off = self.pos - start;
        let rem = (len - local_off).min(buf.len() as u64) as usize;
        file.seek(SeekFrom::Start(local_off))?;
        let n = file.read(&mut buf[..rem])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Write for MultiVolumeRw {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.pos >= self.total_len {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "Запись за пределы многотомного архива при ремонте",
            ));
        }
        let idx = self.parts.partition_point(|&(_, start, len)| start + len <= self.pos);
        if idx >= self.parts.len() {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "Выход за границы томов"));
        }
        let (ref mut file, start, len) = self.parts[idx];
        let local_off = self.pos - start;
        let rem = (len - local_off).min(buf.len() as u64) as usize;
        file.seek(SeekFrom::Start(local_off))?;
        let n = file.write(&buf[..rem])?;
        self.pos += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        for (f, _, _) in &mut self.parts {
            f.flush()?;
        }
        Ok(())
    }
}

impl Seek for MultiVolumeRw {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let target: i128 = match style {
            SeekFrom::Start(o) => o as i128,
            SeekFrom::End(d) => self.total_len as i128 + d as i128,
            SeekFrom::Current(d) => self.pos as i128 + d as i128,
        };
        if target < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Отрицательное смещение при seek по многотомному архиву",
            ));
        }
        self.pos = (target as u64).min(self.total_len);
        Ok(self.pos)
    }
}

enum ArchiveStream {
    Single(File, u64),
    Multi(MultiVolumeReader),
}

impl ArchiveStream {
    fn total_len(&self) -> u64 {
        match self {
            ArchiveStream::Single(_, len) => *len,
            ArchiveStream::Multi(m) => m.total_len,
        }
    }
}

impl Read for ArchiveStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            ArchiveStream::Single(f, _) => f.read(buf),
            ArchiveStream::Multi(m) => m.read(buf),
        }
    }
}

impl Seek for ArchiveStream {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            ArchiveStream::Single(f, _) => f.seek(pos),
            ArchiveStream::Multi(m) => m.seek(pos),
        }
    }
}

fn detect_split_volumes(path: &Path) -> Option<Vec<PathBuf>> {
    let fname = path.file_name()?.to_string_lossy();
    if fname.len() <= 4 || !fname.ends_with(".001") {
        return None;
    }
    let prefix = &fname[..fname.len() - 4];
    let parent = path.parent();
    let mut vols = Vec::new();
    for idx in 1u32..=999 {
        let name = format!("{}.{:03}", prefix, idx);
        let p = match parent {
            Some(dir) if !dir.as_os_str().is_empty() => dir.join(&name),
            _ => PathBuf::from(&name),
        };
        if win_long_path(&p).is_file() {
            vols.push(p);
        } else {
            break;
        }
    }
    if vols.is_empty() { None } else { Some(vols) }
}

fn open_archive_stream(path: &Path) -> Result<(ArchiveStream, bool), String> {
    if let Some(vols) = detect_split_volumes(path) {
        let multi = MultiVolumeReader::open(&vols)?;
        return Ok((ArchiveStream::Multi(multi), vols.len() > 1));
    }
    let f = open_input_file(path).map_err(|e| format!("Ошибка открытия файла: {}", e))?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    Ok((ArchiveStream::Single(f, len), false))
}

/// Создаёт многотомный `.nsc`-архив (`<out>.001`, `<out>.002`, ...) с размером тома `volume_bytes`.
pub fn create_nsc_archive_volumes<F>(
    inputs: &[PathBuf],
    output_base_path: &Path,
    mode: CompressMode,
    block_size: usize,
    password: Option<&str>,
    volume_bytes: u64,
    on_progress: F,
) -> Result<(PackSummary, Vec<PathBuf>), String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    create_nsc_archive_volumes_with_recovery(
        inputs,
        output_base_path,
        mode,
        block_size,
        password,
        volume_bytes,
        None,
        on_progress,
    )
}

fn collect_input_path_keys(inputs: &[PathBuf]) -> Result<Vec<(String, Option<FileIdentity>)>, String> {
    fn visit(p: &Path, out: &mut Vec<(String, Option<FileIdentity>)>) -> Result<(), String> {
        let lp = win_long_path(p);
        let key = canonical_compare_key(&lp);
        out.push((key, extraction_file_id(p)));
        let meta = match fs::symlink_metadata(&lp) {
            Ok(m) => m,
            Err(_) => return Ok(()),
        };
        if meta.is_dir() && !meta.file_type().is_symlink() {
            if let Ok(rd) = fs::read_dir(&lp) {
                for ent in rd.flatten() {
                    visit(&ent.path(), out)?;
                }
            }
        }
        Ok(())
    }
    let mut keys = Vec::new();
    for inp in inputs {
        visit(inp, &mut keys)?;
    }
    Ok(keys)
}

fn check_target_not_in_inputs(
    target: &Path,
    input_keys: &[(String, Option<FileIdentity>)],
) -> Result<(), String> {
    let lp = win_long_path(target);
    let tkey = canonical_compare_key(&lp);
    let tid = extraction_file_id(target);
    let clashes = input_keys.iter().any(|(ikey, iid)| {
        tkey == *ikey
            || match (iid, tid) {
                (Some(a), Some(b)) => *a == b,
                _ => canonical_paths_equal(ikey, &tkey),
            }
    });
    if clashes {
        return Err(format!(
            "Целевой том архива совпадает с исходным файлом или папкой: {}",
            target.display()
        ));
    }
    Ok(())
}

/// Подтверждает, какие из существующих последовательных файлов `<base>.001, .002, ...`
/// действительно образуют **целостный** старый многотомный (или однотомный) архив `NSCA`.
/// Возвращает только подтверждённые тома, покрывающие реальную длину `NSCA` (TOC + опц. NSRR)
/// и прошедшие полную проверку целостности (CRC32 всего контейнера по NSRR или полная проверка
/// чанков/CRC32/AEAD через `verify_chunked_nsca_stream`).
/// При смешении томов разных архивов даже одинакового размера возвращает пустой список.
fn confirmed_old_nsca_volumes(base_str: &str, password: Option<&str>) -> Vec<PathBuf> {
    let mut contiguous = Vec::new();
    let mut sizes = Vec::new();
    for idx in 1..=999u32 {
        let p = PathBuf::from(format!("{}.{:03}", base_str, idx));
        let lp = win_long_path(&p);
        let meta = match fs::symlink_metadata(&lp) {
            Ok(m) if m.is_file() && !is_symlink_or_reparse(&m) => m,
            _ => break,
        };
        contiguous.push(p);
        sizes.push(meta.len());
    }
    if contiguous.is_empty() {
        return Vec::new();
    }
    let total_len: u64 = sizes.iter().copied().sum();
    let mut reader = match MultiVolumeReader::open(&contiguous) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let mut head = [0u8; 5];
    if reader.read_exact(&mut head).is_err() || &head[0..4] != ARCHIVE_MAGIC {
        return Vec::new();
    }
    let flags = match checked_nsca_flags(head[4]) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    if (flags & FLAG_CHUNKED) == 0 {
        return Vec::new();
    }
    let encrypted = (flags & FLAG_ENCRYPTED) != 0;
    let has_rr = (flags & FLAG_RECOVERY) != 0;
    let toc_meta_off: u64 = if encrypted { 5 + 16 + 12 } else { 5 };
    if reader.seek(SeekFrom::Start(toc_meta_off)).is_err() {
        return Vec::new();
    }
    let mut meta_buf = [0u8; 12];
    if reader.read_exact(&mut meta_buf).is_err() {
        return Vec::new();
    }
    let toc_offset = u64::from_le_bytes(meta_buf[0..8].try_into().unwrap());
    let min_toc_off = toc_meta_off + 12;
    if toc_offset < min_toc_off || toc_offset.checked_add(4).is_none_or(|e| e > total_len) {
        return Vec::new();
    }
    if reader.seek(SeekFrom::Start(toc_offset)).is_err() {
        return Vec::new();
    }
    let mut tlen_buf = [0u8; 4];
    if reader.read_exact(&mut tlen_buf).is_err() {
        return Vec::new();
    }
    let toc_len = u32::from_le_bytes(tlen_buf) as u64;
    let payload_end = match toc_offset.checked_add(4).and_then(|v| v.checked_add(toc_len)) {
        Some(v) if v <= total_len => v,
        _ => return Vec::new(),
    };

    let (expected_end, rr_hdr_opt) = if has_rr {
        if payload_end.checked_add(crate::ecc::NSRR_HEADER_LEN as u64).is_none_or(|e| e > total_len) {
            return Vec::new();
        }
        if reader.seek(SeekFrom::Start(payload_end)).is_err() {
            return Vec::new();
        }
        let mut rr_hdr_buf = [0u8; crate::ecc::NSRR_HEADER_LEN];
        if reader.read_exact(&mut rr_hdr_buf).is_err() {
            return Vec::new();
        }
        match crate::ecc::RecoveryHeader::from_bytes(&rr_hdr_buf) {
            Ok(hdr) if hdr.protected_len == payload_end => {
                match payload_end.checked_add(hdr.total_rr_len) {
                    Some(v) if v <= total_len => (v, Some((hdr, rr_hdr_buf))),
                    _ => return Vec::new(),
                }
            }
            _ => return Vec::new(),
        }
    } else {
        (payload_end, None)
    };

    // Находим точную границу томов, на которой заканчивается старый архив NSCA
    let mut acc = 0u64;
    let mut matched_end_idx = None;
    for (i, sz) in sizes.iter().enumerate() {
        acc += *sz;
        if acc == expected_end {
            matched_end_idx = Some(i);
            break;
        }
        if acc > expected_end {
            return Vec::new();
        }
    }
    let Some(end_idx) = matched_end_idx else {
        return Vec::new();
    };
    let candidate = contiguous[..=end_idx].to_vec();

    // Обязательная проверка целостности найденного комплекта:
    // защищает от удаления чужого тома из другого архива того же размера (включая тома с чётностью NSRR)!
    let Ok(mut cand_reader) = MultiVolumeReader::open(&candidate) else {
        return Vec::new();
    };
    if rr_hdr_opt.is_some() {
        if crate::ecc::verify_recovery_record_stream_strict(&mut cand_reader, expected_end, payload_end).is_ok() {
            return candidate;
        }
        return Vec::new();
    }

    if verify_chunked_nsca_stream(
        cand_reader,
        expected_end,
        encrypted,
        false,
        password,
        |_, _, _, _| {},
    )
    .is_ok()
    {
        candidate
    } else {
        Vec::new()
    }
}

pub fn create_nsc_archive_volumes_with_recovery<F>(
    inputs: &[PathBuf],
    output_base_path: &Path,
    mode: CompressMode,
    block_size: usize,
    password: Option<&str>,
    volume_bytes: u64,
    recovery_pct: Option<u8>,
    on_progress: F,
) -> Result<(PackSummary, Vec<PathBuf>), String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    if volume_bytes < 64 * 1024 {
        return Err("Размер тома должен быть не меньше 64 КиБ".into());
    }
    let base_str = output_base_path.to_string_lossy().to_string();
    let input_keys = collect_input_path_keys(inputs)?;
    let confirmed_pre = confirmed_old_nsca_volumes(&base_str, password);
    check_cancelled()?;
    // Проверяем первый том и все подтверждённые старые тома ещё до тяжёлого сжатия
    check_target_not_in_inputs(&PathBuf::from(format!("{}.001", base_str)), &input_keys)?;
    for ev in &confirmed_pre {
        check_target_not_in_inputs(ev, &input_keys)?;
    }

    let (tmp_full_path, tmp_file) = create_exclusive_temp_sibling(output_base_path)
        .map_err(|e| format!("Не удалось создать временный архив: {}", e))?;
    drop(tmp_file);
    let _ = fs::remove_file(win_long_path(&tmp_full_path));

    let summary = match create_nsc_archive_with_recovery(
        inputs,
        &tmp_full_path,
        mode,
        block_size,
        password,
        recovery_pct,
        on_progress,
    ) {
        Ok(s) => s,
        Err(e) => {
            let _ = fs::remove_file(win_long_path(&tmp_full_path));
            return Err(e);
        }
    };

    let split_res: Result<Vec<PathBuf>, String> = (|| {
        let mut src = File::open(win_long_path(&tmp_full_path)).map_err(|e| e.to_string())?;
        let total = src.metadata().map_err(|e| e.to_string())?.len();
        let num_vols = total.div_ceil(volume_bytes).max(1);
        if num_vols > 999 {
            return Err(format!("Слишком много томов ({} > 999): увеличьте размер тома -v", num_vols));
        }

        // 1. Проверяем ВСЕ целевые пути томов и подтверждаем принадлежность хвостовых томов (> num_vols)
        //    к старому комплекту NSCA. Если за пределами нового комплекта (на позиции num_vols + 1)
        //    лежит посторонний/неподтверждённый файл (или каталог), отказываем ДО первого переименования!
        let target_vols: Vec<PathBuf> = (1..=num_vols)
            .map(|vol_idx| PathBuf::from(format!("{}.{:03}", base_str, vol_idx)))
            .collect();
        let confirmed_old = confirmed_old_nsca_volumes(&base_str, password);
        check_cancelled()?;

        if num_vols < 999 {
            let next_after = PathBuf::from(format!("{}.{:03}", base_str, num_vols + 1));
            if win_long_path(&next_after).exists() && !confirmed_old.iter().any(|p| p == &next_after) {
                return Err(format!(
                    "Путь следующего тома {} занят посторонним или неподтверждённым файлом — удалите его вручную перед перепаковкой",
                    next_after.display()
                ));
            }
        }

        let mut to_backup: Vec<PathBuf> = Vec::new();
        for vp in &target_vols {
            if win_long_path(vp).exists() {
                if !confirmed_old.iter().any(|p| p == vp) {
                    return Err(format!(
                        "Путь тома {} занят посторонним или неподтверждённым файлом — удалите его вручную перед созданием томов",
                        vp.display()
                    ));
                }
                to_backup.push(vp.clone());
            }
        }
        // Добавляем только подтверждённые хвостовые тома старого комплекта NSCA (индексы > num_vols)
        for old_v in confirmed_old.iter().skip(num_vols as usize) {
            if win_long_path(old_v).exists() && !to_backup.iter().any(|x| x == old_v) {
                to_backup.push(old_v.clone());
            }
        }

        for vp in target_vols.iter().chain(to_backup.iter()) {
            check_target_not_in_inputs(vp, &input_keys)?;
            if let Ok(meta) = fs::symlink_metadata(win_long_path(vp)) {
                if meta.is_dir() || is_symlink_or_reparse(&meta) {
                    return Err(format!(
                        "Целевой путь тома занят каталогом или ссылкой: {}",
                        vp.display()
                    ));
                }
            }
        }

        // 2. Пишем ВСЕ новые тома сначала во временные файлы (не трогая старый комплект!)
        let mut buf = vec![0u8; STREAM_BUF_SIZE];
        let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(num_vols as usize);
        let mut remaining = total;
        let stage_res: Result<(), String> = (|| {
            for vol_path in &target_vols {
                check_cancelled()?;
                let to_copy = remaining.min(volume_bytes);
                let (tmp_vol, f) = create_exclusive_temp_sibling(vol_path)
                    .map_err(|e| format!("Не удалось создать временный том {}: {}", vol_path.display(), e))?;
                let write_one = (|| -> Result<(), String> {
                    let mut bw = BufWriter::with_capacity(STREAM_BUF_SIZE, f);
                    let mut left = to_copy;
                    while left > 0 {
                        let want = (left as usize).min(buf.len());
                        src.read_exact(&mut buf[..want]).map_err(|e| e.to_string())?;
                        bw.write_all(&buf[..want]).map_err(|e| e.to_string())?;
                        left -= want as u64;
                    }
                    bw.flush().map_err(|e| e.to_string())?;
                    let inner = bw.into_inner().map_err(|e| e.error().to_string())?;
                    inner.sync_all().map_err(|e| e.to_string())?;
                    Ok(())
                })();
                if let Err(e) = write_one {
                    let _ = fs::remove_file(win_long_path(&tmp_vol));
                    return Err(e);
                }
                staged.push((tmp_vol, vol_path.clone()));
                remaining -= to_copy;
            }
            Ok(())
        })();
        if let Err(e) = stage_res {
            for (tmp_vol, _) in &staged {
                let _ = fs::remove_file(win_long_path(tmp_vol));
            }
            return Err(e);
        }

        // 3. Транзакционная публикация всего комплекта:
        //    сначала переносим ВСЕ старые тома (включая лишние хвосты, если томов стало меньше) в бэкапы,
        //    затем публикуем все новые тома; при любом сбое откатываем всё назад!
        let mut backups: Vec<(PathBuf, PathBuf)> = Vec::new();
        let mut published: Vec<PathBuf> = Vec::new();

        let rollback_all = |published: &[PathBuf], staged: &[(PathBuf, PathBuf)], backups: &[(PathBuf, PathBuf)]| {
            for p in published.iter().rev() {
                let _ = fs::remove_file(win_long_path(p));
            }
            for (tmp_vol, _) in staged {
                let _ = fs::remove_file(win_long_path(tmp_vol));
            }
            for (orig, bak) in backups.iter().rev() {
                let _ = fs::rename(win_long_path(bak), win_long_path(orig));
            }
        };

        for orig in &to_backup {
            let (bak_path, bak_file) = match create_exclusive_temp_sibling(orig) {
                Ok(v) => v,
                Err(e) => {
                    rollback_all(&published, &staged, &backups);
                    return Err(format!("Не удалось создать бэкап тома {}: {}", orig.display(), e));
                }
            };
            drop(bak_file);
            let _ = fs::remove_file(win_long_path(&bak_path));
            if let Err(e) = fs::rename(win_long_path(orig), win_long_path(&bak_path)) {
                rollback_all(&published, &staged, &backups);
                return Err(format!("Не удалось зарезервировать старый том {}: {}", orig.display(), e));
            }
            backups.push((orig.clone(), bak_path));
        }

        for (tmp_vol, final_vol) in &staged {
            if let Err(e) = fs::rename(win_long_path(tmp_vol), win_long_path(final_vol)) {
                rollback_all(&published, &staged, &backups);
                return Err(format!("Не удалось опубликовать том {}: {}", final_vol.display(), e));
            }
            published.push(final_vol.clone());
        }

        // Успех публикации: удаляем все бэкапы старых томов (включая read-only через remove_backup_file)
        let mut cleanup_errors = Vec::new();
        for (_, bak) in &backups {
            if let Err(e) = remove_backup_file(bak) {
                cleanup_errors.push(format!("{} ({})", bak.display(), e));
            }
        }
        if !cleanup_errors.is_empty() {
            return Err(format!(
                "Тома обновлены, но не удалось удалить резервные копии: {}",
                cleanup_errors.join("; ")
            ));
        }
        Ok(target_vols)
    })();

    let _ = fs::remove_file(win_long_path(&tmp_full_path));
    let volumes = split_res?;
    Ok((summary, volumes))
}

/// Дописывает новые файлы и папки в существующий потоковый архив `NSCA Chunked` (`.nsc`)
/// без пересжатия старых чанков:
/// - Для незашифрованных архивов по умолчанию сохраняет Write-Ahead журнал отката `.nscomp-journal`
///   и дописывает новые чанки с `old_toc_offset` (O(размер новых файлов), защищено даже от SIGKILL/сбоя питания),
///   либо (при `safe_atomic = true` / `--safe`) пересобирает в атомарном временном файле без правки на месте.
/// - Для зашифрованных архивов перешифровывает сырые сжатые чанки на новый `(salt, nonce_base)` (без расжатия!)
///   в атомарном временном файле, гарантируя отсутствие повторного использования nonce ChaCha20-Poly1305.
/// - Если исходный архив содержал Recovery Record (`-rr`), автоматически пересчитывает `NSRR` для обновлённого архива.
pub fn append_to_nsc_archive<F>(
    archive_path: &Path,
    inputs: &[PathBuf],
    mode: CompressMode,
    block_size: usize,
    password: Option<&str>,
    on_progress: F,
) -> Result<PackSummary, String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    append_to_nsc_archive_with_options(archive_path, inputs, mode, block_size, password, false, on_progress)
}

pub fn append_to_nsc_archive_with_options<F>(
    archive_path: &Path,
    inputs: &[PathBuf],
    mode: CompressMode,
    block_size: usize,
    password: Option<&str>,
    safe_atomic: bool,
    on_progress: F,
) -> Result<PackSummary, String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    check_cancelled()?;
    if inputs.is_empty() {
        return Err("Не выбраны файлы или папки для добавления в архив".into());
    }
    if detect_split_volumes(archive_path).is_some_and(|v| v.len() > 1) {
        return Err("Дописывание в многотомные архивы (.001/.002/...) не поддерживается".into());
    }
    if has_valid_append_journal(archive_path) {
        return Err(format!(
            "Обнаружен журнал прерванной дозаписи ({}): сначала выполните 'nscomp r {}' для отката",
            archive_journal_path(archive_path).display(),
            archive_path.display()
        ));
    }
    let block_size = block_size.max(65_536);

    // 1. Читаем заголовок и оглавление существующего архива NSCA Chunked
    let mut existing = open_input_file(archive_path)
        .map_err(|e| format!("Не удалось открыть архив {}: {}", archive_path.display(), e))?;
    let old_archive_size = existing.metadata().map_err(|e| e.to_string())?.len();
    let mut head = [0u8; 5];
    existing
        .read_exact(&mut head)
        .map_err(|_| "Повреждённый заголовок архива NSCA".to_string())?;
    if &head[0..4] != ARCHIVE_MAGIC {
        return Err("Дописывание поддерживается только для архивов NSCA (.nsc)".into());
    }
    let flags = checked_nsca_flags(head[4])?;
    if (flags & FLAG_CHUNKED) == 0 {
        return Err("Дописывание поддерживается только для потоковых архивов NSCA Chunked".into());
    }
    let encrypted = (flags & FLAG_ENCRYPTED) != 0;
    let has_recovery = (flags & FLAG_RECOVERY) != 0;
    let old_nsca = ChunkedNsca::read(&mut existing, old_archive_size, encrypted, has_recovery, password)?;
    if has_recovery && old_nsca.recovery_pct.is_none() {
        return Err(format!(
            "Повреждена запись восстановления NSRR: сначала выполните 'nscomp r {}' перед дозаписью",
            archive_path.display()
        ));
    }
    let old_rr_pct = old_nsca.recovery_pct;
    let old_toc_offset = old_nsca.toc_offset;
    let old_chunk_count = old_nsca.chunk_count;
    let old_entries = old_nsca.entries;
    let old_chunks_start = if encrypted { 5 + 16 + 12 + 12 } else { 5 + 12 } as u64;

    // 2. Собираем новые пути, запрещая перезапись самого архива (включая жёсткие ссылки!) и коллизии имён
    let arc_key = canonical_compare_key(archive_path);
    let arc_id = extraction_file_id(archive_path);
    let is_same_as_archive = |p: &Path| -> bool {
        if canonical_paths_equal(&canonical_compare_key(p), &arc_key) {
            return true;
        }
        if let (Some(aid), Some(pid)) = (arc_id, extraction_file_id(p)) {
            return aid == pid;
        }
        false
    };
    let mut seen_rel = PackPathSet::new();
    for e in &old_entries {
        seen_rel.insert(&e.path);
    }

    let mut collected: Vec<CollectedEntry> = Vec::new();
    for inp in inputs {
        check_cancelled()?;
        let meta = fs::symlink_metadata(win_long_path(inp))
            .map_err(|e| format!("Не удалось прочитать метаданные {}: {}", inp.display(), e))?;
        if meta.file_type().is_symlink() {
            return Err(format!("Архивация ссылок не поддерживается: {}", inp.display()));
        }
        if is_same_as_archive(inp) {
            return Err(format!(
                "Нельзя добавить архив (или жёсткую ссылку на него) в самого себя: {}",
                inp.display()
            ));
        }
        let base_name = inp
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "file".into());
        if meta.is_file() {
            if !seen_rel.insert(&base_name) {
                return Err(format!(
                    "Файл '{}' уже существует в архиве или указан дважды",
                    base_name
                ));
            }
            collected.push((base_name, inp.clone(), false, file_mtime(&meta), meta.len()));
        } else if meta.is_dir() {
            if !seen_rel.insert(&base_name) {
                return Err(format!(
                    "Папка '{}' уже существует в архиве или указана дважды",
                    base_name
                ));
            }
            collected.push((base_name.clone(), inp.clone(), true, file_mtime(&meta), 0));
            for entry in WalkDir::new(inp).min_depth(1) {
                check_cancelled()?;
                let entry = entry.map_err(|e| format!("Ошибка обхода папки: {}", e))?;
                let m = entry.metadata().map_err(|e| e.to_string())?;
                if m.file_type().is_symlink() || !(m.is_dir() || m.is_file()) {
                    return Err(format!("Неподдерживаемый тип исходного файла: {}", entry.path().display()));
                }
                if is_same_as_archive(entry.path()) {
                    return Err(format!(
                        "Нельзя добавить архив (или жёсткую ссылку на него) внутрь самого себя: {}",
                        entry.path().display()
                    ));
                }
                let rel = entry.path().strip_prefix(inp).map_err(|e| e.to_string())?;
                let rel_str = format!("{}/{}", base_name, rel.to_string_lossy().replace('\\', "/"));
                if !seen_rel.insert(&rel_str) {
                    return Err(format!(
                        "Путь '{}' уже существует в архиве или указан дважды",
                        rel_str
                    ));
                }
                let is_d = m.is_dir();
                collected.push((
                    rel_str,
                    entry.path().to_path_buf(),
                    is_d,
                    file_mtime(&m),
                    if is_d { 0 } else { m.len() },
                ));
            }
        } else {
            return Err(format!("Неподдерживаемый тип исходного файла: {}", inp.display()));
        }
    }

    // Директории вперёд, файлы по расширению и убыванию размера
    collected.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.4.cmp(&a.4))
            .then_with(|| a.0.cmp(&b.0))
    });

    let total_input_bytes = collected.iter().try_fold(0u64, |acc, e| {
        acc.checked_add(e.4).ok_or("Переполнение суммарного размера добавляемых файлов")
    })?;
    let total_bytes_usize = total_input_bytes.min(usize::MAX as u64) as usize;

    // 3. Открываем потоковый приёмник чанков ДО сжатия новых файлов, чтобы каждый сжатый чанк
    //    сразу записывался на диск и освобождался из ОЗУ (пиковая память O(1 чанк), а не O(добавление)).
    let new_flags = FLAG_CHUNKED
        | if encrypted { FLAG_ENCRYPTED } else { 0 }
        | if old_rr_pct.is_some() { FLAG_RECOVERY } else { 0 };

    enum AppendSink {
        Wal {
            jpath: PathBuf,
            rw: File,
            written_chunks: u32,
        },
        SafePlain {
            tmp_path: PathBuf,
            writer: BufWriter<File>,
            toc_meta_pos: u64,
            written_chunks: u32,
        },
        Encrypted {
            tmp_path: PathBuf,
            writer: BufWriter<File>,
            toc_meta_pos: u64,
            cipher: ChaCha20Poly1305,
            nonce_base: [u8; 12],
            written_chunks: u32,
        },
    }

    impl AppendSink {
        fn write_chunk(&mut self, old_chunk_count: u32, comp: &[u8]) -> Result<(), String> {
            match self {
                AppendSink::Wal { rw, written_chunks, .. } => {
                    let clen = u32::try_from(comp.len()).map_err(|_| "Чанк слишком велик для NSCA")?;
                    rw.write_all(&clen.to_le_bytes()).map_err(|e| e.to_string())?;
                    rw.write_all(comp).map_err(|e| e.to_string())?;
                    *written_chunks = written_chunks.checked_add(1).ok_or("Слишком много чанков NSCA")?;
                    Ok(())
                }
                AppendSink::SafePlain { writer, written_chunks, .. } => {
                    let clen = u32::try_from(comp.len()).map_err(|_| "Чанк слишком велик для NSCA")?;
                    writer.write_all(&clen.to_le_bytes()).map_err(|e| e.to_string())?;
                    writer.write_all(comp).map_err(|e| e.to_string())?;
                    *written_chunks = written_chunks.checked_add(1).ok_or("Слишком много чанков NSCA")?;
                    Ok(())
                }
                AppendSink::Encrypted { writer, cipher, nonce_base, written_chunks, .. } => {
                    let cidx = old_chunk_count
                        .checked_add(*written_chunks)
                        .ok_or("Слишком много чанков NSCA")? as u64;
                    let new_nonce = derive_chunk_nonce(nonce_base, cidx);
                    let enc = cipher
                        .encrypt(Nonce::from_slice(&new_nonce), comp)
                        .map_err(|_| "Ошибка шифрования нового чанка".to_string())?;
                    let elen = u32::try_from(enc.len()).map_err(|_| "Чанк слишком велик для NSCA")?;
                    writer.write_all(&elen.to_le_bytes()).map_err(|e| e.to_string())?;
                    writer.write_all(&enc).map_err(|e| e.to_string())?;
                    *written_chunks = written_chunks.checked_add(1).ok_or("Слишком много чанков NSCA")?;
                    Ok(())
                }
            }
        }

        fn written_chunks(&self) -> u32 {
            match self {
                AppendSink::Wal { written_chunks, .. }
                | AppendSink::SafePlain { written_chunks, .. }
                | AppendSink::Encrypted { written_chunks, .. } => *written_chunks,
            }
        }

        fn abort(self, archive_path: &Path) {
            match self {
                AppendSink::Wal { rw, .. } => {
                    drop(rw);
                    let _ = recover_nsc_journal(archive_path);
                }
                AppendSink::SafePlain { tmp_path, writer, .. }
                | AppendSink::Encrypted { tmp_path, writer, .. } => {
                    drop(writer);
                    let _ = fs::remove_file(win_long_path(&tmp_path));
                }
            }
        }
    }

    let mut sink = if !encrypted && !safe_atomic {
        // Быстрый путь O(новые данные) с Write-Ahead журналом отката (.nscomp-journal)
        existing.seek(SeekFrom::Start(old_toc_offset)).map_err(|e| e.to_string())?;
        let old_tail_bytes = read_nsca_bytes(&mut existing, (old_archive_size - old_toc_offset) as usize)?;
        drop(existing);

        let jpath = write_append_journal(
            archive_path,
            flags,
            old_archive_size,
            old_toc_offset,
            old_chunk_count,
            &old_tail_bytes,
        )?;
        let mut rw = match OpenOptions::new()
            .read(true)
            .write(true)
            .open(win_long_path(archive_path))
        {
            Ok(f) => f,
            Err(e) => {
                let _ = fs::remove_file(win_long_path(&jpath));
                return Err(format!("Не удалось открыть архив для записи {}: {}", archive_path.display(), e));
            }
        };
        if let Err(e) = rw.seek(SeekFrom::Start(old_toc_offset)) {
            drop(rw);
            let _ = fs::remove_file(win_long_path(&jpath));
            return Err(e.to_string());
        }
        AppendSink::Wal { jpath, rw, written_chunks: 0 }
    } else if !encrypted {
        // Атомарный режим `--safe` для незашифрованных архивов
        let (tmp_path, tmp_file) = create_exclusive_temp_sibling(archive_path)
            .map_err(|e| format!("Не удалось создать временный архив: {}", e))?;
        let mut writer = BufWriter::with_capacity(STREAM_BUF_SIZE, tmp_file);
        let init_res: Result<u64, String> = (|| {
            writer.write_all(ARCHIVE_MAGIC).map_err(|e| e.to_string())?;
            writer.write_all(&[new_flags]).map_err(|e| e.to_string())?;
            let toc_meta_pos = writer.stream_position().map_err(|e| e.to_string())?;
            writer.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?;
            writer.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;

            existing.seek(SeekFrom::Start(old_chunks_start)).map_err(|e| e.to_string())?;
            let mut left = old_toc_offset - old_chunks_start;
            let mut copy_buf = vec![0u8; STREAM_BUF_SIZE];
            while left > 0 {
                check_cancelled()?;
                let want = left.min(copy_buf.len() as u64) as usize;
                existing.read_exact(&mut copy_buf[..want]).map_err(|e| e.to_string())?;
                writer.write_all(&copy_buf[..want]).map_err(|e| e.to_string())?;
                left -= want as u64;
            }
            Ok(toc_meta_pos)
        })();
        drop(existing);
        let toc_meta_pos = match init_res {
            Ok(pos) => pos,
            Err(e) => {
                drop(writer);
                let _ = fs::remove_file(win_long_path(&tmp_path));
                return Err(e);
            }
        };
        AppendSink::SafePlain { tmp_path, writer, toc_meta_pos, written_chunks: 0 }
    } else {
        // Зашифрованный путь: свежий случайный (salt, nonce_base) -> ноль повторов nonce ChaCha20-Poly1305!
        let pwd = password.filter(|p| !p.is_empty()).ok_or("PASSWORD_REQUIRED")?;
        let mut new_salt = [0u8; 16];
        let mut new_nbase = [0u8; 12];
        getrandom::getrandom(&mut new_salt).map_err(|e| format!("Ошибка RNG: {}", e))?;
        getrandom::getrandom(&mut new_nbase).map_err(|e| format!("Ошибка RNG: {}", e))?;
        let new_key = derive_key(pwd, &new_salt)?;
        let new_cipher = ChaCha20Poly1305::new_from_slice(&new_key).map_err(|e| e.to_string())?;
        let old_cipher = old_nsca.cipher.as_ref().ok_or("Внутренняя ошибка шифра NSCA")?;

        let (tmp_path, tmp_file) = create_exclusive_temp_sibling(archive_path)
            .map_err(|e| format!("Не удалось создать временный архив: {}", e))?;
        let mut writer = BufWriter::with_capacity(STREAM_BUF_SIZE, tmp_file);
        let init_res: Result<u64, String> = (|| {
            writer.write_all(ARCHIVE_MAGIC).map_err(|e| e.to_string())?;
            writer.write_all(&[new_flags]).map_err(|e| e.to_string())?;
            writer.write_all(&new_salt).map_err(|e| e.to_string())?;
            writer.write_all(&new_nbase).map_err(|e| e.to_string())?;
            let toc_meta_pos = writer.stream_position().map_err(|e| e.to_string())?;
            writer.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?;
            writer.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;

            existing.seek(SeekFrom::Start(old_chunks_start)).map_err(|e| e.to_string())?;
            let mut ex_reader = BufReader::with_capacity(STREAM_BUF_SIZE, existing);
            for cidx in 0..old_chunk_count {
                check_cancelled()?;
                let enc_chunk = read_bounded_chunk(&mut ex_reader, old_toc_offset, cidx)?;
                let old_nonce = derive_chunk_nonce(&old_nsca.nonce_base, u64::from(cidx));
                let raw_comp = old_cipher
                    .decrypt(Nonce::from_slice(&old_nonce), enc_chunk.as_ref())
                    .map_err(|_| format!("Повреждённый чанк #{} при обновлении архива", cidx))?;
                let new_nonce = derive_chunk_nonce(&new_nbase, u64::from(cidx));
                let re_enc = new_cipher
                    .encrypt(Nonce::from_slice(&new_nonce), raw_comp.as_ref())
                    .map_err(|_| "Ошибка перешифрования чанка".to_string())?;
                let rlen = u32::try_from(re_enc.len()).map_err(|_| "Чанк слишком велик для NSCA")?;
                writer.write_all(&rlen.to_le_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(&re_enc).map_err(|e| e.to_string())?;
            }
            ensure_chunks_end(&mut ex_reader, old_toc_offset)?;
            Ok(toc_meta_pos)
        })();
        let toc_meta_pos = match init_res {
            Ok(pos) => pos,
            Err(e) => {
                drop(writer);
                let _ = fs::remove_file(win_long_path(&tmp_path));
                return Err(e);
            }
        };
        AppendSink::Encrypted {
            tmp_path,
            writer,
            toc_meta_pos,
            cipher: new_cipher,
            nonce_base: new_nbase,
            written_chunks: 0,
        }
    };

    // 4. Сжимаем добавляемые файлы и сразу пишем каждый готовый solid-чанк в sink
    let mut new_entries = old_entries;
    let mut files_count = 0usize;
    let mut dirs_count = 0usize;
    let mut total_stats = BlockStats::default();
    let solid_hard = if usize::BITS >= 64 {
        let ram_gb = codec::total_system_ram_bytes() / (1024 * 1024 * 1024);
        if ram_gb <= 4 {
            128 * 1024 * 1024
        } else if ram_gb <= 8 {
            256 * 1024 * 1024
        } else if ram_gb < 12 {
            512 * 1024 * 1024
        } else {
            1024 * 1024 * 1024
        }
    } else {
        256 * 1024 * 1024
    };
    let mut solid_buf = Vec::with_capacity(solid_hard.min(total_bytes_usize.max(4096)));
    let mut read_buf = vec![0u8; STREAM_BUF_SIZE];
    let mut processed = 0usize;

    let stream_res: Result<(), String> = (|| {
        let mut flush_new_chunk = |buf: &mut Vec<u8>| -> Result<(), String> {
            if buf.is_empty() {
                return Ok(());
            }
            check_cancelled()?;
            let base_done = processed;
            let chunk_len = buf.len();
            let (comp, st) = codec::compress_bytes_with_progress(buf, mode, block_size, |db, tb, dbytes, tbytes| {
                let scaled = if tbytes > 0 {
                    ((chunk_len as u128 * dbytes as u128) / tbytes as u128) as usize
                } else {
                    0
                };
                on_progress(db, tb, (base_done + scaled).min(total_bytes_usize), total_bytes_usize.max(1));
            });
            check_cancelled()?;
            total_stats.raw += st.raw;
            total_stats.bwt_ns += st.bwt_ns;
            total_stats.lzp += st.lzp;
            total_stats.lz += st.lz;
            total_stats.precomp += st.precomp;
            sink.write_chunk(old_chunk_count, &comp)?;
            processed = (base_done + chunk_len).min(total_bytes_usize);
            buf.clear();
            Ok(())
        };

        for (rel_path, full_path, is_dir, mtime, _est) in collected {
            check_cancelled()?;
            if is_dir {
                dirs_count += 1;
                new_entries.push(ArchiveEntry {
                    path: rel_path,
                    is_dir: true,
                    size: 0,
                    compressed_size: None,
                    mtime,
                    crc32: 0,
                    uses_aes_mac: false,
                });
            } else {
                let f = open_input_file(&full_path)
                    .map_err(|e| format!("Не удалось открыть {}: {}", full_path.display(), e))?;
                let mut reader = BufReader::with_capacity(STREAM_BUF_SIZE, f);
                let mut hasher = Crc32::new();
                let mut file_sz = 0u64;
                loop {
                    check_cancelled()?;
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
                        let space = solid_hard.saturating_sub(solid_buf.len()).max(1);
                        let take = space.min(n - off);
                        solid_buf.extend_from_slice(&slice[off..off + take]);
                        off += take;
                        if solid_buf.len() >= solid_hard {
                            flush_new_chunk(&mut solid_buf)?;
                        }
                    }
                }
                files_count += 1;
                new_entries.push(ArchiveEntry {
                    path: rel_path,
                    is_dir: false,
                    size: file_sz,
                    compressed_size: None,
                    mtime,
                    crc32: hasher.finalize(),
                    uses_aes_mac: false,
                });
            }
        }
        flush_new_chunk(&mut solid_buf)?;
        Ok(())
    })();

    if let Err(e) = stream_res {
        sink.abort(archive_path);
        return Err(e);
    }
    drop(solid_buf);

    let new_chunk_count = match old_chunk_count.checked_add(sink.written_chunks()) {
        Some(v) => v,
        None => {
            sink.abort(archive_path);
            return Err("Слишком много чанков NSCA".into());
        }
    };
    let toc_raw = serialize_toc(&new_entries);
    let (toc_comp, _) = codec::compress_bytes_with_progress(&toc_raw, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
    if let Err(e) = check_cancelled() {
        sink.abort(archive_path);
        return Err(e);
    }
    if toc_comp.is_empty() {
        sink.abort(archive_path);
        return Err("Не удалось сжать обновлённое оглавление NSCA".into());
    }

    // 5. Завершаем запись TOC, заголовка и (если был) NSRR
    let archive_bytes = match sink {
        AppendSink::Wal { jpath, mut rw, .. } => {
            let write_res: Result<u64, String> = (|| {
                let new_toc_offset = rw.stream_position().map_err(|e| e.to_string())?;
                let toc_len = u32::try_from(toc_comp.len()).map_err(|_| "Оглавление слишком велико для NSCA")?;
                rw.write_all(&toc_len.to_le_bytes()).map_err(|e| e.to_string())?;
                rw.write_all(&toc_comp).map_err(|e| e.to_string())?;
                let payload_end = rw.stream_position().map_err(|e| e.to_string())?;

                rw.seek(SeekFrom::Start(4)).map_err(|e| e.to_string())?;
                rw.write_all(&[new_flags]).map_err(|e| e.to_string())?;
                rw.write_all(&new_toc_offset.to_le_bytes()).map_err(|e| e.to_string())?;
                rw.write_all(&new_chunk_count.to_le_bytes()).map_err(|e| e.to_string())?;
                rw.flush().map_err(|e| e.to_string())?;

                let final_len = if let Some(rr_pct) = old_rr_pct {
                    let rr_hdr = crate::ecc::append_recovery_record_to_file(&mut rw, payload_end, rr_pct)?;
                    payload_end + rr_hdr.total_rr_len
                } else {
                    payload_end
                };
                rw.set_len(final_len).map_err(|e| e.to_string())?;
                rw.flush().map_err(|e| e.to_string())?;
                rw.sync_all().map_err(|e| e.to_string())?;
                Ok(final_len)
            })();
            drop(rw);
            match write_res {
                Ok(len) => {
                    let _ = fs::remove_file(win_long_path(&jpath));
                    len
                }
                Err(e) => {
                    let _ = recover_nsc_journal(archive_path);
                    return Err(e);
                }
            }
        }
        AppendSink::SafePlain { tmp_path, mut writer, toc_meta_pos, .. } => {
            let write_res: Result<u64, String> = (|| {
                let new_toc_offset = writer.stream_position().map_err(|e| e.to_string())?;
                let toc_len = u32::try_from(toc_comp.len()).map_err(|_| "Оглавление слишком велико для NSCA")?;
                writer.write_all(&toc_len.to_le_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(&toc_comp).map_err(|e| e.to_string())?;
                let payload_end = writer.stream_position().map_err(|e| e.to_string())?;

                writer.seek(SeekFrom::Start(toc_meta_pos)).map_err(|e| e.to_string())?;
                writer.write_all(&new_toc_offset.to_le_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(&new_chunk_count.to_le_bytes()).map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
                let mut out_file = writer
                    .into_inner()
                    .map_err(|e| format!("Ошибка сброса буфера: {}", e.error()))?;
                let final_len = if let Some(rr_pct) = old_rr_pct {
                    let rr_hdr = crate::ecc::append_recovery_record_to_file(&mut out_file, payload_end, rr_pct)?;
                    payload_end + rr_hdr.total_rr_len
                } else {
                    payload_end
                };
                let _ = out_file.sync_all();
                Ok(final_len)
            })();
            let final_len = match write_res {
                Ok(l) => l,
                Err(e) => {
                    let _ = fs::remove_file(win_long_path(&tmp_path));
                    return Err(e);
                }
            };
            if let Err(e) = replace_file_atomic(&tmp_path, archive_path) {
                let _ = fs::remove_file(win_long_path(&tmp_path));
                return Err(format!("Не удалось сохранить обновлённый архив: {}", e));
            }
            final_len
        }
        AppendSink::Encrypted { tmp_path, mut writer, toc_meta_pos, cipher, nonce_base, .. } => {
            let write_res: Result<u64, String> = (|| {
                let new_toc_offset = writer.stream_position().map_err(|e| e.to_string())?;
                let toc_nonce = derive_chunk_nonce(&nonce_base, u64::MAX);
                let toc_enc = cipher
                    .encrypt(Nonce::from_slice(&toc_nonce), toc_comp.as_ref())
                    .map_err(|_| "Ошибка шифрования оглавления".to_string())?;
                let tlen = u32::try_from(toc_enc.len()).map_err(|_| "Оглавление слишком велико для NSCA")?;
                writer.write_all(&tlen.to_le_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(&toc_enc).map_err(|e| e.to_string())?;
                let payload_end = writer.stream_position().map_err(|e| e.to_string())?;

                writer.seek(SeekFrom::Start(toc_meta_pos)).map_err(|e| e.to_string())?;
                writer.write_all(&new_toc_offset.to_le_bytes()).map_err(|e| e.to_string())?;
                writer.write_all(&new_chunk_count.to_le_bytes()).map_err(|e| e.to_string())?;
                writer.flush().map_err(|e| e.to_string())?;
                let mut out_file = writer
                    .into_inner()
                    .map_err(|e| format!("Ошибка сброса буфера: {}", e.error()))?;
                let final_len = if let Some(rr_pct) = old_rr_pct {
                    let rr_hdr = crate::ecc::append_recovery_record_to_file(&mut out_file, payload_end, rr_pct)?;
                    payload_end + rr_hdr.total_rr_len
                } else {
                    payload_end
                };
                let _ = out_file.sync_all();
                Ok(final_len)
            })();
            let final_len = match write_res {
                Ok(l) => l,
                Err(e) => {
                    let _ = fs::remove_file(win_long_path(&tmp_path));
                    return Err(e);
                }
            };
            if let Err(e) = replace_file_atomic(&tmp_path, archive_path) {
                let _ = fs::remove_file(win_long_path(&tmp_path));
                return Err(format!("Не удалось сохранить обновлённый архив: {}", e));
            }
            final_len
        }
    };

    on_progress(1, 1, total_bytes_usize, total_bytes_usize.max(1));
    Ok(PackSummary {
        files_count,
        dirs_count,
        total_input_bytes,
        archive_bytes,
        encrypted,
        stats: total_stats,
    })
}

fn checked_nsca_flags(flags: u8) -> Result<u8, String> {
    if flags & !(FLAG_ENCRYPTED | FLAG_CHUNKED | FLAG_RECOVERY) != 0 {
        return Err(format!("Неизвестный флаг архива NSCA: {}", flags));
    }
    if (flags & FLAG_RECOVERY) != 0 && (flags & FLAG_CHUNKED) == 0 {
        return Err("Флаг Recovery Record поддерживается только для потоковых архивов NSCA Chunked".into());
    }
    Ok(flags)
}

struct ChunkedNsca {
    entries: Vec<ArchiveEntry>,
    toc_offset: u64,
    chunk_count: u32,
    cipher: Option<ChaCha20Poly1305>,
    nonce_base: [u8; 12],
    recovery_pct: Option<u8>,
    rr_damaged: bool,
}

impl ChunkedNsca {
    fn read<R: Read + Seek>(
        file: &mut R,
        archive_size: u64,
        encrypted: bool,
        has_recovery: bool,
        password: Option<&str>,
    ) -> Result<Self, String> {
        file.seek(SeekFrom::Start(5)).map_err(|e| e.to_string())?;
        let mut nonce_base = [0u8; 12];
        let cipher = if encrypted {
            let pwd = password.filter(|p| !p.is_empty()).ok_or("PASSWORD_REQUIRED")?;
            let mut salt = [0u8; 16];
            file.read_exact(&mut salt)
                .and_then(|_| file.read_exact(&mut nonce_base))
                .map_err(|_| "Повреждённый зашифрованный заголовок NSCA")?;
            let key = derive_key(pwd, &salt)?;
            Some(ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?)
        } else {
            None
        };

        let mut meta = [0u8; 12];
        file.read_exact(&mut meta).map_err(|_| "Повреждённый заголовок NSCA Chunked")?;
        let toc_offset = u64::from_le_bytes(meta[..8].try_into().unwrap());
        let chunk_count = u32::from_le_bytes(meta[8..].try_into().unwrap());
        let chunks_start = file.stream_position().map_err(|e| e.to_string())?;
        let chunks_len = toc_offset.checked_sub(chunks_start)
            .ok_or("Некорректное смещение оглавления NSCA")?;
        let toc_start = toc_offset.checked_add(4).filter(|&end| end <= archive_size)
            .ok_or("Некорректное смещение оглавления NSCA")?;
        if u64::from(chunk_count) * 4 > chunks_len || (chunk_count == 0 && chunks_len != 0) {
            return Err("Некорректное число чанков NSCA".into());
        }
        file.seek(SeekFrom::Start(toc_offset)).map_err(|e| e.to_string())?;
        let mut len = [0u8; 4];
        file.read_exact(&mut len).map_err(|_| "Не удалось прочитать размер оглавления NSCA")?;
        let toc_len = u32::from_le_bytes(len);
        let toc_end = toc_start
            .checked_add(u64::from(toc_len))
            .filter(|&end| end <= archive_size)
            .ok_or("Некорректный размер оглавления NSCA")?;
        let (recovery_pct, rr_damaged) = if has_recovery {
            if toc_end >= archive_size {
                return Err("Некорректная граница оглавления и записи восстановления NSRR".into());
            }
            let res = match crate::ecc::read_recovery_header_either(file, toc_end, archive_size) {
                Ok((rr_hdr, footer_was_damaged)) => (Some(rr_hdr.rr_pct), footer_was_damaged),
                // Если повреждены только метаданные NSRR, но само оглавление и чанки целы,
                // позволяем `l`/`x`/`t` прочитать данные (их целостность всё равно гарантируется CRC32/AEAD).
                Err(_) => (None, true),
            };
            file.seek(SeekFrom::Start(toc_start)).map_err(|e| e.to_string())?;
            res
        } else {
            if toc_end != archive_size {
                return Err("Некорректный размер оглавления NSCA".into());
            }
            (None, false)
        };
        let toc = read_nsca_bytes(file, toc_len as usize)?;
        let comp = if let Some(ref cipher) = cipher {
            let nonce = derive_chunk_nonce(&nonce_base, u64::MAX);
            cipher.decrypt(Nonce::from_slice(&nonce), toc.as_ref())
                .map_err(|_| "Неверный пароль или повреждённый архив")?
        } else {
            toc
        };
        let toc = codec::decompress_bytes_with_progress(&comp, |_, _, _, _| {})?;
        let entries = deserialize_toc(&toc)?;
        file.seek(SeekFrom::Start(chunks_start)).map_err(|e| e.to_string())?;
        Ok(Self { entries, toc_offset, chunk_count, cipher, nonce_base, recovery_pct, rr_damaged })
    }

    fn decode_chunk(&self, chunk: Vec<u8>, index: u32) -> Result<Vec<u8>, String> {
        if let Some(ref cipher) = self.cipher {
            let nonce = derive_chunk_nonce(&self.nonce_base, u64::from(index));
            cipher.decrypt(Nonce::from_slice(&nonce), chunk.as_ref())
                .map_err(|_| format!("Неверный пароль или повреждённый чанк #{}", index))
        } else {
            Ok(chunk)
        }
    }
}

/// Читает оглавление любого поддерживаемого архива (`.nsc` NSCA/NS11, многотомные `.nsc.001`, `.zip`, `.7z`, `.tar`, `.tar.gz`/`.tgz`).
pub fn list_any_archive(path: &Path, password: Option<&str>) -> Result<ArchiveInfo, String> {
    check_cancelled()?;
    let (mut f, is_multi) = open_archive_stream(path)?;
    let archive_size = f.total_len();

    let mut head = [0u8; 8];
    let nread = f.read(&mut head).map_err(|e| e.to_string())?;

    // 1. Наш контейнер NSCA (читаем ТОЛЬКО заголовок + оглавление без загрузки всего архива в RAM!)
    if nread >= 5 && &head[0..4] == ARCHIVE_MAGIC {
        let flags = checked_nsca_flags(head[4])?;
        let encrypted = (flags & FLAG_ENCRYPTED) != 0;
        let chunked = (flags & FLAG_CHUNKED) != 0;
        let has_recovery = (flags & FLAG_RECOVERY) != 0;
        if chunked {
            let nsca = ChunkedNsca::read(&mut f, archive_size, encrypted, has_recovery, password).map_err(|e| {
                if has_valid_append_journal(path) {
                    format!("{} (обнаружен журнал прерванной дозаписи — выполните 'nscomp r {}' для отката)", e, path.display())
                } else {
                    e
                }
            })?;
            let entries = nsca.entries;
            let total_uncompressed = checked_entries_total_size(&entries)?;
            let base_fmt = match (encrypted, is_multi) {
                (true, true) => "NSC (Multi-Volume + ChaCha20)",
                (true, false) => "NSC (NSCA Stream + ChaCha20)",
                (false, true) => "NSC (Multi-Volume Solid)",
                (false, false) => "NSC (NSCA Stream Solid)",
            };
            let fmt = match (nsca.recovery_pct, nsca.rr_damaged) {
                (Some(pct), false) => format!("{} + RR {}%", base_fmt, pct),
                (Some(pct), true) => format!("{} + RR {}% [хвост RR повреждён]", base_fmt, pct),
                (None, true) => format!("{} + RR [метаданные RR повреждены]", base_fmt),
                (None, false) => base_fmt.to_string(),
            };
            return Ok(ArchiveInfo {
                format: fmt,
                encrypted,
                archive_size,
                total_uncompressed,
                entries,
            });
        }

        f.seek(SeekFrom::Start(5)).map_err(|e| e.to_string())?;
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
            let enc_toc = read_nsca_bytes(&mut f, enc_toc_len)?;

            let key = derive_key(pwd, &salt)?;
            let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
            let toc_comp = cipher
                .decrypt(Nonce::from_slice(&nonce_toc), enc_toc.as_ref())
                .map_err(|_| "Неверный пароль или повреждённый архив".to_string())?;
            let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
            let entries = deserialize_toc(&toc_raw)?;
            let total_uncompressed = checked_entries_total_size(&entries)?;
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
            let toc_comp = read_nsca_bytes(&mut f, toc_len)?;
            let toc_raw = codec::decompress_bytes_with_progress(&toc_comp, |_, _, _, _| {})?;
            let entries = deserialize_toc(&toc_raw)?;
            let total_uncompressed = checked_entries_total_size(&entries)?;
            return Ok(ArchiveInfo {
                format: "NSC (NSCA Solid)".into(),
                encrypted: false,
                archive_size,
                total_uncompressed,
                entries,
            });
        }
    }

    // 2. Однофайловый NS12 / NS11
    if nread >= 4 && (&head[0..4] == codec::MAGIC || &head[0..4] == codec::MAGIC_V11) {
        let ver_str = if &head[0..4] == codec::MAGIC { "NS12" } else { "NS11" };
        f.rewind().map_err(|e| e.to_string())?;
        let mut header = [0u8; codec::STREAM_HEADER_LEN];
        f.read_exact(&mut header).map_err(|_| "Обрезанный заголовок NS12/NS11")?;
        let (orig_len, _) = codec::read_stream_header(&header)?;
        let orig_len = orig_len as u64;
        let inner_name = ns12_output_name(path);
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
                mtime: fs::metadata(win_long_path(path)).map(|m| file_mtime(&m)).unwrap_or(0),
                crc32: 0,
                uses_aes_mac: false,
            }],
        });
    }

    // 3. ZIP
    if is_zip_magic(&head, nread) {
        f.rewind().map_err(|e| e.to_string())?;
        let mut zip = zip::ZipArchive::new(CancelReader(f)).map_err(|e| format!("Ошибка чтения ZIP: {}", e))?;
        let mut entries = Vec::with_capacity(zip.len());
        let mut encrypted = false;
        for i in 0..zip.len() {
            check_cancelled()?;
            let zf = zip.by_index_raw(i).map_err(|e| e.to_string())?;
            let is_enc = zf.encrypted();
            if is_enc {
                encrypted = true;
            }
            let sz = zf.size();
            let crc = zf.crc32();
            // В WinZip AES AE-2 (extra field 0x9901, version == 2) поле CRC32 обнулено,
            // а целостность проверяется по коду аутентификации AES HMAC-SHA1.
            let uses_aes_mac = is_enc && zip_extra_has_aes_ae2(zf.extra_data().as_deref());
            entries.push(ArchiveEntry {
                path: zf.name().map_err(|e| format!("Ошибка имени записи ZIP: {}", e))?.into_owned(),
                is_dir: zf.is_dir(),
                size: sz,
                compressed_size: Some(zf.compressed_size()),
                mtime: 0,
                crc32: crc,
                uses_aes_mac,
            });
        }
        return Ok(ArchiveInfo {
            format: "ZIP".into(),
            encrypted,
            archive_size,
            total_uncompressed: checked_entries_total_size(&entries)?,
            entries,
        });
    }

    // 4. 7Z
    if nread >= 6 && &head[0..6] == b"7z\xBC\xAF\x27\x1C" {
        f.rewind().map_err(|e| e.to_string())?;
        let mut file = CancelReader(f);
        let pass_obj = match password.filter(|p| !p.is_empty()) {
            Some(p) => sevenz_rust2::Password::from(p),
            None => sevenz_rust2::Password::empty(),
        };
        let parsed = sevenz_rust2::Archive::read(&mut file, &pass_obj);
        check_cancelled()?;
        let sz_arch = parsed.map_err(|e| map_sevenz_error("Ошибка чтения 7Z", e))?;
        let mut entries = Vec::with_capacity(sz_arch.files.len());
        for f in &sz_arch.files {
            check_cancelled()?;
            if f.is_anti_item {
                continue;
            }
            entries.push(ArchiveEntry {
                path: f.name.clone(),
                is_dir: f.is_directory,
                size: f.size,
                compressed_size: None,
                mtime: 0,
                crc32: f.crc as u32,
                uses_aes_mac: false,
            });
        }
        let has_aes_data = sz_arch.blocks.iter().any(|block| {
            block
                .coders
                .iter()
                .any(|c| c.encoder_method_id() == sevenz_rust2::EncoderMethod::ID_AES256_SHA256)
        });
        let encrypted = if has_aes_data {
            true
        } else if password.filter(|p| !p.is_empty()).is_some() {
            // Если пароль был передан, а AES-потоков данных нет (например, архив только с пустыми
            // файлами/папками или незашифрованный архив с лишним -p), проверяем зашифрованность заголовка.
            file.rewind().map_err(|e| e.to_string())?;
            let probe = sevenz_rust2::Archive::read(&mut file, &sevenz_rust2::Password::empty());
            check_cancelled()?;
            probe.is_err()
        } else {
            false
        };
        return Ok(ArchiveInfo {
            format: "7-Zip (.7z)".into(),
            encrypted,
            archive_size,
            total_uncompressed: checked_entries_total_size(&entries)?,
            entries,
        });
    }

    // 5. TAR.GZ / TGZ или одиночный GZ (поддержка multi-member GZIP!)
    let lower = path.to_string_lossy().to_lowercase();
    if (nread >= 2 && head[0] == 0x1F && head[1] == 0x8B) || lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let is_tar_gz = is_tar_gz_file(path);
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut gz = MultiGzDecoder::new(CancelReader(file));
        if !is_tar_gz {
            let uncomp = copy_with_cancel(&mut gz, &mut io::sink())?;
            return Ok(ArchiveInfo {
                format: "GZIP".into(),
                encrypted: false,
                archive_size,
                total_uncompressed: uncomp,
                entries: vec![ArchiveEntry {
                    path: plain_gz_output_name(path),
                    is_dir: false,
                    size: uncomp,
                    compressed_size: Some(archive_size),
                    mtime: 0,
                    crc32: 0,
                    uses_aes_mac: false,
                }],
            });
        }
        return list_tar(gz, "TAR.GZ", archive_size);
    }

    // 6. TAR
    if lower.ends_with(".tar") {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        return list_tar(file, "TAR", archive_size);
    }

    Err("Неподдерживаемый формат архива (поддерживаются .nsc, .zip, .7z, .tar, .tar.gz)".into())
}

/// Извлекает архив (`.nsc` NSCA/NS11, `.zip`, `.7z`, `.tar`, `.tar.gz`) в `dest_dir`.
/// Проверяет CRC32 каждого файла в NSCA и защищает от path-traversal (`..`).
fn list_tar(reader: impl Read, format: &str, archive_size: u64) -> Result<ArchiveInfo, String> {
    let mut tar = tar::Archive::new(CancelReader(reader));
    let mut entries = Vec::new();
    let mut total_uncompressed = 0u64;
    for entry in tar.entries().map_err(|e| format!("Ошибка чтения {}: {}", format, e))? {
        check_cancelled()?;
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path().map_err(|e| e.to_string())?.to_string_lossy().into_owned();
        let size = entry.size();
        total_uncompressed = total_uncompressed
            .checked_add(size).ok_or("Переполнение суммарного размера файлов в TAR")?;
        entries.push(ArchiveEntry {
            path,
            is_dir: entry.header().entry_type().is_dir(),
            size,
            compressed_size: None,
            mtime: entry.header().mtime().unwrap_or(0),
            crc32: 0,
            uses_aes_mac: false,
        });
    }
    Ok(ArchiveInfo {
        format: format.into(),
        encrypted: false,
        archive_size,
        total_uncompressed,
        entries,
    })
}

struct NscaFile<'a> {
    // Закрываем дескриптор до очистки временного пути при ошибке.
    writer: BufWriter<File>,
    staged: StagedExtraction,
    entry: &'a ArchiveEntry,
    hasher: Crc32,
    remaining: u64,
}

impl<'a> NscaFile<'a> {
    fn new(entry: &'a ArchiveEntry, extraction: &Extraction<'_>) -> Result<Self, String> {
        let (file, staged) = extraction.begin_file(&entry.path)?;
        Ok(Self {
            writer: BufWriter::with_capacity(STREAM_BUF_SIZE, file),
            staged,
            entry,
            hasher: Crc32::new(),
            remaining: entry.size,
        })
    }

    fn append(&mut self, mut data: &[u8]) -> Result<(), String> {
        self.remaining = self.remaining.checked_sub(data.len() as u64)
            .ok_or_else(|| format!("Лишние данные для файла {}", self.entry.path))?;
        copy_with_cancel(&mut data, self)
            .map_err(|e| format!("Ошибка записи {}: {}", self.entry.path, e))?;
        Ok(())
    }

    fn finish(mut self) -> Result<StagedExtraction, String> {
        if self.remaining != 0 {
            return Err(format!("Неожиданный конец данных для файла {}", self.entry.path));
        }
        // Сохраняем порядок Drop writer, staged, в том числе при ошибке CRC или flush.
        check_nsca_crc(self.entry, self.hasher.finalize())?;
        self.writer.flush().map_err(|e| e.to_string())?;
        apply_mtime(self.writer.get_ref(), self.entry.mtime);
        drop(self.writer);
        Ok(self.staged)
    }
}

impl Write for NscaFile<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.writer.write(bytes)?;
        self.hasher.update(&bytes[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

fn extract_legacy_nsca(
    path: &Path,
    password: Option<&str>,
    extraction: &mut Extraction<'_>,
    filters: &[String],
    on_progress: impl Fn(usize, usize, usize, usize) + Sync,
) -> Result<(usize, u64), String> {
    let raw = read_archive_to_end(path)?;
    let (entries, data_comp, _) = parse_nsca_parts(&raw, password)?;
    let mut selection = ExtractionSelection::new(filters);
    let wanted: Vec<_> = entries.iter().map(|e| selection.includes(&e.path)).collect();
    selection.finish("NSCA")?;
    let solid = codec::decompress_bytes_with_progress(&data_comp, on_progress)?;
    let mut remaining = solid.as_slice();
    let mut files = 0;
    let mut bytes = 0;
    let mut staged_dirs: Vec<String> = Vec::new();
    let mut staged_files: Vec<StagedExtraction> = Vec::new();

    for (entry, want) in entries.iter().zip(wanted) {
        check_cancelled()?;
        if entry.is_dir {
            if want {
                staged_dirs.push(entry.path.clone());
            }
            continue;
        }

        let size = usize::try_from(entry.size)
            .map_err(|_| "Некорректный размер записи в архиве NSCA".to_string())?;
        if size > remaining.len() {
            return Err("Неожиданный конец solid-потока при извлечении".into());
        }
        let (mut file, rest) = remaining.split_at(size);
        remaining = rest;
        if want {
            check_nsca_crc(entry, crc32fast::hash(file))?;
            let (staged, copied) = extraction.stage_reader(&entry.path, &mut file, Some(entry.mtime))?;
            staged_files.push(staged);
            bytes += copied;
            files += 1;
        }
    }
    if !remaining.is_empty() {
        return Err("Лишние байты в потоке данных NSCA".into());
    }
    extraction.commit_batch(staged_dirs, staged_files)?;
    Ok((files, bytes))
}

fn run_extraction_with_cleanup<T>(
    archive_path: &Path,
    dest_dir: &Path,
    op: impl FnOnce(&mut Extraction<'_>) -> Result<T, String>,
) -> Result<T, String> {
    check_cancelled()?;
    let mut extraction = Extraction::new(archive_path, dest_dir)?;
    match op(&mut extraction) {
        Ok(val) => Ok(val),
        Err(err) => {
            let cleanup_errs = extraction.cleanup_created_dest_dirs();
            Err(append_rollback_errors(err, cleanup_errs))
        }
    }
}

pub fn extract_any_archive<F>(
    path: &Path,
    dest_dir: &Path,
    password: Option<&str>,
    on_progress: F,
) -> Result<(usize, u64), String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    run_extraction_with_cleanup(path, dest_dir, |extraction| {
    let mut head = [0u8; 8];
    let (mut f, _) = open_archive_stream(path)?;
    let archive_size = f.total_len();
    let nread = f.read(&mut head).map_err(|e| e.to_string())?;

    // 1. NSCA (наш многофайловый контейнер — потоковый Chunked или классический)
    if nread >= 5 && &head[0..4] == ARCHIVE_MAGIC {
        let flags = checked_nsca_flags(head[4])?;
        let encrypted = (flags & FLAG_ENCRYPTED) != 0;
        let chunked = (flags & FLAG_CHUNKED) != 0;
        let has_recovery = (flags & FLAG_RECOVERY) != 0;

        if chunked {
            let archive = ChunkedNsca::read(&mut f, archive_size, encrypted, has_recovery, password).map_err(|e| {
                if has_valid_append_journal(path) {
                    format!("{} (обнаружен журнал прерванной дозаписи — выполните 'nscomp r {}' для отката)", e, path.display())
                } else {
                    e
                }
            })?;
            let entries = &archive.entries;
            let total_uncomp = checked_entries_total_size(entries)?.min(usize::MAX as u64) as usize;
            let mut reader = BufReader::with_capacity(STREAM_BUF_SIZE, f);

            let mut entry_idx = 0usize;
            let mut extracted_files = 0usize;
            let mut extracted_bytes = 0u64;
            let mut cur_file: Option<NscaFile<'_>> = None;
            let mut staged_dirs: Vec<String> = Vec::new();
            let mut staged_files: Vec<StagedExtraction> = Vec::new();
            let advance_trivial = |entry_idx: &mut usize,
                                   extracted_files: &mut usize,
                                   staged_dirs: &mut Vec<String>,
                                   staged_files: &mut Vec<StagedExtraction>,
                                   extraction: &Extraction<'_>|
             -> Result<(), String> {
                while let Some(entry) = entries.get(*entry_idx) {
                    if entry.is_dir {
                        staged_dirs.push(entry.path.clone());
                    } else if entry.size == 0 {
                        check_nsca_crc(entry, 0)?;
                        let (staged, _) =
                            extraction.stage_reader(&entry.path, &mut io::empty(), Some(entry.mtime))?;
                        staged_files.push(staged);
                        *extracted_files += 1;
                    } else {
                        break;
                    }
                    *entry_idx += 1;
                }
                Ok(())
            };

            let mut done_bytes = 0usize;
            for c_idx in 0..archive.chunk_count {
                if codec::is_cancelled() {
                    drop(cur_file.take());
                    return Err("Операция отменена пользователем".into());
                }
                let cbuf = read_bounded_chunk(&mut reader, archive.toc_offset, c_idx)?;
                let comp = archive.decode_chunk(cbuf, c_idx)?;

                let base_done = done_bytes;
                let solid = codec::decompress_bytes_with_progress(&comp, |db, tb, dbytes, _| {
                    let cur = base_done.saturating_add(dbytes).min(total_uncomp);
                    on_progress(db, tb, cur, total_uncomp.max(1));
                })?;
                done_bytes = base_done.saturating_add(solid.len()).min(total_uncomp);

                let mut off = 0usize;
                while off < solid.len() {
                    let mut file = match cur_file.take() {
                        Some(file) => file,
                        None => {
                            advance_trivial(
                                &mut entry_idx,
                                &mut extracted_files,
                                &mut staged_dirs,
                                &mut staged_files,
                                &extraction,
                            )?;
                            let entry = entries.get(entry_idx)
                                .ok_or_else(|| "Лишние данные в solid-потоке NSCA".to_string())?;
                            entry_idx += 1;
                            NscaFile::new(entry, &extraction)?
                        }
                    };
                    let take = file.remaining.min((solid.len() - off) as u64) as usize;
                    file.append(&solid[off..off + take])?;
                    off += take;
                    extracted_bytes += take as u64;
                    if file.remaining == 0 {
                        staged_files.push(file.finish()?);
                        extracted_files += 1;
                    } else {
                        cur_file = Some(file);
                    }
                }
            }

            ensure_chunks_end(&mut reader, archive.toc_offset)?;
            if cur_file.take().is_some() {
                return Err("Неожиданный конец solid-потока при извлечении".into());
            }
            advance_trivial(
                &mut entry_idx,
                &mut extracted_files,
                &mut staged_dirs,
                &mut staged_files,
                &extraction,
            )?;
            if entry_idx < entries.len() {
                return Err("Неожиданный конец solid-потока при извлечении".into());
            }
            extraction.commit_batch(staged_dirs, staged_files)?;

            on_progress(1, 1, total_uncomp, total_uncomp.max(1));
            return Ok((extracted_files, extracted_bytes));
        }

        return extract_legacy_nsca(path, password, extraction, &[], on_progress);
    }

    extract_standard_archive(path, &head[..nread], password, extraction, &[], on_progress)
    })
}

fn normalize_filter_path(s: &str) -> String {
    let mut p = s.replace('\\', "/");
    p = p.trim_matches('/').to_string();
    while let Some(rest) = p.strip_prefix("./") {
        p = rest.trim_start_matches('/').to_string();
    }
    p
}

fn entry_matches_filter(ep: &str, f: &str) -> bool {
    f == "."
        || ep == f
        || (ep.len() > f.len() && ep.starts_with(f) && ep.as_bytes()[f.len()] == b'/')
}

fn mark_matching_filters(entry_path: &str, filters: &[String], matched: &mut [bool]) -> bool {
    if filters.is_empty() {
        return true;
    }
    let ep = normalize_filter_path(entry_path);
    let mut hit = false;
    for (i, f) in filters.iter().enumerate() {
        if entry_matches_filter(&ep, f) {
            matched[i] = true;
            hit = true;
        }
    }
    hit
}

fn ensure_all_filters_matched(filters: &[String], matched: &[bool], archive_label: &str) -> Result<(), String> {
    if let Some(miss_idx) = matched.iter().position(|&m| !m) {
        return Err(format!(
            "Указанный путь '{}' не найден в архиве {}",
            filters[miss_idx], archive_label
        ));
    }
    Ok(())
}

struct ExtractionSelection<'a> {
    filters: &'a [String],
    matched: Vec<bool>,
}

impl<'a> ExtractionSelection<'a> {
    fn new(filters: &'a [String]) -> Self {
        Self { filters, matched: vec![false; filters.len()] }
    }

    fn includes(&mut self, name: &str) -> bool {
        self.filters.is_empty() || mark_matching_filters(name, self.filters, &mut self.matched)
    }

    fn finish(&self, format: &str) -> Result<(), String> {
        ensure_all_filters_matched(self.filters, &self.matched, format)
    }
}

fn map_sevenz_error(ctx: &str, err: sevenz_rust2::Error) -> String {
    match err {
        sevenz_rust2::Error::PasswordRequired | sevenz_rust2::Error::MaybeBadPassword(_) => {
            "PASSWORD_REQUIRED".into()
        }
        sevenz_rust2::Error::Other(msg) => msg.to_string(),
        other => {
            let message = other.to_string();
            let lower = message.to_lowercase();
            if lower.contains("passwordrequired") || lower.contains("wrong password") {
                "PASSWORD_REQUIRED".into()
            } else {
                format!("{}: {}", ctx, message)
            }
        }
    }
}

fn open_zip_entry<'a>(
    zip: &'a mut zip::ZipArchive<File>,
    index: usize,
    password: Option<&str>,
) -> Result<zip::read::ZipFile<'a, File>, String> {
    use zip::result::ZipError;

    if let Some(password) = password.filter(|p| !p.is_empty()) {
        return zip.by_index_decrypt(index, password.as_bytes())
            .map_err(|e| format!("Ошибка пароля ZIP: {}", e));
    }
    zip.by_index(index).map_err(|e| match e {
        ZipError::UnsupportedArchive(ZipError::PASSWORD_REQUIRED) => "PASSWORD_REQUIRED".into(),
        _ => format!("Ошибка ZIP: {}", e),
    })
}

fn open_sevenz(path: &Path, password: Option<&str>) -> Result<sevenz_rust2::ArchiveReader<CancelReader<File>>, String> {
    let password = match password.filter(|p| !p.is_empty()) {
        Some(p) => sevenz_rust2::Password::from(p),
        None => sevenz_rust2::Password::empty(),
    };
    let file = open_input_file(path).map_err(|e| e.to_string())?;
    let reader = sevenz_rust2::ArchiveReader::new(CancelReader(file), password);
    check_cancelled()?;
    reader.map_err(|e| map_sevenz_error("Ошибка открытия 7Z", e))
}

fn is_tar_regular_file(kind: tar::EntryType) -> bool {
    kind.is_file() || kind == tar::EntryType::GNUSparse
}

fn extract_tar<R: Read>(
    reader: R,
    compressed: bool,
    extraction: &mut Extraction<'_>,
    selection: &mut ExtractionSelection<'_>,
) -> Result<(usize, u64), String> {
    let format = if compressed { "TAR.GZ" } else { "TAR" };
    let mut tar = tar::Archive::new(CancelReader(reader));
    let mut staged_dirs = Vec::new();
    let mut staged_files = Vec::new();
    let mut files = 0;
    let mut bytes = 0;
    for entry in tar.entries().map_err(|e| format!("Ошибка {}: {}", format, e))? {
        check_cancelled()?;
        let mut entry = entry.map_err(|e| e.to_string())?;
        let name = entry.path().map_err(|e| e.to_string())?.to_string_lossy().into_owned();
        if !selection.includes(&name) {
            copy_with_cancel(&mut entry, &mut io::sink())?;
            continue;
        }
        let kind = entry.header().entry_type();
        if kind.is_symlink() || kind.is_hard_link() {
            return Err(format!("Небезопасная ссылка (symlink/hardlink) в {} архиве", format));
        }
        if kind.is_dir() {
            if !is_curdir_only(&name) {
                staged_dirs.push(name);
            }
        } else if is_tar_regular_file(kind) {
            let (staged, copied) = extraction.stage_reader(&name, &mut entry, None)?;
            staged_files.push(staged);
            bytes += copied;
            files += 1;
        } else {
            return Err(format!(
                "Неподдерживаемый тип записи в {} ({:?}): {}",
                format, kind, name
            ));
        }
    }

    selection.finish(format)?;
    if compressed {
        verify_gzip_tail(&mut tar.into_inner())?;
    }
    extraction.commit_batch(staged_dirs, staged_files)?;
    Ok((files, bytes))
}

fn extract_standard_archive(
    path: &Path,
    head: &[u8],
    password: Option<&str>,
    extraction: &mut Extraction<'_>,
    filters: &[String],
    on_progress: impl Fn(usize, usize, usize, usize) + Sync,
) -> Result<(usize, u64), String> {
    let mut selection = ExtractionSelection::new(filters);

    if head.starts_with(codec::MAGIC) || head.starts_with(codec::MAGIC_V11) {
        let name = ns12_output_name(path);
        selection.includes(&name);
        selection.finish("NS12")?;
        let raw = read_archive_to_end(path)?;
        let decoded = codec::decompress_bytes_with_progress(&raw, on_progress)?;
        return Ok((1, extraction.write_file(&name, &mut decoded.as_slice(), None)?));
    }

    if is_zip_magic(head, head.len()) {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("Ошибка ZIP: {}", e))?;
        let total = zip.len();
        let wanted_indices: Option<Vec<usize>> = if !filters.is_empty() {
            let mut wanted = Vec::new();
            for i in 0..total {
                check_cancelled()?;
                let name = zip.name_for_index(i)
                    .ok_or_else(|| format!("Запись ZIP {} отсутствует", i))?
                    .map_err(|e| format!("Ошибка имени записи ZIP: {}", e))?;
                if selection.includes(&name) {
                    wanted.push(i);
                }
            }
            // Проверяем все запрошенные фильтры ДО записи каких-либо файлов на диск!
            selection.finish("ZIP")?;
            Some(wanted)
        } else {
            None
        };
        let mut staged_dirs = Vec::new();
        let mut staged_files = Vec::new();
        let mut files = 0;
        let mut bytes = 0;
        let iter_indices: Vec<usize> = wanted_indices.unwrap_or_else(|| (0..total).collect());
        let iter_total = iter_indices.len().max(1);
        for (step, i) in iter_indices.into_iter().enumerate() {
            check_cancelled()?;
            let mut entry = open_zip_entry(&mut zip, i, password)?;
            let name = entry.name().map_err(|e| format!("Ошибка имени записи ZIP: {}", e))?.into_owned();
            if entry.is_dir() {
                staged_dirs.push(name);
            } else {
                let (staged, copied) = extraction.stage_reader(&name, &mut entry, None)?;
                staged_files.push(staged);
                bytes += copied;
                files += 1;
            }
            on_progress(step + 1, iter_total, step + 1, iter_total);
        }
        extraction.commit_batch(staged_dirs, staged_files)?;
        return Ok((files, bytes));
    }

    if head.starts_with(b"7z\xBC\xAF\x27\x1C") {
        let mut archive = open_sevenz(path, password)?;
        let mut staged_dirs = Vec::new();
        let mut staged_files = Vec::new();
        let mut files = 0;
        let mut bytes = 0;
        on_progress(0, 1, 0, 1);
        archive.for_each_entries(|entry, reader| {
            check_cancelled().map_err(|e| sevenz_rust2::Error::Other(e.into()))?;
            if entry.is_anti_item {
                return Ok(true);
            }
            let result = if !selection.includes(entry.name()) {
                // Пропущенную запись solid-архива нужно дочитать до следующей.
                copy_with_cancel(reader, &mut io::sink()).map(|_| ())
            } else if entry.is_directory() {
                staged_dirs.push(entry.name().to_string());
                Ok(())
            } else {
                extraction.stage_reader(entry.name(), reader, None).map(|(staged, copied)| {
                    staged_files.push(staged);
                    files += 1;
                    bytes += copied;
                })
            };
            result.map_err(|e| sevenz_rust2::Error::Other(e.into()))?;
            Ok(true)
        })
        .map_err(|e| map_sevenz_error("Ошибка распаковки 7Z", e))?;
        selection.finish("7Z")?;
        extraction.commit_batch(staged_dirs, staged_files)?;
        on_progress(1, 1, 1, 1);
        return Ok((files, bytes));
    }

    let lower = path.to_string_lossy().to_lowercase();
    let result = if head.starts_with(&[0x1F, 0x8B]) || lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut gzip = MultiGzDecoder::new(CancelReader(file));
        if is_tar_gz_file(path) {
            extract_tar(gzip, true, extraction, &mut selection)?
        } else {
            let name = plain_gz_output_name(path);
            selection.includes(&name);
            selection.finish("GZIP")?;
            (1, extraction.write_file(&name, &mut gzip, None)?)
        }
    } else if lower.ends_with(".tar") {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        extract_tar(file, false, extraction, &mut selection)?
    } else {
        return Err("Неподдерживаемый формат архива".into());
    };
    on_progress(1, 1, 1, 1);
    Ok(result)
}

/// Выборочное извлечение конкретных файлов/папок из архива.
/// Для незашифрованного NSCA Chunked пропускает ненужные чанки через seek по заголовку NS12.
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
    if selected_paths.is_empty() {
        return extract_any_archive(path, dest_dir, password, on_progress);
    }
    let mut filters: Vec<String> = Vec::with_capacity(selected_paths.len());
    for raw in selected_paths {
        let norm = normalize_filter_path(raw);
        if norm.is_empty() {
            return Err("Пустой путь в фильтре выборочного извлечения".into());
        }
        filters.push(norm);
    }

    run_extraction_with_cleanup(path, dest_dir, |extraction| {
    let mut head = [0u8; 8];
    let (mut f, _) = open_archive_stream(path)?;
    let archive_size = f.total_len();
    let nread = f.read(&mut head).map_err(|e| e.to_string())?;

    // 1. NSCA (Chunked с быстрым seek по чанкам + legacy)
    if nread >= 5 && &head[0..4] == ARCHIVE_MAGIC {
        let flags = checked_nsca_flags(head[4])?;
        if (flags & FLAG_CHUNKED) != 0 {
            let encrypted = (flags & FLAG_ENCRYPTED) != 0;
            let has_recovery = (flags & FLAG_RECOVERY) != 0;
            let archive = ChunkedNsca::read(&mut f, archive_size, encrypted, has_recovery, password)?;
            let entries = &archive.entries;

            let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(entries.len());
            let mut wanted_indices: Vec<usize> = Vec::new();
            let mut solid_cursor = 0u64;
            let mut extracted_files = 0usize;
            let mut extracted_bytes = 0u64;
            let mut matched_filters = vec![false; filters.len()];
            let mut max_wanted_end = 0u64;
            let mut wanted_total_bytes = 0u64;

            // Сначала сверяем все запрошенные пути с оглавлением, чтобы не было частичного извлечения
            let mut wanted_flags = vec![false; entries.len()];
            for (idx, e) in entries.iter().enumerate() {
                if mark_matching_filters(&e.path, &filters, &mut matched_filters) {
                    wanted_flags[idx] = true;
                }
            }
            ensure_all_filters_matched(&filters, &matched_filters, "NSCA")?;

            let mut staged_dirs: Vec<String> = Vec::new();
            let mut staged_files: Vec<StagedExtraction> = Vec::new();
            for (idx, e) in entries.iter().enumerate() {
                let want = wanted_flags[idx];
                if e.is_dir {
                    ranges.push((solid_cursor, solid_cursor));
                    if want {
                        staged_dirs.push(e.path.clone());
                    }
                } else if e.size == 0 {
                    ranges.push((solid_cursor, solid_cursor));
                    if want {
                        check_nsca_crc(e, 0)?;
                        let (staged, _) = extraction.stage_reader(&e.path, &mut io::empty(), Some(e.mtime))?;
                        staged_files.push(staged);
                        extracted_files += 1;
                    }
                } else {
                    let start = solid_cursor;
                    let end = solid_cursor
                        .checked_add(e.size)
                        .ok_or_else(|| "Переполнение смещения в оглавлении NSCA".to_string())?;
                    ranges.push((start, end));
                    solid_cursor = end;
                    if want {
                        wanted_indices.push(idx);
                        wanted_total_bytes = wanted_total_bytes
                            .checked_add(e.size)
                            .ok_or_else(|| "Переполнение размера выборки NSCA".to_string())?;
                        if end > max_wanted_end {
                            max_wanted_end = end;
                        }
                    }
                }
            }

            if wanted_indices.is_empty() {
                extraction.commit_batch(staged_dirs, staged_files)?;
                on_progress(1, 1, 1, 1);
                return Ok((extracted_files, 0));
            }

            let mut reader = BufReader::with_capacity(STREAM_BUF_SIZE, f);
            let mut chunk_solid_off = 0u64;
            let mut chunks_read = 0;
            let mut active_file: Option<(usize, NscaFile<'_>)> = None;
            let expected_nonempty_files = wanted_indices.len();
            let mut extracted_nonempty_files = 0usize;
            let total_prog = wanted_total_bytes.min(usize::MAX as u64).max(1) as usize;

            for c_idx in 0..archive.chunk_count {
                if chunk_solid_off >= max_wanted_end {
                    break;
                }
                if codec::is_cancelled() {
                    drop(active_file.take());
                    return Err("Операция отменена пользователем".into());
                }
                let clen = read_chunk_len(&mut reader, archive.toc_offset, c_idx)?;
                chunks_read += 1;

                // Для незашифрованного чанка можно пропустить декодирование по заголовку NS12.
                if !encrypted && clen >= codec::STREAM_HEADER_LEN {
                    let mut hdr = [0u8; codec::STREAM_HEADER_LEN];
                    reader.read_exact(&mut hdr)
                        .map_err(|_| "Неожиданный конец заголовка чанка NSCA")?;
                    let (chunk_orig, _) = codec::read_stream_header(&hdr)?;
                    let chunk_end = chunk_solid_off.checked_add(chunk_orig as u64)
                        .filter(|&end| end <= solid_cursor)
                        .ok_or("Некорректный распакованный размер чанка NSCA")?;
                    let needed = wanted_indices
                        .iter()
                        .any(|&idx| ranges[idx].0 < chunk_end && ranges[idx].1 > chunk_solid_off);
                    if !needed {
                        reader.seek_relative((clen - hdr.len()) as i64)
                            .map_err(|e| format!("Ошибка seek по чанку NSCA: {}", e))?;
                        chunk_solid_off = chunk_end;
                        continue;
                    }
                    reader.seek_relative(-(hdr.len() as i64)).map_err(|e| e.to_string())?;
                }
                let comp = archive.decode_chunk(read_nsca_bytes(&mut reader, clen)?, c_idx)?;

                let solid = codec::decompress_bytes_with_progress(&comp, |db, tb, _, _| {
                    let cur = (extracted_bytes as usize).min(total_prog);
                    on_progress(db, tb, cur, total_prog);
                })?;
                let chunk_end = chunk_solid_off
                    .checked_add(solid.len() as u64)
                    .filter(|&end| end <= solid_cursor)
                    .ok_or("Некорректный распакованный размер чанка NSCA")?;

                for &idx in &wanted_indices {
                    let (f_start, f_end) = ranges[idx];
                    if f_end <= chunk_solid_off || f_start >= chunk_end {
                        continue;
                    }
                    let s_from = f_start.saturating_sub(chunk_solid_off) as usize;
                    let s_to = (f_end.min(chunk_end) - chunk_solid_off) as usize;
                    let slice = &solid[s_from..s_to];
                    let e = &entries[idx];

                    let mut file = match active_file.take() {
                        Some((active_idx, file)) if active_idx == idx => file,
                        Some(_) => return Err("Внутренняя ошибка порядка файлов при выборочном извлечении".into()),
                        None => NscaFile::new(e, &extraction)?,
                    };
                    file.append(slice)?;
                    extracted_bytes += slice.len() as u64;
                    if f_end <= chunk_end {
                        staged_files.push(file.finish()?);
                        extracted_files += 1;
                        extracted_nonempty_files += 1;
                    } else {
                        active_file = Some((idx, file));
                    }
                }

                chunk_solid_off = chunk_end;
                on_progress(1, 1, (extracted_bytes as usize).min(total_prog), total_prog);
            }

            if chunks_read == archive.chunk_count {
                ensure_chunks_end(&mut reader, archive.toc_offset)?;
                if chunk_solid_off != solid_cursor {
                    return Err("Неожиданный конец solid-потока при выборочном извлечении".into());
                }
            }
            if active_file.take().is_some() {
                return Err("Неожиданный конец solid-потока при выборочном извлечении".into());
            }
            if extracted_nonempty_files != expected_nonempty_files {
                return Err(format!(
                    "Неполные данные в архиве NSCA при выборочном извлечении: получено {} из {} файлов",
                    extracted_nonempty_files, expected_nonempty_files
                ));
            }
            extraction.commit_batch(staged_dirs, staged_files)?;
            on_progress(1, 1, total_prog, total_prog);
            return Ok((extracted_files, extracted_bytes));
        }

        return extract_legacy_nsca(path, password, extraction, &filters, on_progress);
    }

    extract_standard_archive(path, &head[..nread], password, extraction, &filters, on_progress)
    })
}

/// Проверяет целостность архива (распаковка всех блоков и сверка CRC32 каждого файла в памяти без записи на диск).
fn verify_chunked_nsca_stream<R, F>(
    mut f: R,
    archive_size: u64,
    encrypted: bool,
    has_recovery: bool,
    password: Option<&str>,
    on_progress: F,
) -> Result<(usize, u64), String>
where
    R: Read + Seek,
    F: Fn(usize, usize, usize, usize) + Sync,
{
    let archive = ChunkedNsca::read(&mut f, archive_size, encrypted, has_recovery, password)?;
    let entries = &archive.entries;
    let total_uncomp = checked_entries_total_size(entries)?.min(usize::MAX as u64) as usize;
    let mut reader = BufReader::with_capacity(STREAM_BUF_SIZE, f);

    let mut entry_idx = 0usize;
    let mut cur_rem = 0u64;
    let mut cur_hasher = Crc32::new();
    let mut cur_expected_crc = 0u32;
    let mut cur_path = String::new();
    let mut verified_files = 0usize;
    let mut verified_bytes = 0u64;
    let mut done_so_far = 0usize;

    let advance_dirs_and_empty =
        |entry_idx: &mut usize, verified_files: &mut usize| -> Result<(), String> {
            while *entry_idx < entries.len() {
                let e = &entries[*entry_idx];
                if e.is_dir {
                    *entry_idx += 1;
                } else if e.size == 0 {
                    if e.crc32 != 0 {
                        return Err(format!(
                            "Ошибка CRC32 для {}: ожидалось {:08X}, получено 00000000",
                            e.path, e.crc32
                        ));
                    }
                    *verified_files += 1;
                    *entry_idx += 1;
                } else {
                    break;
                }
            }
            Ok(())
        };

    advance_dirs_and_empty(&mut entry_idx, &mut verified_files)?;

    for cidx in 0..archive.chunk_count {
        if codec::is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        let cbuf = read_bounded_chunk(&mut reader, archive.toc_offset, cidx)?;
        let comp = archive.decode_chunk(cbuf, cidx)?;

        let base_done = done_so_far;
        let plain = codec::decompress_bytes_with_progress(&comp, |db, tb, dbytes, _| {
            let cur = base_done.saturating_add(dbytes).min(total_uncomp);
            on_progress(db, tb, cur, total_uncomp.max(1));
        })?;
        done_so_far = base_done.saturating_add(plain.len()).min(total_uncomp);

        let mut off = 0usize;
        while off < plain.len() {
            if cur_rem == 0 {
                advance_dirs_and_empty(&mut entry_idx, &mut verified_files)?;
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
            let take = cur_rem.min((plain.len() - off) as u64) as usize;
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
    ensure_chunks_end(&mut reader, archive.toc_offset)?;
    advance_dirs_and_empty(&mut entry_idx, &mut verified_files)?;
    if cur_rem != 0 || entry_idx != entries.len() {
        return Err("Неожиданный конец архива NSCA при проверке".into());
    }
    on_progress(1, 1, total_uncomp, total_uncomp.max(1));
    Ok((verified_files, verified_bytes))
}

pub fn test_any_archive<F>(
    path: &Path,
    password: Option<&str>,
    on_progress: F,
) -> Result<(usize, u64), String>
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    check_cancelled()?;
    let mut head = [0u8; 8];
    let (mut f, _) = open_archive_stream(path)?;
    let archive_size = f.total_len();
    let nread = f.read(&mut head).map_err(|e| e.to_string())?;

    // 1. NSCA (Chunked или классический)
    if nread >= 5 && &head[0..4] == ARCHIVE_MAGIC {
        let flags = checked_nsca_flags(head[4])?;
        let encrypted = (flags & FLAG_ENCRYPTED) != 0;
        let chunked = (flags & FLAG_CHUNKED) != 0;
        let has_recovery = (flags & FLAG_RECOVERY) != 0;

        if chunked {
            return verify_chunked_nsca_stream(f, archive_size, encrypted, has_recovery, password, on_progress);
        }

        // Классический (одночанковый) NSCA
        let raw = read_archive_to_end(path)?;
        let (entries, data_comp, _) = parse_nsca_parts(&raw, password)?;
        let solid = codec::decompress_bytes_with_progress(&data_comp, on_progress)?;
        let mut off = 0usize;
        let mut verified_files = 0usize;
        let mut verified_bytes = 0u64;
        for e in &entries {
            if e.is_dir {
                continue;
            }
            let sz = usize::try_from(e.size)
                .map_err(|_| format!("Некорректный размер записи для {}", e.path))?;
            let end_off = off
                .checked_add(sz)
                .ok_or_else(|| format!("Повреждён поток данных для {}", e.path))?;
            if end_off > solid.len() {
                return Err(format!("Повреждён поток данных для {}", e.path));
            }
            let mut h = Crc32::new();
            h.update(&solid[off..end_off]);
            let calc = h.finalize();
            if calc != e.crc32 {
                return Err(format!(
                    "Ошибка CRC32 для {}: ожидалось {:08X}, получено {:08X}",
                    e.path, e.crc32, calc
                ));
            }
            off = end_off;
            verified_files += 1;
            verified_bytes += e.size;
        }
        if off != solid.len() {
            return Err("Лишние байты в потоке данных NSCA".into());
        }
        return Ok((verified_files, verified_bytes));
    }

    // 2. Сырой одиночный поток NS12 / NS11
    if nread >= 4 && (&head[0..4] == codec::MAGIC || &head[0..4] == codec::MAGIC_V11) {
        let raw = read_archive_to_end(path)?;
        let plain = codec::decompress_bytes_with_progress(&raw, on_progress)?;
        return Ok((1, plain.len() as u64));
    }

    // 3. ZIP (включая пустые ZIP PK\x05\x06)
    if is_zip_magic(&head, nread) {
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("Ошибка ZIP: {}", e))?;
        let total = archive.len();
        let mut verified_files = 0;
        let mut verified_bytes = 0;
        for i in 0..total {
            check_cancelled()?;
            let mut entry = open_zip_entry(&mut archive, i, password)?;
            if !entry.is_dir() {
                let name = entry.name().map_err(|e| format!("Ошибка имени записи ZIP: {}", e))?.into_owned();
                verified_bytes += copy_with_cancel(&mut entry, &mut io::sink())
                    .map_err(|e| format!("Ошибка проверки ZIP {}: {}", name, e))?;
                verified_files += 1;
            }
            on_progress(i + 1, total, i + 1, total);
        }
        return Ok((verified_files, verified_bytes));
    }

    // 4. 7Z
    if nread >= 6 && &head[0..6] == b"7z\xBC\xAF\x27\x1C" {
        check_cancelled()?;
        let mut archive = open_sevenz(path, password)?;
        let mut verified_files = 0;
        let mut verified_bytes = 0;
        on_progress(0, 1, 0, 1);
        archive.for_each_entries(|entry, reader| {
            check_cancelled().map_err(|e| sevenz_rust2::Error::Other(e.into()))?;
            if !entry.is_directory() && !entry.is_anti_item {
                verified_bytes += copy_with_cancel(reader, &mut io::sink())
                    .map_err(|e| sevenz_rust2::Error::Other(e.into()))?;
                verified_files += 1;
            }
            Ok(true)
        })
        .map_err(|e| map_sevenz_error("Ошибка проверки 7Z", e))?;
        check_cancelled()?;
        on_progress(1, 1, 1, 1);
        return Ok((verified_files, verified_bytes));
    }

    // 5. TAR.GZ / TGZ или одиночный GZ (multi-member!)
    let lower = path.to_string_lossy().to_lowercase();
    if (nread >= 2 && head[0] == 0x1F && head[1] == 0x8B) || lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let is_tar_gz = is_tar_gz_file(path);
        let file = open_input_file(path).map_err(|e| e.to_string())?;
        let mut gz = MultiGzDecoder::new(CancelReader(file));
        if !is_tar_gz {
            let sz = copy_with_cancel(&mut gz, &mut io::sink())?;
            on_progress(1, 1, 1, 1);
            return Ok((1, sz));
        }
        let mut tar = tar::Archive::new(CancelReader(gz));
        let mut verified_files = 0usize;
        let mut verified_bytes = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка TAR.GZ: {}", e))? {
            if codec::is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            let mut entry = entry.map_err(|e| e.to_string())?;
            if !entry.header().entry_type().is_dir() {
                let sz = copy_with_cancel(&mut entry, &mut io::sink())?;
                verified_files += 1;
                verified_bytes += sz;
            }
        }
        verify_gzip_tail(&mut tar.into_inner())?;
        on_progress(1, 1, 1, 1);
        return Ok((verified_files, verified_bytes));
    }
    if lower.ends_with(".tar") {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let mut tar = tar::Archive::new(CancelReader(file));
        let mut verified_files = 0usize;
        let mut verified_bytes = 0u64;
        for entry in tar.entries().map_err(|e| format!("Ошибка TAR: {}", e))? {
            if codec::is_cancelled() {
                return Err("Операция отменена пользователем".into());
            }
            let mut entry = entry.map_err(|e| e.to_string())?;
            if !entry.header().entry_type().is_dir() {
                let sz = copy_with_cancel(&mut entry, &mut io::sink())?;
                verified_files += 1;
                verified_bytes += sz;
            }
        }
        on_progress(1, 1, 1, 1);
        return Ok((verified_files, verified_bytes));
    }

    Err("Проверка целостности не поддерживается для этого формата".into())
}

#[cfg(test)]
mod batch_rollback_tests {
    use super::*;
    use std::io::Write;

    fn make_temp_test_dir(tag: &str) -> PathBuf {
        static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "nscomp_batch_test_{}_{}_{}",
            tag,
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_chunked_nsca_rejects_unaccounted_bytes() {
        let root = make_temp_test_dir("section_boundaries");
        let source = root.join("sample.flac");
        let path = root.join("sample.nsc");
        let output = root.join("output");
        let progress = |_, _, _, _| {};
        fs::write(&source, b"sample data").unwrap();
        // Размер блока из публичного API округляется так же, как в RAW-кодеке.
        create_nsc_archive(&[source], &path, CompressMode::Auto, 0, None, progress).unwrap();
        let valid = fs::read(&path).unwrap();
        assert_eq!(list_any_archive(&path, None).unwrap().total_uncompressed, 11);
        assert_eq!(test_any_archive(&path, None, progress).unwrap(), (1, 11));

        let mut trailing = valid.clone();
        trailing.extend_from_slice(b"trailing text");
        fs::write(&path, trailing).unwrap();
        assert!(list_any_archive(&path, None).is_err());
        assert!(test_any_archive(&path, None, progress).is_err());
        assert!(extract_any_archive(&path, &output, None, progress).is_err());

        let toc = u64::from_le_bytes(valid[5..13].try_into().unwrap()) as usize;
        let mut gap = valid;
        gap.insert(toc, 0);
        gap[5..13].copy_from_slice(&((toc + 1) as u64).to_le_bytes());
        fs::write(&path, gap).unwrap();
        assert!(test_any_archive(&path, None, progress).is_err());
        assert!(extract_any_archive(&path, &output, None, progress).is_err());
        assert!(extract_selected_from_archive(&path, &output, None, &["sample.flac".into()], progress).is_err());
        assert!(!output.exists());

        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn test_toc_varint_and_section_end() {
        let mut valid = Vec::new();
        write_varint(&mut valid, u64::MAX);
        assert_eq!(read_varint(&valid, &mut 0).unwrap(), u64::MAX);
        *valid.last_mut().unwrap() = 2;
        assert!(read_varint(&valid, &mut 0).is_err());
        assert!(deserialize_toc(&[0]).unwrap().is_empty());
        assert!(deserialize_toc(&[0, 0]).is_err());
    }

    #[test]
    fn test_gzip_names_and_short_ns12_headers() {
        assert_eq!(plain_gz_output_name(Path::new("🧩.gZ")), "🧩");
        assert_eq!(plain_gz_output_name(Path::new(".gz")), ".gz.out");
        let root = make_temp_test_dir("short_header");
        let path = root.join("empty.nsc");
        let stream = codec::wrap_raw_stream(&[], 65_536);
        fs::write(&path, &stream).unwrap();
        assert_eq!(list_any_archive(&path, None).unwrap().total_uncompressed, 0);
        fs::write(&path, &stream[..stream.len() - 1]).unwrap();
        assert!(list_any_archive(&path, None).unwrap_err().contains("Обрезанный заголовок"));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn test_solid_minhash_groups_similar_files_without_changing_extraction() {
        let root = make_temp_test_dir("solid_minhash");
        let source = root.join("source");
        fs::create_dir(&source).unwrap();
        let mut similar = vec![b'a'; 20 * 1024];
        similar[32] = b'c';
        let files = [
            ("a.log", vec![b'd'; 32]),
            ("b.log", vec![b'e'; 32]),
            ("c.log", vec![b'f'; 32]),
            ("a.txt", vec![b'a'; 20 * 1024]),
            ("b.txt", vec![b'b'; 20 * 1024]),
            ("c.txt", similar),
            ("a.mp4", vec![b'a'; 32]),
            ("b.mp4", vec![b'b'; 32]),
            ("c.mp4", vec![b'a'; 32]),
            ("libdual-01234567.rlib", vec![b'a'; 32]),
            ("libdual-fedcba98.rlib", vec![b'b'; 32]),
            ("libother.rlib", vec![b'a'; 32]),
            ("a.dll", vec![b'a'; 32]),
            ("b.dll", vec![b'b'; 32]),
            ("c.dll", vec![b'a'; 32]),
        ];
        for (name, data) in &files {
            fs::write(source.join(name), data).unwrap();
        }

        let archive = root.join("archive.nsc");
        let progress = |_, _, _, _| {};
        create_nsc_archive(&[source], &archive, CompressMode::Fast, 64 * 1024, None, progress)
            .unwrap();
        let info = list_any_archive(&archive, None).unwrap();
        let paths: Vec<_> = info.entries.iter().map(|entry| entry.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "source",
                "source/libdual-01234567.rlib",
                "source/libdual-fedcba98.rlib",
                "source/libother.rlib",
                "source/a.dll",
                "source/b.dll",
                "source/c.dll",
                "source/a.log",
                "source/b.log",
                "source/c.log",
                "source/a.txt",
                "source/c.txt",
                "source/b.txt",
                "source/a.mp4",
                "source/b.mp4",
                "source/c.mp4",
            ]
        );

        let full = root.join("full");
        extract_any_archive(&archive, &full, None, progress).unwrap();
        for (name, data) in &files {
            assert_eq!(fs::read(full.join("source").join(name)).unwrap(), *data);
        }
        let selected = root.join("selected");
        extract_selected_from_archive(
            &archive,
            &selected,
            None,
            &["source/c.txt".into()],
            progress,
        )
        .unwrap();
        assert_eq!(fs::read(selected.join("source/c.txt")).unwrap(), files[5].1);
        assert_eq!(fs::read_dir(selected.join("source")).unwrap().count(), 1);
        let _ = fs::remove_dir_all(&root);
    }

    fn create_two_entry_zip(zip_path: &Path, name1: &str, data1: &[u8], name2: &str, data2: &[u8]) {
        let f = File::create(zip_path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zw.start_file(name1, opts).unwrap();
        zw.write_all(data1).unwrap();
        zw.start_file(name2, opts).unwrap();
        zw.write_all(data2).unwrap();
        zw.finish().unwrap();
    }

    #[test]
    fn test_zip_selective_parent_file_conflict_preserves_first_file() {
        let root = make_temp_test_dir("parent_file");
        let zip_path = root.join("sample.zip");
        let dest = root.join("out");
        fs::create_dir_all(&dest).unwrap();

        create_two_entry_zip(&zip_path, "first.txt", b"NEW_FIRST", "sub/second.txt", b"NEW_SECOND");

        // Существующий первый файл и обычный файл на месте родительского каталога "sub"
        let first_path = dest.join("first.txt");
        let blocker_path = dest.join("sub");
        fs::write(&first_path, b"OLD_FIRST").unwrap();
        fs::write(&blocker_path, b"BLOCKER_FILE").unwrap();

        let filters = vec!["first.txt".to_string(), "sub/second.txt".to_string()];
        let res = extract_selected_from_archive(&zip_path, &dest, None, &filters, |_, _, _, _| {});
        assert!(res.is_err(), "ожидалась ошибка при занятом родительском пути");
        assert_eq!(fs::read(&first_path).unwrap(), b"OLD_FIRST");
        assert_eq!(fs::read(&blocker_path).unwrap(), b"BLOCKER_FILE");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn test_zip_selective_locked_second_file_rolls_back_first_file() {
        use std::os::windows::fs::OpenOptionsExt;

        let root = make_temp_test_dir("locked_second");
        let zip_path = root.join("sample.zip");
        let dest = root.join("out");
        fs::create_dir_all(&dest).unwrap();

        create_two_entry_zip(&zip_path, "first.txt", b"NEW_FIRST", "nested/second.txt", b"NEW_SECOND");

        let first_path = dest.join("first.txt");
        let second_dir = dest.join("nested");
        let second_path = second_dir.join("second.txt");
        fs::create_dir_all(&second_dir).unwrap();
        fs::write(&first_path, b"OLD_FIRST").unwrap();
        fs::write(&second_path, b"OLD_SECOND").unwrap();

        // Открываем второй файл без FILE_SHARE_DELETE (только FILE_SHARE_READ = 1),
        // чтобы замена/переименование гарантированно завершились ошибкой на Windows.
        let _lock = fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&second_path)
            .unwrap();

        let filters = vec!["first.txt".to_string(), "nested/second.txt".to_string()];
        let res = extract_selected_from_archive(&zip_path, &dest, None, &filters, |_, _, _, _| {});
        assert!(res.is_err(), "ожидалась ошибка при заблокированном втором файле");

        // Первый файл должен быть полностью откатан к исходному содержимому!
        assert_eq!(fs::read(&first_path).unwrap(), b"OLD_FIRST");
        assert_eq!(fs::read(&second_path).unwrap(), b"OLD_SECOND");

        // Убеждаемся, что временные/резервные файлы не остались в папке назначения.
        let remaining: Vec<String> = fs::read_dir(&dest)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(remaining.len(), 2, "лишние файлы в dest: {:?}", remaining);

        drop(_lock);
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn test_rollback_failure_reports_backup_path() {
        use std::os::windows::fs::OpenOptionsExt;

        let root = make_temp_test_dir("rollback_fail");
        let dest = root.join("out");
        fs::create_dir_all(&dest).unwrap();

        let first_path = dest.join("first.txt");
        let bak_path = dest.join(".nscomp_tmp_backup_test");
        fs::write(&first_path, b"NEW_FIRST").unwrap();
        fs::write(&bak_path, b"OLD_FIRST").unwrap();

        // Имитируем сторонний процесс, открывший уже заменённый первый файл без FILE_SHARE_DELETE.
        let _lock = fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&first_path)
            .unwrap();

        let errs = rollback_batch_changes(
            vec![(first_path.clone(), PathBuf::from("first.txt"), Some(bak_path.clone()))],
            Vec::new(),
        );
        assert_eq!(errs.len(), 1, "ожидалась ошибка отката: {:?}", errs);
        let combined = append_rollback_errors("Ошибка записи second.txt".into(), errs);
        assert!(
            combined.contains("ошибки отката"),
            "сообщение должно явно указывать на сбой отката: {}",
            combined
        );
        assert!(
            combined.contains(&bak_path.display().to_string()),
            "сообщение должно указывать путь к резервной копии: {}",
            combined
        );
        assert_eq!(
            fs::read(&bak_path).unwrap(),
            b"OLD_FIRST",
            "резервная копия должна сохраниться на диске"
        );

        drop(_lock);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_zip_selective_readonly_file_replacement_cleans_backup() {
        let root = make_temp_test_dir("readonly_replace");
        let zip_path = root.join("sample.zip");
        let dest = root.join("out");
        fs::create_dir_all(&dest).unwrap();

        create_two_entry_zip(&zip_path, "ro.txt", b"NEW_RO", "other.txt", b"NEW_OTHER");

        let ro_path = dest.join("ro.txt");
        fs::write(&ro_path, b"OLD_RO").unwrap();
        let mut perms = fs::metadata(&ro_path).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&ro_path, perms).unwrap();

        let filters = vec!["ro.txt".to_string(), "other.txt".to_string()];
        let res = extract_selected_from_archive(&zip_path, &dest, None, &filters, |_, _, _, _| {});
        assert!(res.is_ok(), "замена read-only файла должна завершаться успешно: {:?}", res);
        assert_eq!(fs::read(&ro_path).unwrap(), b"NEW_RO");
        assert_eq!(fs::read(dest.join("other.txt")).unwrap(), b"NEW_OTHER");

        let remaining: Vec<String> = fs::read_dir(&dest)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            remaining.len(),
            2,
            "после замены read-only файла не должно оставаться резервных копий: {:?}",
            remaining
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn test_remove_backup_file_locked_readonly_preserves_hardlink_readonly() {
        use std::os::windows::fs::OpenOptionsExt;

        let root = make_temp_test_dir("ro_hardlink_locked");
        let bak_path = root.join(".nscomp_tmp_locked_ro");
        let link_path = root.join("external_hardlink.txt");
        fs::write(&bak_path, b"OLD_RO_DATA").unwrap();
        fs::hard_link(&bak_path, &link_path).unwrap();

        let mut perms = fs::metadata(&bak_path).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&bak_path, perms).unwrap();

        let _lock = fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&bak_path)
            .unwrap();

        let res = remove_backup_file(&bak_path);
        assert!(res.is_err(), "удаление заблокированной резервной копии должно вернуть ошибку");
        assert!(
            fs::metadata(&bak_path).unwrap().permissions().readonly(),
            "резервная копия должна сохранить атрибут «только чтение»"
        );
        assert!(
            fs::metadata(&link_path).unwrap().permissions().readonly(),
            "жёсткая ссылка должна сохранить атрибут «только чтение»"
        );

        drop(_lock);
        let mut clear = fs::metadata(&link_path).unwrap().permissions();
        clear.set_readonly(false);
        let _ = fs::set_permissions(&link_path, clear);
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn test_remove_backup_file_unlocked_readonly_preserves_hardlink_readonly() {
        let root = make_temp_test_dir("ro_hardlink_unlocked");
        let bak_path = root.join(".nscomp_tmp_unlocked_ro");
        let link_path = root.join("external_hardlink.txt");
        fs::write(&bak_path, b"OLD_RO_DATA").unwrap();
        fs::hard_link(&bak_path, &link_path).unwrap();

        let mut perms = fs::metadata(&bak_path).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(&bak_path, perms).unwrap();

        let res = remove_backup_file(&bak_path);
        assert!(res.is_ok(), "удаление незаблокированной read-only копии должно пройти успешно: {:?}", res);
        assert!(!bak_path.exists(), "резервная копия должна быть удалена");
        assert_eq!(fs::read(&link_path).unwrap(), b"OLD_RO_DATA");
        assert!(
            fs::metadata(&link_path).unwrap().permissions().readonly(),
            "жёсткая ссылка должна сохранить атрибут «только чтение» после удаления резервной копии"
        );

        let mut clear = fs::metadata(&link_path).unwrap().permissions();
        clear.set_readonly(false);
        let _ = fs::set_permissions(&link_path, clear);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_remove_readonly_fallback_reports_restore_failure() {
        let mut set_calls = Vec::new();
        let res = remove_readonly_fallback(
            |ro| {
                set_calls.push(ro);
                if ro {
                    Err(io::Error::new(io::ErrorKind::PermissionDenied, "restore denied"))
                } else {
                    Ok(())
                }
            },
            || Err(io::Error::new(io::ErrorKind::PermissionDenied, "remove denied")),
        );
        assert_eq!(set_calls, vec![false, true]);
        let err = res.expect_err("ожидалась ошибка удаления и восстановления атрибута");
        let msg = err.to_string();
        assert!(msg.contains("remove denied"), "нет исходной ошибки удаления: {}", msg);
        assert!(
            msg.contains("не удалось восстановить атрибут «только чтение»") && msg.contains("restore denied"),
            "нет ошибки восстановления атрибута: {}",
            msg
        );
    }

    #[cfg(windows)]
    #[test]
    fn test_disposition_ex_unsupported_filter() {
        assert!(!is_disposition_ex_unsupported(&io::Error::from_raw_os_error(5)));  // ERROR_ACCESS_DENIED
        assert!(!is_disposition_ex_unsupported(&io::Error::from_raw_os_error(32))); // ERROR_SHARING_VIOLATION
        assert!(!is_disposition_ex_unsupported(&io::Error::from_raw_os_error(33))); // ERROR_LOCK_VIOLATION
        assert!(is_disposition_ex_unsupported(&io::Error::from_raw_os_error(1)));   // ERROR_INVALID_FUNCTION
        assert!(is_disposition_ex_unsupported(&io::Error::from_raw_os_error(50)));  // ERROR_NOT_SUPPORTED
        assert!(is_disposition_ex_unsupported(&io::Error::from_raw_os_error(87)));  // ERROR_INVALID_PARAMETER
        assert!(is_disposition_ex_unsupported(&io::Error::from_raw_os_error(120))); // ERROR_CALL_NOT_IMPLEMENTED
    }

    #[cfg(windows)]
    #[test]
    fn test_nsca_selective_locked_second_file_rolls_back_first_file() {
        use std::os::windows::fs::OpenOptionsExt;

        let root = make_temp_test_dir("nsca_locked_second");
        let src_dir = root.join("src");
        let dest = root.join("out");
        let nsc_path = root.join("sample.nsc");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&dest).unwrap();

        let src_first = src_dir.join("first.txt");
        let src_second = src_dir.join("second.txt");
        fs::write(&src_first, b"NEW_NSCA_FIRST").unwrap();
        fs::write(&src_second, b"NEW_NSCA_SECOND").unwrap();

        create_nsc_archive(
            &[src_first, src_second],
            &nsc_path,
            CompressMode::Fast,
            1 << 20,
            None,
            |_, _, _, _| {},
        )
        .unwrap();

        let first_path = dest.join("first.txt");
        let second_path = dest.join("second.txt");
        fs::write(&first_path, b"OLD_FIRST").unwrap();
        fs::write(&second_path, b"OLD_SECOND").unwrap();

        let _lock = fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&second_path)
            .unwrap();

        let filters = vec!["first.txt".to_string(), "second.txt".to_string()];
        let res = extract_selected_from_archive(&nsc_path, &dest, None, &filters, |_, _, _, _| {});
        assert!(res.is_err(), "ожидалась ошибка при заблокированном втором файле NSCA");

        assert_eq!(fs::read(&first_path).unwrap(), b"OLD_FIRST");
        assert_eq!(fs::read(&second_path).unwrap(), b"OLD_SECOND");

        let remaining: Vec<String> = fs::read_dir(&dest)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(remaining.len(), 2, "лишние файлы в dest после отката NSCA: {:?}", remaining);

        drop(_lock);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_list_zip_detects_real_aes_ae2_entries() {
        let root = make_temp_test_dir("zip_ae2_detect");
        let zip_path = root.join("mixed_ae2.zip");

        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);

            let plain_stored = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            zw.start_file("empty.txt", plain_stored).unwrap();

            let plain_deflated = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            zw.start_file("plain.txt", plain_deflated).unwrap();
            zw.write_all(b"plain hello world").unwrap();

            // В zip 9.9.0 файлы < 20 байт шифруются в WinZip AE-2 (CRC32 == 0, проверка по AES-MAC),
            // а файлы >= 20 байт — в WinZip AE-1 (CRC32 != 0).
            let aes_stored = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored)
                .with_aes_encryption(zip::AesMode::Aes256, "secret123");
            zw.start_file("aes_dir/ae2_stored.txt", aes_stored).unwrap();
            zw.write_all(b"tiny secret").unwrap();

            let aes_deflated = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated)
                .with_aes_encryption(zip::AesMode::Aes256, "secret123");
            zw.start_file("aes_dir/ae2_deflated.txt", aes_deflated).unwrap();
            zw.write_all(b"aaaabbbbcccc").unwrap();

            let aes_ae1 = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated)
                .with_aes_encryption(zip::AesMode::Aes256, "secret123");
            zw.start_file("aes_dir/ae1_long.txt", aes_ae1).unwrap();
            zw.write_all(b"long payload >= 20 bytes uses WinZip AE-1 with CRC32").unwrap();

            zw.finish().unwrap();
        }

        let info = list_any_archive(&zip_path, None).unwrap();
        assert_eq!(info.format, "ZIP");
        assert!(info.encrypted);

        let by_path = |p: &str| {
            info.entries
                .iter()
                .find(|e| e.path == p)
                .unwrap_or_else(|| panic!("missing entry {}", p))
        };
        assert!(!by_path("empty.txt").uses_aes_mac, "пустой обычный файл не должен помечаться AE-2");
        assert!(!by_path("plain.txt").uses_aes_mac, "обычный файл не должен помечаться AE-2");
        assert!(!by_path("aes_dir/ae1_long.txt").uses_aes_mac, "AE-1 файл с CRC32 не должен помечаться AE-2");
        assert_ne!(by_path("aes_dir/ae1_long.txt").crc32, 0);
        assert!(by_path("aes_dir/ae2_stored.txt").uses_aes_mac, "Stored AES AE-2 файл должен помечаться AE-2");
        assert_eq!(by_path("aes_dir/ae2_stored.txt").crc32, 0);
        assert!(by_path("aes_dir/ae2_deflated.txt").uses_aes_mac, "Deflated AES AE-2 файл должен помечаться AE-2");
        assert_eq!(by_path("aes_dir/ae2_deflated.txt").crc32, 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn test_full_extract_locked_second_file_rolls_back_first_file() {
        use std::os::windows::fs::OpenOptionsExt;

        let root = make_temp_test_dir("full_extract_rollback");
        let zip_path = root.join("sample.zip");
        let tar_path = root.join("sample.tar");
        let nsc_path = root.join("sample.nsc");
        let src_dir = root.join("src");
        fs::create_dir_all(&src_dir).unwrap();

        create_two_entry_zip(&zip_path, "first.txt", b"NEW_ZIP_1", "second.txt", b"NEW_ZIP_2");

        {
            let tf = File::create(&tar_path).unwrap();
            let mut tb = tar::Builder::new(tf);
            for (name, data) in [("first.txt", b"NEW_TAR_1".as_slice()), ("second.txt", b"NEW_TAR_2".as_slice())] {
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(data.len() as u64);
                hdr.set_mode(0o644);
                hdr.set_cksum();
                tb.append_data(&mut hdr, name, data).unwrap();
            }
            tb.finish().unwrap();
        }

        let s1 = src_dir.join("first.txt");
        let s2 = src_dir.join("second.txt");
        fs::write(&s1, b"NEW_NSC_1").unwrap();
        fs::write(&s2, b"NEW_NSC_2").unwrap();
        create_nsc_archive(&[s1, s2], &nsc_path, CompressMode::Fast, 1 << 20, None, |_, _, _, _| {}).unwrap();

        for (label, arch_path) in [("ZIP", &zip_path), ("TAR", &tar_path), ("NSCA", &nsc_path)] {
            let dest = root.join(format!("out_{}", label));
            fs::create_dir_all(&dest).unwrap();
            let first_path = dest.join("first.txt");
            let second_path = dest.join("second.txt");
            fs::write(&first_path, b"OLD_1").unwrap();
            fs::write(&second_path, b"OLD_2").unwrap();

            let _lock = fs::OpenOptions::new()
                .read(true)
                .share_mode(1)
                .open(&second_path)
                .unwrap();

            let res = extract_any_archive(arch_path, &dest, None, |_, _, _, _| {});
            assert!(res.is_err(), "{}: полная распаковка должна вернуть ошибку", label);
            assert_eq!(fs::read(&first_path).unwrap(), b"OLD_1", "{}: первый файл должен быть откатан", label);
            assert_eq!(fs::read(&second_path).unwrap(), b"OLD_2", "{}: второй файл не должен измениться", label);
            drop(_lock);
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_ns12_rejects_trailing_bytes() {
        let root = make_temp_test_dir("ns12_trailing");
        let ns12_path = root.join("concat.nsc");

        let (mut stream1, _) = codec::compress_bytes_with_progress(
            b"first stream payload",
            CompressMode::Fast,
            1 << 20,
            |_, _, _, _| {},
        );
        let (stream2, _) = codec::compress_bytes_with_progress(
            b"second stream payload",
            CompressMode::Fast,
            1 << 20,
            |_, _, _, _| {},
        );
        stream1.extend_from_slice(&stream2);
        fs::write(&ns12_path, &stream1).unwrap();

        assert!(
            codec::decompress_bytes_with_progress(&stream1, |_, _, _, _| {}).is_err(),
            "NS12 декодер должен отклонять лишний хвост"
        );
        assert!(
            test_any_archive(&ns12_path, None, |_, _, _, _| {}).is_err(),
            "test_any_archive должен отклонять NS12 с лишним хвостом"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_tar_fifo_selection_returns_error() {
        let root = make_temp_test_dir("tar_fifo");
        let tar_path = root.join("with_fifo.tar");
        let dest_root = root.join("fresh_out");
        let dest = dest_root.join("sub");

        {
            let tf = File::create(&tar_path).unwrap();
            let mut tb = tar::Builder::new(tf);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_entry_type(tar::EntryType::Fifo);
            hdr.set_size(0);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            tb.append_data(&mut hdr, "my_fifo", io::empty()).unwrap();
            tb.finish().unwrap();
        }

        let filters = vec!["my_fifo".to_string()];
        let res = extract_selected_from_archive(&tar_path, &dest, None, &filters, |_, _, _, _| {});
        assert!(res.is_err(), "выбор FIFO в TAR должен возвращать ошибку, а не ложный успех");
        assert!(
            !dest_root.exists(),
            "при ошибке до публикации вновь созданная папка назначения не должна оставаться на диске"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_dest_dir_cleanup_failure_reported() {
        let root = make_temp_test_dir("dest_cleanup_fail");
        let dummy_arc = root.join("dummy.zip");
        fs::write(&dummy_arc, b"not_a_zip").unwrap();
        let dest = root.join("created_dest");

        let res: Result<(), String> = run_extraction_with_cleanup(&dummy_arc, &dest, |_ext| {
            // Кладём посторонний файл внутрь вновь созданной папки назначения,
            // чтобы fs::remove_dir при откате гарантированно вернул ошибку.
            fs::write(dest.join("blocker.txt"), b"x").unwrap();
            Err("Операция отменена пользователем".into())
        });
        let err = res.expect_err("ожидалась ошибка отмены + ошибка очистки каталога");
        assert!(err.contains("Операция отменена"), "нет исходной ошибки: {}", err);
        assert!(
            err.contains("ошибки отката") && err.contains(&dest.display().to_string()),
            "сбой удаления созданной папки должен попадать в отчёт: {}",
            err
        );

        let _ = fs::remove_dir_all(&root);
    }
}
