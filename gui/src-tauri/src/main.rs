#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use nscomp::archive;
use nscomp::codec::{BlockStats, CompressMode};
use serde::Serialize;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;
use tauri::{AppHandle, Emitter, LogicalSize, Manager, Size, WindowEvent};

static ACTIVE_OPS: OnceLock<(Mutex<usize>, Condvar)> = OnceLock::new();
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
static CLOSE_WAITER_STARTED: AtomicBool = AtomicBool::new(false);

fn active_ops() -> &'static (Mutex<usize>, Condvar) {
    ACTIVE_OPS.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

struct ActiveOpGuard;

impl ActiveOpGuard {
    fn acquire() -> Result<Self, String> {
        let (lock, _) = active_ops();
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        if SHUTTING_DOWN.load(Ordering::SeqCst) {
            return Err("Приложение закрывается".into());
        }
        if *count > 0 {
            return Err("Уже выполняется другая операция с архивом".into());
        }
        *count += 1;
        // Сбрасываем флаг отмены строго под тем же мьютексом, что и begin_shutdown,
        // и только при отсутствии других активных операций, чтобы не потерять ручную отмену.
        nscomp::codec::reset_cancel();
        Ok(Self)
    }
}

impl Drop for ActiveOpGuard {
    fn drop(&mut self) {
        let (lock, cvar) = active_ops();
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            cvar.notify_all();
        }
    }
}

fn begin_shutdown_and_check_active() -> bool {
    let (lock, _) = active_ops();
    let count = lock.lock().unwrap_or_else(|e| e.into_inner());
    SHUTTING_DOWN.store(true, Ordering::SeqCst);
    nscomp::codec::request_cancel();
    *count > 0
}

fn wait_for_active_ops() {
    let (lock, cvar) = active_ops();
    let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
    while *count > 0 {
        count = cvar.wait(count).unwrap_or_else(|e| e.into_inner());
    }
}

#[derive(Clone, Serialize)]
struct ProgressPayload {
    stage: String,
    percent: f64,
    done_blocks: usize,
    total_blocks: usize,
    done_bytes: usize,
    total_bytes: usize,
    speed_mb_s: f64,
}

#[derive(Clone, Serialize)]
struct GuiEntry {
    path: String,
    is_dir: bool,
    size: u64,
    compressed_size: Option<u64>,
    crc32: String,
    uses_aes_mac: bool,
}

#[derive(Clone, Serialize)]
struct GuiArchiveInfo {
    archive_path: String,
    format: String,
    encrypted: bool,
    archive_size: u64,
    total_uncompressed: u64,
    entries: Vec<GuiEntry>,
}

#[derive(Clone, Serialize)]
struct GuiPackResult {
    output_path: String,
    files_count: usize,
    dirs_count: usize,
    input_size: u64,
    output_size: u64,
    ratio_percent: f64,
    elapsed_ms: f64,
    speed_mb_s: f64,
    blocks_summary: String,
    encrypted: bool,
    volumes_count: usize,
    recovery_pct: Option<u8>,
}

#[derive(Clone, Serialize)]
struct GuiRepairResult {
    archive_path: String,
    had_journal_recovery: bool,
    had_recovery_record: bool,
    rr_pct: u8,
    total_data_sectors: u32,
    damaged_data_sectors: usize,
    repaired_data_sectors: usize,
    repaired_parity_sectors: usize,
    repaired_metadata: bool,
    verified_ok: bool,
    elapsed_ms: f64,
}

#[derive(Clone, Serialize)]
struct GuiExtractResult {
    dest_dir: String,
    files_count: usize,
    bytes_extracted: u64,
    elapsed_ms: f64,
    speed_mb_s: f64,
}

fn parse_mode(s: &str) -> CompressMode {
    match s {
        "fast" => CompressMode::Fast,
        "ultra" => CompressMode::Ultra,
        "bwt_ns" => CompressMode::BwtNs,
        "lzp" => CompressMode::Lzp,
        _ => CompressMode::Auto,
    }
}

fn format_blocks(st: BlockStats) -> String {
    let mut parts = Vec::new();
    if st.bwt_ns > 0 { parts.push(format!("NS: {}", st.bwt_ns)); }
    if st.lz > 0 { parts.push(format!("LZ: {}", st.lz)); }
    if st.lzp > 0 { parts.push(format!("LZP: {}", st.lzp)); }
    if st.raw > 0 { parts.push(format!("RAW: {}", st.raw)); }
    if st.precomp > 0 { parts.push(format!("PRE: {}", st.precomp)); }
    if parts.is_empty() { "—".into() } else { parts.join(" · ") }
}

fn emit_progress(
    app: &AppHandle,
    stage: &str,
    done_blocks: usize,
    total_blocks: usize,
    done_bytes: usize,
    total_bytes: usize,
    started: Instant,
) {
    let percent = if total_bytes == 0 {
        100.0
    } else {
        ((done_bytes as f64 / total_bytes as f64) * 100.0).min(100.0)
    };
    let secs = started.elapsed().as_secs_f64().max(0.0001);
    let speed_mb_s = (done_bytes as f64 / 1_048_576.0) / secs;
    let _ = app.emit(
        "nscomp-progress",
        ProgressPayload {
            stage: stage.to_string(),
            percent,
            done_blocks,
            total_blocks,
            done_bytes,
            total_bytes,
            speed_mb_s,
        },
    );
}

#[tauri::command]
async fn open_archive_info(
    archive_path: String,
    password: Option<String>,
) -> Result<GuiArchiveInfo, String> {
    let op_guard = ActiveOpGuard::acquire()?;
    tauri::async_runtime::spawn_blocking(move || {
        let _op_guard = op_guard;
        let p = PathBuf::from(&archive_path);
        let info = archive::list_any_archive(&p, password.as_deref())?;
        Ok(GuiArchiveInfo {
            archive_path,
            format: info.format,
            encrypted: info.encrypted,
            archive_size: info.archive_size,
            total_uncompressed: info.total_uncompressed,
            entries: info
                .entries
                .into_iter()
                .map(|e| GuiEntry {
                    path: e.path,
                    is_dir: e.is_dir,
                    size: e.size,
                    compressed_size: e.compressed_size,
                    crc32: if e.is_dir || e.crc32 == 0 {
                        "—".into()
                    } else {
                        format!("{:08X}", e.crc32)
                    },
                    uses_aes_mac: e.uses_aes_mac,
                })
                .collect(),
        })
    })
    .await
    .map_err(|e| format!("Ошибка потока: {}", e))?
}

#[tauri::command]
async fn pack_archive(
    app: AppHandle,
    inputs: Vec<String>,
    output_path: String,
    algo: String,
    block_mb: usize,
    password: Option<String>,
    volume_mb: Option<u64>,
    recovery_pct: Option<u8>,
) -> Result<GuiPackResult, String> {
    let mode = parse_mode(&algo);
    let block_size = block_mb.clamp(1, 64) * 1_048_576;
    let vol_mb_opt = volume_mb.filter(|&v| v > 0).map(|v| v.clamp(1, 65536));
    let rr_opt = match recovery_pct {
        None | Some(0) => None,
        Some(p) if (1..=10).contains(&p) => Some(p),
        Some(p) => return Err(format!("Процент записи восстановления RR должен быть от 1 до 10 (указано {})", p)),
    };
    let op_guard = ActiveOpGuard::acquire()?;
    tauri::async_runtime::spawn_blocking(move || {
        let _op_guard = op_guard;
        let paths: Vec<PathBuf> = inputs.into_iter().map(PathBuf::from).collect();
        let out = PathBuf::from(&output_path);
        let t0 = Instant::now();
        emit_progress(&app, "Сбор файлов и сжатие...", 0, 0, 0, 1, t0);

        let app_c = app.clone();
        let (summary, final_output_path, volumes_count) = if let Some(v_mb) = vol_mb_opt {
            let (s, vols) = archive::create_nsc_archive_volumes_with_recovery(
                &paths,
                &out,
                mode,
                block_size,
                password.as_deref(),
                v_mb * 1_048_576,
                rr_opt,
                move |db, tb, dbytes, tbytes| {
                    emit_progress(&app_c, "Сжатие и нарезка томов (NS12)...", db, tb, dbytes, tbytes, t0);
                },
            )?;
            let first = vols
                .first()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or(output_path);
            (s, first, vols.len())
        } else {
            let s = archive::create_nsc_archive_with_recovery(
                &paths,
                &out,
                mode,
                block_size,
                password.as_deref(),
                rr_opt,
                move |db, tb, dbytes, tbytes| {
                    emit_progress(&app_c, "Сжатие блоков (NS12)...", db, tb, dbytes, tbytes, t0);
                },
            )?;
            (s, output_path, 1usize)
        };

        let dt = t0.elapsed().as_secs_f64();
        let ratio = if summary.total_input_bytes == 0 {
            100.0
        } else {
            (summary.archive_bytes as f64 / summary.total_input_bytes as f64) * 100.0
        };
        let speed = (summary.total_input_bytes as f64 / 1_048_576.0) / dt.max(0.0001);

        emit_progress(
            &app,
            if volumes_count > 1 {
                "Многотомный архив создан"
            } else {
                "Архив успешно создан"
            },
            1,
            1,
            summary.total_input_bytes as usize,
            summary.total_input_bytes.max(1) as usize,
            t0,
        );

        Ok(GuiPackResult {
            output_path: final_output_path,
            files_count: summary.files_count,
            dirs_count: summary.dirs_count,
            input_size: summary.total_input_bytes,
            output_size: summary.archive_bytes,
            ratio_percent: ratio,
            elapsed_ms: dt * 1000.0,
            speed_mb_s: speed,
            blocks_summary: format_blocks(summary.stats),
            encrypted: summary.encrypted,
            volumes_count,
            recovery_pct: rr_opt,
        })
    })
    .await
    .map_err(|e| format!("Ошибка потока: {}", e))?
}

#[tauri::command]
async fn append_archive(
    app: AppHandle,
    archive_path: String,
    inputs: Vec<String>,
    algo: String,
    block_mb: usize,
    password: Option<String>,
    safe_atomic: Option<bool>,
) -> Result<GuiPackResult, String> {
    let mode = parse_mode(&algo);
    let block_size = block_mb.clamp(1, 64) * 1_048_576;
    let safe_mode = safe_atomic.unwrap_or(false);
    let op_guard = ActiveOpGuard::acquire()?;
    tauri::async_runtime::spawn_blocking(move || {
        let _op_guard = op_guard;
        let arc = PathBuf::from(&archive_path);
        let paths: Vec<PathBuf> = inputs.into_iter().map(PathBuf::from).collect();
        let t0 = Instant::now();
        emit_progress(
            &app,
            if safe_mode {
                "Атомарное дописывание в архив (--safe)..."
            } else {
                "Дописывание в архив NSCA..."
            },
            0,
            0,
            0,
            1,
            t0,
        );

        let app_c = app.clone();
        let summary = archive::append_to_nsc_archive_with_options(
            &arc,
            &paths,
            mode,
            block_size,
            password.as_deref(),
            safe_mode,
            move |db, tb, dbytes, tbytes| {
                emit_progress(&app_c, "Дописывание новых блоков...", db, tb, dbytes, tbytes, t0);
            },
        )?;

        let dt = t0.elapsed().as_secs_f64();
        let ratio = if summary.total_input_bytes == 0 {
            100.0
        } else {
            (summary.archive_bytes as f64 / summary.total_input_bytes as f64) * 100.0
        };
        let speed = (summary.total_input_bytes as f64 / 1_048_576.0) / dt.max(0.0001);

        emit_progress(
            &app,
            "Файлы дописаны в архив",
            1,
            1,
            summary.total_input_bytes as usize,
            summary.total_input_bytes.max(1) as usize,
            t0,
        );

        Ok(GuiPackResult {
            output_path: archive_path,
            files_count: summary.files_count,
            dirs_count: summary.dirs_count,
            input_size: summary.total_input_bytes,
            output_size: summary.archive_bytes,
            ratio_percent: ratio,
            elapsed_ms: dt * 1000.0,
            speed_mb_s: speed,
            blocks_summary: format_blocks(summary.stats),
            encrypted: summary.encrypted,
            volumes_count: 1,
            recovery_pct: None,
        })
    })
    .await
    .map_err(|e| format!("Ошибка потока: {}", e))?
}

#[tauri::command]
async fn extract_archive(
    app: AppHandle,
    archive_path: String,
    dest_dir: String,
    password: Option<String>,
) -> Result<GuiExtractResult, String> {
    let op_guard = ActiveOpGuard::acquire()?;
    tauri::async_runtime::spawn_blocking(move || {
        let _op_guard = op_guard;
        let arc = PathBuf::from(&archive_path);
        let dest = PathBuf::from(&dest_dir);
        let t0 = Instant::now();
        emit_progress(&app, "Извлечение архива...", 0, 0, 0, 1, t0);

        let app_c = app.clone();
        let (files_count, bytes_extracted) = archive::extract_any_archive(
            &arc,
            &dest,
            password.as_deref(),
            move |db, tb, dbytes, tbytes| {
                emit_progress(&app_c, "Распаковка...", db, tb, dbytes, tbytes, t0);
            },
        )?;

        let dt = t0.elapsed().as_secs_f64();
        let speed = (bytes_extracted as f64 / 1_048_576.0) / dt.max(0.0001);
        emit_progress(
            &app,
            "Извлечение завершено",
            1,
            1,
            bytes_extracted as usize,
            bytes_extracted.max(1) as usize,
            t0,
        );

        Ok(GuiExtractResult {
            dest_dir,
            files_count,
            bytes_extracted,
            elapsed_ms: dt * 1000.0,
            speed_mb_s: speed,
        })
    })
    .await
    .map_err(|e| format!("Ошибка потока: {}", e))?
}

#[tauri::command]
async fn extract_selected(
    app: AppHandle,
    archive_path: String,
    dest_dir: String,
    paths: Vec<String>,
    password: Option<String>,
) -> Result<GuiExtractResult, String> {
    let op_guard = ActiveOpGuard::acquire()?;
    tauri::async_runtime::spawn_blocking(move || {
        let _op_guard = op_guard;
        let arc = PathBuf::from(&archive_path);
        let dest = PathBuf::from(&dest_dir);
        let t0 = Instant::now();
        emit_progress(&app, "Выборочное извлечение (seek по чанкам)...", 0, 0, 0, 1, t0);

        let app_c = app.clone();
        let (files_count, bytes_extracted) = archive::extract_selected_from_archive(
            &arc,
            &dest,
            password.as_deref(),
            &paths,
            move |db, tb, dbytes, tbytes| {
                emit_progress(&app_c, "Выборочная распаковка...", db, tb, dbytes, tbytes, t0);
            },
        )?;

        let dt = t0.elapsed().as_secs_f64();
        let speed = (bytes_extracted as f64 / 1_048_576.0) / dt.max(0.0001);
        emit_progress(
            &app,
            "Извлечение завершено",
            1,
            1,
            bytes_extracted as usize,
            bytes_extracted.max(1) as usize,
            t0,
        );

        Ok(GuiExtractResult {
            dest_dir,
            files_count,
            bytes_extracted,
            elapsed_ms: dt * 1000.0,
            speed_mb_s: speed,
        })
    })
    .await
    .map_err(|e| format!("Ошибка потока: {}", e))?
}

#[tauri::command]
async fn test_archive(
    app: AppHandle,
    archive_path: String,
    password: Option<String>,
) -> Result<GuiExtractResult, String> {
    let op_guard = ActiveOpGuard::acquire()?;
    tauri::async_runtime::spawn_blocking(move || {
        let _op_guard = op_guard;
        let arc = PathBuf::from(&archive_path);
        let t0 = Instant::now();
        emit_progress(&app, "Проверка целостности архива...", 0, 0, 0, 1, t0);

        let app_c = app.clone();
        let (files_count, bytes_verified) = archive::test_any_archive(
            &arc,
            password.as_deref(),
            move |db, tb, dbytes, tbytes| {
                emit_progress(&app_c, "Проверка целостности...", db, tb, dbytes, tbytes, t0);
            },
        )?;

        let dt = t0.elapsed().as_secs_f64();
        let speed = (bytes_verified as f64 / 1_048_576.0) / dt.max(0.0001);
        emit_progress(
            &app,
            "Архив цел",
            1,
            1,
            bytes_verified as usize,
            bytes_verified.max(1) as usize,
            t0,
        );

        Ok(GuiExtractResult {
            dest_dir: archive_path,
            files_count,
            bytes_extracted: bytes_verified,
            elapsed_ms: dt * 1000.0,
            speed_mb_s: speed,
        })
    })
    .await
    .map_err(|e| format!("Ошибка потока: {}", e))?
}

#[tauri::command]
async fn repair_archive(
    app: AppHandle,
    archive_path: String,
) -> Result<GuiRepairResult, String> {
    let op_guard = ActiveOpGuard::acquire()?;
    tauri::async_runtime::spawn_blocking(move || {
        let _op_guard = op_guard;
        let arc = PathBuf::from(&archive_path);
        let t0 = Instant::now();
        emit_progress(&app, "Восстановление архива (WAL / Reed-Solomon)...", 0, 0, 0, 1, t0);

        let app_c = app.clone();
        let rep = archive::repair_nsc_archive_with_progress(&arc, move |dg, tg, dbytes, tbytes| {
            emit_progress(&app_c, "Восстановление (Reed-Solomon ECC)...", dg, tg, dbytes, tbytes, t0);
        })?;
        let dt = t0.elapsed().as_secs_f64();

        emit_progress(&app, "Восстановление завершено", 1, 1, 1, 1, t0);

        Ok(GuiRepairResult {
            archive_path,
            had_journal_recovery: rep.had_journal_recovery,
            had_recovery_record: rep.had_recovery_record,
            rr_pct: rep.rr_pct,
            total_data_sectors: rep.total_data_sectors,
            damaged_data_sectors: rep.damaged_data_sectors,
            repaired_data_sectors: rep.repaired_data_sectors,
            repaired_parity_sectors: rep.repaired_parity_sectors,
            repaired_metadata: rep.repaired_metadata,
            verified_ok: rep.verified_ok,
            elapsed_ms: dt * 1000.0,
        })
    })
    .await
    .map_err(|e| format!("Ошибка потока: {}", e))?
}

#[tauri::command]
async fn is_directory_path(path: PathBuf) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || path.is_dir()).await.map_err(|e| e.to_string())
}

#[tauri::command]
fn open_in_explorer(path: String) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        let p = PathBuf::from(&path);
        if p.is_dir() {
            Command::new("explorer")
                .arg(&path)
                .spawn()
                .map_err(|e| e.to_string())?;
        } else {
            Command::new("explorer")
                .args(["/select,", &path])
                .spawn()
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

#[derive(Clone, Serialize)]
struct StartupArgs {
    mode: String, // "none" | "open" | "queue" | "pack" | "extract-here" | "extract-folder"
    path: Option<String>,
    paths: Vec<String>,
    output_path: Option<String>,
    compact: bool,
    version: String,
}

fn build_default_nsc_path(srcs: &[String]) -> String {
    let first = srcs.first().map(|s| s.as_str()).unwrap_or("");
    let trimmed = first.trim_end_matches(|c| c == '\\' || c == '/');
    let p = PathBuf::from(trimmed);
    let parent = p.parent().unwrap_or_else(|| std::path::Path::new("."));
    let stem = if srcs.len() > 1 {
        parent
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "archive".to_string())
    } else if p.is_dir() {
        p.file_name()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "archive".to_string())
    } else {
        p.file_stem()
            .or_else(|| p.file_name())
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "archive".to_string())
    };

    let mut candidate = parent.join(format!("{}.nsc", stem));
    let mut n = 2usize;
    while candidate.exists() {
        candidate = parent.join(format!("{} ({}).nsc", stem, n));
        n += 1;
    }
    candidate.to_string_lossy().to_string()
}

fn build_extract_dest(src: &str, into_subfolder: bool) -> String {
    let p = PathBuf::from(src);
    let parent = p.parent().unwrap_or_else(|| std::path::Path::new("."));
    if !into_subfolder {
        return parent.to_string_lossy().to_string();
    }
    let fname = p
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let trimmed = if fname.to_ascii_lowercase().ends_with(".nsc.001") {
        fname[..fname.len() - 8].to_string()
    } else if fname.to_ascii_lowercase().ends_with(".001") {
        fname[..fname.len() - 4].to_string()
    } else {
        p.file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default()
    };
    let stem = if trimmed.is_empty() { "extracted".to_string() } else { trimmed };
    parent.join(stem).to_string_lossy().to_string()
}

fn parse_startup_args() -> StartupArgs {
    let ver = env!("CARGO_PKG_VERSION").to_string();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() >= 2 {
        match args[0].as_str() {
            "--pack" => {
                let paths = args[1..].to_vec();
                let out = build_default_nsc_path(&paths);
                return StartupArgs {
                    mode: "pack".into(),
                    path: paths.first().cloned(),
                    paths,
                    output_path: Some(out),
                    compact: true,
                    version: ver,
                };
            }
            "--queue" => {
                let paths = args[1..].to_vec();
                return StartupArgs {
                    mode: "queue".into(),
                    path: paths.first().cloned(),
                    paths,
                    output_path: None,
                    compact: false,
                    version: ver,
                };
            }
            "--extract-here" => {
                let src = args[1].clone();
                let dest = build_extract_dest(&src, false);
                return StartupArgs {
                    mode: "extract-here".into(),
                    path: Some(src.clone()),
                    paths: vec![src],
                    output_path: Some(dest),
                    compact: true,
                    version: ver,
                };
            }
            "--extract-folder" => {
                let src = args[1].clone();
                let dest = build_extract_dest(&src, true);
                return StartupArgs {
                    mode: "extract-folder".into(),
                    path: Some(src.clone()),
                    paths: vec![src],
                    output_path: Some(dest),
                    compact: true,
                    version: ver,
                };
            }
            _ => {}
        }
    }
    if let Some(first) = args.first() {
        if !first.starts_with('-') {
            return StartupArgs {
                mode: "open".into(),
                path: Some(first.clone()),
                paths: vec![first.clone()],
                output_path: None,
                compact: false,
                version: ver,
            };
        }
    }
    StartupArgs {
        mode: "none".into(),
        path: None,
        paths: Vec::new(),
        output_path: None,
        compact: false,
        version: ver,
    }
}

#[tauri::command]
fn get_startup_args() -> StartupArgs {
    parse_startup_args()
}

#[tauri::command]
fn minimize_window(app: AppHandle) -> Result<(), String> {
    if let Some(w) = app.get_webview_window("main") {
        w.minimize().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn toggle_maximize_window(app: AppHandle) -> Result<bool, String> {
    if let Some(w) = app.get_webview_window("main") {
        let is_max = w.is_maximized().unwrap_or(false);
        if is_max {
            w.unmaximize().map_err(|e| e.to_string())?;
            return Ok(false);
        } else {
            w.maximize().map_err(|e| e.to_string())?;
            return Ok(true);
        }
    }
    Ok(false)
}

#[tauri::command]
fn start_drag_window(app: AppHandle) -> Result<(), String> {
    if let Some(w) = app.get_webview_window("main") {
        w.start_dragging().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn cancel_operation() {
    nscomp::codec::request_cancel();
}

#[tauri::command]
fn close_window(app: AppHandle) -> Result<(), String> {
    if let Some(w) = app.get_webview_window("main") {
        w.close().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if begin_shutdown_and_check_active() {
                    // Не даём процессу завершиться посреди публикации/отката файлов:
                    // скрываем окно и ждём штатного завершения фоновой операции.
                    api.prevent_close();
                    let _ = window.hide();
                    if !CLOSE_WAITER_STARTED.swap(true, Ordering::SeqCst) {
                        let win = window.clone();
                        std::thread::spawn(move || {
                            wait_for_active_ops();
                            let _ = win.destroy();
                        });
                    }
                }
            }
        })
        .setup(|app| {
            let st = parse_startup_args();
            if st.compact {
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.set_min_size(Some(Size::Logical(LogicalSize::new(400.0, 236.0))));
                    let _ = w.set_size(Size::Logical(LogicalSize::new(430.0, 250.0)));
                    let _ = w.set_resizable(false);
                    let title = if st.mode == "pack" {
                        "NSComp — Сжатие..."
                    } else {
                        "NSComp — Извлечение..."
                    };
                    let _ = w.set_title(title);
                    let _ = w.center();
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_startup_args,
            open_archive_info,
            is_directory_path,
            pack_archive,
            append_archive,
            extract_archive,
            extract_selected,
            test_archive,
            repair_archive,
            open_in_explorer,
            minimize_window,
            toggle_maximize_window,
            start_drag_window,
            cancel_operation,
            close_window
        ])
        .run(tauri::generate_context!())
        .expect("Ошибка запуска NSComp GUI");
}
