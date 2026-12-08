// Архиватор nscomp (формат NS12 + потоковый многофайловый зашифрованный контейнер NSCA)
use nscomp::archive;
use nscomp::codec::{self, BlockStats, CompressMode};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const STREAM_SINGLE_FILE_THRESHOLD: u64 = 256 * 1024 * 1024;

fn format_blocks(st: BlockStats) -> String {
    let mut parts = Vec::new();
    if st.bwt_ns > 0 { parts.push(format!("NS:{}", st.bwt_ns)); }
    if st.lz > 0 { parts.push(format!("LZ:{}", st.lz)); }
    if st.lzp > 0 { parts.push(format!("LZP:{}", st.lzp)); }
    if st.raw > 0 { parts.push(format!("RAW:{}", st.raw)); }
    if st.precomp > 0 { parts.push(format!("PRE:{}", st.precomp)); }
    if parts.is_empty() { "-".into() } else { parts.join(", ") }
}

fn print_usage() {
    println!(concat!(
        "NSComp v",
        env!("CARGO_PKG_VERSION"),
        " (формат NS12 / BWT-NS v4 + NS-CM v3 + NS-Img2D v2 + NS-Text v2 + BT4 LZ-DualProb + NS-GGUF Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS + Deflate/GZIP/PNG-2D/JPEG/BMP/WAV/Float32)"
    ));
    println!();
    println!("Многофайловые архивы (папки, CRC32, пароль на просмотр и распаковку):");
    println!("  nscomp a  <out.nsc> <file_or_dir...> [-m MODE] [-b MB] [-v MB] [-rr [1..10]] [-p PASS]  Создать solid-архив (или тома .001)");
    println!("  nscomp u  <archive.nsc> <file_or_dir...> [-m MODE] [-b MB] [--safe] [-p PASS]           Дописать файлы без пересжатия (с WAL-журналом)");
    println!("  nscomp r  <archive.nsc|.001>                                                            Восстановить архив (журнал 'u' + Reed-Solomon ECC)");
    println!("  nscomp l  <archive> [-p PASS]                                                           Показать содержимое (.nsc/.001/.zip/.7z/.tar.gz)");
    println!("  nscomp t  <archive> [-p PASS]                                                           Проверить целостность архива (CRC32/AEAD без распаковки на диск)");
    println!("  nscomp x  <archive> <dest_dir> [file_or_dir...] [-p PASS]                               Извлечь архив (или выбранные пути через seek)");
    println!();
    println!("Одиночный файл (NS12 / потоковый NS1F для >256 МБ и stdin/stdout '-'):");
    println!("  nscomp c  <in|-> <out.nsc|-> [-m fast|normal|ultra] [-b MB]   Сжать (пресет: fast / normal / ultra)");
    println!("  nscomp cn <in|-> <out.nsc|-> [-b MB]                          Сжать (Максимум: BWT-NS + Ultra)");
    println!("  nscomp cf <in|-> <out.nsc|-> [-b MB]                          Сжать (Быстрый LZP-4)");
    println!("  nscomp d  <in.nsc|-> <out|->                                  Распаковать одиночный файл или поток");
    println!("  nscomp t  <file> [-m fast|normal|ultra] [-b MB]               Тест сжатия/распаковки сырого файла (бенчмарк)");
    println!("  -m MODE                                                   Пресет скорости: fast | normal (по умолч.) | ultra");
    println!("  -b MB                                                     Размер блока 1..64 МБ (по умолч.: fast=4, normal=32, ultra=64)");
    println!("  -v MB                                                     Разбить архив на тома по MB МиБ (.001, .002, ...), только для 'a'");
    println!("  -rr [PCT]                                                 Запись восстановления Reed-Solomon ECC 1..10% (по умолч. 3%), для 'a'");
    println!("  --safe                                                    Атомарная дозапись через временный файл (копирует старые чанки), для 'u'");
    println!("  -p PASS                                                   Пароль (шифрует имена файлов и данные)");
    println!("  -p=PASS                                                   Пароль, совпадающий с именем флага (например, -p=-m)");
}

fn parse_preset(s: &str) -> Option<CompressMode> {
    Some(match s.to_ascii_lowercase().as_str() {
        "normal" | "auto" => CompressMode::Auto,
        "fast" | "f" => CompressMode::Fast,
        "ultra" | "u" | "max" => CompressMode::Ultra,
        "lzp" => CompressMode::Lzp,
        "bwt" | "bwt_ns" => CompressMode::BwtNs,
        _ => return None,
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() == 2 && matches!(args[1].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }
    if args.len() < 3 {
        print_usage();
        std::process::exit(1);
    }

    let mut block_mb_opt: Option<usize> = None;
    let mut volume_mb_opt: Option<u64> = None;
    let mut recovery_pct_opt: Option<u8> = None;
    let mut safe_atomic = false;
    let mut password: Option<String> = None;
    let mut preset_mode = CompressMode::Auto;
    let mut mode_explicit = false;
    let mut positional: Vec<&str> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        if let Some(value) = args[i].strip_prefix("-p=") {
            password = Some(value.to_owned());
            i += 1;
        } else if let Some(value) = args[i].strip_prefix("-rr=") {
            let Ok(pct @ 1..=10) = value.trim_end_matches('%').parse::<u8>() else {
                eprintln!("Ошибка: процент Recovery Record -rr должен быть целым числом от 1 до 10");
                std::process::exit(1);
            };
            recovery_pct_opt = Some(pct);
            i += 1;
        } else if args[i] == "-rr" {
            if let Some(next) = args.get(i + 1) {
                let trimmed = next.trim_end_matches('%');
                if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
                    let Ok(pct @ 1..=10) = trimmed.parse::<u8>() else {
                        eprintln!("Ошибка: процент Recovery Record -rr должен быть целым числом от 1 до 10");
                        std::process::exit(1);
                    };
                    recovery_pct_opt = Some(pct);
                    i += 2;
                    continue;
                }
            }
            recovery_pct_opt = Some(3);
            i += 1;
        } else if args[i] == "--safe" {
            safe_atomic = true;
            i += 1;
        } else if matches!(args[i].as_str(), "-b" | "-p" | "-m" | "-v") {
            let value = args.get(i + 1).filter(|value| {
                !matches!(value.as_str(), "-b" | "-p" | "-m" | "-v" | "-rr" | "--safe" | "-h" | "--help")
                    && !value.starts_with("-p=")
                    && !value.starts_with("-rr=")
            });
            let Some(value) = value else {
                eprintln!("Ошибка: флаг {} требует значение", args[i]);
                std::process::exit(1);
            };
            match args[i].as_str() {
                "-b" => {
                    let Ok(block_mb @ 1..=64) = value.parse::<usize>() else {
                        eprintln!("Ошибка: размер блока -b должен быть целым числом от 1 до 64 МБ");
                        std::process::exit(1);
                    };
                    block_mb_opt = Some(block_mb);
                }
                "-v" => {
                    let Ok(vol_mb @ 1..=65536) = value.parse::<u64>() else {
                        eprintln!("Ошибка: размер тома -v должен быть целым числом от 1 до 65536 МиБ");
                        std::process::exit(1);
                    };
                    volume_mb_opt = Some(vol_mb);
                }
                "-p" => {
                    password = Some(value.clone());
                }
                "-m" => {
                    let Some(mode) = parse_preset(value) else {
                        eprintln!("Ошибка: неизвестный режим сжатия '{}'", value);
                        std::process::exit(1);
                    };
                    preset_mode = mode;
                    mode_explicit = true;
                }
                _ => unreachable!(),
            }
            i += 2;
        } else {
            positional.push(&args[i]);
            i += 1;
        }
    }

    if positional.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    let cmd = positional[0];
    if password.as_deref() == Some("") {
        eprintln!("Ошибка: пароль не может быть пустым");
        std::process::exit(1);
    }
    if password.is_some() && !matches!(cmd, "a" | "u" | "l" | "x" | "t") {
        eprintln!(
            "Ошибка: флаг -p (шифрование/пароль) поддерживается только для контейнерных команд a, u, l, x и t (команда '{}' работает с сырым потоком NS12)",
            cmd
        );
        std::process::exit(1);
    }
    if volume_mb_opt.is_some() && cmd != "a" {
        eprintln!("Ошибка: флаг -v (разбиение на тома) поддерживается только для команды 'a'");
        std::process::exit(1);
    }
    if recovery_pct_opt.is_some() && cmd != "a" {
        eprintln!("Ошибка: флаг -rr (Recovery Record ECC) поддерживается только для команды 'a'");
        std::process::exit(1);
    }
    if safe_atomic && cmd != "u" {
        eprintln!("Ошибка: флаг --safe поддерживается только для команды 'u'");
        std::process::exit(1);
    }
    let block_mb = block_mb_opt.unwrap_or(match preset_mode {
        CompressMode::Fast | CompressMode::Lzp => 4,
        CompressMode::Ultra => 64,
        _ => 32,
    });
    let block_size = block_mb * 1_048_576;

    match cmd {
        "a" => {
            if positional.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let out_path = Path::new(positional[1]);
            let inputs: Vec<PathBuf> = positional[2..].iter().map(PathBuf::from).collect();
            let t0 = Instant::now();
            if let Some(vol_mb) = volume_mb_opt {
                let vol_bytes = vol_mb * 1_048_576;
                match archive::create_nsc_archive_volumes_with_recovery(
                    &inputs,
                    out_path,
                    preset_mode,
                    block_size,
                    password.as_deref(),
                    vol_bytes,
                    recovery_pct_opt,
                    |_, _, _, _| {},
                ) {
                    Ok((s, vols)) => {
                        let dt = t0.elapsed().as_secs_f64();
                        let ratio = if s.total_input_bytes == 0 {
                            0.0
                        } else {
                            s.archive_bytes as f64 / s.total_input_bytes as f64 * 100.0
                        };
                        let first_vol = vols
                            .first()
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| out_path.display().to_string());
                        let rr_tag = match recovery_pct_opt {
                            Some(p) => format!(" | RR {}%", p),
                            None => String::new(),
                        };
                        println!(
                            "Многотомный архив создан: {} ({} томов по {} МиБ) | файлов: {}, папок: {} | {} -> {} байт ({:.2}%) | {:.1} мс | блоки: [{}]{}{}",
                            first_vol,
                            vols.len(),
                            vol_mb,
                            s.files_count,
                            s.dirs_count,
                            s.total_input_bytes,
                            s.archive_bytes,
                            ratio,
                            dt * 1000.0,
                            format_blocks(s.stats),
                            rr_tag,
                            if s.encrypted { " | ЗАШИФРОВАН" } else { "" }
                        );
                    }
                    Err(e) => {
                        eprintln!("Ошибка: {}", e);
                        std::process::exit(1);
                    }
                }
            } else {
                match archive::create_nsc_archive_with_recovery(
                    &inputs,
                    out_path,
                    preset_mode,
                    block_size,
                    password.as_deref(),
                    recovery_pct_opt,
                    |_, _, _, _| {},
                ) {
                    Ok(s) => {
                        let dt = t0.elapsed().as_secs_f64();
                        let ratio = if s.total_input_bytes == 0 {
                            0.0
                        } else {
                            s.archive_bytes as f64 / s.total_input_bytes as f64 * 100.0
                        };
                        let rr_tag = match recovery_pct_opt {
                            Some(p) => format!(" | RR {}%", p),
                            None => String::new(),
                        };
                        println!(
                            "Архив создан: {} | файлов: {}, папок: {} | {} -> {} байт ({:.2}%) | {:.1} мс | блоки: [{}]{}{}",
                            out_path.display(),
                            s.files_count,
                            s.dirs_count,
                            s.total_input_bytes,
                            s.archive_bytes,
                            ratio,
                            dt * 1000.0,
                            format_blocks(s.stats),
                            rr_tag,
                            if s.encrypted { " | ЗАШИФРОВАН" } else { "" }
                        );
                    }
                    Err(e) => {
                        eprintln!("Ошибка: {}", e);
                        std::process::exit(1);
                    }
                }
            }
        }
        "u" => {
            if positional.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let arc_path = Path::new(positional[1]);
            let inputs: Vec<PathBuf> = positional[2..].iter().map(PathBuf::from).collect();
            let t0 = Instant::now();
            match archive::append_to_nsc_archive_with_options(
                arc_path,
                &inputs,
                preset_mode,
                block_size,
                password.as_deref(),
                safe_atomic,
                |_, _, _, _| {},
            ) {
                Ok(s) => {
                    let dt = t0.elapsed().as_secs_f64();
                    println!(
                        "Архив обновлён: {} | добавлено файлов: {}, папок: {} ({} байт) -> итоговый архив {} байт | {:.1} мс | блоки: [{}]{}{}",
                        arc_path.display(),
                        s.files_count,
                        s.dirs_count,
                        s.total_input_bytes,
                        s.archive_bytes,
                        dt * 1000.0,
                        format_blocks(s.stats),
                        if safe_atomic { " | SAFE" } else { "" },
                        if s.encrypted { " | ЗАШИФРОВАН" } else { "" }
                    );
                }
                Err(e) => {
                    eprintln!("Ошибка: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "r" => {
            let arc = Path::new(positional[1]);
            let t0 = Instant::now();
            match archive::repair_nsc_archive(arc) {
                Ok(rep) => {
                    let dt = t0.elapsed().as_secs_f64();
                    if rep.had_journal_recovery && !rep.had_recovery_record {
                        println!(
                            "Архив восстановлен из журнала прерванной дозаписи: {} | {:.1} мс | OK",
                            arc.display(),
                            dt * 1000.0
                        );
                    } else if rep.repaired_data_sectors == 0
                        && rep.repaired_parity_sectors == 0
                        && !rep.repaired_metadata
                        && !rep.had_journal_recovery
                    {
                        println!(
                            "Архив цел: {} | RR {}% ({} секторов данных проверено, CRC32 OK) | {:.1} мс",
                            arc.display(),
                            rep.rr_pct,
                            rep.total_data_sectors,
                            dt * 1000.0
                        );
                    } else if rep.repaired_data_sectors == 0
                        && rep.repaired_parity_sectors == 0
                        && rep.repaired_metadata
                        && !rep.had_journal_recovery
                    {
                        println!(
                            "Архив восстановлен: {} | RR {}% | исправлены метаданные NSRR (заголовок/таблицы CRC32), данные целы ({} секторов) | CRC32 OK | {:.1} мс",
                            arc.display(),
                            rep.rr_pct,
                            rep.total_data_sectors,
                            dt * 1000.0
                        );
                    } else {
                        println!(
                            "Архив восстановлен: {} |{} RR {}% | исправлено секторов данных: {}/{}, чётности: {}{} | CRC32 OK | {:.1} мс",
                            arc.display(),
                            if rep.had_journal_recovery { " откат WAL-журнала |" } else { "" },
                            rep.rr_pct,
                            rep.repaired_data_sectors,
                            rep.total_data_sectors,
                            rep.repaired_parity_sectors,
                            if rep.repaired_metadata { ", метаданные NSRR" } else { "" },
                            dt * 1000.0
                        );
                    }
                }
                Err(e) => {
                    eprintln!("Ошибка восстановления: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "l" => {
            let arc = Path::new(positional[1]);
            match archive::list_any_archive(arc, password.as_deref()) {
                Ok(info) => {
                    println!(
                        "Архив: {} | Формат: {} | Размер: {} байт | Распакован: {} байт{}",
                        arc.display(),
                        info.format,
                        info.archive_size,
                        info.total_uncompressed,
                        if info.encrypted { " | [ЗАШИФРОВАН]" } else { "" }
                    );
                    println!("{:>12}  {:>8}  {}", "Размер", "CRC32", "Путь");
                    println!("{}", "-".repeat(60));
                    for e in &info.entries {
                        if e.is_dir {
                            println!("{:>12}  {:>8}  {}/", "<DIR>", "-", e.path);
                        } else {
                            println!("{:>12}  {:08X}  {}", e.size, e.crc32, e.path);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Ошибка: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "x" => {
            if positional.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let arc = Path::new(positional[1]);
            let dest = Path::new(positional[2]);
            let selected: Vec<String> = positional[3..].iter().map(|s| (*s).to_string()).collect();
            let t0 = Instant::now();
            let res = if selected.is_empty() {
                archive::extract_any_archive(arc, dest, password.as_deref(), |_, _, _, _| {})
            } else {
                archive::extract_selected_from_archive(arc, dest, password.as_deref(), &selected, |_, _, _, _| {})
            };
            match res {
                Ok((files, bytes)) => {
                    let dt = t0.elapsed().as_secs_f64();
                    println!(
                        "Извлечено: {} файлов ({} байт) в {} за {:.1} мс",
                        files,
                        bytes,
                        dest.display(),
                        dt * 1000.0
                    );
                }
                Err(e) => {
                    eprintln!("Ошибка: {}", e);
                    std::process::exit(1);
                }
            }
        }
        "c" | "cn" | "cf" => {
            if positional.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let in_arg = positional[1];
            let out_arg = positional[2];
            let in_is_stdin = in_arg == "-";
            let out_is_stdout = out_arg == "-";
            let in_path = Path::new(in_arg);
            let out_path = Path::new(out_arg);
            if !in_is_stdin && !out_is_stdout {
                if let Err(e) = archive::ensure_distinct_paths(in_path, out_path) {
                    eprintln!("Ошибка: {}", e);
                    std::process::exit(1);
                }
            }
            let mode = match cmd {
                "cn" => CompressMode::BwtNs,
                "cf" => CompressMode::Lzp,
                _ => preset_mode,
            };
            let use_framed_stream = if in_is_stdin {
                true
            } else {
                match fs::metadata(in_path) {
                    Ok(m) => m.len() > STREAM_SINGLE_FILE_THRESHOLD,
                    Err(e) => {
                        eprintln!("Ошибка чтения {}: {}", in_path.display(), e);
                        std::process::exit(1);
                    }
                }
            };
            let t0 = Instant::now();
            let (in_len, out_len, stats) = if use_framed_stream {
                let chunk_size = (block_size.saturating_mul(4))
                    .clamp(64 * 1024 * 1024, STREAM_SINGLE_FILE_THRESHOLD as usize);
                let run_with_reader = |r: &mut dyn io::Read| -> Result<(u64, u64, BlockStats), String> {
                    if out_is_stdout {
                        let stdout = io::stdout();
                        let mut bw = io::BufWriter::with_capacity(256 * 1024, stdout.lock());
                        codec::compress_stream_framed(r, &mut bw, mode, block_size, chunk_size)
                    } else {
                        let inp_opt = if in_is_stdin { None } else { Some(in_path) };
                        archive::write_atomic_distinct_with(inp_opt, out_path, |bw| {
                            codec::compress_stream_framed(r, bw, mode, block_size, chunk_size)
                        })
                    }
                };
                let res = if in_is_stdin {
                    let stdin = io::stdin();
                    let mut br = BufReader::with_capacity(256 * 1024, stdin.lock());
                    run_with_reader(&mut br)
                } else {
                    match File::open(in_path) {
                        Ok(f) => {
                            let mut br = BufReader::with_capacity(256 * 1024, f);
                            run_with_reader(&mut br)
                        }
                        Err(e) => Err(format!("Ошибка чтения {}: {}", in_path.display(), e)),
                    }
                };
                match res {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("Ошибка: {}", e);
                        std::process::exit(1);
                    }
                }
            } else {
                let data = match fs::read(in_path) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("Ошибка чтения {}: {}", in_path.display(), e);
                        std::process::exit(1);
                    }
                };
                let (comp, stats) =
                    codec::compress_bytes_with_progress(&data, mode, block_size, |_, _, _, _| {});
                if out_is_stdout {
                    let stdout = io::stdout();
                    let mut lock = stdout.lock();
                    if let Err(e) = lock.write_all(&comp).and_then(|_| lock.flush()) {
                        eprintln!("Ошибка записи stdout: {}", e);
                        std::process::exit(1);
                    }
                } else if let Err(e) = archive::write_atomic_distinct_file(in_path, out_path, &comp) {
                    eprintln!("Ошибка: {}", e);
                    std::process::exit(1);
                }
                (data.len() as u64, comp.len() as u64, stats)
            };
            let dt = t0.elapsed().as_secs_f64();
            let ratio = if in_len == 0 { 0.0 } else { out_len as f64 / in_len as f64 * 100.0 };
            let bpb = if in_len == 0 { 0.0 } else { out_len as f64 * 8.0 / in_len as f64 };
            let speed = (in_len as f64 / 1_048_576.0) / dt.max(0.0001);
            let msg = format!(
                "Сжато [{}]: {} -> {} байт ({:.2}%, {:.3} бит/байт) за {:.1} мс ({:.1} МБ/с) [блоки: {}]",
                cmd, in_len, out_len, ratio, bpb, dt * 1000.0, speed, format_blocks(stats)
            );
            if out_is_stdout { eprintln!("{}", msg); } else { println!("{}", msg); }
        }
        "d" => {
            if positional.len() < 3 {
                print_usage();
                std::process::exit(1);
            }
            let in_arg = positional[1];
            let out_arg = positional[2];
            let in_is_stdin = in_arg == "-";
            let out_is_stdout = out_arg == "-";
            let in_path = Path::new(in_arg);
            let out_path = Path::new(out_arg);
            if !in_is_stdin && !out_is_stdout {
                if let Err(e) = archive::ensure_distinct_paths(in_path, out_path) {
                    eprintln!("Ошибка: {}", e);
                    std::process::exit(1);
                }
            }
            let t0 = Instant::now();
            let run_with_reader = |r: &mut dyn io::Read| -> Result<(u64, u64), String> {
                if out_is_stdout {
                    let stdout = io::stdout();
                    let mut bw = io::BufWriter::with_capacity(256 * 1024, stdout.lock());
                    codec::decompress_stream_auto(r, &mut bw)
                } else {
                    let inp_opt = if in_is_stdin { None } else { Some(in_path) };
                    archive::write_atomic_distinct_with(inp_opt, out_path, |bw| {
                        codec::decompress_stream_auto(r, bw)
                    })
                }
            };
            let res = if in_is_stdin {
                let stdin = io::stdin();
                let mut br = BufReader::with_capacity(256 * 1024, stdin.lock());
                run_with_reader(&mut br)
            } else {
                match File::open(in_path) {
                    Ok(f) => {
                        let mut br = BufReader::with_capacity(256 * 1024, f);
                        run_with_reader(&mut br)
                    }
                    Err(e) => Err(format!("Ошибка чтения {}: {}", in_path.display(), e)),
                }
            };
            let (in_len, out_len) = match res {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("Ошибка распаковки: {}", e);
                    std::process::exit(1);
                }
            };
            let dt = t0.elapsed().as_secs_f64();
            let speed = (out_len as f64 / 1_048_576.0) / dt.max(0.0001);
            let msg = format!(
                "Распаковано: {} -> {} байт за {:.1} мс ({:.1} МБ/с)",
                in_len, out_len, dt * 1000.0, speed
            );
            if out_is_stdout { eprintln!("{}", msg); } else { println!("{}", msg); }
        }
        "t" | "tn" | "tf" => {
            let target_path = Path::new(positional[1]);
            let looks_like_archive = cmd == "t" && !mode_explicit && block_mb_opt.is_none() && {
                let lower = target_path.to_string_lossy().to_ascii_lowercase();
                let by_ext = lower.ends_with(".nsc")
                    || lower.ends_with(".001")
                    || lower.ends_with(".zip")
                    || lower.ends_with(".7z")
                    || lower.ends_with(".tar")
                    || lower.ends_with(".tgz")
                    || lower.ends_with(".tar.gz");
                let by_magic = File::open(target_path)
                    .ok()
                    .and_then(|mut f| {
                        let mut m = [0u8; 4];
                        io::Read::read_exact(&mut f, &mut m).ok().map(|_| m)
                    })
                    .is_some_and(|m| matches!(&m, b"NSCA" | b"NS12" | b"NS11" | b"NS1F"));
                password.is_some() || by_ext || by_magic
            };
            if looks_like_archive {
                let t0 = Instant::now();
                let is_ns1f = File::open(target_path)
                    .ok()
                    .and_then(|mut f| {
                        let mut m = [0u8; 4];
                        io::Read::read_exact(&mut f, &mut m).ok().map(|_| m == *b"NS1F")
                    })
                    .unwrap_or(false);
                if is_ns1f {
                    let res = File::open(target_path)
                        .map_err(|e| format!("Ошибка чтения {}: {}", target_path.display(), e))
                        .and_then(|f| {
                            let mut br = BufReader::with_capacity(256 * 1024, f);
                            let mut sink = io::sink();
                            codec::decompress_stream_auto(&mut br, &mut sink)
                        });
                    match res {
                        Ok((in_len, out_len)) => {
                            let dt = t0.elapsed().as_secs_f64();
                            println!(
                                "Проверка потока OK: {} ({} -> {} байт) за {:.1} мс",
                                target_path.display(),
                                in_len,
                                out_len,
                                dt * 1000.0
                            );
                        }
                        Err(e) => {
                            eprintln!("Ошибка проверки целостности: {}", e);
                            std::process::exit(1);
                        }
                    }
                } else {
                    match archive::test_any_archive(target_path, password.as_deref(), |_, _, _, _| {}) {
                        Ok((files, bytes)) => {
                            let dt = t0.elapsed().as_secs_f64();
                            println!(
                                "Проверка архива OK: {} | файлов: {} ({} байт), CRC32/AEAD OK | {:.1} мс",
                                target_path.display(),
                                files,
                                bytes,
                                dt * 1000.0
                            );
                        }
                        Err(e) => {
                            eprintln!("Ошибка проверки целостности: {}", e);
                            std::process::exit(1);
                        }
                    }
                }
                return;
            }
            let mode = match cmd {
                "tn" => CompressMode::BwtNs,
                "tf" => CompressMode::Lzp,
                _ => preset_mode,
            };
            let data = match fs::read(positional[1]) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Ошибка чтения {}: {}", positional[1], e);
                    std::process::exit(1);
                }
            };
            let t0 = Instant::now();
            let (comp, stats) =
                codec::compress_bytes_with_progress(&data, mode, block_size, |_, _, _, _| {});
            let dt_c = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            let dec = match codec::decompress_bytes_with_progress(&comp, |_, _, _, _| {}) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Ошибка распаковки: {}", e);
                    std::process::exit(1);
                }
            };
            let dt_d = t1.elapsed().as_secs_f64();

            let ok = dec == data;
            let ratio = if data.is_empty() { 0.0 } else { comp.len() as f64 / data.len() as f64 * 100.0 };
            let bpb = if data.is_empty() { 0.0 } else { comp.len() as f64 * 8.0 / data.len() as f64 };
            println!(
                "[{}] {}: {} -> {} байт ({:.2}%, {:.3} бит/байт) | сж: {:.1} мс, расп: {:.1} мс | блоки: [{}] | {}",
                cmd, positional[1], data.len(), comp.len(), ratio, bpb, dt_c * 1000.0, dt_d * 1000.0,
                format_blocks(stats), if ok { "OK (100%)" } else { "MISMATCH!" }
            );
            if !ok { std::process::exit(1); }
        }
        _ => {
            print_usage();
            std::process::exit(1);
        }
    }
}
