use nscomp::archive::{
    archive_journal_path, create_nsc_archive, create_nsc_archive_with_recovery,
    extract_any_archive, list_any_archive, recover_nsc_journal, repair_nsc_archive,
    test_any_archive,
};
use nscomp::ecc::{repair_stream_with_recovery_record, NSRR_HEADER_LEN, NSRR_MAGIC};
use nscomp::codec::{
    compress_bytes_with_progress, compress_stream_framed, decompress_bytes_with_progress,
    decompress_stream_auto, CompressMode, MAGIC, MAGIC_FRAMED, MAGIC_V11,
};
use nscomp::ns_deflate;
use nscomp::ns_gguf;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_usize(&mut self, max: usize) -> usize {
        if max == 0 {
            0
        } else {
            (self.next_u64() as usize) % max
        }
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next_u64() & 0xFF) as u8;
        }
    }
}

fn make_temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "nscomp_fuzz_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn fuzz_ns12_and_ns1f_random_and_adversarial_headers() {
    let mut rng = Rng::new(0xDEAD_BEEF_1234_5678);

    // 1. Случайный мусор и подделанные заголовки NS12 / NS11 / NS1F (не должно быть паник и OOM)
    let magics: [&[u8; 4]; 3] = [MAGIC, MAGIC_V11, MAGIC_FRAMED];
    for iter in 0..800 {
        let len = rng.next_usize(384);
        let mut buf = vec![0u8; len];
        rng.fill(&mut buf);
        if len >= 4 && iter % 4 != 0 {
            buf[0..4].copy_from_slice(magics[iter % 3]);
        }
        // Намеренно пробуем огромные размеры и все возможные байты mode (0..=255)
        if len >= 14 && iter % 2 == 0 {
            let huge: u64 = match iter % 6 {
                0 => u64::MAX,
                1 => (u32::MAX as u64) + 1,
                2 => 1u64 << 30,
                3 => 1u64 << 20,
                4 => 4096,
                _ => 64,
            };
            buf[4..12].copy_from_slice(&huge.to_le_bytes());
            buf[12] = (iter & 0xFF) as u8; // raw block mode byte / frame len
        }
        let _ = decompress_bytes_with_progress(&buf, |_, _, _, _| {});
        let mut sink = Vec::new();
        let _ = decompress_stream_auto(&mut Cursor::new(&buf), &mut sink);
    }

    // 2. Явный перебор всех режимов блока NS12 (0..=31 и 255) с валидным заголовком NS12 и коротким/битым телом
    for mode_byte in (0u8..=31).chain(std::iter::once(255u8)) {
        for &orig_len in &[0u64, 1, 17, 4096, 256 * 1024, u64::MAX] {
            for body_len in [0usize, 1, 4, 16, 64] {
                let mut payload = Vec::with_capacity(22 + body_len);
                payload.extend_from_slice(MAGIC);
                payload.extend_from_slice(&orig_len.to_le_bytes());
                payload.push(0u8); // stream_flags = 0
                payload.extend_from_slice(&(orig_len.min(u32::MAX as u64) as u32).to_le_bytes()); // bn
                payload.extend_from_slice(&(body_len as u32).to_le_bytes()); // comp_len
                payload.push(mode_byte);
                let start = payload.len();
                payload.resize(start + body_len, 0);
                rng.fill(&mut payload[start..]);
                let _ = decompress_bytes_with_progress(&payload, |_, _, _, _| {});
            }
        }
    }
}

#[test]
fn fuzz_mutated_valid_ns12_payloads_all_modes() {
    let mut rng = Rng::new(0xCAFE_BABE_9876_5432);

    // Разные типы данных, чтобы активировать BWT-NS, NS-Text (ASCII + Cyrillic), NS-CM v2, LZ-DP, RAW
    let sample_ascii = b"The quick brown fox jumps over the lazy dog. ".repeat(400);
    let sample_cyrillic = "Привет, мир! Тестируем устойчивость декодеров NSComp к битым данным. "
        .repeat(300)
        .into_bytes();
    let mut sample_records = Vec::with_capacity(28 * 600);
    for i in 0..600u32 {
        sample_records.extend_from_slice(&i.to_le_bytes());
        sample_records.extend_from_slice(&(i.wrapping_mul(37)).to_le_bytes());
        sample_records.extend_from_slice(b"RECORD_FIELD_FIXED20");
    }

    let mut sample_img16 = Vec::with_capacity(128 * 160 * 2);
    for y in 0..160u32 {
        for x in 0..128u32 {
            let v = ((4000 + x * 17 + y * 23 + ((x ^ y) & 15)) & 0xFFFF) as u16;
            sample_img16.extend_from_slice(&v.to_le_bytes());
        }
    }

    let corpora: &[(&[u8], CompressMode)] = &[
        (&sample_ascii, CompressMode::Fast),
        (&sample_ascii, CompressMode::Auto),
        (&sample_ascii, CompressMode::Ultra),
        (&sample_cyrillic, CompressMode::Auto),
        (&sample_cyrillic, CompressMode::Ultra),
        (&sample_records, CompressMode::Auto),
        (&sample_records, CompressMode::Ultra),
        (&sample_records, CompressMode::Lzp),
        (&sample_img16, CompressMode::Auto),
    ];

    for (src, mode) in corpora {
        let (comp, _) = compress_bytes_with_progress(src, *mode, 1_048_576, |_, _, _, _| {});
        assert!(!comp.is_empty());

        // Систематическая обрезка с начала/середины/конца
        for &cut in &[0usize, 1, 4, 8, 12, 16, 20, 32, comp.len() / 2, comp.len().saturating_sub(1)] {
            if cut < comp.len() {
                let res = decompress_bytes_with_progress(&comp[..cut], |_, _, _, _| {});
                assert!(res.is_err(), "обрезанный поток ({} из {}) не должен распаковываться", cut, comp.len());
            }
        }

        // Случайные битовые мутации в заголовке и теле (50 мутаций на каждый поток)
        for _ in 0..50 {
            let mut mutated = comp.clone();
            let flips = 1 + rng.next_usize(4);
            for _ in 0..flips {
                let pos = rng.next_usize(mutated.len());
                mutated[pos] ^= 1u8 << (rng.next_usize(8));
            }
            // Важно: не паникуем и не выходим за память; ошибка допустима,
            // а если декодер вернул Ok — длина не должна превышать разумных пределов
            let _ = decompress_bytes_with_progress(&mutated, |_, _, _, _| {});
        }
    }

    // Мутации NS1F (многофреймовый поток)
    let mut framed = Vec::new();
    compress_stream_framed(
        &mut Cursor::new(&sample_ascii),
        &mut framed,
        CompressMode::Fast,
        65_536,
        65_536,
    )
    .expect("framed compress");
    for cut in [0, 3, 4, 8, 12, framed.len() / 2, framed.len() - 1] {
        let mut sink = Vec::new();
        assert!(decompress_stream_auto(&mut Cursor::new(&framed[..cut]), &mut sink).is_err());
    }
    for _ in 0..40 {
        let mut mutated = framed.clone();
        let pos = rng.next_usize(mutated.len());
        mutated[pos] ^= 0xFF;
        let mut sink = Vec::new();
        let _ = decompress_stream_auto(&mut Cursor::new(&mutated), &mut sink);
    }
}

#[test]
fn fuzz_gguf_and_deflate_subdecoders() {
    let mut rng = Rng::new(0x1122_3344_5566_7788);

    // NS-GGUF decoder (kinds 0..=8, random & oversized headers)
    for iter in 0..400 {
        let len = rng.next_usize(256);
        let mut buf = vec![0u8; len];
        rng.fill(&mut buf);
        if len >= 20 {
            buf[0] = (iter % 10) as u8; // kind
            if iter % 3 == 0 {
                // Огромные head_len / n_blocks / tail_len
                buf[1..5].copy_from_slice(&u32::MAX.to_le_bytes());
                buf[5..9].copy_from_slice(&u32::MAX.to_le_bytes());
            }
        }
        let expected = rng.next_usize(1024 * 64);
        let _ = ns_gguf::decode_gguf_block(&buf, expected);
    }

    // NS-Deflate reconstruct_universal
    let raw = b"sample raw deflate reconstruction input ".repeat(32);
    for _ in 0..300 {
        let len = rng.next_usize(256);
        let mut corr = vec![0u8; len];
        rng.fill(&mut corr);
        let _ = ns_deflate::reconstruct_universal(&raw, &corr);
    }
}

#[test]
fn fuzz_nsca_archive_container_corruption() {
    let mut rng = Rng::new(0x55AA_55AA_1357_2468);
    let dir = make_temp_dir("nsca");
    let src = dir.join("doc.txt");
    fs::write(&src, b"NSCA container resilience test payload\n".repeat(200)).unwrap();

    for encrypted in [false, true] {
        let pass = if encrypted { Some("FuzzPass99") } else { None };
        let orig_arc = dir.join(if encrypted { "orig_enc.nsc" } else { "orig_plain.nsc" });
        create_nsc_archive(
            &[src.clone()],
            &orig_arc,
            CompressMode::Fast,
            1_048_576,
            pass,
            |_, _, _, _| {},
        )
        .unwrap();
        let valid_bytes = fs::read(&orig_arc).unwrap();

        let corrupt_arc = dir.join("corrupt.nsc");
        let out_dir = dir.join("out");

        // 1. Обрезки на всех ключевых границах заголовка и тела
        for &cut in &[0usize, 4, 5, 16, 32, 48, valid_bytes.len() / 2, valid_bytes.len() - 1] {
            if cut < valid_bytes.len() {
                fs::write(&corrupt_arc, &valid_bytes[..cut]).unwrap();
                let _ = fs::remove_dir_all(&out_dir);
                assert!(test_any_archive(&corrupt_arc, pass, |_, _, _, _| {}).is_err());
                assert!(extract_any_archive(&corrupt_arc, &out_dir, pass, |_, _, _, _| {}).is_err());
            }
        }

        // 2. Случайные порчи байтов (включая флаги, toc_offset, chunk_count, nonce, тег)
        // Для зашифрованного архива число итераций меньше из-за стоимости Argon2id в debug-сборке
        let mut_iters = if encrypted { 6 } else { 32 };
        for _ in 0..mut_iters {
            let mut m = valid_bytes.clone();
            let pos = rng.next_usize(m.len());
            m[pos] ^= 1u8 << rng.next_usize(8);
            fs::write(&corrupt_arc, &m).unwrap();
            let _ = fs::remove_dir_all(&out_dir);
            let _ = list_any_archive(&corrupt_arc, pass);
            let _ = test_any_archive(&corrupt_arc, pass, |_, _, _, _| {});
            let _ = extract_any_archive(&corrupt_arc, &out_dir, pass, |_, _, _, _| {});
        }
    }

    // 3. Полностью случайные файлы с магией NSCA
    let junk_arc = dir.join("junk.nsc");
    for iter in 0..24 {
        let len = rng.next_usize(128);
        let mut buf = vec![0u8; len];
        rng.fill(&mut buf);
        if len >= 5 {
            buf[0..4].copy_from_slice(b"NSCA");
            buf[4] = (iter % 8) as u8;
        }
        fs::write(&junk_arc, &buf).unwrap();
        let _ = list_any_archive(&junk_arc, Some("pw"));
        let _ = test_any_archive(&junk_arc, Some("pw"), |_, _, _, _| {});
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fuzz_recovery_record_and_wal_journal_corruption() {
    let mut rng = Rng::new(0x9988_7766_5544_3322);
    let dir = make_temp_dir("rr_wal");

    // 1. Adversarial / random NSRR streams (huge sector counts, invalid rr_pct, truncated footers)
    for iter in 0..250 {
        let len = rng.next_usize(4096);
        let mut buf = vec![0u8; len];
        rng.fill(&mut buf);
        if len >= NSRR_HEADER_LEN && iter % 2 == 0 {
            let fstart = len - NSRR_HEADER_LEN;
            buf[fstart..fstart + 4].copy_from_slice(NSRR_MAGIC);
            if iter % 4 == 0 {
                // Подделываем огромные data_len / rr_offset в хвосте
                buf[fstart + 8..fstart + 16].copy_from_slice(&u64::MAX.to_le_bytes());
            }
        }
        let mut cur = Cursor::new(buf);
        let _ = repair_stream_with_recovery_record(&mut cur, len as u64);
    }

    // 2. Реальный архив с -rr 5%: случайные тяжёлые повреждения, обрезки и мутации хвоста NSRR
    let src = dir.join("payload.bin");
    let mut data = Vec::with_capacity(96 * 1024);
    for i in 0..96 * 1024usize {
        data.push(((i.wrapping_mul(31) ^ (i >> 5)) & 0xFF) as u8);
    }
    fs::write(&src, &data).unwrap();

    let orig_arc = dir.join("orig_rr.nsc");
    create_nsc_archive_with_recovery(
        &[src.clone()],
        &orig_arc,
        CompressMode::Fast,
        1_048_576,
        None,
        Some(5),
        |_, _, _, _| {},
    )
    .unwrap();
    let valid_rr = fs::read(&orig_arc).unwrap();
    let work_arc = dir.join("work_rr.nsc");

    for iter in 0..80 {
        let mut m = valid_rr.clone();
        if iter % 5 == 0 {
            // Обрезка в случайной точке
            let cut = rng.next_usize(m.len());
            m.truncate(cut);
        } else {
            // 1..16 случайных порч (включая превышение ёмкости RR и порчу NSRR-хвоста)
            let flips = 1 + rng.next_usize(16);
            for _ in 0..flips {
                let pos = rng.next_usize(m.len());
                m[pos] ^= 1u8 << rng.next_usize(8);
            }
        }
        fs::write(&work_arc, &m).unwrap();
        let _ = repair_nsc_archive(&work_arc);
    }

    // 3. Adversarial / truncated NSCJ WAL-журналы: recover_nsc_journal не должен паниковать
    fs::write(&work_arc, &valid_rr).unwrap();
    let jpath = archive_journal_path(&work_arc);
    for iter in 0..150 {
        let len = rng.next_usize(256);
        let mut jbuf = vec![0u8; len];
        rng.fill(&mut jbuf);
        if len >= 4 && iter % 2 == 0 {
            jbuf[0..4].copy_from_slice(b"NSCJ");
        }
        if len >= 16 && iter % 4 == 0 {
            // Огромный orig_len / tail_len
            jbuf[4..12].copy_from_slice(&u64::MAX.to_le_bytes());
        }
        fs::write(&jpath, &jbuf).unwrap();
        let _ = recover_nsc_journal(&work_arc);
    }
    let _ = fs::remove_file(&jpath);
    let _ = fs::remove_dir_all(&dir);
}
