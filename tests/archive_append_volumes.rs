use nscomp::archive::{
    append_to_nsc_archive, create_nsc_archive, create_nsc_archive_volumes, extract_any_archive,
    extract_selected_from_archive, list_any_archive, test_any_archive,
};
use nscomp::codec::CompressMode;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

fn make_temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "nscomp_step3_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn pseudo_data(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if i % 64 < 32 {
            // Структурированный/текстовый фрагмент
            out.push(b'a' + ((i as u8).wrapping_add(seed as u8) % 26));
        } else {
            // Псевдослучайный байт, чтобы объём не схлопывался до пары КБ
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.push((x & 0xFF) as u8);
        }
    }
    out
}

#[test]
fn nsca_append_plain_preserves_old_chunks_and_extracts_all() {
    let dir = make_temp_dir("append_plain");
    let f1 = dir.join("alpha.txt");
    let f2 = dir.join("beta.bin");
    let sub = dir.join("sub");
    fs::create_dir_all(&sub).unwrap();
    let f3 = sub.join("gamma.txt");
    let f_empty = dir.join("empty.dat");

    let d1 = b"Hello NSComp! ".repeat(500);
    let d2 = pseudo_data(11, 120_000);
    let d3 = b"Appended nested file content\n".repeat(400);

    fs::write(&f1, &d1).unwrap();
    fs::write(&f2, &d2).unwrap();
    fs::write(&f3, &d3).unwrap();
    fs::write(&f_empty, b"").unwrap();

    let arc = dir.join("test.nsc");
    let s1 = create_nsc_archive(
        &[f1.clone(), f2.clone()],
        &arc,
        CompressMode::Fast,
        1_048_576,
        None,
        |_, _, _, _| {},
    )
    .expect("create initial archive");
    assert_eq!(s1.files_count, 2);

    // Сохраняем байты первого сжатого чанка (начиная с offset 17 до old_toc_offset),
    // чтобы доказать, что старый чанк вообще не пересжимался и остался побайтово тем же.
    let raw_before = fs::read(&arc).unwrap();
    let old_toc_off = u64::from_le_bytes(raw_before[5..13].try_into().unwrap()) as usize;
    let old_chunks_region = raw_before[17..old_toc_off].to_vec();

    // Дописываем папку sub/ и пустой файл
    let s2 = append_to_nsc_archive(
        &arc,
        &[sub.clone(), f_empty.clone()],
        CompressMode::Fast,
        1_048_576,
        None,
        |_, _, _, _| {},
    )
    .expect("append to archive");
    assert_eq!(s2.files_count, 2);
    assert_eq!(s2.dirs_count, 1);

    let raw_after = fs::read(&arc).unwrap();
    assert_eq!(
        &raw_after[17..old_toc_off],
        &old_chunks_region[..],
        "старые сжатые чанки должны остаться побайтово неизменными"
    );

    // Запрет дубликатов и самодобавления
    assert!(
        append_to_nsc_archive(&arc, &[f1.clone()], CompressMode::Fast, 1_048_576, None, |_, _, _, _| {})
            .is_err(),
        "дублирующийся файл должен отклоняться"
    );
    assert!(
        append_to_nsc_archive(&arc, &[arc.clone()], CompressMode::Fast, 1_048_576, None, |_, _, _, _| {})
            .is_err(),
        "добавление архива в самого себя должно отклоняться"
    );

    // Проверяем list, test, extract и selective extract
    let info = list_any_archive(&arc, None).unwrap();
    assert_eq!(info.entries.len(), 5); // alpha.txt, beta.bin, sub, sub/gamma.txt, empty.dat
    let (tested, _) = test_any_archive(&arc, None, |_, _, _, _| {}).unwrap();
    assert_eq!(tested, 4);

    let out_dir = dir.join("out");
    let (extracted, _) = extract_any_archive(&arc, &out_dir, None, |_, _, _, _| {}).unwrap();
    assert_eq!(extracted, 4);
    assert_eq!(fs::read(out_dir.join("alpha.txt")).unwrap(), d1);
    assert_eq!(fs::read(out_dir.join("beta.bin")).unwrap(), d2);
    assert_eq!(fs::read(out_dir.join("sub").join("gamma.txt")).unwrap(), d3);
    assert_eq!(fs::read(out_dir.join("empty.dat")).unwrap(), b"");

    let sel_dir = dir.join("sel");
    let (sel_cnt, _) = extract_selected_from_archive(
        &arc,
        &sel_dir,
        None,
        &["sub/gamma.txt".to_string()],
        |_, _, _, _| {},
    )
    .unwrap();
    assert_eq!(sel_cnt, 1);
    assert_eq!(fs::read(sel_dir.join("sub").join("gamma.txt")).unwrap(), d3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nsca_append_encrypted_rotates_nonce_and_salt() {
    let dir = make_temp_dir("append_enc");
    let f1 = dir.join("secret1.txt");
    let f2 = dir.join("secret2.bin");
    let d1 = b"Top secret payload 1\n".repeat(300);
    let d2 = pseudo_data(77, 90_000);
    fs::write(&f1, &d1).unwrap();
    fs::write(&f2, &d2).unwrap();

    let arc = dir.join("enc.nsc");
    let pass = "S3cr3t!Pass";
    create_nsc_archive(
        &[f1.clone()],
        &arc,
        CompressMode::Fast,
        1_048_576,
        Some(pass),
        |_, _, _, _| {},
    )
    .unwrap();

    let raw_before = fs::read(&arc).unwrap();
    let old_salt_and_nonce = raw_before[5..33].to_vec();

    // Без пароля и с неверным паролем — ошибка
    assert!(
        append_to_nsc_archive(&arc, &[f2.clone()], CompressMode::Fast, 1_048_576, None, |_, _, _, _| {})
            .is_err()
    );
    assert!(
        append_to_nsc_archive(
            &arc,
            &[f2.clone()],
            CompressMode::Fast,
            1_048_576,
            Some("wrong"),
            |_, _, _, _| {}
        )
        .is_err()
    );

    // С верным паролем — успех и свежий (salt, nonce_base)
    append_to_nsc_archive(
        &arc,
        &[f2.clone()],
        CompressMode::Fast,
        1_048_576,
        Some(pass),
        |_, _, _, _| {},
    )
    .expect("encrypted append");

    let raw_after = fs::read(&arc).unwrap();
    assert_ne!(
        &raw_after[5..33],
        &old_salt_and_nonce[..],
        "при дописывании в зашифрованный архив (salt, nonce_base) обязан обновиться"
    );

    let (tested, _) = test_any_archive(&arc, Some(pass), |_, _, _, _| {}).unwrap();
    assert_eq!(tested, 2);

    let out_dir = dir.join("out");
    extract_any_archive(&arc, &out_dir, Some(pass), |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out_dir.join("secret1.txt")).unwrap(), d1);
    assert_eq!(fs::read(out_dir.join("secret2.bin")).unwrap(), d2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nsca_split_volumes_plain_and_encrypted_roundtrip() {
    let dir = make_temp_dir("volumes");
    let f1 = dir.join("blob_a.bin");
    let f2 = dir.join("blob_b.bin");
    let d1 = pseudo_data(101, 220_000);
    let d2 = pseudo_data(202, 180_000);
    fs::write(&f1, &d1).unwrap();
    fs::write(&f2, &d2).unwrap();

    for encrypted in [false, true] {
        let pass = if encrypted { Some("VolPass#2026") } else { None };
        let base = dir.join(if encrypted { "multi_enc.nsc" } else { "multi.nsc" });
        let (summary, vols) = create_nsc_archive_volumes(
            &[f1.clone(), f2.clone()],
            &base,
            CompressMode::Fast,
            1_048_576,
            pass,
            64 * 1024, // 64 KiB -> должно получиться >= 3 томов
            |_, _, _, _| {},
        )
        .expect("create split volumes");

        assert!(vols.len() >= 3, "ожидалось >= 3 томов, получено {}", vols.len());
        let first_vol = &vols[0];
        assert!(first_vol.to_string_lossy().ends_with(".001"));

        // Проверяем суммарный размер томов == summary.archive_bytes
        let sum_sizes: u64 = vols.iter().map(|p| fs::metadata(p).unwrap().len()).sum();
        assert_eq!(sum_sizes, summary.archive_bytes);

        // list / test / extract / selective extract по первому тому `.001`
        let info = list_any_archive(first_vol, pass).expect("list multi-volume");
        assert!(info.format.contains("Multi-Volume"), "format={}", info.format);
        assert_eq!(info.entries.len(), 2);

        let (tested, _) = test_any_archive(first_vol, pass, |_, _, _, _| {}).expect("test multi-volume");
        assert_eq!(tested, 2);

        let out_dir = dir.join(if encrypted { "out_enc" } else { "out_plain" });
        let (cnt, _) = extract_any_archive(first_vol, &out_dir, pass, |_, _, _, _| {})
            .expect("extract multi-volume");
        assert_eq!(cnt, 2);
        assert_eq!(fs::read(out_dir.join("blob_a.bin")).unwrap(), d1);
        assert_eq!(fs::read(out_dir.join("blob_b.bin")).unwrap(), d2);

        let sel_dir = dir.join(if encrypted { "sel_enc" } else { "sel_plain" });
        let (sel_cnt, _) = extract_selected_from_archive(
            first_vol,
            &sel_dir,
            pass,
            &["blob_b.bin".to_string()],
            |_, _, _, _| {},
        )
        .expect("selective extract multi-volume");
        assert_eq!(sel_cnt, 1);
        assert_eq!(fs::read(sel_dir.join("blob_b.bin")).unwrap(), d2);

        // Дописывание в многотомный архив должно корректно отклоняться
        let f3 = dir.join("extra.txt");
        fs::write(&f3, b"extra").unwrap();
        assert!(
            append_to_nsc_archive(first_vol, &[f3], CompressMode::Fast, 1_048_576, pass, |_, _, _, _| {})
                .is_err()
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
