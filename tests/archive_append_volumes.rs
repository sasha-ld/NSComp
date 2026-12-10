use nscomp::archive::{
    append_to_nsc_archive, archive_journal_path, create_nsc_archive, create_nsc_archive_volumes,
    create_nsc_archive_volumes_with_recovery, extract_any_archive, extract_selected_from_archive,
    list_any_archive, recover_nsc_journal, test_any_archive,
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

#[test]
fn volume_repack_cleans_stale_tail_and_failed_publish_preserves_old_set() {
    let dir = make_temp_dir("vol_tx");
    let big = dir.join("big.bin");
    let small = dir.join("small.bin");
    let d_big = pseudo_data(301, 400_000);
    let d_small = pseudo_data(302, 10_000);
    fs::write(&big, &d_big).unwrap();
    fs::write(&small, &d_small).unwrap();

    let base = dir.join("pkg.nsc");
    // 1. Создаём комплект из >= 3 томов (.001, .002, .003...)
    let (_, vols_big) = create_nsc_archive_volumes(
        &[big.clone()],
        &base,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    )
    .expect("create initial 3+ volume set");
    assert!(vols_big.len() >= 3);
    let old_vol1_bytes = fs::read(&vols_big[0]).unwrap();
    let old_vol2_bytes = fs::read(&vols_big[1]).unwrap();
    let stale_tail = vols_big.last().unwrap().clone();

    // 2. Перепаковываем с меньшим числом томов (1–2 тома): старый лишний том должен быть удалён,
    //    а новый архив должен открываться и проверяться без ошибок!
    let (_, vols_small) = create_nsc_archive_volumes(
        &[small.clone()],
        &base,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    )
    .expect("repack into fewer volumes");
    assert!(vols_small.len() < vols_big.len());
    assert!(!stale_tail.exists(), "старый лишний том {} остался на диске!", stale_tail.display());
    let (tested, _) = test_any_archive(&vols_small[0], None, |_, _, _, _| {}).expect("test repacked volumes");
    assert_eq!(tested, 1);

    // 3. Откат при отказе записи второго тома: создаём папку на месте .002 (при существующем .001),
    //    пытаемся записать большой комплект -> отказ, а существующий .001 сохранён байт-в-байт!
    let base2 = dir.join("rollback.nsc");
    let (_, vols_init) = create_nsc_archive_volumes(
        &[small.clone()],
        &base2,
        CompressMode::Fast,
        1_048_576,
        None,
        128 * 1024,
        |_, _, _, _| {},
    )
    .expect("create single-vol .001");
    assert_eq!(vols_init.len(), 1);
    let saved_v1 = fs::read(&vols_init[0]).unwrap();
    let blocker_v2 = dir.join("rollback.nsc.002");
    fs::create_dir(&blocker_v2).unwrap();

    let res = create_nsc_archive_volumes(
        &[big.clone()],
        &base2,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    );
    assert!(res.is_err(), "запись тома поверх каталога должна завершиться ошибкой");
    assert!(vols_init[0].exists(), "существующий первый том был удалён при отказе записи второго!");
    assert_eq!(fs::read(&vols_init[0]).unwrap(), saved_v1);
    assert_ne!(old_vol1_bytes, old_vol2_bytes);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn volume_creation_rejects_overwriting_input_file() {
    let dir = make_temp_dir("vol_self_overwrite");
    let base = dir.join("self.nsc");
    let inp_v1 = dir.join("self.nsc.001");
    let inp_v2 = dir.join("self.nsc.002");
    let orig_v1 = pseudo_data(401, 90_000);
    let orig_v2 = pseudo_data(402, 90_000);
    fs::write(&inp_v1, &orig_v1).unwrap();
    fs::write(&inp_v2, &orig_v2).unwrap();

    // Попытка перезаписать входной файл первым или вторым томом должна быть отклонена
    let err1 = create_nsc_archive_volumes(
        &[inp_v1.clone(), inp_v2.clone()],
        &base,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    );
    assert!(err1.is_err(), "создание томов не должно перезаписывать входной файл .001/.002");
    assert_eq!(fs::read(&inp_v1).unwrap(), orig_v1);
    assert_eq!(fs::read(&inp_v2).unwrap(), orig_v2);

    // И если входной файл только .002 (а .001 ещё не существует), то второй том тоже не должен его перезаписать
    fs::remove_file(&inp_v1).unwrap();
    let other = dir.join("other.bin");
    let orig_other = pseudo_data(403, 120_000);
    fs::write(&other, &orig_other).unwrap();
    let err2 = create_nsc_archive_volumes(
        &[other.clone(), inp_v2.clone()],
        &base,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    );
    assert!(err2.is_err(), "создание второго тома не должно перезаписывать входной файл .002");
    assert_eq!(fs::read(&inp_v2).unwrap(), orig_v2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn extract_multivolume_protects_all_volumes_from_overwrite() {
    let dir = make_temp_dir("vol_extract_guard");
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    // Файл в архиве имеет имя второго тома: "split.nsc.002"
    let payload_file = src_dir.join("split.nsc.002");
    let payload = pseudo_data(501, 150_000);
    fs::write(&payload_file, &payload).unwrap();

    let arc_dir = dir.join("arc");
    fs::create_dir_all(&arc_dir).unwrap();
    let base = arc_dir.join("split.nsc");
    let (_, vols) = create_nsc_archive_volumes(
        &[payload_file],
        &base,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    )
    .expect("create 2+ volumes");
    assert!(vols.len() >= 2);
    let vol2_before = fs::read(&vols[1]).unwrap();

    // Попытка извлечь архив прямо в arc_dir (где лежит split.nsc.002) должна завершиться ошибкой
    let res = extract_any_archive(&vols[0], &arc_dir, None, |_, _, _, _| {});
    assert!(res.is_err(), "извлечение не должно перезаписывать второй том собственного архива");
    assert_eq!(fs::read(&vols[1]).unwrap(), vol2_before, "второй том архива был повреждён!");
    test_any_archive(&vols[0], None, |_, _, _, _| {}).expect("архив должен остаться целым");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wal_append_refuses_to_overwrite_foreign_journal_file() {
    let dir = make_temp_dir("wal_foreign");
    let f1 = dir.join("a.txt");
    let f2 = dir.join("b.txt");
    fs::write(&f1, b"hello alpha").unwrap();
    fs::write(&f2, b"hello beta").unwrap();

    let arc = dir.join("data.nsc");
    create_nsc_archive(&[f1], &arc, CompressMode::Fast, 1_048_576, None, |_, _, _, _| {}).unwrap();

    // Создаём обычный пользовательский файл по пути <archive>.nscomp-journal
    let jpath = archive_journal_path(&arc);
    let foreign_content = b"user important notes - do not delete or overwrite!\n";
    fs::write(&jpath, foreign_content).unwrap();

    assert!(
        recover_nsc_journal(&arc).is_err(),
        "recover_nsc_journal не должен молча удалять чужой файл .nscomp-journal"
    );
    assert_eq!(fs::read(&jpath).unwrap(), foreign_content);

    assert!(
        append_to_nsc_archive(&arc, &[f2], CompressMode::Fast, 1_048_576, None, |_, _, _, _| {}).is_err(),
        "append_to_nsc_archive не должен перезаписывать чужой файл .nscomp-journal"
    );
    assert_eq!(fs::read(&jpath).unwrap(), foreign_content);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn volume_repack_rejects_unconfirmed_tail_files_and_preserves_them_and_cleans_readonly() {
    let dir = make_temp_dir("vol_edge_cases");
    let big = dir.join("big.bin");
    let small = dir.join("small.bin");
    fs::write(&big, pseudo_data(601, 200_000)).unwrap();
    fs::write(&small, pseudo_data(602, 10_000)).unwrap();

    // 1. Посторонний .002 при отсутствии .001: публикация и 1-томного, и 2-томного архива
    //    обязана вернуть ошибку и сохранить посторонний .002 байт-в-байт!
    let base_no_v1 = dir.join("nov1.nsc");
    let foreign_v2_a = dir.join("nov1.nsc.002");
    let foreign_bytes_a = b"unrelated user file named .002 without .001\n";
    fs::write(&foreign_v2_a, foreign_bytes_a).unwrap();
    let res_a1 = create_nsc_archive_volumes(
        &[small.clone()],
        &base_no_v1,
        CompressMode::Fast,
        1_048_576,
        None,
        128 * 1024,
        |_, _, _, _| {},
    );
    assert!(res_a1.is_err(), "1 том: нельзя удалять посторонний .002 при отсутствии .001");
    assert_eq!(fs::read(&foreign_v2_a).unwrap(), foreign_bytes_a);
    assert!(!dir.join("nov1.nsc.001").exists());

    let res_a2 = create_nsc_archive_volumes(
        &[big.clone()],
        &base_no_v1,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    );
    assert!(res_a2.is_err(), "2 тома: нельзя перезаписывать посторонний .002 при отсутствии .001");
    assert_eq!(fs::read(&foreign_v2_a).unwrap(), foreign_bytes_a);
    assert!(!dir.join("nov1.nsc.001").exists(), ".001 не должен публиковаться при ошибке");

    // 2. Посторонний .002 рядом с корректным однотомным .001: перепаковка и в 1 том, и в 2 тома
    //    обязана вернуть ошибку и сохранить как .001, так и посторонний .002 байт-в-байт!
    let base_single = dir.join("single.nsc");
    let (_, single_vols) = create_nsc_archive_volumes(
        &[small.clone()],
        &base_single,
        CompressMode::Fast,
        1_048_576,
        None,
        128 * 1024,
        |_, _, _, _| {},
    )
    .expect("create valid single-volume .001");
    assert_eq!(single_vols.len(), 1);
    let single_v1_before = fs::read(&single_vols[0]).unwrap();
    let foreign_v2_b = dir.join("single.nsc.002");
    let foreign_bytes_b = b"unrelated user file sitting next to single-volume .001\n";
    fs::write(&foreign_v2_b, foreign_bytes_b).unwrap();

    let res_b1 = create_nsc_archive_volumes(
        &[small.clone()],
        &base_single,
        CompressMode::Fast,
        1_048_576,
        None,
        128 * 1024,
        |_, _, _, _| {},
    );
    assert!(res_b1.is_err(), "1 том: нельзя удалять посторонний .002 рядом с однотомным .001");
    assert_eq!(fs::read(&foreign_v2_b).unwrap(), foreign_bytes_b);
    assert_eq!(fs::read(&single_vols[0]).unwrap(), single_v1_before);

    let res_b2 = create_nsc_archive_volumes(
        &[big.clone()],
        &base_single,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    );
    assert!(res_b2.is_err(), "2 тома: нельзя перезаписывать посторонний .002 рядом с однотомным .001");
    assert_eq!(fs::read(&foreign_v2_b).unwrap(), foreign_bytes_b);
    assert_eq!(fs::read(&single_vols[0]).unwrap(), single_v1_before);

    // 3. Пропуск в нумерации (.001 существует, .002 нет, .003 существует): перепаковка в 2 тома
    //    должна завершиться ошибкой, т.к. .003 не подтверждён, и сохранить .003 байт-в-байт!
    let base_gap = dir.join("gap.nsc");
    let gap_v1 = dir.join("gap.nsc.001");
    let gap_v3 = dir.join("gap.nsc.003");
    fs::write(&gap_v1, b"stale v1").unwrap();
    fs::write(&gap_v3, b"unconfirmed v3 after gap").unwrap();
    let res_gap = create_nsc_archive_volumes(
        &[big.clone()],
        &base_gap,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    );
    assert!(res_gap.is_err(), "перепаковка в 2 тома при неподтверждённом .003 должна завершиться ошибкой");
    assert_eq!(fs::read(&gap_v3).unwrap(), b"unconfirmed v3 after gap");

    // 4. Подтверждённый старый многотомный архив с readonly .001: перепаковка в 1 том корректно
    //    удаляет read-only бэкап и подтверждённый .002 без мусорных .nscomp_tmp_*!
    let base_ro = dir.join("roset.nsc");
    let (_, ro_vols) = create_nsc_archive_volumes(
        &[big],
        &base_ro,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    )
    .expect("create 2-volume set");
    assert_eq!(ro_vols.len(), 2);
    let mut perms = fs::metadata(&ro_vols[0]).unwrap().permissions();
    perms.set_readonly(true);
    fs::set_permissions(&ro_vols[0], perms).unwrap();

    let (_, ro_new) = create_nsc_archive_volumes(
        &[small.clone()],
        &base_ro,
        CompressMode::Fast,
        1_048_576,
        None,
        128 * 1024,
        |_, _, _, _| {},
    )
    .expect("repack confirmed 2-volume set with readonly .001 into 1 volume");
    assert_eq!(ro_new.len(), 1);
    assert!(!ro_vols[1].exists(), "подтверждённый старый .002 должен быть удалён");
    let leftover_tmps: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().contains("nscomp"))
        .collect();
    assert!(leftover_tmps.is_empty(), "остались временные бэкапы: {:?}", leftover_tmps);
    test_any_archive(&ro_new[0], None, |_, _, _, _| {}).expect("новый 1-томный архив должен быть читаемым");

    // 5. Чужой каталог на месте хвостового тома .002 при перепаковке в 1 том не должен переноситься!
    let base_dir = dir.join("taildir.nsc");
    let td_v1 = dir.join("taildir.nsc.001");
    let td_v2_dir = dir.join("taildir.nsc.002");
    fs::write(&td_v1, b"old v1").unwrap();
    fs::create_dir(&td_v2_dir).unwrap();
    let inside_file = td_v2_dir.join("keep.txt");
    fs::write(&inside_file, b"important user dir content").unwrap();

    let res = create_nsc_archive_volumes(
        &[small],
        &base_dir,
        CompressMode::Fast,
        1_048_576,
        None,
        128 * 1024,
        |_, _, _, _| {},
    );
    assert!(res.is_err(), "перепаковка не должна трогать чужой каталог на месте .002");
    assert!(td_v2_dir.is_dir(), "чужой каталог .002 был перемещён или удалён!");
    assert_eq!(fs::read(&inside_file).unwrap(), b"important user dir content");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn append_rejects_hardlink_to_self_direct_and_nested() {
    let dir = make_temp_dir("append_hardlink");
    let f1 = dir.join("init.txt");
    fs::write(&f1, b"initial content").unwrap();

    let arc = dir.join("self.nsc");
    create_nsc_archive(&[f1], &arc, CompressMode::Fast, 1_048_576, None, |_, _, _, _| {}).unwrap();

    let hl_direct = dir.join("alias.dat");
    if fs::hard_link(&arc, &hl_direct).is_ok() {
        assert!(
            append_to_nsc_archive(&arc, &[hl_direct], CompressMode::Fast, 1_048_576, None, |_, _, _, _| {})
                .is_err(),
            "дозапись должна отклонять прямую жёсткую ссылку на сам архив"
        );
    }

    let nested_dir = dir.join("sub");
    fs::create_dir_all(&nested_dir).unwrap();
    let hl_nested = nested_dir.join("nested_alias.dat");
    if fs::hard_link(&arc, &hl_nested).is_ok() {
        assert!(
            append_to_nsc_archive(&arc, &[nested_dir], CompressMode::Fast, 1_048_576, None, |_, _, _, _| {})
                .is_err(),
            "дозапись должна отклонять жёсткую ссылку на сам архив внутри входной папки"
        );
    }

    test_any_archive(&arc, None, |_, _, _, _| {}).expect("архив должен остаться нетронутым");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn volume_repack_rejects_mismatched_same_size_volume_from_other_archive() {
    let dir = make_temp_dir("vol_mix_same_size");
    let f_a = dir.join("a.bin");
    let f_b = dir.join("b.bin");
    let f_small = dir.join("small.bin");
    // Высокоэнтропийные несжимаемые данные одинакового размера (> 64 КиБ -> RAW -> ровно 2 тома
    // с абсолютно одинаковой длиной .001 и .002 у архивов A и B!)
    let make_incomp = |mut x: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        for b in &mut out {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (x >> 33) as u8;
        }
        out
    };
    fs::write(&f_a, make_incomp(0x1111_2222_3333_4444, 90_000)).unwrap();
    fs::write(&f_b, make_incomp(0x5555_6666_7777_8888, 90_000)).unwrap();
    fs::write(&f_small, b"tiny replacement payload").unwrap();

    let base_a = dir.join("arch_a.nsc");
    let base_b = dir.join("arch_b.nsc");
    let (_, vols_a) = create_nsc_archive_volumes(
        &[f_a],
        &base_a,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    )
    .expect("create archive A");
    let (_, vols_b) = create_nsc_archive_volumes(
        &[f_b],
        &base_b,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        |_, _, _, _| {},
    )
    .expect("create archive B");
    assert_eq!(vols_a.len(), 2);
    assert_eq!(vols_b.len(), 2);
    assert_eq!(
        fs::metadata(&vols_a[1]).unwrap().len(),
        fs::metadata(&vols_b[1]).unwrap().len(),
        "тома .002 должны иметь одинаковую длину для воспроизведения сценария"
    );

    // Подменяем второй том архива A вторым томом из другого архива B того же размера
    let b_vol2_bytes = fs::read(&vols_b[1]).unwrap();
    let a_vol1_bytes = fs::read(&vols_a[0]).unwrap();
    fs::write(&vols_a[1], &b_vol2_bytes).unwrap();
    assert!(test_any_archive(&vols_a[0], None, |_, _, _, _| {}).is_err());

    // Перепаковка A в 1 том обязана вернуть ошибку и сохранить оба файла A.001 и чужой .002 байт-в-байт!
    let res = create_nsc_archive_volumes(
        &[f_small],
        &base_a,
        CompressMode::Fast,
        1_048_576,
        None,
        128 * 1024,
        |_, _, _, _| {},
    );
    assert!(
        res.is_err(),
        "перепаковка не должна удалять чужой том .002 от другого архива того же размера"
    );
    assert_eq!(fs::read(&vols_a[0]).unwrap(), a_vol1_bytes, "A.001 не должен измениться");
    assert_eq!(fs::read(&vols_a[1]).unwrap(), b_vol2_bytes, "чужой .002 не должен быть удалён или изменён");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn volume_repack_rejects_mismatched_nsrr_parity_only_volume() {
    let dir = make_temp_dir("vol_mix_nsrr_parity");
    let make_incomp = |mut x: u64, len: usize| -> Vec<u8> {
        let mut out = vec![0u8; len];
        for b in &mut out {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (x >> 33) as u8;
        }
        out
    };
    // ~1.4 МиБ несжимаемых данных + -rr 10% -> ~150+ КиБ области чётности NSRR -> при томе 64 КиБ
    // предпоследний том целиком состоит из секторов чётности NSRR (между защищёнными данными и хвостом)!
    let f_a = dir.join("pa.bin");
    let f_b = dir.join("pb.bin");
    let f_small = dir.join("small.bin");
    fs::write(&f_a, make_incomp(0xAAAA_BBBB_CCCC_DDDD, 1_450_000)).unwrap();
    fs::write(&f_b, make_incomp(0x1234_5678_9ABC_DEF0, 1_450_000)).unwrap();
    fs::write(&f_small, b"tiny replacement").unwrap();

    let base_a = dir.join("rr_a.nsc");
    let base_b = dir.join("rr_b.nsc");
    let (_, vols_a) = create_nsc_archive_volumes_with_recovery(
        &[f_a],
        &base_a,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        Some(10),
        |_, _, _, _| {},
    )
    .expect("create RR archive A");
    let (_, vols_b) = create_nsc_archive_volumes_with_recovery(
        &[f_b],
        &base_b,
        CompressMode::Fast,
        1_048_576,
        None,
        64 * 1024,
        Some(10),
        |_, _, _, _| {},
    )
    .expect("create RR archive B");
    assert_eq!(vols_a.len(), vols_b.len());
    assert!(vols_a.len() >= 25, "ожидалось >= 25 томов, получено {}", vols_a.len());

    // Предпоследний том целиком находится внутри области чётности NSRR (после данных и до футера)
    let parity_vol_idx = vols_a.len() - 2;
    assert_eq!(
        fs::metadata(&vols_a[parity_vol_idx]).unwrap().len(),
        fs::metadata(&vols_b[parity_vol_idx]).unwrap().len()
    );
    let b_parity_bytes = fs::read(&vols_b[parity_vol_idx]).unwrap();
    let a_v1_bytes = fs::read(&vols_a[0]).unwrap();
    fs::write(&vols_a[parity_vol_idx], &b_parity_bytes).unwrap();

    // Перепаковка A в 1 том обязана обнаружить чужой том чётности NSRR, вернуть ошибку
    // и сохранить все файлы (включая чужой том чётности) байт-в-байт!
    let res = create_nsc_archive_volumes(
        &[f_small],
        &base_a,
        CompressMode::Fast,
        1_048_576,
        None,
        128 * 1024,
        |_, _, _, _| {},
    );
    assert!(
        res.is_err(),
        "перепаковка не должна удалять чужой том чётности NSRR из другого архива"
    );
    assert_eq!(fs::read(&vols_a[0]).unwrap(), a_v1_bytes);
    assert_eq!(fs::read(&vols_a[parity_vol_idx]).unwrap(), b_parity_bytes);

    let _ = fs::remove_dir_all(&dir);
}
