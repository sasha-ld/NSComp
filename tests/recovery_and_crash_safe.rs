use nscomp::archive::{
    append_to_nsc_archive_with_options, archive_journal_path, create_nsc_archive,
    create_nsc_archive_volumes_with_recovery, create_nsc_archive_with_recovery,
    extract_any_archive, list_any_archive, repair_nsc_archive, test_any_archive,
};
use nscomp::codec::CompressMode;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(name: &str) -> PathBuf {
    let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "nscomp_rr_test_{}_{}_{}",
        name,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn make_pseudo_data(len: usize, seed: u32) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut s = seed;
    for (i, b) in out.iter_mut().enumerate() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        // Смесь повторяемых блоков и энтропии, чтобы архив хорошо сжимался и имел заметный размер
        *b = if (i & 31) < 20 {
            ((i / 32) as u8).wrapping_add((i & 15) as u8)
        } else {
            (s >> 24) as u8
        };
    }
    out
}

#[test]
fn recovery_record_repairs_plain_and_encrypted_archives_after_severe_damage() {
    let dir = temp_dir("rr_plain_enc");
    let src1 = dir.join("alpha.bin");
    let src2 = dir.join("beta.txt");
    let d1 = make_pseudo_data(600_000, 0x1111_2222);
    let d2 = "Строка для проверки восстановления NSRR Reed-Solomon ECC!\n".repeat(4000).into_bytes();
    fs::write(&src1, &d1).unwrap();
    fs::write(&src2, &d2).unwrap();

    // 1. Обычный (незашифрованный) архив с -rr 5%
    let arc_plain = dir.join("plain_rr.nsc");
    create_nsc_archive_with_recovery(
        &[src1.clone(), src2.clone()],
        &arc_plain,
        CompressMode::Fast,
        256 * 1024,
        None,
        Some(5),
        |_, _, _, _| {},
    )
    .unwrap();

    let info = list_any_archive(&arc_plain, None).unwrap();
    assert!(info.format.contains("RR 5%"), "expected RR 5% in format: {}", info.format);
    assert_eq!(info.entries.len(), 2);

    let orig_bytes = fs::read(&arc_plain).unwrap();
    let mut damaged = orig_bytes.clone();
    // Стираем заголовок NSCA (первые 32 байта), портим середину данных и портим футер NSRR!
    for b in &mut damaged[0..32] {
        *b = 0x00;
    }
    let mid = damaged.len() / 3;
    for b in &mut damaged[mid..mid + 4096] {
        *b ^= 0xFF;
    }
    let end = damaged.len();
    for b in &mut damaged[end - 48..end] {
        *b = 0xAA;
    }
    fs::write(&arc_plain, &damaged).unwrap();

    // До ремонта архив не должен читаться
    assert!(list_any_archive(&arc_plain, None).is_err());

    // Ремонт должен побайтово восстановить весь архив
    let rep = repair_nsc_archive(&arc_plain).expect("plain RR repair failed");
    assert!(rep.had_recovery_record);
    assert!(!rep.had_journal_recovery);
    assert!(rep.verified_ok);
    assert!(rep.repaired_data_sectors >= 2);
    assert_eq!(fs::read(&arc_plain).unwrap(), orig_bytes);

    let out_dir = dir.join("out_plain");
    extract_any_archive(&arc_plain, &out_dir, None, |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out_dir.join("alpha.bin")).unwrap(), d1);
    assert_eq!(fs::read(out_dir.join("beta.txt")).unwrap(), d2);
    test_any_archive(&arc_plain, None, |_, _, _, _| {}).unwrap();

    // 2. Зашифрованный архив с -rr 5%: ремонт НЕ требует пароля!
    let arc_enc = dir.join("enc_rr.nsc");
    create_nsc_archive_with_recovery(
        &[src1.clone(), src2.clone()],
        &arc_enc,
        CompressMode::Fast,
        256 * 1024,
        Some("secret-rr-pass"),
        Some(5),
        |_, _, _, _| {},
    )
    .unwrap();

    let orig_enc = fs::read(&arc_enc).unwrap();
    let mut dmg_enc = orig_enc.clone();
    // Портим salt/nonce в заголовке + зашифрованные данные
    dmg_enc[6] ^= 0x80;
    dmg_enc[20] ^= 0x40;
    let mid_e = dmg_enc.len() / 2;
    for b in &mut dmg_enc[mid_e..mid_e + 2048] {
        *b ^= 0x5A;
    }
    fs::write(&arc_enc, &dmg_enc).unwrap();

    assert!(list_any_archive(&arc_enc, Some("secret-rr-pass")).is_err());
    let rep_e = repair_nsc_archive(&arc_enc).expect("encrypted RR repair must succeed without password");
    assert!(rep_e.verified_ok);
    assert!(rep_e.repaired_data_sectors >= 2);
    assert_eq!(fs::read(&arc_enc).unwrap(), orig_enc);

    let out_enc = dir.join("out_enc");
    extract_any_archive(&arc_enc, &out_enc, Some("secret-rr-pass"), |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out_enc.join("alpha.bin")).unwrap(), d1);
    assert_eq!(fs::read(out_enc.join("beta.txt")).unwrap(), d2);

    // 3. Повреждения сверх лимита чётности должны чисто возвращать Err
    let mut ruined = orig_bytes.clone();
    for b in &mut ruined[0..(orig_bytes.len() / 2)] {
        *b ^= 0xCC;
    }
    fs::write(&arc_plain, &ruined).unwrap();
    assert!(repair_nsc_archive(&arc_plain).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn append_preserves_recovery_record_for_wal_safe_and_encrypted() {
    let dir = temp_dir("rr_append");
    let f1 = dir.join("one.bin");
    let f2 = dir.join("two.bin");
    let f3 = dir.join("three.bin");
    let d1 = make_pseudo_data(220_000, 1);
    let d2 = make_pseudo_data(220_000, 2);
    let d3 = make_pseudo_data(220_000, 3);
    fs::write(&f1, &d1).unwrap();
    fs::write(&f2, &d2).unwrap();
    fs::write(&f3, &d3).unwrap();

    // Plain + RR -> append (WAL) -> append (--safe) -> damage new chunk -> repair -> extract all
    let arc = dir.join("app_rr.nsc");
    create_nsc_archive_with_recovery(&[f1.clone()], &arc, CompressMode::Fast, 256 * 1024, None, Some(4), |_, _, _, _| {})
        .unwrap();
    append_to_nsc_archive_with_options(&arc, &[f2.clone()], CompressMode::Fast, 256 * 1024, None, false, |_, _, _, _| {})
        .unwrap();
    assert!(!archive_journal_path(&arc).exists(), "journal must be removed after successful append");
    append_to_nsc_archive_with_options(&arc, &[f3.clone()], CompressMode::Fast, 256 * 1024, None, true, |_, _, _, _| {})
        .unwrap();

    let info = list_any_archive(&arc, None).unwrap();
    assert!(info.format.contains("RR 4%"));
    assert_eq!(info.entries.len(), 3);

    // Портим область в конце данных (где лежат новые чанки и TOC)
    let mut raw = fs::read(&arc).unwrap();
    let pos_dmg = raw.len() * 3 / 4;
    for b in &mut raw[pos_dmg..pos_dmg + 512] {
        *b ^= 0xFF;
    }
    fs::write(&arc, &raw).unwrap();

    let rep = repair_nsc_archive(&arc).expect("repair after append+RR failed");
    assert!(rep.verified_ok && rep.repaired_data_sectors >= 1);
    let out = dir.join("out_all");
    extract_any_archive(&arc, &out, None, |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out.join("one.bin")).unwrap(), d1);
    assert_eq!(fs::read(out.join("two.bin")).unwrap(), d2);
    assert_eq!(fs::read(out.join("three.bin")).unwrap(), d3);

    // Encrypted + RR -> append -> damage -> repair -> extract
    let arc_e = dir.join("app_enc_rr.nsc");
    create_nsc_archive_with_recovery(
        &[f1.clone()],
        &arc_e,
        CompressMode::Fast,
        256 * 1024,
        Some("pw123"),
        Some(4),
        |_, _, _, _| {},
    )
    .unwrap();
    append_to_nsc_archive_with_options(
        &arc_e,
        &[f2.clone()],
        CompressMode::Fast,
        256 * 1024,
        Some("pw123"),
        false,
        |_, _, _, _| {},
    )
    .unwrap();
    let mut raw_e = fs::read(&arc_e).unwrap();
    let p_e = raw_e.len() / 2;
    raw_e[p_e] ^= 0xFF;
    fs::write(&arc_e, &raw_e).unwrap();
    let rep_e = repair_nsc_archive(&arc_e).expect("repair encrypted append+RR failed");
    assert!(rep_e.verified_ok && rep_e.repaired_data_sectors >= 1);
    let out_e = dir.join("out_enc_all");
    extract_any_archive(&arc_e, &out_e, Some("pw123"), |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out_e.join("one.bin")).unwrap(), d1);
    assert_eq!(fs::read(out_e.join("two.bin")).unwrap(), d2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wal_journal_recovers_interrupted_append_bit_for_bit() {
    let dir = temp_dir("wal_crash");
    let f1 = dir.join("orig.bin");
    let f2 = dir.join("new.bin");
    let d1 = make_pseudo_data(180_000, 0xCAFE);
    let d2 = make_pseudo_data(50_000, 0xBEEF);
    fs::write(&f1, &d1).unwrap();
    fs::write(&f2, &d2).unwrap();

    let arc = dir.join("crashed.nsc");
    create_nsc_archive(&[f1.clone()], &arc, CompressMode::Fast, 256 * 1024, None, |_, _, _, _| {}).unwrap();
    let orig_bytes = fs::read(&arc).unwrap();
    let old_flags = orig_bytes[4];
    let old_toc_offset = u64::from_le_bytes(orig_bytes[5..13].try_into().unwrap());
    let old_chunk_count = u32::from_le_bytes(orig_bytes[13..17].try_into().unwrap());
    let old_archive_size = orig_bytes.len() as u64;
    let old_tail = &orig_bytes[old_toc_offset as usize..];

    // Формируем валидный WAL-журнал NSCJ (как перед началом записи на месте)
    let jpath = archive_journal_path(&arc);
    let mut jbuf = Vec::new();
    jbuf.extend_from_slice(b"NSCJ");
    jbuf.push(1u8);
    jbuf.push(old_flags);
    jbuf.extend_from_slice(&0u16.to_le_bytes());
    jbuf.extend_from_slice(&old_archive_size.to_le_bytes());
    jbuf.extend_from_slice(&old_toc_offset.to_le_bytes());
    jbuf.extend_from_slice(&old_chunk_count.to_le_bytes());
    jbuf.extend_from_slice(&(old_tail.len() as u32).to_le_bytes());
    jbuf.extend_from_slice(old_tail);
    let mut h = crc32fast::Hasher::new();
    h.update(&jbuf);
    jbuf.extend_from_slice(&h.finalize().to_le_bytes());
    fs::write(&jpath, &jbuf).unwrap();

    // Симулируем жёсткий SIGKILL в самый критический момент:
    // TOC на old_toc_offset уже перезаписан мусором новых чанков, файл удлинён, а заголовок поломан наполовину!
    {
        let mut rw = OpenOptions::new().read(true).write(true).open(&arc).unwrap();
        rw.seek(SeekFrom::Start(old_toc_offset)).unwrap();
        rw.write_all(&vec![0xDEu8; old_tail.len() + 12_345]).unwrap();
        rw.seek(SeekFrom::Start(5)).unwrap();
        rw.write_all(&[0x11, 0x22, 0x33, 0x44]).unwrap(); // полузаписанный toc_offset!
        rw.flush().unwrap();
    }

    // Обычное чтение должно выдать ошибку с подсказкой про `nscomp r`, а повторный `u` должен отказаться
    let list_err = list_any_archive(&arc, None).unwrap_err();
    assert!(list_err.contains("nscomp r"), "expected recovery hint in error: {}", list_err);
    assert!(append_to_nsc_archive_with_options(&arc, &[f2.clone()], CompressMode::Fast, 256 * 1024, None, false, |_, _, _, _| {}).is_err());

    // `repair_nsc_archive` (nscomp r) должен побайтово откатить архив к исходному состоянию
    let rep = repair_nsc_archive(&arc).expect("WAL journal recovery must succeed");
    assert!(rep.had_journal_recovery);
    assert!(!rep.had_recovery_record);
    assert!(rep.verified_ok);
    assert!(!jpath.exists(), "journal must be cleaned up after rollback");
    assert_eq!(fs::read(&arc).unwrap(), orig_bytes, "rolled-back archive must match original byte-for-byte");

    // Проверяем, что исходные файлы извлекаются без единой ошибки
    let out = dir.join("out_recovered");
    extract_any_archive(&arc, &out, None, |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out.join("orig.bin")).unwrap(), d1);

    // Заодно проверяем, что после отката можно нормально выполнить `nscomp u`
    append_to_nsc_archive_with_options(&arc, &[f2.clone()], CompressMode::Fast, 256 * 1024, None, false, |_, _, _, _| {}).unwrap();
    let mut f = OpenOptions::new().read(true).open(&arc).unwrap();
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).unwrap();
    assert_eq!(&magic, b"NSCA");
    assert_eq!(list_any_archive(&arc, None).unwrap().entries.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn damaged_rr_tail_still_allows_extract_and_reports_metadata_repair() {
    let dir = temp_dir("rr_tail_only");
    let f1 = dir.join("doc.bin");
    let d1 = make_pseudo_data(300_000, 0x4242);
    fs::write(&f1, &d1).unwrap();

    let arc = dir.join("tail_rr.nsc");
    create_nsc_archive_with_recovery(&[f1], &arc, CompressMode::Fast, 256 * 1024, None, Some(5), |_, _, _, _| {})
        .unwrap();
    let orig = fs::read(&arc).unwrap();

    // Портим ТОЛЬКО последние 40 байт (футер NSRR), не трогая данные архива
    let mut dmg = orig.clone();
    let n = dmg.len();
    for b in &mut dmg[n - 40..n] {
        *b ^= 0xFF;
    }
    fs::write(&arc, &dmg).unwrap();

    // `l`, `x`, `t` должны работать без ошибок даже при битом хвосте RR!
    let info = list_any_archive(&arc, None).expect("list must work when only RR tail is damaged");
    assert!(info.format.contains("хвост RR повреждён"), "unexpected format: {}", info.format);
    let out = dir.join("out");
    extract_any_archive(&arc, &out, None, |_, _, _, _| {}).expect("extract must work when only RR tail is damaged");
    assert_eq!(fs::read(out.join("doc.bin")).unwrap(), d1);
    test_any_archive(&arc, None, |_, _, _, _| {}).expect("test must work when only RR tail is damaged");

    // `r` должен починить метаданные и честно выставить repaired_metadata = true
    let rep = repair_nsc_archive(&arc).expect("repair tail must succeed");
    assert!(rep.verified_ok);
    assert_eq!(rep.repaired_data_sectors, 0);
    assert_eq!(rep.repaired_parity_sectors, 0);
    assert!(rep.repaired_metadata, "repaired_metadata must be true when footer was fixed");
    assert_eq!(fs::read(&arc).unwrap(), orig);

    // Повторный `r` уже не должен сообщать о ремонте метаданных
    let rep2 = repair_nsc_archive(&arc).expect("second verify must succeed");
    assert!(!rep2.repaired_metadata);
    assert_eq!(rep2.repaired_data_sectors, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multivolume_encrypted_archive_with_rr_repairs_in_place() {
    let dir = temp_dir("rr_multivol_enc");
    let f1 = dir.join("part_a.bin");
    let f2 = dir.join("part_b.bin");
    let d1 = make_pseudo_data(400_000, 0xAAAA);
    let d2 = make_pseudo_data(400_000, 0xBBBB);
    fs::write(&f1, &d1).unwrap();
    fs::write(&f2, &d2).unwrap();

    let base = dir.join("split_enc.nsc");
    let (_sum, vols) = create_nsc_archive_volumes_with_recovery(
        &[f1, f2],
        &base,
        CompressMode::Fast,
        256 * 1024,
        Some("multi-pass"),
        128 * 1024, // тома по 128 КиБ -> несколько томов .001, .002, .003, ...
        Some(5),
        |_, _, _, _| {},
    )
    .unwrap();
    assert!(vols.len() >= 3, "expected >= 3 volumes, got {}", vols.len());

    let orig_vols: Vec<Vec<u8>> = vols.iter().map(|p| fs::read(p).unwrap()).collect();

    // Портим одновременно:
    // - том .001 (первые 20 байт заголовка + salt!)
    // - том .002 (2 КиБ шифртекста в середине!)
    // - последний том (футер NSRR в самом конце!)
    {
        let mut v0 = orig_vols[0].clone();
        for b in &mut v0[0..20] {
            *b = 0;
        }
        fs::write(&vols[0], &v0).unwrap();

        let mut v1 = orig_vols[1].clone();
        for b in &mut v1[4096..6144] {
            *b ^= 0x5A;
        }
        fs::write(&vols[1], &v1).unwrap();

        let last_i = vols.len() - 1;
        let mut vl = orig_vols[last_i].clone();
        let ln = vl.len();
        for b in &mut vl[ln - 32..ln] {
            *b = 0xEE;
        }
        fs::write(&vols[last_i], &vl).unwrap();
    }

    assert!(extract_any_archive(&vols[0], &dir.join("bad_out"), Some("multi-pass"), |_, _, _, _| {}).is_err());

    // Ремонтируем многотомный зашифрованный архив прямо на месте БЕЗ пароля!
    let rep = repair_nsc_archive(&vols[0]).expect("multi-volume encrypted RR repair must succeed");
    assert!(rep.verified_ok);
    assert!(rep.repaired_data_sectors >= 2);
    assert!(rep.repaired_metadata);

    for (p, expected) in vols.iter().zip(orig_vols.iter()) {
        assert_eq!(&fs::read(p).unwrap(), expected, "volume {} must match original byte-for-byte", p.display());
    }

    let out = dir.join("out_mv");
    extract_any_archive(&vols[0], &out, Some("multi-pass"), |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out.join("part_a.bin")).unwrap(), d1);
    assert_eq!(fs::read(out.join("part_b.bin")).unwrap(), d2);
    test_any_archive(&vols[0], Some("multi-pass"), |_, _, _, _| {}).unwrap();

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tiny_and_empty_archives_with_rr_repair_and_safe_append() {
    let dir = temp_dir("rr_tiny_empty");
    let empty_file = dir.join("empty.txt");
    let tiny_file = dir.join("tiny.txt");
    let extra_file = dir.join("extra.txt");
    fs::write(&empty_file, b"").unwrap();
    fs::write(&tiny_file, b"tiny-nsrr!").unwrap();
    fs::write(&extra_file, b"hello").unwrap();

    // 1. Архив из одного 0-байтного файла с -rr 3%
    let arc_empty = dir.join("empty_rr.nsc");
    create_nsc_archive_with_recovery(
        &[empty_file.clone()],
        &arc_empty,
        CompressMode::Auto,
        256 * 1024,
        None,
        Some(3),
        |_, _, _, _| {},
    )
    .unwrap();
    let orig_empty = fs::read(&arc_empty).unwrap();
    let info_empty = list_any_archive(&arc_empty, None).unwrap();
    assert!(info_empty.format.contains("RR 3%"), "unexpected format: {}", info_empty.format);
    assert_eq!(info_empty.entries.len(), 1);
    assert_eq!(info_empty.entries[0].size, 0);

    // Портим заголовок NSCA и футер NSRR на крошечном архиве (сектор 256 Б, 1 полоса)
    let mut dmg_empty = orig_empty.clone();
    for b in &mut dmg_empty[0..16] {
        *b ^= 0xFF;
    }
    let end_e = dmg_empty.len();
    for b in &mut dmg_empty[end_e - 24..end_e] {
        *b = 0x55;
    }
    fs::write(&arc_empty, &dmg_empty).unwrap();
    assert!(list_any_archive(&arc_empty, None).is_err());

    let rep_empty = repair_nsc_archive(&arc_empty).expect("empty-file RR repair must succeed");
    assert!(rep_empty.had_recovery_record);
    assert!(rep_empty.verified_ok);
    assert!(rep_empty.repaired_data_sectors >= 1);
    assert!(rep_empty.repaired_metadata);
    assert_eq!(fs::read(&arc_empty).unwrap(), orig_empty);

    let out_empty = dir.join("out_empty");
    extract_any_archive(&arc_empty, &out_empty, None, |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out_empty.join("empty.txt")).unwrap(), b"");
    test_any_archive(&arc_empty, None, |_, _, _, _| {}).unwrap();

    // 2. Крошечный файл (10 байт) + -rr 5% + u --safe + повреждение + ремонт + проверка
    let arc_tiny = dir.join("tiny_rr.nsc");
    create_nsc_archive_with_recovery(
        &[tiny_file.clone()],
        &arc_tiny,
        CompressMode::Auto,
        256 * 1024,
        None,
        Some(5),
        |_, _, _, _| {},
    )
    .unwrap();
    append_to_nsc_archive_with_options(
        &arc_tiny,
        &[extra_file.clone()],
        CompressMode::Auto,
        256 * 1024,
        None,
        true,
        |_, _, _, _| {},
    )
    .unwrap();
    let orig_tiny = fs::read(&arc_tiny).unwrap();

    let mut dmg_tiny = orig_tiny.clone();
    dmg_tiny[0] ^= 0xAA;
    let idx = 40.min(dmg_tiny.len() - 1);
    dmg_tiny[idx] ^= 0x55;
    fs::write(&arc_tiny, &dmg_tiny).unwrap();
    assert!(test_any_archive(&arc_tiny, None, |_, _, _, _| {}).is_err());

    let rep_tiny = repair_nsc_archive(&arc_tiny).expect("tiny+safe-append RR repair must succeed");
    assert!(rep_tiny.verified_ok);
    assert!(rep_tiny.repaired_data_sectors >= 1);
    assert_eq!(fs::read(&arc_tiny).unwrap(), orig_tiny);

    let out_tiny = dir.join("out_tiny");
    extract_any_archive(&arc_tiny, &out_tiny, None, |_, _, _, _| {}).unwrap();
    assert_eq!(fs::read(out_tiny.join("tiny.txt")).unwrap(), b"tiny-nsrr!");
    assert_eq!(fs::read(out_tiny.join("extra.txt")).unwrap(), b"hello");
    test_any_archive(&arc_tiny, None, |_, _, _, _| {}).unwrap();

    let _ = fs::remove_dir_all(&dir);
}
