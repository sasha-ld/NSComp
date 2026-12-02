pub mod archive;
pub mod codec;
pub mod ns_deflate;
pub mod ns_gguf;
pub mod ns_jpeg;
pub mod ns_mp3;
#[allow(dead_code)]
mod ns_mp3_tables;
pub mod ns_wav;

#[cfg(test)]
mod tests {
    use crate::archive::{create_nsc_archive, extract_any_archive, list_any_archive};
    use crate::codec::{compress_bytes_with_progress, decompress_bytes_with_progress, CompressMode};
    use std::fs;

    fn roundtrip(data: &[u8], mode: CompressMode, block_size: usize) -> Vec<u8> {
        let (comp, _) = compress_bytes_with_progress(data, mode, block_size, |_, _, _, _| {});
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).expect("decompress failed");
        assert_eq!(dec, data, "roundtrip mismatch for mode");
        comp
    }

    #[test]
    fn empty_and_tiny_inputs() {
        for mode in [CompressMode::Auto, CompressMode::BwtNs, CompressMode::Lzp] {
            roundtrip(&[], mode, 1_048_576);
            roundtrip(&[42], mode, 1_048_576);
            roundtrip(b"ab", mode, 1_048_576);
            roundtrip(b"banana", mode, 1_048_576);
        }
    }

    #[test]
    fn repeating_and_alternating_patterns() {
        let same = vec![b'A'; 8192];
        let alt: Vec<u8> = b"abababab".iter().copied().cycle().take(8192).collect();
        for mode in [CompressMode::Auto, CompressMode::BwtNs, CompressMode::Lzp] {
            let c1 = roundtrip(&same, mode, 1_048_576);
            assert!(c1.len() < 100);
            let c2 = roundtrip(&alt, mode, 1_048_576);
            assert!(c2.len() < 120);
        }
    }

    #[test]
    fn text_and_code_compression() {
        let src = include_bytes!("codec.rs");
        let comp = roundtrip(src, CompressMode::Auto, 1_048_576);
        assert!(comp.len() < src.len() / 4, "expected >4x compression on Rust source");
    }

    #[test]
    fn random_noise_and_odd_period_repeats() {
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut next_byte = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s & 0xFF) as u8
        };

        let noise: Vec<u8> = (0..100_000).map(|_| next_byte()).collect();
        roundtrip(&noise, CompressMode::Auto, 65_536);

        let chunk: Vec<u8> = (0..65_537).map(|_| next_byte()).collect();
        let mut rep = Vec::with_capacity(65_537 * 6);
        for _ in 0..6 {
            rep.extend_from_slice(&chunk);
        }
        let comp = roundtrip(&rep, CompressMode::Auto, 131_072);
        assert!(comp.len() < chunk.len() + 4096);
    }

    #[test]
    fn dependent_pairs_max_mode() {
        let mut s = 0xCAFE_BABE_DEAD_BEEFu64;
        let mut cur = 0u8;
        let mut data = Vec::with_capacity(131_072);
        for _ in 0..131_072 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            cur = cur.wrapping_add((s & 0x1F) as u8);
            data.push(cur);
        }
        let comp = roundtrip(&data, CompressMode::BwtNs, 131_072);
        assert!(comp.len() < data.len() * 75 / 100);
    }

    #[test]
    fn multi_file_folder_and_password_roundtrip() {
        let tmp = std::env::temp_dir().join("nscomp_unit_test_v12");
        let _ = fs::remove_dir_all(&tmp);
        let src_dir = tmp.join("sample_dir");
        fs::create_dir_all(src_dir.join("sub/empty_dir")).unwrap();
        fs::write(src_dir.join("a.txt"), b"Hello NSComp solid archive! ".repeat(200)).unwrap();
        fs::write(src_dir.join("empty.bin"), b"").unwrap();
        fs::write(src_dir.join("sub/b.txt"), b"Hello NSComp solid archive! ".repeat(200)).unwrap();

        let arc_path = tmp.join("secret.nsc");
        let summary = create_nsc_archive(
            &[src_dir.clone()],
            &arc_path,
            CompressMode::Auto,
            1_048_576,
            Some("MySuperSecret123!"),
            |_, _, _, _| {},
        )
        .expect("pack failed");
        assert!(summary.encrypted);
        assert_eq!(summary.files_count, 3);

        // Без пароля даже список файлов недоступен!
        assert_eq!(
            list_any_archive(&arc_path, None).unwrap_err(),
            "PASSWORD_REQUIRED"
        );
        // Неверный пароль отклоняется!
        assert!(list_any_archive(&arc_path, Some("wrong_pass")).is_err());

        // С верным паролем видим оглавление и извлекаем с проверкой CRC32
        let info = list_any_archive(&arc_path, Some("MySuperSecret123!")).expect("list failed");
        assert!(info.encrypted);
        assert!(info.entries.iter().any(|e| e.path.ends_with("sub/b.txt")));

        let out_dir = tmp.join("extracted");
        let (fcnt, _) = extract_any_archive(&arc_path, &out_dir, Some("MySuperSecret123!"), |_, _, _, _| {})
            .expect("extract failed");
        assert_eq!(fcnt, 3);
        assert!(out_dir.join("sample_dir/sub/empty_dir").is_dir());
        assert_eq!(fs::read(out_dir.join("sample_dir/empty.bin")).unwrap(), b"");
        assert_eq!(
            fs::read(out_dir.join("sample_dir/a.txt")).unwrap(),
            fs::read(src_dir.join("a.txt")).unwrap()
        );
        assert_eq!(
            fs::read(out_dir.join("sample_dir/sub/b.txt")).unwrap(),
            fs::read(src_dir.join("sub/b.txt")).unwrap()
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn utf8_text_not_binary_and_lz_dualprob_plus_byte_shuffle() {
        // Русский UTF-8 текст НЕ должен классифицироваться как бинарный!
        let ru = "Привет, мир! Тестируем сжатие русского UTF-8 текста в NSComp v0.14. ".repeat(200);
        assert!(!crate::codec::is_binary_block(ru.as_bytes()));
        let (comp_ru, st_ru) = compress_bytes_with_progress(ru.as_bytes(), CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert_eq!(st_ru.bwt_ns, 1);
        assert_eq!(decompress_bytes_with_progress(&comp_ru, |_, _, _, _| {}).unwrap(), ru.as_bytes());

        // Массив f32 с плавным ростом -> проверяем Byte-Shuffle + точность roundtrip
        let mut floats = Vec::with_capacity(65_536);
        for i in 0..16_384u32 {
            let v = (i as f32) * 0.125 + ((i % 7) as f32) * 0.001;
            floats.extend_from_slice(&v.to_le_bytes());
        }
        assert!(crate::codec::is_binary_block(&floats));
        let comp_f = roundtrip(&floats, CompressMode::Auto, 1_048_576);
        assert!(comp_f.len() < floats.len() / 5, "expected >5x on f32 array, got {}", comp_f.len());

        // Синтетический бинарник с выровненными 4-байтными записями и повторами -> LZ-DualProb (mode = 4)
        let mut bin = Vec::with_capacity(131_072);
        for i in 0..32_768u32 {
            let w: u32 = if i % 5 == 0 { 0 } else { (i & 0xFF) | ((i % 13) << 16) };
            bin.extend_from_slice(&w.to_le_bytes());
        }
        let (comp_b, st_b) = compress_bytes_with_progress(&bin, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert!(st_b.lz + st_b.bwt_ns >= 1);
        assert_eq!(decompress_bytes_with_progress(&comp_b, |_, _, _, _| {}).unwrap(), bin);
    }

    #[test]
    fn deflate_zip_and_zlib_precomp_exact_repack() {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::{Cursor, Write};
        use zip::write::SimpleFileOptions;

        // 1. Синтетический DOCX/XLSX-подобный ZIP с несколькими XML-файлами
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
            for k in 0..5 {
                zw.start_file(format!("word/section_{}.xml", k), opts).unwrap();
                let mut xml = String::new();
                for row in 0..80 {
                    xml.push_str(&format!(
                        "<w:p><w:r><w:t>Section {} Row {}: NSComp transparent Deflate exact-repack test payload!</w:t></w:r></w:p>\n",
                        k, row
                    ));
                }
                zw.write_all(xml.as_bytes()).unwrap();
            }
            zw.finish().unwrap();
        }
        let zip_bytes = cursor.into_inner();
        let (comp_zip, st_zip) = compress_bytes_with_progress(&zip_bytes, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert_eq!(st_zip.precomp, 5, "expected all 5 Deflate streams to exact-repack");
        assert!(
            comp_zip.len() < zip_bytes.len() * 50 / 100,
            "expected >2x compression over already-deflated ZIP: {} -> {}",
            zip_bytes.len(),
            comp_zip.len()
        );
        let dec_zip = decompress_bytes_with_progress(&comp_zip, |_, _, _, _| {}).unwrap();
        assert_eq!(dec_zip, zip_bytes, "ZIP must restore 100% bit-for-bit!");

        // 2. Синтетический PDF-подобный файл с Zlib (/FlateDecode) потоками
        let mut pdf_like = b"%PDF-1.7\n".to_vec();
        for k in 0..3 {
            pdf_like.extend_from_slice(b"1 0 obj << /Filter /FlateDecode >> stream\n");
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(6));
            let mut text = String::new();
            for row in 0..80 {
                text.push_str(&format!(
                    "BT /F1 12 Tf (Page {} Line {}: NSComp Preflate Zlib test payload!) Tj ET\n",
                    k, row
                ));
            }
            enc.write_all(text.as_bytes()).unwrap();
            let zdata = enc.finish().unwrap();
            pdf_like.extend_from_slice(&zdata);
            pdf_like.extend_from_slice(b"\nendstream endobj\n");
        }
        let (comp_pdf, st_pdf) = compress_bytes_with_progress(&pdf_like, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert_eq!(st_pdf.precomp, 3, "expected all 3 Zlib streams to exact-repack");
        assert!(
            comp_pdf.len() < pdf_like.len() * 65 / 100,
            "expected strong recompression over Zlib PDF streams: {} -> {}",
            pdf_like.len(),
            comp_pdf.len()
        );
        let dec_pdf = decompress_bytes_with_progress(&comp_pdf, |_, _, _, _| {}).unwrap();
        assert_eq!(dec_pdf, pdf_like, "PDF/Zlib must restore 100% bit-for-bit!");
    }

    #[test]
    fn multi_idat_png_subtract_green_planar_med_roundtrip() {
        use crc32fast::Hasher as Crc32;
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;

        let w = 128usize;
        let h = 128usize;
        let bpp = 4usize; // RGBA 8-bit
        let row_bytes = w * bpp;
        let mut pixels = vec![0u8; h * row_bytes];
        for y in 0..h {
            for x in 0..w {
                let g = ((x * 2 + y) & 0xFF) as u8;
                let r = g.wrapping_add(((x ^ y) & 0x0F) as u8);
                let b = g.wrapping_sub(((x + y * 3) & 0x07) as u8);
                let a = 255u8;
                let off = y * row_bytes + x * bpp;
                pixels[off] = r;
                pixels[off + 1] = g;
                pixels[off + 2] = b;
                pixels[off + 3] = a;
            }
        }
        // Накладываем реальные PNG-фильтры 0..4 (None/Sub/Up/Average/Paeth) как настоящий PNG-кодер!
        let mut raw = Vec::with_capacity(h * (1 + row_bytes));
        for y in 0..h {
            let ft = (y % 5) as u8;
            raw.push(ft);
            let cur = y * row_bytes;
            for x in 0..row_bytes {
                let left = if x >= bpp { pixels[cur + x - bpp] } else { 0 };
                let up = if y > 0 { pixels[cur - row_bytes + x] } else { 0 };
                let ul = if y > 0 && x >= bpp { pixels[cur - row_bytes + x - bpp] } else { 0 };
                let pred = match ft {
                    0 => 0,
                    1 => left,
                    2 => up,
                    3 => (((left as u16) + (up as u16)) >> 1) as u8,
                    _ => {
                        let (a, b, c) = (left as i32, up as i32, ul as i32);
                        let p = a + b - c;
                        let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                        if pa <= pb && pa <= pc { left } else if pb <= pc { up } else { ul }
                    }
                };
                raw.push(pixels[cur + x].wrapping_sub(pred));
            }
        }
        let mut zenc = ZlibEncoder::new(Vec::new(), Compression::new(6));
        zenc.write_all(&raw).unwrap();
        let zdata = zenc.finish().unwrap();

        let push_chunk = |out: &mut Vec<u8>, ctype: &[u8; 4], body: &[u8]| {
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            out.extend_from_slice(ctype);
            out.extend_from_slice(body);
            let mut h = Crc32::new();
            h.update(ctype);
            h.update(body);
            out.extend_from_slice(&h.finalize().to_be_bytes());
        };

        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&(w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA, non-interlaced
        push_chunk(&mut png, b"IHDR", &ihdr);

        // Режем zlib на 4 отдельных IDAT-чанка!
        let part_sz = (zdata.len() + 3) / 4;
        for chunk in zdata.chunks(part_sz) {
            push_chunk(&mut png, b"IDAT", chunk);
        }
        push_chunk(&mut png, b"IEND", &[]);

        let (comp, st) = compress_bytes_with_progress(&png, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert_eq!(st.precomp, 1, "expected multi-IDAT PNG to be stitched & preflated");
        assert!(
            comp.len() < png.len() * 80 / 100,
            "expected strong compression over multi-IDAT PNG: {} -> {}",
            png.len(),
            comp.len()
        );
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, png, "multi-IDAT PNG must restore 100% bit-for-bit!");
    }

    #[test]
    fn wav_pcm16_stereo_mid_side_delta2_roundtrip() {
        let frames = 16_384usize; // 64 КБ stereo 16-bit PCM
        let mut pcm = Vec::with_capacity(frames * 4);
        for i in 0..frames {
            let t = i as f64;
            let base = (t * 0.0628).sin() * 14000.0 + (t * 0.19).cos() * 4000.0;
            let side = (t * 0.0314).sin() * 900.0;
            let l = (base + side).round() as i16;
            let r = (base - side).round() as i16;
            pcm.extend_from_slice(&l.to_le_bytes());
            pcm.extend_from_slice(&r.to_le_bytes());
        }
        let info_chunk = b"NSComp v0.19 test"; // 17 байт -> 1 байт RIFF padding!
        let riff_payload_len = 4 + (8 + 16) + (8 + info_chunk.len() + 1) + (8 + pcm.len());
        let mut wav = Vec::with_capacity(8 + riff_payload_len);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(riff_payload_len as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        // fmt chunk (16 bytes, PCM=1, stereo=2, 44100 Hz, 16-bit)
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&44100u32.to_le_bytes());
        wav.extend_from_slice(&(44100u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        // JUNK chunk с нечётной длиной (проверка RIFF 2-byte alignment)
        wav.extend_from_slice(b"JUNK");
        wav.extend_from_slice(&(info_chunk.len() as u32).to_le_bytes());
        wav.extend_from_slice(info_chunk);
        wav.push(0u8);
        // data chunk
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);

        let (comp, st) = compress_bytes_with_progress(&wav, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert_eq!(st.precomp, 1, "expected WAV PCM-16 prefilter to activate");
        assert!(
            comp.len() < wav.len() * 45 / 100,
            "expected strong WAV PCM-16 compression: {} -> {}",
            wav.len(),
            comp.len()
        );
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, wav, "WAV PCM-16 must restore 100% bit-for-bit!");
    }

    #[test]
    fn float32_planar_weights_roundtrip() {
        let count = 16_384usize;
        let mut raw = Vec::with_capacity(count * 4 + 3);
        let mut x: u32 = 0x1234_5678;
        for i in 0..count {
            let val: f32 = match i {
                0 => 0.0f32,
                1 => -0.0f32,
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => f32::NAN,
                _ => {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    let t = i as f32;
                    let noise = (((x >> 24) as f32) / 255.0 - 0.5) * 0.002;
                    (t * 0.025).sin() * 0.45 + (t * 0.071).cos() * 0.12 + noise
                }
            };
            raw.extend_from_slice(&val.to_le_bytes());
        }
        // Нечётный хвост 3 байта для проверки 100% обратимости на любой длине
        raw.extend_from_slice(&[0xDE, 0xAD, 0xBE]);

        let (comp, st) = compress_bytes_with_progress(&raw, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert!(st.bwt_ns >= 1, "expected Float32-Planar BWT-NS to win");
        assert!(
            comp.len() < raw.len() * 78 / 100,
            "expected strong Float32-Planar compression: {} -> {}",
            raw.len(),
            comp.len()
        );
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, raw, "Float32-Planar must restore 100% bit-for-bit (including NaN/-0.0/tail)!");
    }

    #[test]
    fn arm64_bcj_planar_roundtrip() {
        let insns = 8192usize; // 32 КБ синтетического AArch64-кода
        let mut raw = Vec::with_capacity(insns * 4 + 2);
        let targets: [u32; 4] = [64, 512, 2048, 4096];
        let pages: [u32; 4] = [1, 2, 3, 5];
        for idx in 0..insns {
            let w: u32 = match idx % 16 {
                0 => 0xA9BF_7BFD, // STP x29, x30, [sp, #-16]!
                1 => 0x9100_03FD, // MOV x29, sp
                2 | 6 | 10 => {
                    // BL target (PC-relative imm26)
                    let t = targets[(idx / 4) % targets.len()];
                    let imm26 = t.wrapping_sub(idx as u32) & 0x03FF_FFFF;
                    0x9400_0000 | imm26
                }
                3 | 9 => {
                    // ADRP x0, page (PC-relative imm21)
                    let p = pages[(idx / 3) % pages.len()];
                    let pc_page = (idx as u32) >> 10;
                    let imm21 = p.wrapping_sub(pc_page) & 0x001F_FFFF;
                    0x9000_0000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5)
                }
                13 => {
                    // B target
                    let t = targets[idx % targets.len()];
                    let imm26 = t.wrapping_sub(idx as u32) & 0x03FF_FFFF;
                    0x1400_0000 | imm26
                }
                14 => 0xA8C1_7BFD, // LDP x29, x30, [sp], #16
                15 => 0xD65F_03C0, // RET
                _ => 0xAA00_03E0 | (((idx as u32) & 7) << 16) | ((idx as u32) & 7), // MOV Xd, Xm
            };
            raw.extend_from_slice(&w.to_le_bytes());
        }
        // Нечётный хвост 2 байта
        raw.extend_from_slice(&[0x42, 0x99]);

        let (comp, st) = compress_bytes_with_progress(&raw, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert!(st.bwt_ns >= 1, "expected ARM64 BCJ-Planar (mode 6) BWT-NS to win");
        assert!(
            comp.len() < raw.len() * 15 / 100,
            "expected huge ARM64 BCJ-Planar compression: {} -> {}",
            raw.len(),
            comp.len()
        );
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, raw, "ARM64 BCJ-Planar must restore 100% bit-for-bit!");
    }

    #[test]
    fn ns_deflate_universal_roundtrip() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        let mut payload = Vec::with_capacity(65_536);
        for i in 0..2048usize {
            payload.extend_from_slice(
                format!("row={:04};val={};msg=universal_deflate_test_stream\n", i, (i * 37) % 1000).as_bytes(),
            );
        }
        for level in [1u32, 6, 9] {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::new(level));
            enc.write_all(&payload).unwrap();
            let defl = enc.finish().unwrap();
            let (raw, corr) = crate::ns_deflate::preflate_universal_res(&defl, 16 * 1024 * 1024)
                .unwrap_or_else(|e| panic!("ns_deflate::preflate_universal failed at level {}: {}", level, e));
            assert_eq!(raw, payload);
            assert!(
                corr.len() < defl.len() * 35 / 100,
                "expected compact NS-Preflate corr at level {}: defl={}, corr={}",
                level,
                defl.len(),
                corr.len()
            );
            let rebuilt = crate::ns_deflate::reconstruct_universal(&raw, &corr).unwrap();
            assert_eq!(rebuilt, defl, "NS-Preflate must restore 100% bit-for-bit at level {}!", level);
        }
    }

    #[test]
    fn wav_pcm24_stereo_roundtrip() {
        let frames = 8192usize; // 48 КБ stereo 24-bit PCM
        let mut pcm = Vec::with_capacity(frames * 6);
        for i in 0..frames {
            let t = i as f64;
            let base = (t * 0.045).sin() * 3_200_000.0 + (t * 0.13).cos() * 600_000.0;
            let side = (t * 0.02).sin() * 120_000.0;
            let l = (base + side).round() as i32;
            let r = (base - side).round() as i32;
            for v in [l, r] {
                let u = (v as u32) & 0x00FF_FFFF;
                pcm.push((u & 0xFF) as u8);
                pcm.push(((u >> 8) & 0xFF) as u8);
                pcm.push(((u >> 16) & 0xFF) as u8);
            }
        }
        let riff_len = 4 + (8 + 16) + (8 + pcm.len());
        let mut wav = Vec::with_capacity(8 + riff_len);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(riff_len as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&48000u32.to_le_bytes());
        wav.extend_from_slice(&(48000u32 * 6).to_le_bytes());
        wav.extend_from_slice(&6u16.to_le_bytes());
        wav.extend_from_slice(&24u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);

        let (comp, st) = compress_bytes_with_progress(&wav, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert_eq!(st.precomp, 1, "expected WAV PCM-24 prefilter to activate");
        assert!(
            comp.len() < wav.len() * 55 / 100,
            "expected strong WAV PCM-24 compression: {} -> {}",
            wav.len(),
            comp.len()
        );
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, wav, "WAV PCM-24 must restore 100% bit-for-bit!");
    }

    #[test]
    fn bmp_24bit_rgb_with_row_padding_roundtrip() {
        let w = 129usize; // 129 * 3 = 387 -> +1 байт выравнивания на строку (stride = 388)
        let h = 64usize;
        let stride = (w * 3 + 3) & !3;
        let pix_len = stride * h;
        let file_len = 54 + pix_len;
        let mut bmp = Vec::with_capacity(file_len);
        // BITMAPFILEHEADER (14 bytes)
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&(file_len as u32).to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&54u32.to_le_bytes());
        // BITMAPINFOHEADER (40 bytes)
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&(w as i32).to_le_bytes());
        bmp.extend_from_slice(&(h as i32).to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
        bmp.extend_from_slice(&(pix_len as u32).to_le_bytes());
        bmp.extend_from_slice(&[0u8; 16]);
        for y in 0..h {
            for x in 0..w {
                let g = ((x * 2 + y * 3) & 0xFF) as u8;
                let b = g.wrapping_add(((x ^ y) & 0x07) as u8);
                let r = g.wrapping_sub(((x + y) & 0x0F) as u8);
                bmp.push(b);
                bmp.push(g);
                bmp.push(r);
            }
            bmp.push((y as u8) ^ 0x5A); // ненулевой байт padding для проверки 100% точности!
        }

        let (comp, st) = compress_bytes_with_progress(&bmp, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert_eq!(st.precomp, 1, "expected BMP 24-bit prefilter to activate");
        assert!(
            comp.len() < bmp.len() * 35 / 100,
            "expected strong BMP 24-bit compression: {} -> {}",
            bmp.len(),
            comp.len()
        );
        let dec = decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap();
        assert_eq!(dec, bmp, "BMP 24-bit must restore 100% bit-for-bit (including row padding)!");
    }

    #[test]
    fn test_any_archive_crc32_integrity() {
        let tmp = std::env::temp_dir().join("nscomp_v22_test_verify");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let f1 = tmp.join("alpha.txt");
        let f2 = tmp.join("beta.bin");
        fs::write(&f1, "Проверка целостности NSComp v0.22!\n".repeat(400)).unwrap();
        fs::write(&f2, (0..8192u32).map(|x| (x * 13) as u8).collect::<Vec<u8>>()).unwrap();

        let arc = tmp.join("verify.nsc");
        create_nsc_archive(
            &[f1.clone(), f2.clone()],
            &arc,
            CompressMode::Auto,
            1_048_576,
            Some("v22_pass"),
            |_, _, _, _| {},
        )
        .unwrap();

        let (files_ok, bytes_ok) =
            crate::archive::test_any_archive(&arc, Some("v22_pass"), |_, _, _, _| {}).unwrap();
        assert_eq!(files_ok, 2);
        assert_eq!(bytes_ok, fs::metadata(&f1).unwrap().len() + fs::metadata(&f2).unwrap().len());
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn archive_rejects_self_overwrite_and_duplicate_names() {
        let tmp = std::env::temp_dir().join("nscomp_v26_safety_test");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("left")).unwrap();
        fs::create_dir_all(tmp.join("right")).unwrap();

        let f_left = tmp.join("left").join("report.txt");
        let f_right = tmp.join("right").join("report.txt");
        fs::write(&f_left, b"important left data").unwrap();
        fs::write(&f_right, b"important right data").unwrap();

        // 1. Запрет перезаписи исходника поверх самого себя
        let res_self = create_nsc_archive(
            &[f_left.clone()],
            &f_left,
            CompressMode::Auto,
            1_048_576,
            None,
            |_, _, _, _| {},
        );
        assert!(res_self.is_err(), "self-overwrite must be rejected");
        assert_eq!(fs::read(&f_left).unwrap(), b"important left data");

        // 2. Запрет коллизии одноимённых файлов в корне архива
        let arc_dup = tmp.join("dup.nsc");
        let res_dup = create_nsc_archive(
            &[f_left.clone(), f_right.clone()],
            &arc_dup,
            CompressMode::Auto,
            1_048_576,
            None,
            |_, _, _, _| {},
        );
        assert!(res_dup.is_err(), "duplicate archive entry names must be rejected");
        assert!(!arc_dup.exists(), "output archive must not be created on name collision");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn gzip_precomp_and_speed_presets_roundtrip() {
        use flate2::write::GzEncoder;
        use flate2::Compression;
        use std::io::Write;

        // 1. Multi-member GZIP (2 склеенных .gz потока с FNAME заголовком) -> exact precomp repack!
        let mut payload1 = Vec::new();
        for i in 0..800 {
            payload1.extend_from_slice(
                format!("2026-11-29T21:00:{:02} INFO service=nscomp req_id={} status=200 msg=ok\n", i % 60, i).as_bytes(),
            );
        }
        let mut payload2 = Vec::new();
        for i in 0..500 {
            payload2.extend_from_slice(
                format!("{{\"row\":{},\"kind\":\"gzip_member_2\",\"val\":{}}}\n", i, i * 17).as_bytes(),
            );
        }

        let mut gz_stream = Vec::new();
        {
            let mut enc1 = flate2::GzBuilder::new()
                .filename("part1.log")
                .write(&mut gz_stream, Compression::default());
            enc1.write_all(&payload1).unwrap();
            enc1.finish().unwrap();
        }
        {
            let mut enc2 = GzEncoder::new(&mut gz_stream, Compression::best());
            enc2.write_all(&payload2).unwrap();
            enc2.finish().unwrap();
        }

        let (comp_gz, st_gz) = compress_bytes_with_progress(&gz_stream, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert_eq!(st_gz.precomp, 2, "expected both GZIP members to be precomped");
        assert!(
            comp_gz.len() < gz_stream.len(),
            "expected NSComp to shrink GZIP stream: {} -> {}",
            gz_stream.len(),
            comp_gz.len()
        );
        let dec_gz = decompress_bytes_with_progress(&comp_gz, |_, _, _, _| {}).unwrap();
        assert_eq!(dec_gz, gz_stream, "GZIP stream must restore 100% bit-for-bit!");

        // 2. Все три пресета (Fast / Auto / Ultra) -> 100% обратимость!
        for &m in &[CompressMode::Fast, CompressMode::Auto, CompressMode::Ultra] {
            let (c, _) = compress_bytes_with_progress(&payload1, m, 1_048_576, |_, _, _, _| {});
            let d = decompress_bytes_with_progress(&c, |_, _, _, _| {}).unwrap();
            assert_eq!(d, payload1, "preset roundtrip failed");
        }
    }

    #[test]
    fn selective_extract_seek_roundtrip() {
        let base = std::env::temp_dir().join("nscomp_test_selective");
        let _ = std::fs::remove_dir_all(&base);
        let src = base.join("src");
        let sub = src.join("docs");
        std::fs::create_dir_all(&sub).unwrap();
        let data_a = b"alpha_payload_1234567890".repeat(200);
        let data_b = b"beta_document_content_abcdef".repeat(300);
        let data_c = b"gamma_ignored_file".repeat(150);
        std::fs::write(src.join("a.txt"), &data_a).unwrap();
        std::fs::write(sub.join("b.txt"), &data_b).unwrap();
        std::fs::write(src.join("c.bin"), &data_c).unwrap();
        std::fs::write(sub.join("empty.txt"), b"").unwrap();

        let arc = base.join("bundle.nsc");
        crate::archive::create_nsc_archive(
            &[src.clone()],
            &arc,
            CompressMode::Fast,
            1_048_576,
            None,
            |_, _, _, _| {},
        )
        .unwrap();

        // 1. Извлекаем только один файл src/docs/b.txt
        let out1 = base.join("out_one");
        let (fc1, bytes1) = crate::archive::extract_selected_from_archive(
            &arc,
            &out1,
            None,
            &["src/docs/b.txt".to_string()],
            |_, _, _, _| {},
        )
        .unwrap();
        assert_eq!(fc1, 1);
        assert_eq!(bytes1, data_b.len() as u64);
        assert_eq!(std::fs::read(out1.join("src/docs/b.txt")).unwrap(), data_b);
        assert!(!out1.join("src/a.txt").exists());
        assert!(!out1.join("src/c.bin").exists());

        // 2. Извлекаем всю подпапку src/docs (включая empty.txt)
        let out2 = base.join("out_dir");
        let (fc2, bytes2) = crate::archive::extract_selected_from_archive(
            &arc,
            &out2,
            None,
            &["src/docs".to_string()],
            |_, _, _, _| {},
        )
        .unwrap();
        assert_eq!(fc2, 2);
        assert_eq!(bytes2, data_b.len() as u64);
        assert_eq!(std::fs::read(out2.join("src/docs/b.txt")).unwrap(), data_b);
        assert_eq!(std::fs::read(out2.join("src/docs/empty.txt")).unwrap(), b"");
        assert!(!out2.join("src/a.txt").exists());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ns_gguf_q4k_and_q6k_roundtrip() {
        // 1. Синтетический поток Q4_K (144 Б/суперблок) с ненулевым смещением head=17 и tail=29
        let mut q4 = Vec::with_capacity(17 + 700 * 144 + 29);
        q4.extend_from_slice(&[0xABu8; 17]);
        let mut rng = 0x1234_5678u32;
        for b in 0..700usize {
            // FP16 d и dmin — маленькие положительные числа (b1, b3 in 0x20..0x38)
            q4.push((b & 0xFF) as u8);
            q4.push(0x28 + (b & 3) as u8);
            q4.push(((b * 7) & 0xFF) as u8);
            q4.push(0x24 + (b & 3) as u8);
            // scales[12]
            for j in 0..12 {
                q4.push(((b + j * 5) & 0x3F) as u8);
            }
            // qs[128] — реалистичные гауссовы 4-битные веса 0..15 с пиком около 7
            for _ in 0..128 {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let a = (rng >> 24) & 15;
                let b1 = (rng >> 20) & 15;
                let lo = ((a + b1) >> 1) as u8;
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let c = (rng >> 24) & 15;
                let d1 = (rng >> 20) & 15;
                let hi = ((c + d1) >> 1) as u8;
                q4.push(lo | (hi << 4));
            }
        }
        q4.extend_from_slice(&[0xCDu8; 29]);
        let (comp_q4, st_q4) = compress_bytes_with_progress(&q4, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert!(st_q4.precomp >= 1, "expected NS-GGUF mode=9 to trigger on Q4_K");
        assert!(comp_q4.len() < q4.len() * 95 / 100);
        assert_eq!(decompress_bytes_with_progress(&comp_q4, |_, _, _, _| {}).unwrap(), q4);

        // 2. Синтетический поток Q6_K (210 Б/суперблок) с head=31 и tail=19
        let mut q6 = Vec::with_capacity(31 + 500 * 210 + 19);
        q6.extend_from_slice(&[0x55u8; 31]);
        for b in 0..500usize {
            // ql[128] + qh[64] (веса вокруг 32 -> qh преимущественно 0xAA / 0x55)
            for k in 0..128 {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                q6.push(((rng >> 24) as u8).wrapping_add(k as u8));
            }
            for _ in 0..64 {
                q6.push(0xAA); // high 2 bits == 2 (вокруг 32)
            }
            // scales[16] — маленькие i8
            for j in 0..16 {
                q6.push(((b + j) % 9) as u8);
            }
            // FP16 d
            q6.push((b & 0xFF) as u8);
            q6.push(0x2C + (b & 3) as u8);
        }
        q6.extend_from_slice(&[0xEEu8; 19]);
        let (comp_q6, st_q6) = compress_bytes_with_progress(&q6, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert!(st_q6.precomp >= 1, "expected NS-GGUF mode=9 to trigger on Q6_K");
        assert!(comp_q6.len() < q6.len() * 85 / 100);
        assert_eq!(decompress_bytes_with_progress(&comp_q6, |_, _, _, _| {}).unwrap(), q6);

        // 3. Fuzz-защита декодера NS-GGUF
        assert!(crate::ns_gguf::decode_gguf_block(&[99, 0, 0], 144).is_err());
        assert!(crate::ns_gguf::decode_gguf_block(&[1, 200, 0], 144).is_err());
    }

    #[test]
    fn ns_wav_lpc_pcm16_pcm24_and_guards() {
        for &(ch, bps) in &[(1u8, 2u8), (2, 2), (1, 3), (2, 3)] {
            let frames = 6000usize;
            let mut pcm = Vec::with_capacity(frames * (ch as usize) * (bps as usize));
            for i in 0..frames {
                let t = i as f64 * 0.045;
                // Включаем тихий участок (wasted/silent) и гармонический сигнал
                let l: i32 = if i < 4096 && i >= 3500 {
                    0
                } else {
                    let scale = if bps == 3 { 2_000_000.0 } else { 14_000.0 };
                    ((t.sin() * 0.7 + (t * 2.3).cos() * 0.3) * scale) as i32
                };
                let r = l.wrapping_add(((t * 0.5).sin() * 200.0) as i32);
                let vals = if ch == 2 { [l, r] } else { [l, 0] };
                for c in 0..(ch as usize) {
                    if bps == 2 {
                        pcm.extend_from_slice(&(vals[c] as i16).to_le_bytes());
                    } else {
                        let v = (vals[c] as u32) & 0x00FF_FFFF;
                        pcm.push((v & 0xFF) as u8);
                        pcm.push(((v >> 8) & 0xFF) as u8);
                        pcm.push(((v >> 16) & 0xFF) as u8);
                    }
                }
            }
            let comp = crate::ns_wav::compress_wav_lpc(&pcm, ch, bps).expect("wav lpc encode");
            assert!(comp.len() < pcm.len() * 60 / 100, "ch={} bps={} comp={}/{}", ch, bps, comp.len(), pcm.len());
            let dec = crate::ns_wav::decompress_wav_lpc(&comp, pcm.len(), ch, bps).expect("wav lpc decode");
            assert_eq!(dec, pcm);
        }
        // Защита от битых/OOM потоков
        assert!(crate::ns_wav::decompress_wav_lpc(&[1, 2, 3], 1024, 2, 2).is_err());
        assert!(crate::ns_wav::decompress_wav_lpc(&[0; 16], 300 * 1024 * 1024, 2, 2).is_err());
        assert!(crate::ns_wav::decompress_wav_lpc(&[0; 16], 1024, 3, 2).is_err());
    }

    #[test]
    fn ns_mp3_synthetic_stream_and_guards() {
        // Собираем 16 валидных фреймов MPEG-1 Layer III (128 kbps, 44.1 kHz, stereo -> 417 Б/фрейм)
        let mut mp3 = Vec::new();
        mp3.extend_from_slice(b"ID3\x03\x00\x00\x00\x00\x00\x0a1234567890");
        let frames_start = mp3.len();
        for f in 0..16usize {
            // 4-байтовый заголовок: FF FB 90 64 (MPEG-1, Layer III, no CRC, 128k, 44.1k, pad=0, joint stereo)
            mp3.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x64]);
            // 32-байтовый side_info (все part2_3_length = 64 бит -> 4*(64/8)=32 Б, big_values=0, count1table=1 (Table B))
            let mut side = [0u8; 32];
            // Записываем part2_3_length=64 (0x040) и count1table_select=1 в каждый из 4 грануло-каналов (биты 20, 79, 138, 197)
            let set_bits = |buf: &mut [u8], bit_off: usize, val: u32, nbits: usize| {
                for b in 0..nbits {
                    if ((val >> (nbits - 1 - b)) & 1) != 0 {
                        let p = bit_off + b;
                        buf[p >> 3] |= 1u8 << (7 - (p & 7));
                    }
                }
            };
            for gc in 0..4usize {
                let base = 20 + gc * 59;
                set_bits(&mut side, base, 64, 12);     // part2_3_length = 64 bits
                set_bits(&mut side, base + 58, 1, 1);  // count1table_select = 1 (Table B: 1111 = all-zero quad)
            }
            mp3.extend_from_slice(&side);
            // 381 Б main_data слот (417 - 4 - 32): 32 Б 0xFF (нулевые квады Table B) + 349 Б предсказуемого паттерна
            mp3.extend_from_slice(&[0xFFu8; 32]);
            for k in 0..349usize {
                mp3.push(((f + k) & 7) as u8);
            }
        }
        assert!(crate::ns_mp3::probe_mp3_stream(&mp3, frames_start, 1_048_576).is_some());
        let (comp, st) = compress_bytes_with_progress(&mp3, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert!(st.precomp >= 1, "expected NS-MP3 precomp to trigger");
        assert!(comp.len() < mp3.len() * 50 / 100);
        assert_eq!(decompress_bytes_with_progress(&comp, |_, _, _, _| {}).unwrap(), mp3);

        // Защита от битых/OOM потоков NS-MP3
        assert!(crate::ns_mp3::decompress_mp3_stream(&[1, 0, 0], 4096).is_err());
        assert!(crate::ns_mp3::decompress_mp3_stream(&[99; 16], 4096).is_err());
        assert!(crate::ns_mp3::decompress_mp3_stream(&[1; 16], 300 * 1024 * 1024).is_err());
    }

    #[test]
    fn security_tar_symlink_plain_gz_and_opaque_fast_path() {
        let base = std::env::temp_dir().join(format!("nscomp_sec_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. Защита от TarSlip (симлинк внутри TAR должен отклоняться!)
        let evil_tar = base.join("evil.tar");
        {
            let f = fs::File::create(&evil_tar).unwrap();
            let mut b = tar::Builder::new(f);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_entry_type(tar::EntryType::Symlink);
            hdr.set_size(0);
            hdr.set_cksum();
            b.append_link(&mut hdr, "escape", "/etc/passwd").unwrap();
            b.finish().unwrap();
        }
        let out_evil = base.join("out_evil");
        assert!(extract_any_archive(&evil_tar, &out_evil, None, |_, _, _, _| {}).is_err());

        // 2. Обычный одиночный .gz (НЕ tar.gz) распаковывается чисто
        let plain_gz = base.join("dump.txt.gz");
        let payload = b"Plain single-file gzip payload for NSComp verification!\n".repeat(50);
        {
            use std::io::Write;
            let f = fs::File::create(&plain_gz).unwrap();
            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            enc.write_all(&payload).unwrap();
            enc.finish().unwrap();
        }
        let out_gz = base.join("out_gz");
        let (fcnt, fbytes) = extract_any_archive(&plain_gz, &out_gz, None, |_, _, _, _| {}).unwrap();
        assert_eq!(fcnt, 1);
        assert_eq!(fbytes as usize, payload.len());
        assert_eq!(fs::read(out_gz.join("dump.txt")).unwrap(), payload);

        // 3. Быстрый RAW-путь для .mp4 в solid-архиве + побитовая целостность
        let src = base.join("mix");
        fs::create_dir_all(&src).unwrap();
        let mut fake_mp4 = vec![0u8; 200_000];
        let mut rng = 0x1234_5678u32;
        for b in &mut fake_mp4 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (rng >> 24) as u8;
        }
        let text_data = b"Hello NSComp solid archive! ".repeat(500);
        fs::write(src.join("clip.mp4"), &fake_mp4).unwrap();
        fs::write(src.join("notes.txt"), &text_data).unwrap();
        let arc = base.join("mix.nsc");
        let summary = create_nsc_archive(&[src], &arc, CompressMode::Auto, 1_048_576, None, |_, _, _, _| {}).unwrap();
        assert!(summary.stats.raw >= 1, "expected opaque .mp4 chunk to take fast RAW path");
        let out_mix = base.join("out_mix");
        extract_any_archive(&arc, &out_mix, None, |_, _, _, _| {}).unwrap();
        assert_eq!(fs::read(out_mix.join("mix/clip.mp4")).unwrap(), fake_mp4);
        assert_eq!(fs::read(out_mix.join("mix/notes.txt")).unwrap(), text_data);

        let _ = fs::remove_dir_all(&base);
    }
}
