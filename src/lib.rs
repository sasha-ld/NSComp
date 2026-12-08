pub mod archive;
pub(crate) mod bwt;
pub(crate) mod bwt_ns;
pub(crate) mod cm;
pub mod codec;
pub mod ecc;
pub(crate) mod entropy;
pub(crate) mod lrm;
pub(crate) mod lz_dp;
pub(crate) mod ns_img2d;
pub(crate) mod ns_text;
pub(crate) mod precomp;
pub(crate) mod prefilters;
pub(crate) mod rans;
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
        let progress = std::sync::Mutex::new((0, 0));
        let dec_gz = decompress_bytes_with_progress(&comp_gz, |_, _, done, total| {
            *progress.lock().unwrap() = (done, total);
        })
        .unwrap();
        assert_eq!(dec_gz, gz_stream, "GZIP stream must restore 100% bit-for-bit!");
        assert_eq!(progress.into_inner().unwrap(), (gz_stream.len(), gz_stream.len()));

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
        let (comp_q4_fast, st_q4_fast) = compress_bytes_with_progress(&q4, CompressMode::Fast, 1_048_576, |_, _, _, _| {});
        assert!(st_q4_fast.precomp >= 1, "expected NS-GGUF mode=9 to trigger on Q4_K in Fast mode");
        assert!(comp_q4_fast.len() < q4.len() * 95 / 100);
        assert_eq!(decompress_bytes_with_progress(&comp_q4_fast, |_, _, _, _| {}).unwrap(), q4);
        let (comp_q4, _) = compress_bytes_with_progress(&q4, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert!(comp_q4.len() <= comp_q4_fast.len());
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
        let (comp_q6_fast, st_q6_fast) = compress_bytes_with_progress(&q6, CompressMode::Fast, 1_048_576, |_, _, _, _| {});
        assert!(st_q6_fast.precomp >= 1, "expected NS-GGUF mode=9 to trigger on Q6_K in Fast mode");
        assert!(comp_q6_fast.len() < q6.len() * 85 / 100);
        assert_eq!(decompress_bytes_with_progress(&comp_q6_fast, |_, _, _, _| {}).unwrap(), q6);
        let (comp_q6, _) = compress_bytes_with_progress(&q6, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        assert!(comp_q6.len() <= comp_q6_fast.len());
        assert_eq!(decompress_bytes_with_progress(&comp_q6, |_, _, _, _| {}).unwrap(), q6);

        // 3. Fuzz-защита декодера NS-GGUF
        assert!(crate::ns_gguf::decode_gguf_block(&[99, 0, 0], 144).is_err());
        assert!(crate::ns_gguf::decode_gguf_block(&[1, 200, 0], 144).is_err());
    }

    #[test]
    fn ns_gguf_q5k_q8_0_and_iq4xs_roundtrip() {
        let mut rng = 0x51A7_9E37u32;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng
        };

        // 1. Q5_K (176 Б/суперблок) с head=23, tail=41
        let mut q5 = Vec::with_capacity(23 + 600 * 176 + 41);
        q5.extend_from_slice(&[0x33u8; 23]);
        for b in 0..600usize {
            q5.push((b & 0xFF) as u8);
            q5.push(0x28 + (b & 3) as u8);
            q5.push(((b * 11) & 0xFF) as u8);
            q5.push(0x24 + (b & 3) as u8);
            for j in 0..12 {
                q5.push(((b + j * 7) & 0x3F) as u8);
            }
            // qh[32] + qs[128] — гауссовы 5-битные веса 0..31 с пиком около 15..16
            let mut qh = [0u8; 32];
            let mut qs = [0u8; 128];
            for g in 0..4 {
                for k in 0..32 {
                    let a = (next_u32() >> 27) & 31;
                    let b1 = (next_u32() >> 27) & 31;
                    let q_lo = ((a + b1) >> 1) as u8;
                    let c = (next_u32() >> 27) & 31;
                    let d1 = (next_u32() >> 27) & 31;
                    let q_hi = ((c + d1) >> 1) as u8;
                    qs[g * 32 + k] = (q_lo & 0xF) | ((q_hi & 0xF) << 4);
                    qh[k] |= ((q_lo >> 4) << (g * 2)) | ((q_hi >> 4) << (g * 2 + 1));
                }
            }
            q5.extend_from_slice(&qh);
            q5.extend_from_slice(&qs);
        }
        q5.extend_from_slice(&[0x77u8; 41]);
        assert_eq!(crate::ns_gguf::detect_gguf_block(&q5), Some((crate::ns_gguf::GGUF_KIND_Q5K, 23)));
        let (comp_q5, st_q5) = compress_bytes_with_progress(&q5, CompressMode::Fast, 1_048_576, |_, _, _, _| {});
        assert!(st_q5.precomp >= 1, "expected NS-GGUF mode=9 to trigger on Q5_K");
        assert!(comp_q5.len() < q5.len() * 94 / 100);
        assert_eq!(decompress_bytes_with_progress(&comp_q5, |_, _, _, _| {}).unwrap(), q5);

        // 2. Q8_0 (34 Б/блок) с head=13, tail=19
        let mut q8 = Vec::with_capacity(13 + 2800 * 34 + 19);
        q8.extend_from_slice(&[0x9Au8; 13]);
        for b in 0..2800usize {
            q8.push(((b * 37) & 0xFF) as u8); // d_lo (высокая энтропия)
            q8.push(0x2C + (b & 3) as u8);    // d_hi (низкая энтропия)
            for k in 0..32 {
                // Центрированные вокруг 0 гауссовы i8 веса + проверка крайних значений (-128, -1, 0, 1, 127)
                let v: i8 = if b == 0 && k < 5 {
                    [i8::MIN, -1, 0, 1, i8::MAX][k]
                } else {
                    let u1 = ((next_u32() >> 24) as i32) - 128;
                    let u2 = ((next_u32() >> 24) as i32) - 128;
                    let u3 = ((next_u32() >> 24) as i32) - 128;
                    let u4 = ((next_u32() >> 24) as i32) - 128;
                    ((u1 + u2 + u3 + u4) / 4).clamp(-128, 127) as i8
                };
                q8.push(v as u8);
            }
        }
        q8.extend_from_slice(&[0x4Bu8; 19]);
        assert_eq!(crate::ns_gguf::detect_gguf_block(&q8), Some((crate::ns_gguf::GGUF_KIND_Q8_0, 13)));
        let (comp_q8, st_q8) = compress_bytes_with_progress(&q8, CompressMode::Fast, 1_048_576, |_, _, _, _| {});
        assert!(st_q8.precomp >= 1, "expected NS-GGUF mode=9 to trigger on Q8_0");
        assert!(comp_q8.len() < q8.len() * 93 / 100);
        assert_eq!(decompress_bytes_with_progress(&comp_q8, |_, _, _, _| {}).unwrap(), q8);

        // 3. IQ4_XS (136 Б/суперблок) с head=19, tail=27
        let mut iq4 = Vec::with_capacity(19 + 700 * 136 + 27);
        iq4.extend_from_slice(&[0x61u8; 19]);
        for b in 0..700usize {
            iq4.push(((b * 29) & 0xFF) as u8);
            iq4.push(0x2A + (b & 3) as u8);
            // scales_h (2 B) + scales_l (4 B): 8 6-битных шкал около 32
            let mut sh = 0u16;
            let mut sl = [0u8; 4];
            for ib in 0..8usize {
                let sc = 28 + ((b + ib * 3) & 7);
                sh |= (((sc >> 4) & 3) as u16) << (2 * ib);
                sl[ib >> 1] |= ((sc & 0xF) as u8) << ((ib & 1) * 4);
            }
            iq4.extend_from_slice(&sh.to_le_bytes());
            iq4.extend_from_slice(&sl);
            // qs[128] — 4-битные индексы с пиком около 7..8
            for _ in 0..128 {
                let a = (next_u32() >> 28) & 15;
                let b1 = (next_u32() >> 28) & 15;
                let lo = ((a + b1) >> 1) as u8;
                let c = (next_u32() >> 28) & 15;
                let d1 = (next_u32() >> 28) & 15;
                let hi = ((c + d1) >> 1) as u8;
                iq4.push(lo | (hi << 4));
            }
        }
        iq4.extend_from_slice(&[0xE2u8; 27]);
        assert_eq!(crate::ns_gguf::detect_gguf_block(&iq4), Some((crate::ns_gguf::GGUF_KIND_IQ4XS, 19)));
        let (comp_iq4, st_iq4) = compress_bytes_with_progress(&iq4, CompressMode::Fast, 1_048_576, |_, _, _, _| {});
        assert!(st_iq4.precomp >= 1, "expected NS-GGUF mode=9 to trigger on IQ4_XS");
        assert!(comp_iq4.len() < iq4.len() * 94 / 100);
        assert_eq!(decompress_bytes_with_progress(&comp_iq4, |_, _, _, _| {}).unwrap(), iq4);

        // 4. Fuzz-защита новых типов NS-GGUF
        assert!(crate::ns_gguf::decode_gguf_block(&[crate::ns_gguf::GGUF_KIND_Q8_0, 34, 0], 68).is_err());
        assert!(crate::ns_gguf::decode_gguf_block(&[crate::ns_gguf::GGUF_KIND_Q5K, 176, 0], 352).is_err());
        assert!(crate::ns_gguf::decode_gguf_block(&[crate::ns_gguf::GGUF_KIND_IQ4XS, 136, 0], 272).is_err());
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

    #[test]
    fn audit_p1_p2_regression_suite() {
        use std::io::Write;
        let base = std::env::temp_dir().join(format!("nscomp_audit_reg_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // P1 #1: Ошибка/отмена перезаписи поверх существующего архива НЕ удаляет старый архив!
        let src_file = base.join("orig.txt");
        fs::write(&src_file, b"original precious archive data".repeat(20)).unwrap();
        let arc = base.join("existing.nsc");
        create_nsc_archive(&[src_file.clone()], &arc, CompressMode::Auto, 1_048_576, None, |_, _, _, _| {}).unwrap();
        let orig_arc_bytes = fs::read(&arc).unwrap();
        let missing_src = base.join("does_not_exist.bin");
        let res_fail = create_nsc_archive(&[src_file.clone(), missing_src], &arc, CompressMode::Auto, 1_048_576, None, |_, _, _, _| {});
        assert!(res_fail.is_err());
        assert_eq!(fs::read(&arc).unwrap(), orig_arc_bytes, "previous archive must survive failed/cancelled overwrite!");

        // P1 #3: Многосекционный GZIP (2 секции) полностью просматривается, проверяется и извлекается!
        let multi_gz = base.join("multi.txt.gz");
        let part1 = b"Hello world\n";
        let part2 = b"Second gzip member!";
        {
            let mut f = fs::File::create(&multi_gz).unwrap();
            let mut e1 = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            e1.write_all(part1).unwrap();
            let b1 = e1.finish().unwrap();
            let mut e2 = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            e2.write_all(part2).unwrap();
            let b2 = e2.finish().unwrap();
            f.write_all(&b1).unwrap();
            f.write_all(&b2).unwrap();
        }
        let info_gz = list_any_archive(&multi_gz, None).unwrap();
        assert_eq!(info_gz.format, "GZIP");
        assert_eq!(info_gz.total_uncompressed as usize, part1.len() + part2.len());
        let (tf, tb) = crate::archive::test_any_archive(&multi_gz, None, |_, _, _, _| {}).unwrap();
        assert_eq!((tf, tb as usize), (1, part1.len() + part2.len()));
        let out_mgz = base.join("out_mgz");
        let (ef, eb) = extract_any_archive(&multi_gz, &out_mgz, None, |_, _, _, _| {}).unwrap();
        assert_eq!((ef, eb as usize), (1, part1.len() + part2.len()));
        let mut expected_mgz = part1.to_vec();
        expected_mgz.extend_from_slice(part2);
        assert_eq!(fs::read(out_mgz.join("multi.txt")).unwrap(), expected_mgz);

        // P2 #1 & #2: Пустой корректный ZIP (PK\x05\x06) проходит list + test, а выборочное извлечение отсутствующего пути даёт Err!
        let empty_zip = base.join("empty.zip");
        {
            let f = fs::File::create(&empty_zip).unwrap();
            let z = zip::ZipWriter::new(f);
            z.finish().unwrap();
        }
        let zinfo = list_any_archive(&empty_zip, None).unwrap();
        assert_eq!(zinfo.entries.len(), 0);
        let (ztf, ztb) = crate::archive::test_any_archive(&empty_zip, None, |_, _, _, _| {}).unwrap();
        assert_eq!((ztf, ztb), (0, 0));
        let out_ez = base.join("out_ez");
        assert!(crate::archive::extract_selected_from_archive(
            &empty_zip,
            &out_ez,
            None,
            &["missing.txt".to_string()],
            |_, _, _, _| {}
        )
        .is_err());

        // P1 #4: Ошибка CRC32 при распаковке NSCA НЕ портит уже существующий файл на диске!
        let out_crc = base.join("out_crc");
        fs::create_dir_all(&out_crc).unwrap();
        let existing_good = out_crc.join("orig.txt");
        fs::write(&existing_good, b"KEEP_ME_SAFE").unwrap();
        // Портим один байт внутри чанка данных (не в заголовке/TOC), чтобы CRC32 не сошёлся
        let mut bad_arc = orig_arc_bytes.clone();
        // Если архив слишком мал или портим данные — проверим, что ошибка оставляет existing_good нетронутым
        let mid = 30.min(bad_arc.len().saturating_sub(1));
        bad_arc[mid] ^= 0xFF;
        let bad_arc_path = base.join("bad_crc.nsc");
        fs::write(&bad_arc_path, &bad_arc).unwrap();
        assert!(extract_any_archive(&bad_arc_path, &out_crc, None, |_, _, _, _| {}).is_err());
        assert_eq!(fs::read(&existing_good).unwrap(), b"KEEP_ME_SAFE");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn audit_round2_regression_suite() {
        use std::io::Write;
        let base = std::env::temp_dir().join(format!("nscomp_audit_r2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. Длинные имена (244 символа) для самого архива и файла внутри — make_temp_sibling не превышает 255 символов
        let long_stem = "a".repeat(240);
        let long_file_name = format!("{}.txt", long_stem); // 244 chars
        let long_arc_name = format!("{}.nsc", long_stem);  // 244 chars
        let long_src = base.join(&long_file_name);
        let long_payload = b"long filename payload check 244 chars!";
        fs::write(&long_src, long_payload).unwrap();
        let long_arc = base.join(&long_arc_name);
        create_nsc_archive(&[long_src], &long_arc, CompressMode::Auto, 1_048_576, None, |_, _, _, _| {}).unwrap();
        let out_long = base.join("out_long");
        extract_any_archive(&long_arc, &out_long, None, |_, _, _, _| {}).unwrap();
        assert_eq!(fs::read(out_long.join(&long_file_name)).unwrap(), long_payload);

        // 2. replace_file_atomic НЕ перемещает существующий каталог и НЕ оставляет .nscomp_tmp_*
        //    во всех 4 сценариях: полное и выборочное извлечение NSCA и GZIP!
        let assert_no_tmp_files = |dir: &std::path::Path| {
            for ent in fs::read_dir(dir).unwrap() {
                let name = ent.unwrap().file_name().to_string_lossy().to_string();
                assert!(
                    !name.contains(".nscomp_tmp_"),
                    "leftover temporary file {} in {}",
                    name,
                    dir.display()
                );
            }
        };

        let normal_src = base.join("collide.txt");
        fs::write(&normal_src, b"file colliding with directory").unwrap();
        let collide_arc = base.join("collide.nsc");
        create_nsc_archive(&[normal_src], &collide_arc, CompressMode::Auto, 1_048_576, None, |_, _, _, _| {}).unwrap();

        let collide_gz = base.join("collide.txt.gz");
        {
            let f = fs::File::create(&collide_gz).unwrap();
            let mut enc = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            enc.write_all(b"gzip colliding with directory").unwrap();
            enc.finish().unwrap();
        }

        for case_idx in 0..4 {
            let out_dir_collide = base.join(format!("out_dir_collide_{}", case_idx));
            let existing_dir = out_dir_collide.join("collide.txt");
            fs::create_dir_all(&existing_dir).unwrap();
            let sentinel = existing_dir.join("keep.txt");
            fs::write(&sentinel, b"DO_NOT_MOVE_DIR").unwrap();

            let res = match case_idx {
                0 => extract_any_archive(&collide_arc, &out_dir_collide, None, |_, _, _, _| {}),
                1 => crate::archive::extract_selected_from_archive(
                    &collide_arc,
                    &out_dir_collide,
                    None,
                    &["collide.txt".to_string()],
                    |_, _, _, _| {},
                ),
                2 => extract_any_archive(&collide_gz, &out_dir_collide, None, |_, _, _, _| {}),
                _ => crate::archive::extract_selected_from_archive(
                    &collide_gz,
                    &out_dir_collide,
                    None,
                    &["collide.txt".to_string()],
                    |_, _, _, _| {},
                ),
            };
            assert!(res.is_err(), "case {} must fail when target is a directory", case_idx);
            assert!(existing_dir.is_dir(), "case {}: existing directory must remain a directory", case_idx);
            assert_eq!(fs::read(&sentinel).unwrap(), b"DO_NOT_MOVE_DIR");
            assert_no_tmp_files(&out_dir_collide);
        }

        // 3. Выборочное извлечение многосекционного обычного .gz
        let multi_gz = base.join("sel_multi.txt.gz");
        let part1 = b"First part!\n";
        let part2 = b"Second part! 123456";
        {
            let mut f = fs::File::create(&multi_gz).unwrap();
            let mut e1 = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            e1.write_all(part1).unwrap();
            let b1 = e1.finish().unwrap();
            let mut e2 = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            e2.write_all(part2).unwrap();
            let b2 = e2.finish().unwrap();
            f.write_all(&b1).unwrap();
            f.write_all(&b2).unwrap();
        }
        let out_sgz = base.join("out_sgz");
        assert!(crate::archive::extract_selected_from_archive(
            &multi_gz,
            &out_sgz,
            None,
            &["wrong.txt".to_string()],
            |_, _, _, _| {}
        )
        .is_err());
        let (sf, sb) = crate::archive::extract_selected_from_archive(
            &multi_gz,
            &out_sgz,
            None,
            &["sel_multi.txt".to_string()],
            |_, _, _, _| {},
        )
        .unwrap();
        assert_eq!((sf, sb as usize), (1, part1.len() + part2.len()));
        let mut expected_gz = part1.to_vec();
        expected_gz.extend_from_slice(part2);
        assert_eq!(fs::read(out_sgz.join("sel_multi.txt")).unwrap(), expected_gz);
        assert_no_tmp_files(&out_sgz);

        // Вспомогательная кодировка LEB128 varint для конструирования валидных TOC в Chunked NSCA (flags = 2)
        let push_varint = |out: &mut Vec<u8>, mut v: u64| {
            loop {
                let mut b = (v & 0x7F) as u8;
                v >>= 7;
                if v != 0 {
                    b |= 0x80;
                }
                out.push(b);
                if v == 0 {
                    break;
                }
            }
        };

        // 4. Полная и выборочная распаковка пустого файла NSCA Chunked с плохим CRC32:
        //    подтверждаем чтение через list_any_archive и точный текст ошибки CRC32!
        let mut raw_toc = Vec::new();
        push_varint(&mut raw_toc, 1); // count = 1
        let ename = b"empty_bad.txt";
        push_varint(&mut raw_toc, ename.len() as u64);
        raw_toc.extend_from_slice(ename);
        raw_toc.push(0u8); // is_dir = false
        push_varint(&mut raw_toc, 0); // size = 0
        push_varint(&mut raw_toc, 0); // mtime = 0
        raw_toc.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes()); // bad crc32 != 0
        let (toc_comp, _) = compress_bytes_with_progress(&raw_toc, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        let mut bad_empty_arc = Vec::new();
        bad_empty_arc.extend_from_slice(b"NSCA");
        bad_empty_arc.push(2u8); // flags = FLAG_CHUNKED
        let toc_off: u64 = 4 + 1 + 8 + 4;
        bad_empty_arc.extend_from_slice(&toc_off.to_le_bytes());
        bad_empty_arc.extend_from_slice(&0u32.to_le_bytes()); // chunk_count = 0
        bad_empty_arc.extend_from_slice(&(toc_comp.len() as u32).to_le_bytes());
        bad_empty_arc.extend_from_slice(&toc_comp);
        let bad_empty_path = base.join("bad_empty.nsc");
        fs::write(&bad_empty_path, &bad_empty_arc).unwrap();

        let parsed_info = list_any_archive(&bad_empty_path, None).unwrap();
        assert_eq!(parsed_info.format, "NSC (NSCA Stream Solid)");
        assert_eq!(parsed_info.entries.len(), 1);
        assert_eq!(parsed_info.entries[0].path, "empty_bad.txt");
        assert_eq!(parsed_info.entries[0].crc32, 0xDEAD_BEEF);

        let out_empty = base.join("out_empty");
        fs::create_dir_all(&out_empty).unwrap();
        let keep_empty = out_empty.join("empty_bad.txt");
        fs::write(&keep_empty, b"ORIGINAL_CONTENT").unwrap();

        let err_full_empty = extract_any_archive(&bad_empty_path, &out_empty, None, |_, _, _, _| {}).unwrap_err();
        assert!(
            err_full_empty.contains("Ошибка CRC32 для пустого файла empty_bad.txt"),
            "unexpected error: {}",
            err_full_empty
        );
        assert_eq!(fs::read(&keep_empty).unwrap(), b"ORIGINAL_CONTENT");
        assert_no_tmp_files(&out_empty);

        let err_sel_empty = crate::archive::extract_selected_from_archive(
            &bad_empty_path,
            &out_empty,
            None,
            &["empty_bad.txt".to_string()],
            |_, _, _, _| {},
        )
        .unwrap_err();
        assert!(
            err_sel_empty.contains("Ошибка CRC32 для пустого файла empty_bad.txt"),
            "unexpected error: {}",
            err_sel_empty
        );
        assert_eq!(fs::read(&keep_empty).unwrap(), b"ORIGINAL_CONTENT");
        assert_no_tmp_files(&out_empty);

        let err_test_empty = crate::archive::test_any_archive(&bad_empty_path, None, |_, _, _, _| {}).unwrap_err();
        assert!(
            err_test_empty.contains("Ошибка CRC32 для empty_bad.txt"),
            "unexpected test_any_archive error: {}",
            err_test_empty
        );

        // 4b. Некорректная/предельная дата mtime = u64::MAX в оглавлении не вызывает панику при распаковке
        let mtime_payload = b"payload with u64::MAX mtime";
        let mtime_crc = {
            let mut h = crc32fast::Hasher::new();
            h.update(mtime_payload);
            h.finalize()
        };
        let mut mtime_toc = Vec::new();
        push_varint(&mut mtime_toc, 2); // пустой + непустой файлы с mtime = u64::MAX
        push_varint(&mut mtime_toc, b"zero_max_mtime.txt".len() as u64);
        mtime_toc.extend_from_slice(b"zero_max_mtime.txt");
        mtime_toc.push(0u8);
        push_varint(&mut mtime_toc, 0);
        push_varint(&mut mtime_toc, u64::MAX);
        mtime_toc.extend_from_slice(&0u32.to_le_bytes());

        push_varint(&mut mtime_toc, b"data_max_mtime.txt".len() as u64);
        mtime_toc.extend_from_slice(b"data_max_mtime.txt");
        mtime_toc.push(0u8);
        push_varint(&mut mtime_toc, mtime_payload.len() as u64);
        push_varint(&mut mtime_toc, u64::MAX);
        mtime_toc.extend_from_slice(&mtime_crc.to_le_bytes());

        let (mtime_chunk_comp, _) = compress_bytes_with_progress(mtime_payload, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        let (mtime_toc_comp, _) = compress_bytes_with_progress(&mtime_toc, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        let mut mtime_arc = Vec::new();
        mtime_arc.extend_from_slice(b"NSCA");
        mtime_arc.push(2u8); // FLAG_CHUNKED
        let mtime_toc_off = 17u64 + 4 + mtime_chunk_comp.len() as u64;
        mtime_arc.extend_from_slice(&mtime_toc_off.to_le_bytes());
        mtime_arc.extend_from_slice(&1u32.to_le_bytes()); // chunk_count = 1
        mtime_arc.extend_from_slice(&(mtime_chunk_comp.len() as u32).to_le_bytes());
        mtime_arc.extend_from_slice(&mtime_chunk_comp);
        mtime_arc.extend_from_slice(&(mtime_toc_comp.len() as u32).to_le_bytes());
        mtime_arc.extend_from_slice(&mtime_toc_comp);
        let mtime_arc_path = base.join("max_mtime.nsc");
        fs::write(&mtime_arc_path, &mtime_arc).unwrap();

        let out_mtime_full = base.join("out_mtime_full");
        let (mf_cnt, mf_bytes) = extract_any_archive(&mtime_arc_path, &out_mtime_full, None, |_, _, _, _| {}).unwrap();
        assert_eq!((mf_cnt, mf_bytes as usize), (2, mtime_payload.len()));
        assert_eq!(fs::read(out_mtime_full.join("zero_max_mtime.txt")).unwrap(), b"");
        assert_eq!(fs::read(out_mtime_full.join("data_max_mtime.txt")).unwrap(), mtime_payload);

        let out_mtime_sel = base.join("out_mtime_sel");
        let (ms_cnt, ms_bytes) = crate::archive::extract_selected_from_archive(
            &mtime_arc_path,
            &out_mtime_sel,
            None,
            &["zero_max_mtime.txt".to_string(), "data_max_mtime.txt".to_string()],
            |_, _, _, _| {},
        )
        .unwrap();
        assert_eq!((ms_cnt, ms_bytes as usize), (2, mtime_payload.len()));

        // 5. Переполнение toc_offset (u64::MAX) в NSCA Chunked (flags = 2) проверяется до seek
        let mut ovf_arc = Vec::new();
        ovf_arc.extend_from_slice(b"NSCA");
        ovf_arc.push(2u8); // flags = FLAG_CHUNKED
        ovf_arc.extend_from_slice(&u64::MAX.to_le_bytes()); // toc_offset = u64::MAX
        ovf_arc.extend_from_slice(&0u32.to_le_bytes());
        let ovf_path = base.join("ovf_toc.nsc");
        fs::write(&ovf_path, &ovf_arc).unwrap();
        for err in [
            list_any_archive(&ovf_path, None).unwrap_err(),
            extract_any_archive(&ovf_path, &out_empty, None, |_, _, _, _| {}).unwrap_err(),
            crate::archive::extract_selected_from_archive(&ovf_path, &out_empty, None, &["a".to_string()], |_, _, _, _| {}).unwrap_err(),
            crate::archive::test_any_archive(&ovf_path, None, |_, _, _, _| {}).unwrap_err(),
        ] {
            assert!(
                err.contains("Некорректное смещение оглавления NSCA"),
                "unexpected toc_offset overflow error: {}",
                err
            );
        }

        // 6. Переполнение суммарного размера записей в TOC (два файла по u64::MAX - 5)
        let mut ovf_sum_toc = Vec::new();
        push_varint(&mut ovf_sum_toc, 2); // 2 entries
        for name in [b"a.bin".as_slice(), b"b.bin".as_slice()] {
            push_varint(&mut ovf_sum_toc, name.len() as u64);
            ovf_sum_toc.extend_from_slice(name);
            ovf_sum_toc.push(0u8);
            push_varint(&mut ovf_sum_toc, u64::MAX - 5);
            push_varint(&mut ovf_sum_toc, 0);
            ovf_sum_toc.extend_from_slice(&0u32.to_le_bytes());
        }
        let (ovf_sum_comp, _) = compress_bytes_with_progress(&ovf_sum_toc, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        let mut ovf_sum_arc = Vec::new();
        ovf_sum_arc.extend_from_slice(b"NSCA");
        ovf_sum_arc.push(2u8); // FLAG_CHUNKED
        ovf_sum_arc.extend_from_slice(&17u64.to_le_bytes()); // toc_offset = 17
        ovf_sum_arc.extend_from_slice(&0u32.to_le_bytes());
        ovf_sum_arc.extend_from_slice(&(ovf_sum_comp.len() as u32).to_le_bytes());
        ovf_sum_arc.extend_from_slice(&ovf_sum_comp);
        let ovf_sum_path = base.join("ovf_sum.nsc");
        fs::write(&ovf_sum_path, &ovf_sum_arc).unwrap();
        for err in [
            list_any_archive(&ovf_sum_path, None).unwrap_err(),
            extract_any_archive(&ovf_sum_path, &out_empty, None, |_, _, _, _| {}).unwrap_err(),
            crate::archive::extract_selected_from_archive(&ovf_sum_path, &out_empty, None, &["a.bin".to_string()], |_, _, _, _| {}).unwrap_err(),
            crate::archive::test_any_archive(&ovf_sum_path, None, |_, _, _, _| {}).unwrap_err(),
        ] {
            assert!(
                err.contains("Переполнение суммарного размера записей в архиве"),
                "unexpected sum overflow error: {}",
                err
            );
        }

        // 7. Переполнение смещения при пропуске чанка в extract_selected_from_archive (chunk_solid_off + chunk_orig)
        let mut skip_toc = Vec::new();
        push_varint(&mut skip_toc, 2);
        for name in [b"first.bin".as_slice(), b"second.bin".as_slice()] {
            push_varint(&mut skip_toc, name.len() as u64);
            skip_toc.extend_from_slice(name);
            skip_toc.push(0u8);
            push_varint(&mut skip_toc, 16); // каждый по 16 байт -> second.bin занимает [16..32)
            push_varint(&mut skip_toc, 0);
            skip_toc.extend_from_slice(&0u32.to_le_bytes());
        }
        let (skip_toc_comp, _) = compress_bytes_with_progress(&skip_toc, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        // Чанк 0 (не нужен для second.bin): заголовок NS12 с chunk_orig = 10 -> chunk_solid_off становится 10
        // Чанк 1: заголовок NS12 с chunk_orig = u64::MAX -> 10 + u64::MAX переполняется при проверке пропуска!
        let mut fake_chunks = Vec::new();
        fake_chunks.extend_from_slice(&13u32.to_le_bytes());
        fake_chunks.extend_from_slice(b"NS12");
        fake_chunks.extend_from_slice(&10u64.to_le_bytes());
        fake_chunks.push(0); // stream flags
        fake_chunks.extend_from_slice(&13u32.to_le_bytes());
        fake_chunks.extend_from_slice(b"NS12");
        fake_chunks.extend_from_slice(&u64::MAX.to_le_bytes());
        fake_chunks.push(0);

        let mut ovf_skip_arc = Vec::new();
        ovf_skip_arc.extend_from_slice(b"NSCA");
        ovf_skip_arc.push(2u8); // FLAG_CHUNKED
        let skip_toc_off = 17u64 + fake_chunks.len() as u64;
        ovf_skip_arc.extend_from_slice(&skip_toc_off.to_le_bytes());
        ovf_skip_arc.extend_from_slice(&2u32.to_le_bytes()); // chunk_count = 2
        ovf_skip_arc.extend_from_slice(&fake_chunks);
        ovf_skip_arc.extend_from_slice(&(skip_toc_comp.len() as u32).to_le_bytes());
        ovf_skip_arc.extend_from_slice(&skip_toc_comp);
        let ovf_skip_path = base.join("ovf_skip.nsc");
        fs::write(&ovf_skip_path, &ovf_skip_arc).unwrap();

        let err_skip = crate::archive::extract_selected_from_archive(
            &ovf_skip_path,
            &out_empty,
            None,
            &["second.bin".to_string()],
            |_, _, _, _| {},
        )
        .unwrap_err();
        assert!(
            err_skip.contains("Некорректный распакованный размер чанка NSCA")
                || err_skip.contains("Некорректная исходная длина потока NS12"),
            "unexpected skip overflow error: {}",
            err_skip
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn audit_round3_regression_suite() {
        use std::io::Write;
        let base = std::env::temp_dir().join(format!("nscomp_audit_r3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. P1: Коллизии Unicode-имён на Windows (А.txt vs а.txt, É.txt vs é.txt)
        #[cfg(windows)]
        {
            let d1 = base.join("u1");
            let d2 = base.join("u2");
            fs::create_dir_all(&d1).unwrap();
            fs::create_dir_all(&d2).unwrap();
            let f_upper = d1.join("А.txt");
            let f_lower = d2.join("а.txt");
            fs::write(&f_upper, b"upper cyrillic").unwrap();
            fs::write(&f_lower, b"lower cyrillic").unwrap();
            let err_cyr = create_nsc_archive(
                &[f_upper, f_lower],
                &base.join("cyr.nsc"),
                CompressMode::Auto,
                1_048_576,
                None,
                |_, _, _, _| {},
            )
            .unwrap_err();
            assert!(err_cyr.contains("Конфликт имён"), "unexpected: {}", err_cyr);

            let e_upper = d1.join("É.txt");
            let e_lower = d2.join("é.txt");
            fs::write(&e_upper, b"upper latin").unwrap();
            fs::write(&e_lower, b"lower latin").unwrap();
            let err_lat = create_nsc_archive(
                &[e_upper, e_lower],
                &base.join("lat.nsc"),
                CompressMode::Auto,
                1_048_576,
                None,
                |_, _, _, _| {},
            )
            .unwrap_err();
            assert!(err_lat.contains("Конфликт имён"), "unexpected: {}", err_lat);
        }

        // 2. P2: TAR и TAR.GZ с корневой записью "." распаковываются целиком без ошибки
        let dot_tar = base.join("dot_root.tar");
        {
            let f = fs::File::create(&dot_tar).unwrap();
            let mut b = tar::Builder::new(f);
            let mut dir_hdr = tar::Header::new_gnu();
            dir_hdr.set_entry_type(tar::EntryType::Directory);
            dir_hdr.set_size(0);
            dir_hdr.set_mode(0o755);
            dir_hdr.set_cksum();
            b.append_data(&mut dir_hdr, ".", std::io::empty()).unwrap();

            let payload = b"hello from dot-rooted tar";
            let mut file_hdr = tar::Header::new_gnu();
            file_hdr.set_entry_type(tar::EntryType::Regular);
            file_hdr.set_size(payload.len() as u64);
            file_hdr.set_mode(0o644);
            file_hdr.set_cksum();
            b.append_data(&mut file_hdr, "./inside.txt", &payload[..]).unwrap();
            b.finish().unwrap();
        }
        let dot_tgz = base.join("dot_root.tar.gz");
        {
            let tar_bytes = fs::read(&dot_tar).unwrap();
            let f = fs::File::create(&dot_tgz).unwrap();
            let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            gz.write_all(&tar_bytes).unwrap();
            gz.finish().unwrap();
        }
        let out_tar = base.join("out_dot_tar");
        let (tf, _) = extract_any_archive(&dot_tar, &out_tar, None, |_, _, _, _| {}).unwrap();
        assert_eq!(tf, 1);
        assert_eq!(fs::read(out_tar.join("inside.txt")).unwrap(), b"hello from dot-rooted tar");

        let out_tgz = base.join("out_dot_tgz");
        let (gf, _) = extract_any_archive(&dot_tgz, &out_tgz, None, |_, _, _, _| {}).unwrap();
        assert_eq!(gf, 1);
        assert_eq!(fs::read(out_tgz.join("inside.txt")).unwrap(), b"hello from dot-rooted tar");

        // Выборочное извлечение корня "." из TAR и TAR.GZ извлекает все файлы (включая имена без префикса "./")
        let dot_plain_tar = base.join("dot_plain.tar");
        {
            let f = fs::File::create(&dot_plain_tar).unwrap();
            let mut b = tar::Builder::new(f);
            let mut dir_hdr = tar::Header::new_gnu();
            dir_hdr.set_entry_type(tar::EntryType::Directory);
            dir_hdr.set_size(0);
            dir_hdr.set_mode(0o755);
            dir_hdr.set_cksum();
            b.append_data(&mut dir_hdr, ".", std::io::empty()).unwrap();

            let payload = b"plain root item without dot-slash";
            let mut file_hdr = tar::Header::new_gnu();
            file_hdr.set_entry_type(tar::EntryType::Regular);
            file_hdr.set_size(payload.len() as u64);
            file_hdr.set_mode(0o644);
            file_hdr.set_cksum();
            b.append_data(&mut file_hdr, "item.txt", &payload[..]).unwrap();
            b.finish().unwrap();
        }
        let dot_plain_tgz = base.join("dot_plain.tar.gz");
        {
            let tar_bytes = fs::read(&dot_plain_tar).unwrap();
            let f = fs::File::create(&dot_plain_tgz).unwrap();
            let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            gz.write_all(&tar_bytes).unwrap();
            gz.finish().unwrap();
        }
        let out_dot_sel_tar = base.join("out_dot_sel_tar");
        let (stf, _) = crate::archive::extract_selected_from_archive(
            &dot_plain_tar,
            &out_dot_sel_tar,
            None,
            &[".".to_string()],
            |_, _, _, _| {},
        )
        .unwrap();
        assert_eq!(stf, 1);
        assert_eq!(fs::read(out_dot_sel_tar.join("item.txt")).unwrap(), b"plain root item without dot-slash");

        let out_dot_sel_tgz = base.join("out_dot_sel_tgz");
        let (sgf, _) = crate::archive::extract_selected_from_archive(
            &dot_plain_tgz,
            &out_dot_sel_tgz,
            None,
            &[".".to_string()],
            |_, _, _, _| {},
        )
        .unwrap();
        assert_eq!(sgf, 1);
        assert_eq!(fs::read(out_dot_sel_tgz.join("item.txt")).unwrap(), b"plain root item without dot-slash");

        // 2b. P1/P2: Коллизия имён при распаковке ZIP (A.txt + a.txt) на Windows возвращает ошибку и сохраняет первый файл,
        //            а İ.txt (U+0130) и i̇.txt (U+0069 U+0307) — разные файлы на NTFS и НЕ дают ложную коллизию!
        #[cfg(windows)]
        {
            let col_zip = base.join("case_collide.zip");
            {
                let f = fs::File::create(&col_zip).unwrap();
                let mut zw = zip::ZipWriter::new(f);
                let opts = zip::write::SimpleFileOptions::default();
                zw.start_file("A.txt", opts).unwrap();
                zw.write_all(b"FIRST_UPPER_A").unwrap();
                zw.start_file("a.txt", opts).unwrap();
                zw.write_all(b"SECOND_LOWER_A").unwrap();
                zw.finish().unwrap();
            }
            let out_col_full = base.join("out_col_zip_full");
            let err_col = extract_any_archive(&col_zip, &out_col_full, None, |_, _, _, _| {}).unwrap_err();
            assert!(
                err_col.contains("Конфликт имён при распаковке"),
                "unexpected zip collision error: {}",
                err_col
            );
            assert!(
                !out_col_full.join("A.txt").exists(),
                "при транзакционном отказе из-за коллизии имён частичный A.txt не должен оставаться на диске"
            );

            let distinct_zip = base.join("ntfs_distinct_unicode.zip");
            {
                let f = fs::File::create(&distinct_zip).unwrap();
                let mut zw = zip::ZipWriter::new(f);
                let opts = zip::write::SimpleFileOptions::default();
                for (name, body) in [
                    ("\u{0130}.txt", b"PRECOMPOSED_I_DOT".as_slice()),
                    ("i\u{0307}.txt", b"COMBINING_I_DOT".as_slice()),
                    ("I.txt", b"ASCII_UPPER_I".as_slice()),
                    ("\u{0131}.txt", b"DOTLESS_LOWER_I".as_slice()),
                    ("\u{03C3}.txt", b"GREEK_SIGMA".as_slice()),
                    ("\u{03C2}.txt", b"GREEK_FINAL_SIGMA".as_slice()),
                ] {
                    zw.start_file(name, opts).unwrap();
                    zw.write_all(body).unwrap();
                }
                zw.finish().unwrap();
            }
            let out_distinct = base.join("out_distinct_ntfs");
            let (df, _) = extract_any_archive(&distinct_zip, &out_distinct, None, |_, _, _, _| {}).unwrap();
            assert_eq!(df, 6);
            assert_eq!(fs::read(out_distinct.join("\u{0130}.txt")).unwrap(), b"PRECOMPOSED_I_DOT");
            assert_eq!(fs::read(out_distinct.join("i\u{0307}.txt")).unwrap(), b"COMBINING_I_DOT");
            assert_eq!(fs::read(out_distinct.join("I.txt")).unwrap(), b"ASCII_UPPER_I");
            assert_eq!(fs::read(out_distinct.join("\u{0131}.txt")).unwrap(), b"DOTLESS_LOWER_I");
            assert_eq!(fs::read(out_distinct.join("\u{03C3}.txt")).unwrap(), b"GREEK_SIGMA");
            assert_eq!(fs::read(out_distinct.join("\u{03C2}.txt")).unwrap(), b"GREEK_FINAL_SIGMA");

            // И упаковка этих же 6 файлов в NSCA на Windows (CompareStringOrdinal) тоже проходит без ложных коллизий!
            let distinct_nsc = base.join("ntfs_distinct_unicode.nsc");
            let distinct_inputs = vec![
                out_distinct.join("\u{0130}.txt"),
                out_distinct.join("i\u{0307}.txt"),
                out_distinct.join("I.txt"),
                out_distinct.join("\u{0131}.txt"),
                out_distinct.join("\u{03C3}.txt"),
                out_distinct.join("\u{03C2}.txt"),
            ];
            let ps = create_nsc_archive(
                &distinct_inputs,
                &distinct_nsc,
                CompressMode::Auto,
                1_048_576,
                None,
                |_, _, _, _| {},
            )
            .unwrap();
            assert_eq!(ps.files_count, 6);
            let out_distinct_nsc = base.join("out_distinct_nsc");
            let (nf2, _) = extract_any_archive(&distinct_nsc, &out_distinct_nsc, None, |_, _, _, _| {}).unwrap();
            assert_eq!(nf2, 6);
            assert_eq!(fs::read(out_distinct_nsc.join("I.txt")).unwrap(), b"ASCII_UPPER_I");
            assert_eq!(fs::read(out_distinct_nsc.join("\u{0131}.txt")).unwrap(), b"DOTLESS_LOWER_I");
            assert_eq!(fs::read(out_distinct_nsc.join("\u{03C3}.txt")).unwrap(), b"GREEK_SIGMA");
            assert_eq!(fs::read(out_distinct_nsc.join("\u{03C2}.txt")).unwrap(), b"GREEK_FINAL_SIGMA");
        }

        // 3. P2: Выборочная распаковка ZIP не требует пароль для чужой зашифрованной записи
        let mixed_zip = base.join("mixed_enc.zip");
        {
            let f = fs::File::create(&mixed_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let enc_opts = zip::write::SimpleFileOptions::default()
                .with_aes_encryption(zip::AesMode::Aes256, "topsecret");
            zw.start_file("secret.txt", enc_opts).unwrap();
            zw.write_all(b"classified data").unwrap();
            let pub_opts = zip::write::SimpleFileOptions::default();
            zw.start_file("public.txt", pub_opts).unwrap();
            zw.write_all(b"public data").unwrap();
            zw.finish().unwrap();
        }
        let out_pub = base.join("out_pub_zip");
        let (pf, _) = crate::archive::extract_selected_from_archive(
            &mixed_zip,
            &out_pub,
            None,
            &["public.txt".to_string()],
            |_, _, _, _| {},
        )
        .unwrap();
        assert_eq!(pf, 1);
        assert_eq!(fs::read(out_pub.join("public.txt")).unwrap(), b"public data");

        let err_sec = crate::archive::extract_selected_from_archive(
            &mixed_zip,
            &out_pub,
            None,
            &["secret.txt".to_string()],
            |_, _, _, _| {},
        )
        .unwrap_err();
        assert_eq!(err_sec, "PASSWORD_REQUIRED");

        // 4. P2: Однофайловый NS12 учитывает фильтр при выборочном извлечении
        let ns12_path = base.join("single.bin.nsc");
        let ns12_payload = b"single stream ns12 content";
        let (ns12_comp, _) = compress_bytes_with_progress(ns12_payload, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        fs::write(&ns12_path, &ns12_comp).unwrap();
        let out_ns12 = base.join("out_ns12");
        assert!(crate::archive::extract_selected_from_archive(
            &ns12_path,
            &out_ns12,
            None,
            &["other.bin".to_string()],
            |_, _, _, _| {}
        )
        .is_err());
        assert!(!out_ns12.join("single.bin").exists());
        let (nf, nb) = crate::archive::extract_selected_from_archive(
            &ns12_path,
            &out_ns12,
            None,
            &["single.bin".to_string()],
            |_, _, _, _| {},
        )
        .unwrap();
        assert_eq!((nf, nb as usize), (1, ns12_payload.len()));
        assert_eq!(fs::read(out_ns12.join("single.bin")).unwrap(), ns12_payload);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn audit_round4_regression_suite() {
        use std::io::Write;
        let base = std::env::temp_dir().join(format!("nscomp_audit_r4_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. P1: Однофайловый STREAM.NSC (заглавное расширение) в ту же папку НЕ перезаписывает исходный архив!
        let ns12_payload = b"important payload inside uppercase .NSC stream!";
        let (ns12_comp, _) = compress_bytes_with_progress(ns12_payload, CompressMode::Auto, 1_048_576, |_, _, _, _| {});
        let upper_nsc = base.join("STREAM.NSC");
        fs::write(&upper_nsc, &ns12_comp).unwrap();
        let (f1, b1) = extract_any_archive(&upper_nsc, &base, None, |_, _, _, _| {}).unwrap();
        assert_eq!((f1, b1 as usize), (1, ns12_payload.len()));
        assert_eq!(fs::read(&upper_nsc).unwrap(), ns12_comp, "source STREAM.NSC must remain intact!");
        assert_eq!(fs::read(base.join("STREAM")).unwrap(), ns12_payload);

        // И файл без .nsc в ту же папку извлекается в .out, не трогая исходник
        let no_ext_nsc = base.join("RAWDATA");
        fs::write(&no_ext_nsc, &ns12_comp).unwrap();
        extract_any_archive(&no_ext_nsc, &base, None, |_, _, _, _| {}).unwrap();
        assert_eq!(fs::read(&no_ext_nsc).unwrap(), ns12_comp);
        assert_eq!(fs::read(base.join("RAWDATA.out")).unwrap(), ns12_payload);

        // Unicode-имя без расширения (например, "🧩a" = 5 байт UTF-8) не вызывает панику при просмотре и извлечении
        let emoji_nsc = base.join("🧩a");
        fs::write(&emoji_nsc, &ns12_comp).unwrap();
        let einfo = list_any_archive(&emoji_nsc, None).unwrap();
        assert_eq!(einfo.entries[0].path, "🧩a.out");
        extract_any_archive(&emoji_nsc, &base, None, |_, _, _, _| {}).unwrap();
        assert_eq!(fs::read(base.join("🧩a.out")).unwrap(), ns12_payload);

        // 2. P2: Явно переданный пустой пароль Some("") отклоняется с ошибкой
        let src_f = base.join("secret_src.txt");
        fs::write(&src_f, b"must be encrypted if -p was given").unwrap();
        let err_empty_pwd = create_nsc_archive(
            &[src_f.clone()],
            &base.join("empty_pwd.nsc"),
            CompressMode::Auto,
            1_048_576,
            Some(""),
            |_, _, _, _| {},
        )
        .unwrap_err();
        assert!(err_empty_pwd.contains("Пароль не может быть пустым"), "unexpected: {}", err_empty_pwd);

        // 3. P2: Выбор нескольких путей [existing, missing] в ZIP, TAR, TAR.GZ и NSCA возвращает ошибку!
        let multi_nsc = base.join("multi_sel.nsc");
        create_nsc_archive(&[src_f.clone()], &multi_nsc, CompressMode::Auto, 1_048_576, None, |_, _, _, _| {}).unwrap();
        let multi_zip = base.join("multi_sel.zip");
        {
            let f = fs::File::create(&multi_zip).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file("ok.txt", zip::write::SimpleFileOptions::default()).unwrap();
            zw.write_all(b"ok").unwrap();
            zw.finish().unwrap();
        }
        let multi_tar = base.join("multi_sel.tar");
        {
            let f = fs::File::create(&multi_tar).unwrap();
            let mut tb = tar::Builder::new(f);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_entry_type(tar::EntryType::Regular);
            hdr.set_size(2);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            tb.append_data(&mut hdr, "ok.txt", &b"ok"[..]).unwrap();
            tb.finish().unwrap();
        }
        let multi_tgz = base.join("multi_sel.tar.gz");
        {
            let tb = fs::read(&multi_tar).unwrap();
            let f = fs::File::create(&multi_tgz).unwrap();
            let mut gz = flate2::write::GzEncoder::new(f, flate2::Compression::default());
            gz.write_all(&tb).unwrap();
            gz.finish().unwrap();
        }
        let out_ms = base.join("out_ms");
        let err_nsc = crate::archive::extract_selected_from_archive(
            &multi_nsc,
            &out_ms,
            None,
            &["secret_src.txt".to_string(), "missing.txt".to_string()],
            |_, _, _, _| {},
        )
        .unwrap_err();
        assert!(err_nsc.contains("missing.txt"), "unexpected: {}", err_nsc);
        for arc in [&multi_zip, &multi_tar, &multi_tgz] {
            let err = crate::archive::extract_selected_from_archive(
                arc,
                &out_ms,
                None,
                &["ok.txt".to_string(), "missing.txt".to_string()],
                |_, _, _, _| {},
            )
            .unwrap_err();
            assert!(err.contains("missing.txt"), "arc={} unexpected: {}", arc.display(), err);
        }

        // 4. P2: test_any_archive на TAR.GZ с испорченным CRC32 в трейлере GZIP возвращает ошибку!
        let mut bad_tgz_bytes = fs::read(&multi_tgz).unwrap();
        let len_tgz = bad_tgz_bytes.len();
        bad_tgz_bytes[len_tgz - 8] ^= 0xFF; // портим CRC32 в трейлере GZIP (TAR внутри остаётся валидным!)
        let bad_tgz = base.join("bad_crc_trailer.tar.gz");
        fs::write(&bad_tgz, &bad_tgz_bytes).unwrap();
        assert!(
            crate::archive::test_any_archive(&bad_tgz, None, |_, _, _, _| {}).is_err(),
            "corrupted GZIP trailer CRC32 in TAR.GZ must fail test_any_archive!"
        );
        assert!(!out_ms.exists(), "после ошибки фильтра вновь созданный out_ms должен быть удалён");
        fs::create_dir_all(&out_ms).unwrap();
        let target = out_ms.join("ok.txt");
        fs::write(&target, b"previous contents").unwrap();
        assert!(extract_any_archive(&bad_tgz, &out_ms, None, |_, _, _, _| {}).is_err());
        assert!(crate::archive::extract_selected_from_archive(
            &bad_tgz, &out_ms, None, &["ok.txt".into()], |_, _, _, _| {},
        ).is_err());
        assert_eq!(fs::read(&target).unwrap(), b"previous contents");
        assert!(fs::read_dir(&out_ms).unwrap().all(|entry| {
            !entry.unwrap().file_name().to_string_lossy().starts_with(".nscomp_tmp_")
        }));

        // 5. P2: Повреждённый NS12 с переполнением meta_len (varint = u64::MAX) не паникует!
        for flag in [1u8, 2u8, 5u8] {
            let mut bad_ns12 = Vec::new();
            bad_ns12.extend_from_slice(b"NS12");
            bad_ns12.extend_from_slice(&100u64.to_le_bytes()); // orig_len
            bad_ns12.push(flag);
            // LEB128 для u64::MAX (10 байт: 9x 0xFF + 0x01)
            bad_ns12.extend_from_slice(&[0xFF; 9]);
            bad_ns12.push(0x01);
            bad_ns12.extend_from_slice(&[0x00; 16]);
            assert!(
                decompress_bytes_with_progress(&bad_ns12, |_, _, _, _| {}).is_err(),
                "flag={} must return Err without panic",
                flag
            );
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn extraction_preserves_source_for_full_and_selected_modes() {
        use crate::archive::extract_selected_from_archive;
        use std::io::Write;

        let base = std::env::temp_dir().join(format!("nscomp_extract_source_{}", std::process::id()));
        let source_dir = base.join("inputs");
        fs::create_dir_all(&source_dir).unwrap();
        let payload = b"ordinary archived file";

        for ext in ["nsc", "zip", "7z", "tar", "tar.gz"] {
            let name = format!("archive.{ext}");
            let source = source_dir.join(&name);
            let archive = base.join(&name);
            fs::write(&source, payload).unwrap();
            match ext {
                "nsc" => {
                    create_nsc_archive(&[source], &archive, CompressMode::Auto, 1_048_576, None, |_, _, _, _| {}).unwrap();
                }
                "zip" => {
                    let mut zip = zip::ZipWriter::new(fs::File::create(&archive).unwrap());
                    zip.start_file(&name, zip::write::SimpleFileOptions::default()).unwrap();
                    zip.write_all(payload).unwrap();
                    zip.finish().unwrap();
                }
                "7z" => sevenz_rust2::compress_to_path(&source, &archive).unwrap(),
                _ => {
                    let mut tar = tar::Builder::new(Vec::new());
                    tar.append_path_with_name(&source, &name).unwrap();
                    let mut data = tar.into_inner().unwrap();
                    if ext == "tar.gz" {
                        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
                        gzip.write_all(&data).unwrap();
                        data = gzip.finish().unwrap();
                    }
                    fs::write(&archive, data).unwrap();
                }
            }

            let original = fs::read(&archive).unwrap();
            let full = extract_any_archive(&archive, &base, None, |_, _, _, _| {});
            assert!(full.unwrap_err().contains("совпадает с исходным архивом"), "{ext}");
            assert_eq!(fs::read(&archive).unwrap(), original);
            let selected = extract_selected_from_archive(&archive, &base, None, &[name], |_, _, _, _| {});
            assert!(selected.unwrap_err().contains("совпадает с исходным архивом"), "{ext}");
            assert_eq!(fs::read(&archive).unwrap(), original);
        }

        let mut text = [b'x'; 600];
        text[257..262].copy_from_slice(b"ustar");
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(&text).unwrap();
        let archive = base.join("plain.txt.gz");
        fs::write(&archive, gzip.finish().unwrap()).unwrap();
        assert_eq!(list_any_archive(&archive, None).unwrap().format, "GZIP");
        assert_eq!(extract_any_archive(&archive, &base, None, |_, _, _, _| {}).unwrap(), (1, 600));
        assert_eq!(fs::read(base.join("plain.txt")).unwrap(), text);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn audit_round5_regression_suite() {
        use std::io::Write;
        let base = std::env::temp_dir().join(format!("nscomp_audit_r5_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 1. P1: write_atomic_distinct_file отклоняет совпадение входного и выходного пути (защита CLI c/d)
        let src = base.join("same.bin");
        fs::write(&src, b"KEEP_SOURCE_INTACT").unwrap();
        let err_same = crate::archive::write_atomic_distinct_file(&src, &src, b"OVERWRITE").unwrap_err();
        assert!(err_same.contains("совпадает с исходным"), "unexpected: {}", err_same);
        assert_eq!(fs::read(&src).unwrap(), b"KEEP_SOURCE_INTACT");

        // 2. P2: Ошибочный выбор [existing, missing] в ZIP и TAR НЕ изменяет уже существующий файл в папке назначения!
        let zip_path = base.join("atomic_sel.zip");
        {
            let f = fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file("ok.txt", zip::write::SimpleFileOptions::default()).unwrap();
            zw.write_all(b"NEW_DATA_SHOULD_NOT_LAND").unwrap();
            zw.finish().unwrap();
        }
        let tar_path = base.join("atomic_sel.tar");
        {
            let f = fs::File::create(&tar_path).unwrap();
            let mut tb = tar::Builder::new(f);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_entry_type(tar::EntryType::Regular);
            hdr.set_size(24);
            hdr.set_mode(0o644);
            hdr.set_cksum();
            tb.append_data(&mut hdr, "ok.txt", &b"NEW_DATA_SHOULD_NOT_LAND"[..]).unwrap();
            tb.finish().unwrap();
        }
        for (idx, arc) in [&zip_path, &tar_path].iter().enumerate() {
            let out_dir = base.join(format!("out_atomic_{}", idx));
            fs::create_dir_all(&out_dir).unwrap();
            let existing = out_dir.join("ok.txt");
            fs::write(&existing, b"OLD_PRECIOUS_FILE").unwrap();
            let err = crate::archive::extract_selected_from_archive(
                arc,
                &out_dir,
                None,
                &["ok.txt".to_string(), "missing.txt".to_string()],
                |_, _, _, _| {},
            )
            .unwrap_err();
            assert!(err.contains("missing.txt"), "unexpected: {}", err);
            assert_eq!(fs::read(&existing).unwrap(), b"OLD_PRECIOUS_FILE");

            // 3. P2: Явный пустой фильтр "" отклоняется с ошибкой, а не распаковывает архив целиком
            let err_empty = crate::archive::extract_selected_from_archive(
                arc,
                &out_dir,
                None,
                &["".to_string()],
                |_, _, _, _| {},
            )
            .unwrap_err();
            assert!(err_empty.contains("Пустой путь в фильтре"), "unexpected: {}", err_empty);
            assert_eq!(fs::read(&existing).unwrap(), b"OLD_PRECIOUS_FILE");
        }

        // 4. P2: Огромный orig_len (usize::MAX) в заголовке NS12 Precomp/LRM возвращает Err без паники (try_reserve_exact)
        let mut oom_ns12 = Vec::new();
        oom_ns12.extend_from_slice(b"NS12");
        oom_ns12.extend_from_slice(&u64::MAX.to_le_bytes()); // orig_len = u64::MAX
        oom_ns12.push(2u8); // stream_flags = Precomp
        // meta_len = 2, meta = [1 (count), 0 (kind=Preflate)], exp_len = 0
        oom_ns12.extend_from_slice(&[2, 1, 0, 0]);
        assert!(decompress_bytes_with_progress(&oom_ns12, |_, _, _, _| {}).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}
