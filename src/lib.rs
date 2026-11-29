pub mod archive;
pub mod codec;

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
}
