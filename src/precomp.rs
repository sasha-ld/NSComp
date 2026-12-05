//! Прозрачный exact-repack префильтр Deflate / GZIP / Zlib / PNG / JPEG / WAV / BMP.

use crate::codec::is_cancelled;
use crate::entropy::{read_varint, write_varint};
use crc32fast::Hasher as Crc32;
use flate2::{Decompress, FlushDecompress, Status};
use preflate_rs::{preflate_whole_deflate_stream, recreate_whole_deflate_stream, PreflateConfig};
use std::convert::TryInto;
use std::sync::Mutex;

// --- Прозрачный preflate-префильтр Deflate / Zlib / многочанковый PNG (.docx, .xlsx, .pptx, .epub, .jar, .apk, .zip, .pdf, .png) ---
// Работает с ЛЮБЫМ Deflate-кодером (Office, .NET, Java, zlib, 7-Zip, WinRAR, miniz, Pillow) со 100% побайтовой верификацией!
#[inline]
fn quick_deflate_header_ok(src: &[u8]) -> bool {
    if src.is_empty() {
        return false;
    }
    let btype = (src[0] >> 1) & 3;
    if btype == 3 {
        return false; // BTYPE == 3 запрещён стандартом Deflate
    }
    if btype == 0 {
        // Несжатый блок: после 1-го байта идут LEN (u16) и NLEN == !LEN (u16)
        if src.len() < 5 {
            return false;
        }
        let len = u16::from_le_bytes([src[1], src[2]]);
        let nlen = u16::from_le_bytes([src[3], src[4]]);
        return len == !nlen;
    }
    true
}

fn inflate_bounds(
    dec: &mut Decompress,
    zlib_header: bool,
    src: &[u8],
    max_out: usize,
    tmp: &mut [u8; 16_384],
) -> Option<(usize, usize)> {
    dec.reset(zlib_header);
    let mut out_len = 0usize;
    let mut first = true;
    loop {
        let in_pos = dec.total_in() as usize;
        let in_slice = if in_pos < src.len() { &src[in_pos..] } else { &[] };
        let before_in = dec.total_in();
        let before_out = dec.total_out();
        // На первом шаге используем микро-срез 128 байт — ложные 78 9C отсекаются за ~50 нс!
        let buf: &mut [u8] = if first { &mut tmp[..128] } else { &mut tmp[..] };
        first = false;
        let status = dec.decompress(in_slice, buf, FlushDecompress::None).ok()?;
        let produced = (dec.total_out() - before_out) as usize;
        out_len += produced;
        if out_len > max_out {
            return None;
        }
        match status {
            Status::StreamEnd => return Some((out_len, dec.total_in() as usize)),
            Status::Ok | Status::BufError => {
                if dec.total_in() == before_in && produced == 0 {
                    return None;
                }
            }
        }
    }
}

fn safe_preflate(slice: &[u8], cfg: &PreflateConfig) -> Option<(preflate_rs::PreflateStreamChunkResult, preflate_rs::PlainText)> {
    // Защита от возможных внутренних паник preflate-rs на нестандартных/битых Deflate-потоках (напр. внутри ISO/WIM)
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        preflate_whole_deflate_stream(slice, cfg)
    })) {
        Ok(Ok(pair)) => Some(pair),
        _ => None,
    }
}

/// Пробует сначала быстрый preflate-rs, а если он вернул None (Windows WIC, zlib-ng min_len=3, zopfli, libdeflate),
/// переключается на собственный универсальный бит-точный NS-Preflate (`is_universal = true`).
fn preflate_any(slice: &[u8], cfg: &PreflateConfig) -> Option<(Vec<u8>, Vec<u8>, bool)> {
    if let Some((res, pt)) = safe_preflate(slice, cfg) {
        let raw = pt.text();
        if res.compressed_size == slice.len()
            && raw.len() >= 128
            && raw.len() > slice.len()
            && res.corrections.len() < slice.len() / 2
        {
            return Some((raw.to_vec(), res.corrections, false));
        }
    }
    if let Some((raw, corr)) = crate::ns_deflate::preflate_universal(slice, cfg.plain_text_limit) {
        return Some((raw, corr, true));
    }
    None
}

// --- Биективный префильтр пикселей PNG: Unfilter -> SubtractGreen (u8) -> Planar -> 2D MED ---
#[inline]
fn png_paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[inline]
fn med_pred(w: u8, n: u8, nw: u8) -> u8 {
    let (w, n, nw) = (w as i32, n as i32, nw as i32);
    let lo = w.min(n);
    let hi = w.max(n);
    if nw >= hi {
        lo as u8
    } else if nw <= lo {
        hi as u8
    } else {
        (w + n - nw) as u8
    }
}

#[inline]
fn png_bpp(color_type: u8) -> usize {
    match color_type {
        0 => 1, // Grayscale 8-bit
        2 => 3, // RGB 8-bit
        3 => 1, // Palette / Indexed 8-bit (v0.29.0: 2D neighbor-match bijection)
        4 => 2, // Grayscale + Alpha 8-bit (v0.29.0: Planar + 2D MED)
        6 => 4, // RGBA 8-bit
        _ => 0,
    }
}

#[inline(always)]
fn png_palette_preds(left: u8, up: u8, nw: u8) -> ([u8; 3], usize) {
    let mut p = [left, 0, 0];
    let mut k = 1usize;
    if up != left {
        p[k] = up;
        k += 1;
    }
    if nw != left && nw != up {
        p[k] = nw;
        k += 1;
    }
    (p, k)
}

#[inline(always)]
pub(crate) fn png_palette_2d_encode(px: u8, left: u8, up: u8, nw: u8) -> u8 {
    let (preds, k) = png_palette_preds(left, up, nw);
    let mut greater = 0u8;
    for j in 0..k {
        if px == preds[j] {
            return j as u8;
        }
        if preds[j] > px {
            greater += 1;
        }
    }
    px + greater
}

#[inline(always)]
pub(crate) fn png_palette_2d_decode(code: u8, left: u8, up: u8, nw: u8) -> u8 {
    let (mut preds, k) = png_palette_preds(left, up, nw);
    if (code as usize) < k {
        return preds[code as usize];
    }
    // Сортируем 1..3 уникальных предсказателя по возрастанию
    if k >= 2 && preds[0] > preds[1] {
        preds.swap(0, 1);
    }
    if k == 3 {
        if preds[1] > preds[2] {
            preds.swap(1, 2);
        }
        if preds[0] > preds[1] {
            preds.swap(0, 1);
        }
    }
    let mut val = code - (k as u8);
    for j in 0..k {
        if val >= preds[j] {
            val += 1;
        }
    }
    val
}

pub(crate) fn png_pixels_encode(raw: &[u8], width: usize, height: usize, color_type: u8) -> Option<Vec<u8>> {
    let bpp = png_bpp(color_type);
    if bpp == 0 || width == 0 || height == 0 {
        return None;
    }
    let row_bytes = width.checked_mul(bpp)?;
    let stride = row_bytes + 1;
    if raw.len() != height.checked_mul(stride)? {
        return None;
    }

    let mut filter_types = Vec::with_capacity(height);
    let mut recon = vec![0u8; height * row_bytes];

    for y in 0..height {
        let src_row = &raw[y * stride..(y + 1) * stride];
        let ft = src_row[0];
        if ft > 4 {
            return None;
        }
        filter_types.push(ft);
        let filt = &src_row[1..];
        let dst_off = y * row_bytes;
        for x in 0..row_bytes {
            let left = if x >= bpp { recon[dst_off + x - bpp] } else { 0 };
            let up = if y > 0 { recon[dst_off - row_bytes + x] } else { 0 };
            let up_left = if y > 0 && x >= bpp { recon[dst_off - row_bytes + x - bpp] } else { 0 };
            let pred = match ft {
                0 => 0,
                1 => left,
                2 => up,
                3 => (((left as u16) + (up as u16)) >> 1) as u8,
                _ => png_paeth(left, up, up_left),
            };
            recon[dst_off + x] = filt[x].wrapping_add(pred);
        }
    }

    // SubtractGreen (чистая u8-биекция!) + Planar + 2D MED (для color_type == 3 — 2D neighbor-match биекция!)
    let plane_sz = width * height;
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(&filter_types);

    if color_type == 3 {
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { recon[row + x - 1] } else { 0 };
                let n = if y > 0 { recon[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { recon[row - width + x - 1] } else { 0 };
                out.push(png_palette_2d_encode(recon[row + x], w, n, nw));
            }
        }
        debug_assert_eq!(out.len(), raw.len());
        return Some(out);
    }

    let mut plane = vec![0u8; plane_sz];
    for ch in 0..bpp {
        for i in 0..plane_sz {
            let base = i * bpp;
            plane[i] = if bpp >= 3 {
                let r = recon[base];
                let g = recon[base + 1];
                let b = recon[base + 2];
                match ch {
                    0 => g,
                    1 => r.wrapping_sub(g),
                    2 => b.wrapping_sub(g),
                    _ => recon[base + 3],
                }
            } else {
                recon[base + ch]
            };
        }
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { plane[row + x - 1] } else { 0 };
                let n = if y > 0 { plane[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { plane[row - width + x - 1] } else { 0 };
                out.push(plane[row + x].wrapping_sub(med_pred(w, n, nw)));
            }
        }
    }

    debug_assert_eq!(out.len(), raw.len());
    Some(out)
}

pub(crate) fn png_pixels_decode(enc: &[u8], width: usize, height: usize, color_type: u8) -> Result<Vec<u8>, String> {
    let bpp = png_bpp(color_type);
    if bpp == 0 || width == 0 || height == 0 {
        return Err("Некорректные параметры PNG".into());
    }
    let row_bytes = width.checked_mul(bpp).ok_or("Переполнение размеров PNG")?;
    let plane_sz = width.checked_mul(height).ok_or("Переполнение размеров PNG")?;
    let expected_len = plane_sz
        .checked_mul(bpp)
        .and_then(|v| v.checked_add(height))
        .ok_or("Переполнение размеров PNG")?;
    if enc.len() != expected_len {
        return Err("Некорректная длина пиксельного потока PNG".into());
    }

    let filter_types = &enc[..height];
    let mut recon = vec![0u8; plane_sz * bpp];

    if color_type == 3 {
        let src = &enc[height..height + plane_sz];
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { recon[row + x - 1] } else { 0 };
                let n = if y > 0 { recon[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { recon[row - width + x - 1] } else { 0 };
                recon[row + x] = png_palette_2d_decode(src[row + x], w, n, nw);
            }
        }
    } else {
        let mut planes = vec![vec![0u8; plane_sz]; bpp];

        for ch in 0..bpp {
            let src = &enc[height + ch * plane_sz..height + (ch + 1) * plane_sz];
            let p = &mut planes[ch];
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    let w = if x > 0 { p[row + x - 1] } else { 0 };
                    let n = if y > 0 { p[row - width + x] } else { 0 };
                    let nw = if x > 0 && y > 0 { p[row - width + x - 1] } else { 0 };
                    p[row + x] = src[row + x].wrapping_add(med_pred(w, n, nw));
                }
            }
        }

        for i in 0..plane_sz {
            let base = i * bpp;
            if bpp >= 3 {
                let g = planes[0][i];
                let dr = planes[1][i];
                let db = planes[2][i];
                recon[base] = dr.wrapping_add(g);
                recon[base + 1] = g;
                recon[base + 2] = db.wrapping_add(g);
                if bpp == 4 {
                    recon[base + 3] = planes[3][i];
                }
            } else {
                for ch in 0..bpp {
                    recon[base + ch] = planes[ch][i];
                }
            }
        }
    }

    // Накладываем ровно исходные фильтры строк (0..4)
    let stride = row_bytes + 1;
    let mut raw = Vec::with_capacity(height * stride);
    for y in 0..height {
        let ft = filter_types[y];
        raw.push(ft);
        let cur_off = y * row_bytes;
        for x in 0..row_bytes {
            let left = if x >= bpp { recon[cur_off + x - bpp] } else { 0 };
            let up = if y > 0 { recon[cur_off - row_bytes + x] } else { 0 };
            let up_left = if y > 0 && x >= bpp { recon[cur_off - row_bytes + x - bpp] } else { 0 };
            let pred = match ft {
                0 => 0,
                1 => left,
                2 => up,
                3 => (((left as u16) + (up as u16)) >> 1) as u8,
                _ => png_paeth(left, up, up_left),
            };
            raw.push(recon[cur_off + x].wrapping_sub(pred));
        }
    }
    Ok(raw)
}

// --- Биективный префильтр WAV PCM-16 / PCM-24 (RIFF/WAVE): Stereo Mid/Side + 2nd-order Δ² + ZigZag + Planar ---
fn parse_wav_pcm(data: &[u8], start: usize) -> Option<(usize, usize, u8, u8)> {
    let n = data.len();
    if start + 44 > n || &data[start..start + 4] != b"RIFF" || &data[start + 8..start + 12] != b"WAVE" {
        return None;
    }
    let riff_sz = u32::from_le_bytes(data[start + 4..start + 8].try_into().unwrap()) as usize;
    let riff_end = start.saturating_add(8).saturating_add(riff_sz).min(n);
    let mut cp = start + 12;
    let mut channels = 0u8;
    let mut bps_bytes = 0u8;
    let mut fmt_ok = false;

    while cp + 8 <= riff_end {
        let cid = &data[cp..cp + 4];
        let clen = u32::from_le_bytes(data[cp + 4..cp + 8].try_into().unwrap()) as usize;
        let payload_off = cp + 8;
        if payload_off + clen > n {
            return None;
        }
        if cid == b"fmt " && clen >= 16 {
            let audio_fmt = u16::from_le_bytes([data[payload_off], data[payload_off + 1]]);
            let ch = u16::from_le_bytes([data[payload_off + 2], data[payload_off + 3]]);
            let bps = u16::from_le_bytes([data[payload_off + 14], data[payload_off + 15]]);
            if audio_fmt == 1 && (ch == 1 || ch == 2) && (bps == 16 || bps == 24) {
                channels = ch as u8;
                bps_bytes = (bps / 8) as u8;
                fmt_ok = true;
            } else {
                return None;
            }
        } else if cid == b"data" && fmt_ok {
            let frame_sz = (channels as usize) * (bps_bytes as usize);
            let usable = (clen / frame_sz) * frame_sz;
            if usable >= 4096 {
                return Some((payload_off, usable, channels, bps_bytes));
            }
            return None;
        }
        let step = clen + (clen & 1); // RIFF чанки выровнены по 2 байта
        cp = payload_off.saturating_add(step);
    }
    None
}

#[inline]
fn sext24(v: i32) -> i32 {
    (v << 8) >> 8
}

fn wav_pcm24_encode(raw: &[u8], channels: u8) -> Vec<u8> {
    let ch = channels as usize;
    let frames = raw.len() / (ch * 3);
    let mut out = vec![0u8; raw.len()];
    let mut p1 = [0i32; 2];
    let mut p2 = [0i32; 2];

    for f in 0..frames {
        let base = f * ch * 3;
        let s0 = sext24(
            (raw[base] as i32) | ((raw[base + 1] as i32) << 8) | ((raw[base + 2] as i32) << 16),
        );
        let vals = if ch == 2 {
            let s1 = sext24(
                (raw[base + 3] as i32)
                    | ((raw[base + 4] as i32) << 8)
                    | ((raw[base + 5] as i32) << 16),
            );
            [s0, sext24(s1.wrapping_sub(s0))]
        } else {
            [s0, 0]
        };

        for c in 0..ch {
            let cur = vals[c];
            let pred = sext24(p1[c].wrapping_mul(2).wrapping_sub(p2[c]));
            let res = sext24(cur.wrapping_sub(pred));
            p2[c] = p1[c];
            p1[c] = cur;
            let zz = (((res << 1) ^ (res >> 31)) as u32) & 0x00FF_FFFF;
            let ch_off = c * frames * 3;
            out[ch_off + f] = ((zz >> 16) & 0xFF) as u8;
            out[ch_off + frames + f] = ((zz >> 8) & 0xFF) as u8;
            out[ch_off + frames * 2 + f] = (zz & 0xFF) as u8;
        }
    }
    out
}

fn wav_pcm24_decode(enc: &[u8], channels: u8) -> Result<Vec<u8>, String> {
    let ch = channels as usize;
    if (ch != 1 && ch != 2) || enc.len() % (ch * 3) != 0 {
        return Err("Некорректные параметры WAV PCM-24".into());
    }
    let frames = enc.len() / (ch * 3);
    let mut out = vec![0u8; enc.len()];
    let mut p1 = [0i32; 2];
    let mut p2 = [0i32; 2];

    for f in 0..frames {
        let mut vals = [0i32; 2];
        for c in 0..ch {
            let ch_off = c * frames * 3;
            let zz = ((enc[ch_off + f] as u32) << 16)
                | ((enc[ch_off + frames + f] as u32) << 8)
                | (enc[ch_off + frames * 2 + f] as u32);
            let res = sext24(((zz >> 1) as i32) ^ -((zz & 1) as i32));
            let pred = sext24(p1[c].wrapping_mul(2).wrapping_sub(p2[c]));
            let cur = sext24(res.wrapping_add(pred));
            p2[c] = p1[c];
            p1[c] = cur;
            vals[c] = cur;
        }
        let base = f * ch * 3;
        let v0 = (vals[0] as u32) & 0x00FF_FFFF;
        out[base] = (v0 & 0xFF) as u8;
        out[base + 1] = ((v0 >> 8) & 0xFF) as u8;
        out[base + 2] = ((v0 >> 16) & 0xFF) as u8;
        if ch == 2 {
            let r = (sext24(vals[1].wrapping_add(vals[0])) as u32) & 0x00FF_FFFF;
            out[base + 3] = (r & 0xFF) as u8;
            out[base + 4] = ((r >> 8) & 0xFF) as u8;
            out[base + 5] = ((r >> 16) & 0xFF) as u8;
        }
    }
    Ok(out)
}

// --- Биективный префильтр BMP (24-bit BGR / 32-bit BGRA BI_RGB): SubtractGreen(u8) + Planar + 2D MED ---
fn parse_bmp_rgb(data: &[u8], start: usize) -> Option<(usize, usize, u32, u32, u8)> {
    let n = data.len();
    if start + 54 > n || data[start] != b'B' || data[start + 1] != b'M' {
        return None;
    }
    let pixel_off = u32::from_le_bytes(data[start + 10..start + 14].try_into().unwrap()) as usize;
    let dib_size = u32::from_le_bytes(data[start + 14..start + 18].try_into().unwrap());
    if pixel_off < 54 || pixel_off > 65_536 || dib_size < 40 || dib_size > 124 {
        return None;
    }
    let width_i = i32::from_le_bytes(data[start + 18..start + 22].try_into().unwrap());
    let height_i = i32::from_le_bytes(data[start + 22..start + 26].try_into().unwrap());
    let planes = u16::from_le_bytes([data[start + 26], data[start + 27]]);
    let bpp_bits = u16::from_le_bytes([data[start + 28], data[start + 29]]);
    let compression = u32::from_le_bytes(data[start + 30..start + 34].try_into().unwrap());
    if width_i <= 0 || width_i > 32_768 || height_i == 0 || height_i.unsigned_abs() > 32_768 {
        return None;
    }
    if planes != 1 || compression != 0 || (bpp_bits != 24 && bpp_bits != 32) {
        return None;
    }
    let w = width_i as usize;
    let h = height_i.unsigned_abs() as usize;
    let bpp = (bpp_bits / 8) as usize;
    let row_stride = (w.checked_mul(bpp)?.checked_add(3)?) & !3;
    let data_len = row_stride.checked_mul(h)?;
    if data_len < 4096 || start.checked_add(pixel_off)?.checked_add(data_len)? > n {
        return None;
    }
    Some((start + pixel_off, data_len, w as u32, h as u32, bpp as u8))
}

fn bmp_rgb_encode(raw: &[u8], width: usize, height: usize, bpp: usize) -> Vec<u8> {
    let row_bytes = width * bpp;
    let row_stride = (row_bytes + 3) & !3;
    let pad_len = row_stride - row_bytes;
    let plane_sz = width * height;
    let mut out = Vec::with_capacity(raw.len());

    // Сохраняем точные байты выравнивания строк (0..3 байта на строку) в начале
    if pad_len > 0 {
        for y in 0..height {
            let off = y * row_stride + row_bytes;
            out.extend_from_slice(&raw[off..off + pad_len]);
        }
    }

    // BGR(A) -> SubtractGreen (G, B-G, R-G, [A]) + Planar + 2D MED
    let mut plane = vec![0u8; plane_sz];
    for ch in 0..bpp {
        for y in 0..height {
            let src_row = y * row_stride;
            let dst_row = y * width;
            for x in 0..width {
                let p = src_row + x * bpp;
                let b = raw[p];
                let g = raw[p + 1];
                let r = raw[p + 2];
                plane[dst_row + x] = match ch {
                    0 => g,
                    1 => b.wrapping_sub(g),
                    2 => r.wrapping_sub(g),
                    _ => raw[p + 3],
                };
            }
        }
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { plane[row + x - 1] } else { 0 };
                let n = if y > 0 { plane[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { plane[row - width + x - 1] } else { 0 };
                out.push(plane[row + x].wrapping_sub(med_pred(w, n, nw)));
            }
        }
    }
    debug_assert_eq!(out.len(), raw.len());
    out
}

fn bmp_rgb_decode(enc: &[u8], width: usize, height: usize, bpp: usize) -> Result<Vec<u8>, String> {
    if (bpp != 3 && bpp != 4) || width == 0 || height == 0 {
        return Err("Некорректные параметры BMP".into());
    }
    let row_bytes = width.checked_mul(bpp).ok_or("Переполнение BMP")?;
    let row_stride = (row_bytes.checked_add(3).ok_or("Переполнение BMP")?) & !3;
    let pad_len = row_stride - row_bytes;
    let pad_total = pad_len.checked_mul(height).ok_or("Переполнение BMP")?;
    let plane_sz = width.checked_mul(height).ok_or("Переполнение BMP")?;
    let expected = plane_sz
        .checked_mul(bpp)
        .and_then(|v| v.checked_add(pad_total))
        .ok_or("Переполнение BMP")?;
    if enc.len() != expected {
        return Err("Некорректная длина потока BMP".into());
    }

    let mut planes = vec![vec![0u8; plane_sz]; bpp];
    for ch in 0..bpp {
        let src = &enc[pad_total + ch * plane_sz..pad_total + (ch + 1) * plane_sz];
        let p = &mut planes[ch];
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let w = if x > 0 { p[row + x - 1] } else { 0 };
                let n = if y > 0 { p[row - width + x] } else { 0 };
                let nw = if x > 0 && y > 0 { p[row - width + x - 1] } else { 0 };
                p[row + x] = src[row + x].wrapping_add(med_pred(w, n, nw));
            }
        }
    }

    let mut out = vec![0u8; expected];
    for y in 0..height {
        let dst_row = y * row_stride;
        let src_row = y * width;
        for x in 0..width {
            let idx = src_row + x;
            let g = planes[0][idx];
            let db = planes[1][idx];
            let dr = planes[2][idx];
            let p = dst_row + x * bpp;
            out[p] = db.wrapping_add(g);
            out[p + 1] = g;
            out[p + 2] = dr.wrapping_add(g);
            if bpp == 4 {
                out[p + 3] = planes[3][idx];
            }
        }
        if pad_len > 0 {
            let po = y * pad_len;
            out[dst_row + row_bytes..dst_row + row_stride].copy_from_slice(&enc[po..po + pad_len]);
        }
    }
    Ok(out)
}

fn wav_pcm16_encode(raw: &[u8], channels: u8) -> Vec<u8> {
    let ch = channels as usize;
    let frames = raw.len() / (ch * 2);
    let mut out = vec![0u8; raw.len()];
    let mut p1 = [0i16; 2];
    let mut p2 = [0i16; 2];

    for f in 0..frames {
        let base = f * ch * 2;
        let s0 = i16::from_le_bytes([raw[base], raw[base + 1]]);
        let vals = if ch == 2 {
            let s1 = i16::from_le_bytes([raw[base + 2], raw[base + 3]]);
            [s0, s1.wrapping_sub(s0)] // Биективное Stereo Mid/Side: (L, R - L)
        } else {
            [s0, 0]
        };

        for c in 0..ch {
            let cur = vals[c];
            let pred = p1[c].wrapping_mul(2).wrapping_sub(p2[c]);
            let res = cur.wrapping_sub(pred);
            p2[c] = p1[c];
            p1[c] = cur;
            let zz = ((res << 1) ^ (res >> 15)) as u16;
            let ch_off = c * frames * 2;
            out[ch_off + f] = (zz >> 8) as u8;
            out[ch_off + frames + f] = (zz & 0xFF) as u8;
        }
    }
    out
}

fn wav_pcm16_decode(enc: &[u8], channels: u8) -> Result<Vec<u8>, String> {
    let ch = channels as usize;
    if (ch != 1 && ch != 2) || enc.len() % (ch * 2) != 0 {
        return Err("Некорректные параметры WAV PCM-16".into());
    }
    let frames = enc.len() / (ch * 2);
    let mut out = vec![0u8; enc.len()];
    let mut p1 = [0i16; 2];
    let mut p2 = [0i16; 2];

    for f in 0..frames {
        let mut vals = [0i16; 2];
        for c in 0..ch {
            let ch_off = c * frames * 2;
            let zz = ((enc[ch_off + f] as u16) << 8) | (enc[ch_off + frames + f] as u16);
            let res = ((zz >> 1) as i16) ^ -((zz & 1) as i16);
            let pred = p1[c].wrapping_mul(2).wrapping_sub(p2[c]);
            let cur = res.wrapping_add(pred);
            p2[c] = p1[c];
            p1[c] = cur;
            vals[c] = cur;
        }
        let base = f * ch * 2;
        out[base..base + 2].copy_from_slice(&vals[0].to_le_bytes());
        if ch == 2 {
            let r = vals[1].wrapping_add(vals[0]);
            out[base + 2..base + 4].copy_from_slice(&r.to_le_bytes());
        }
    }
    Ok(out)
}

enum PrecompRec {
    Deflate {
        lit_len: usize,
        corr: Vec<u8>,
        raw_len: usize,
        comp_len: usize,
        universal: bool,
    },
    PngIdat {
        lit_len: usize,
        zlib_hdr: [u8; 2],
        adler32: [u8; 4],
        idat_lens: Vec<usize>,
        corr: Vec<u8>,
        raw_len: usize,
        comp_len: usize,
        pixel_meta: Option<(u32, u32, u8)>, // (width, height, color_type) если применён SubtractGreen+Planar+MED
        universal: bool,
    },
    WavPcm {
        lit_len: usize,
        channels: u8,
        bps_bytes: u8, // 2 = PCM-16 (kind=3), 3 = PCM-24 (kind=8)
        data_len: usize,
    },
    JpegScan {
        lit_len: usize,
        hdr_len: usize,
        payload: Vec<u8>,
        orig_scan_len: usize,
    },
    BmpRgb {
        lit_len: usize,
        width: u32,
        height: u32,
        bpp: u8,
        data_len: usize,
    },
    ProgJpeg {
        lit_len: usize,
        hdr_len: usize,
        payload: Vec<u8>,
        orig_body_len: usize,
    },
    WavLpc {
        lit_len: usize,
        channels: u8,
        bps_bytes: u8,
        data_len: usize,
        payload: Vec<u8>,
    },
    Mp3Stream {
        lit_len: usize,
        orig_len: usize,
        payload: Vec<u8>,
    },
}

/// Разбирает заголовок GZIP (RFC 1952, 1F 8B 08) и возвращает смещение начала сырого Deflate-потока.
fn parse_gzip_header(data: &[u8], i: usize) -> Option<usize> {
    let n = data.len();
    if i + 18 > n || data[i] != 0x1F || data[i + 1] != 0x8B || data[i + 2] != 0x08 {
        return None;
    }
    let flg = data[i + 3];
    if (flg & 0xE0) != 0 {
        return None;
    }
    let mut p = i + 10;
    let max_hdr = (i + 4096).min(n);
    if (flg & 0x04) != 0 {
        if p + 2 > max_hdr {
            return None;
        }
        let xlen = u16::from_le_bytes([data[p], data[p + 1]]) as usize;
        p += 2 + xlen;
        if p > max_hdr {
            return None;
        }
    }
    if (flg & 0x08) != 0 {
        while p < max_hdr && data[p] != 0 {
            p += 1;
        }
        if p >= max_hdr {
            return None;
        }
        p += 1;
    }
    if (flg & 0x10) != 0 {
        while p < max_hdr && data[p] != 0 {
            p += 1;
        }
        if p >= max_hdr {
            return None;
        }
        p += 1;
    }
    if (flg & 0x02) != 0 {
        p += 2;
        if p > max_hdr {
            return None;
        }
    }
    if p + 10 <= n { Some(p) } else { None }
}

pub(crate) fn precomp_scan_range(data: &[u8], start: usize, end: usize, max_single: usize) -> Vec<usize> {
    let n = data.len();
    let lim = end.min(n.saturating_sub(8));
    let mut hits = Vec::new();
    let mut zlib_dec = Decompress::new(true);
    let mut raw_dec = Decompress::new(false);
    let mut tmp = [0u8; 16_384];
    let mut i = start;

    while i < lim {
        let b0 = data[i];
        if b0 == 0x89
            && i + 33 < n
            && &data[i..i + 8] == b"\x89PNG\r\n\x1a\n"
            && &data[i + 12..i + 16] == b"IHDR"
        {
            let ihdr_len = u32::from_be_bytes(data[i + 8..i + 12].try_into().unwrap()) as usize;
            if ihdr_len == 13 && i + 33 <= n {
                let mut cp = i + 8;
                let mut idat_start = None;
                let mut idat_end = 0usize;
                let mut idat_concat: Vec<u8> = Vec::new();
                let mut crc_ok = true;
                while cp + 12 <= n {
                    let clen = u32::from_be_bytes(data[cp..cp + 4].try_into().unwrap()) as usize;
                    let ctype = &data[cp + 4..cp + 8];
                    if cp + 12 + clen > n {
                        crc_ok = false;
                        break;
                    }
                    if ctype == b"IDAT" {
                        let expected_crc = u32::from_be_bytes(data[cp + 8 + clen..cp + 12 + clen].try_into().unwrap());
                        let mut h = Crc32::new();
                        h.update(&data[cp + 4..cp + 8 + clen]);
                        if h.finalize() != expected_crc {
                            crc_ok = false;
                            break;
                        }
                        if idat_start.is_none() {
                            idat_start = Some(cp);
                        }
                        idat_concat.extend_from_slice(&data[cp + 8..cp + 8 + clen]);
                        idat_end = cp + 12 + clen;
                        cp = idat_end;
                    } else if idat_start.is_some() {
                        break;
                    } else {
                        cp += 12 + clen;
                        if ctype == b"IEND" {
                            break;
                        }
                    }
                }
                if crc_ok
                    && idat_start.is_some()
                    && idat_concat.len() >= 38
                    && idat_concat[0] == 0x78
                    && quick_deflate_header_ok(&idat_concat[2..])
                {
                    if let Some((raw_sz, consumed)) = inflate_bounds(&mut zlib_dec, true, &idat_concat, max_single, &mut tmp) {
                        if consumed == idat_concat.len() && raw_sz >= 128 && raw_sz > consumed {
                            hits.push(i);
                            i = idat_end;
                            continue;
                        }
                    }
                }
            }
            i += 8;
            continue;
        }

        if b0 == 0xFF && i + 16 < n && data[i + 1] == 0xD8 && data[i + 2] == 0xFF {
            if let Some(info) = crate::ns_jpeg::parse_baseline_jpeg(data, i) {
                hits.push(i);
                i = info.jpeg_end;
                continue;
            }
            if let Some(pinfo) = crate::ns_jpeg::parse_progressive_jpeg(data, i) {
                hits.push(i);
                i = pinfo.jpeg_end;
                continue;
            }
            i += 2;
            continue;
        }

        if b0 == 0xFF && i + 4096 <= n && (data[i + 1] & 0xFE) == 0xFA {
            let scan_cap = (lim.saturating_sub(i)).max(16_384).min(max_single);
            if let Some(mp3_end) = crate::ns_mp3::probe_mp3_stream(data, i, scan_cap) {
                hits.push(i);
                i = mp3_end;
                continue;
            }
            i += 1;
            continue;
        }

        if b0 == 0x52 && i + 44 <= n && &data[i..i + 4] == b"RIFF" && &data[i + 8..i + 12] == b"WAVE" {
            if let Some((data_off, usable, _ch, _bps)) = parse_wav_pcm(data, i) {
                hits.push(i);
                i = data_off + usable;
                continue;
            }
            i += 4;
            continue;
        }

        if b0 == b'B' && i + 54 <= n && data[i + 1] == b'M' {
            if let Some((data_off, data_len, _, _, _)) = parse_bmp_rgb(data, i) {
                hits.push(i);
                i = data_off + data_len;
                continue;
            }
            i += 2;
            continue;
        }

        if b0 == 0x1F && i + 18 < n && data[i + 1] == 0x8B && data[i + 2] == 0x08 {
            if let Some(data_off) = parse_gzip_header(data, i) {
                if quick_deflate_header_ok(&data[data_off..]) {
                    if let Some((raw_sz, infl_consumed)) = inflate_bounds(&mut raw_dec, false, &data[data_off..], max_single, &mut tmp) {
                        let trailer_off = data_off + infl_consumed;
                        if raw_sz >= 128 && infl_consumed >= 32 && raw_sz > infl_consumed && trailer_off + 8 <= n {
                            let isize_le = u32::from_le_bytes(data[trailer_off + 4..trailer_off + 8].try_into().unwrap());
                            if isize_le == (raw_sz as u32) {
                                hits.push(i);
                                i = trailer_off + 8;
                                continue;
                            }
                        }
                    }
                }
            }
            i += 2;
            continue;
        }

        if b0 == 0x50 && i + 30 < n && data[i + 1] == 0x4B && data[i + 2] == 0x03 && data[i + 3] == 0x04 {
            let flags = u16::from_le_bytes([data[i + 6], data[i + 7]]);
            let method = u16::from_le_bytes([data[i + 8], data[i + 9]]);
            let comp_sz_hdr = u32::from_le_bytes([data[i + 18], data[i + 19], data[i + 20], data[i + 21]]) as usize;
            let name_len = u16::from_le_bytes([data[i + 26], data[i + 27]]) as usize;
            let extra_len = u16::from_le_bytes([data[i + 28], data[i + 29]]) as usize;
            let data_off = i + 30 + name_len + extra_len;
            if (flags & 1) == 0 && method == 8 && data_off + 16 < n && quick_deflate_header_ok(&data[data_off..]) {
                let slice = if comp_sz_hdr > 0 && data_off + comp_sz_hdr <= n {
                    &data[data_off..data_off + comp_sz_hdr]
                } else {
                    &data[data_off..]
                };
                if let Some((raw_sz, infl_consumed)) = inflate_bounds(&mut raw_dec, false, slice, max_single, &mut tmp) {
                    if raw_sz >= 128 && infl_consumed >= 32 && raw_sz > infl_consumed {
                        hits.push(i);
                        i = data_off + infl_consumed;
                        continue;
                    }
                }
            }
            i += 4;
            continue;
        }

        if b0 == 0x78
            && matches!(data[i + 1], 0x01 | 0x5E | 0x9C | 0xDA)
            && quick_deflate_header_ok(&data[i + 2..])
        {
            if let Some((raw_sz, consumed)) = inflate_bounds(&mut zlib_dec, true, &data[i..], max_single, &mut tmp) {
                if raw_sz >= 128 && consumed >= 38 && raw_sz > consumed {
                    hits.push(i);
                    i += consumed;
                    continue;
                }
            }
        }

        i += 1;
    }
    hits
}

pub(crate) fn precomp_encode(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>, usize, Vec<(usize, usize)>)> {
    let n = data.len();
    if n < 512 {
        return None;
    }

    let max_expanded = n.saturating_mul(16).saturating_add(32 * 1024 * 1024).min(512 * 1024 * 1024);
    let max_single = max_expanded.min(128 * 1024 * 1024);

    // Многопоточный пред-сканер кандидатов на крупных чанках (>= 2 МБ):
    // все ядра параллельно отсеивают ложные 78 9C через inflate_bounds, 0 МБ аллокаций при отсутствии потоков!
    let candidates: Vec<usize> = if n >= 2 * 1024 * 1024 {
        let max_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
        let workers = max_threads.min(n / (1024 * 1024)).max(1);
        let slice_len = (n + workers - 1) / workers;
        let parts: Vec<Mutex<Vec<usize>>> = (0..workers).map(|_| Mutex::new(Vec::new())).collect();
        let parts_ref = &parts;
        std::thread::scope(|s| {
            for w in 0..workers {
                let start = w * slice_len;
                let end = ((w + 1) * slice_len).min(n);
                if start >= end {
                    continue;
                }
                s.spawn(move || {
                    let local = precomp_scan_range(data, start, end, max_single);
                    *parts_ref[w].lock().unwrap() = local;
                });
            }
        });
        let mut all = Vec::new();
        for p in parts {
            all.extend(p.into_inner().unwrap());
        }
        all
    } else {
        precomp_scan_range(data, 0, n, max_single)
    };

    if candidates.is_empty() {
        return None;
    }

    let mut expanded: Vec<u8> = Vec::new(); // Ленивая аллокация: только при первой подтверждённой записи!
    let mut records: Vec<PrecompRec> = Vec::new();
    let mut exp_ranges: Vec<(usize, usize)> = Vec::new();
    let mut lit_start = 0usize;
    let mut cur_min_i = 0usize;
    let mut total_raw = 0usize;
    let mut total_comp = 0usize;
    let mut total_corr = 0usize;
    let mut has_wav = false;
    let mut has_jpeg = false;
    let mut zlib_dec = Decompress::new(true);
    let mut raw_dec = Decompress::new(false);
    let mut tmp = [0u8; 16_384];

    for i in candidates {
        if i < cur_min_i || i + 8 >= n || expanded.len() >= max_expanded {
            continue;
        }
        let b0 = data[i];

        // 0. Многочанковый PNG (\x89PNG\r\n\x1a\n): склейка цепочки IDAT + Preflate + (Unfilter + SubtractGreen + Planar + MED)
        if b0 == 0x89
            && i + 33 < n
            && &data[i..i + 8] == b"\x89PNG\r\n\x1a\n"
            && &data[i + 12..i + 16] == b"IHDR"
        {
            let ihdr_len = u32::from_be_bytes(data[i + 8..i + 12].try_into().unwrap()) as usize;
            if ihdr_len == 13 && i + 33 <= n {
                let width = u32::from_be_bytes(data[i + 16..i + 20].try_into().unwrap());
                let height = u32::from_be_bytes(data[i + 20..i + 24].try_into().unwrap());
                let bit_depth = data[i + 24];
                let color_type = data[i + 25];
                let compression = data[i + 26];
                let filter_method = data[i + 27];
                let interlace = data[i + 28];

                let mut cp = i + 8;
                let mut idat_start = None;
                let mut idat_end = 0usize;
                let mut idat_lens: Vec<usize> = Vec::new();
                let mut idat_concat: Vec<u8> = Vec::new();
                let mut crc_ok = true;

                while cp + 12 <= n {
                    let clen = u32::from_be_bytes(data[cp..cp + 4].try_into().unwrap()) as usize;
                    let ctype = &data[cp + 4..cp + 8];
                    if cp + 12 + clen > n {
                        crc_ok = false;
                        break;
                    }
                    if ctype == b"IDAT" {
                        let expected_crc = u32::from_be_bytes(data[cp + 8 + clen..cp + 12 + clen].try_into().unwrap());
                        let mut h = Crc32::new();
                        h.update(&data[cp + 4..cp + 8 + clen]);
                        if h.finalize() != expected_crc {
                            crc_ok = false;
                            break;
                        }
                        if idat_start.is_none() {
                            idat_start = Some(cp);
                        }
                        idat_lens.push(clen);
                        idat_concat.extend_from_slice(&data[cp + 8..cp + 8 + clen]);
                        idat_end = cp + 12 + clen;
                        cp = idat_end;
                    } else if idat_start.is_some() {
                        break;
                    } else {
                        cp += 12 + clen;
                        if ctype == b"IEND" {
                            break;
                        }
                    }
                }

                if crc_ok
                    && idat_start.is_some()
                    && idat_concat.len() >= 38
                    && idat_concat[0] == 0x78
                    && quick_deflate_header_ok(&idat_concat[2..])
                {
                    let budget = (max_expanded - expanded.len()).min(128 * 1024 * 1024);
                    if let Some((raw_sz, consumed)) = inflate_bounds(&mut zlib_dec, true, &idat_concat, budget, &mut tmp) {
                        if consumed == idat_concat.len() && raw_sz >= 128 && raw_sz > consumed {
                            let deflate_len = consumed - 6;
                            let cfg = PreflateConfig {
                                max_chain_length: 4096,
                                plain_text_limit: budget,
                                verify_compression: true,
                            };
                            if let Some((raw, corr, universal)) = preflate_any(&idat_concat[2..2 + deflate_len], &cfg) {
                                let istart = idat_start.unwrap();
                                let zlib_hdr = [idat_concat[0], idat_concat[1]];
                                let adler32: [u8; 4] = idat_concat[consumed - 4..consumed].try_into().unwrap();

                                let (payload_bytes, pixel_meta) = if compression == 0
                                    && filter_method == 0
                                    && bit_depth == 8
                                    && interlace == 0
                                    && png_bpp(color_type) > 0
                                {
                                    if let Some(enc_px) = png_pixels_encode(&raw, width as usize, height as usize, color_type) {
                                        (enc_px, Some((width, height, color_type)))
                                    } else {
                                        (raw, None)
                                    }
                                } else {
                                    (raw, None)
                                };

                                if expanded.capacity() == 0 {
                                    expanded.reserve(n);
                                }
                                let lit_len = istart - lit_start;
                                expanded.extend_from_slice(&data[lit_start..istart]);
                                let exp_s = expanded.len();
                                expanded.extend_from_slice(&payload_bytes);
                                exp_ranges.push((exp_s, expanded.len()));
                                total_raw += payload_bytes.len();
                                total_comp += deflate_len;
                                total_corr += corr.len();
                                records.push(PrecompRec::PngIdat {
                                    lit_len,
                                    zlib_hdr,
                                    adler32,
                                    idat_lens,
                                    corr,
                                    raw_len: payload_bytes.len(),
                                    comp_len: deflate_len,
                                    pixel_meta,
                                    universal,
                                });
                                lit_start = idat_end;
                                cur_min_i = idat_end;
                                continue;
                            }
                        }
                    }
                }
            }
            continue;
        }

        // 0c. Baseline SOF0 & Progressive SOF2 JPEG (FF D8 FF): Huffman -> 2D-контекстный DualProb Range Coder
        if b0 == 0xFF && i + 16 < n && data[i + 1] == 0xD8 && data[i + 2] == 0xFF {
            if let Some(info) = crate::ns_jpeg::parse_baseline_jpeg(data, i) {
                let orig_scan = &data[info.scan_start..info.scan_end];
                if let Some(payload) = crate::ns_jpeg::compress_jpeg_scan(&info, orig_scan) {
                    if expanded.capacity() == 0 {
                        expanded.reserve(n.min(4 * 1024 * 1024));
                    }
                    let lit_len = info.scan_start - lit_start;
                    let hdr_len = info.scan_start - i;
                    expanded.extend_from_slice(&data[lit_start..info.scan_start]);
                    has_jpeg = true;
                    total_corr += payload.len();
                    records.push(PrecompRec::JpegScan {
                        lit_len,
                        hdr_len,
                        payload,
                        orig_scan_len: orig_scan.len(),
                    });
                    lit_start = info.scan_end;
                    cur_min_i = info.jpeg_end;
                    continue;
                }
            } else if let Some(pinfo) = crate::ns_jpeg::parse_progressive_jpeg(data, i) {
                if let Some(payload) = crate::ns_jpeg::compress_prog_jpeg(&pinfo, data) {
                    let hdr_slice = &data[i..pinfo.first_scan_start];
                    let orig_body = &data[pinfo.first_scan_start..pinfo.eoi_pos];
                    // Строгая 100% побайтовая самопроверка Progressive SOF2 перед принятием!
                    if let Ok(rebuilt) = crate::ns_jpeg::decompress_prog_jpeg(hdr_slice, &payload) {
                        if rebuilt == orig_body {
                            if expanded.capacity() == 0 {
                                expanded.reserve(n.min(4 * 1024 * 1024));
                            }
                            let lit_len = pinfo.first_scan_start - lit_start;
                            let hdr_len = pinfo.first_scan_start - i;
                            expanded.extend_from_slice(&data[lit_start..pinfo.first_scan_start]);
                            has_jpeg = true;
                            total_corr += payload.len();
                            records.push(PrecompRec::ProgJpeg {
                                lit_len,
                                hdr_len,
                                payload,
                                orig_body_len: orig_body.len(),
                            });
                            lit_start = pinfo.eoi_pos;
                            cur_min_i = pinfo.jpeg_end;
                            continue;
                        }
                    }
                }
            }
            continue;
        }

        // 0c2. MPEG-1 Layer III (.mp3): NS-MP3 (биективный репакер Хаффмана + bit reservoir -> DualProb RC;
        // каждый гранул уже побитово проверен inline внутри compress_mp3_stream!)
        if b0 == 0xFF && i + 4096 <= n && (data[i + 1] & 0xFE) == 0xFA {
            if let Some((consumed, payload)) = crate::ns_mp3::compress_mp3_stream(&data[i..], max_single) {
                if expanded.capacity() == 0 {
                    expanded.reserve(n.min(4 * 1024 * 1024));
                }
                let lit_len = i - lit_start;
                expanded.extend_from_slice(&data[lit_start..i]);
                has_jpeg = true;
                total_corr += payload.len();
                records.push(PrecompRec::Mp3Stream {
                    lit_len,
                    orig_len: consumed,
                    payload,
                });
                lit_start = i + consumed;
                cur_min_i = lit_start;
                continue;
            }
            continue;
        }

        // 0b. WAV PCM-16 / PCM-24 (RIFF/WAVE): NS-WAV-LPC (4-mode Stereo + LPC-12 + DualProb RC) с фоллбеком на Δ²+Planar
        if b0 == 0x52 && i + 44 <= n && &data[i..i + 4] == b"RIFF" && &data[i + 8..i + 12] == b"WAVE" {
            if let Some((data_off, usable, channels, bps_bytes)) = parse_wav_pcm(data, i) {
                let pcm_raw = &data[data_off..data_off + usable];
                if let Some(payload) = crate::ns_wav::compress_wav_lpc(pcm_raw, channels, bps_bytes) {
                    if payload.len() + 32 < usable {
                        if expanded.capacity() == 0 {
                            expanded.reserve(n.min(4 * 1024 * 1024));
                        }
                        let lit_len = data_off - lit_start;
                        expanded.extend_from_slice(&data[lit_start..data_off]);
                        has_wav = true;
                        total_corr += payload.len();
                        records.push(PrecompRec::WavLpc {
                            lit_len,
                            channels,
                            bps_bytes,
                            data_len: usable,
                            payload,
                        });
                        lit_start = data_off + usable;
                        cur_min_i = lit_start;
                        continue;
                    }
                }
                if expanded.capacity() == 0 {
                    expanded.reserve(n);
                }
                let lit_len = data_off - lit_start;
                expanded.extend_from_slice(&data[lit_start..data_off]);
                let exp_s = expanded.len();
                let enc = if bps_bytes == 3 {
                    wav_pcm24_encode(pcm_raw, channels)
                } else {
                    wav_pcm16_encode(pcm_raw, channels)
                };
                expanded.extend_from_slice(&enc);
                exp_ranges.push((exp_s, expanded.len()));
                has_wav = true;
                records.push(PrecompRec::WavPcm {
                    lit_len,
                    channels,
                    bps_bytes,
                    data_len: usable,
                });
                lit_start = data_off + usable;
                cur_min_i = lit_start;
                continue;
            }
            continue;
        }

        // 0d. BMP 24/32-bit BI_RGB: SubtractGreen(u8) + Planar + 2D MED -> BWT-NS v2
        if b0 == b'B' && i + 54 <= n && data[i + 1] == b'M' {
            if let Some((data_off, data_len, w, h, bpp)) = parse_bmp_rgb(data, i) {
                if expanded.capacity() == 0 {
                    expanded.reserve(n);
                }
                let lit_len = data_off - lit_start;
                expanded.extend_from_slice(&data[lit_start..data_off]);
                let exp_s = expanded.len();
                let enc = bmp_rgb_encode(&data[data_off..data_off + data_len], w as usize, h as usize, bpp as usize);
                expanded.extend_from_slice(&enc);
                exp_ranges.push((exp_s, expanded.len()));
                has_wav = true; // активируем precomp даже при raw_len == comp_len
                records.push(PrecompRec::BmpRgb {
                    lit_len,
                    width: w,
                    height: h,
                    bpp,
                    data_len,
                });
                lit_start = data_off + data_len;
                cur_min_i = lit_start;
                continue;
            }
            continue;
        }

        // 0e. GZIP-поток (1F 8B 08: .gz, .tar.gz, .tgz, multi-member gzip) — 100% обратная совместимость через PrecompRec::Deflate!
        if b0 == 0x1F && i + 18 < n && data[i + 1] == 0x8B && data[i + 2] == 0x08 {
            if let Some(data_off) = parse_gzip_header(data, i) {
                if quick_deflate_header_ok(&data[data_off..]) {
                    let budget = (max_expanded - expanded.len()).min(128 * 1024 * 1024);
                    if let Some((raw_sz, infl_consumed)) = inflate_bounds(&mut raw_dec, false, &data[data_off..], budget, &mut tmp) {
                        let trailer_off = data_off + infl_consumed;
                        if raw_sz >= 128 && infl_consumed >= 32 && raw_sz > infl_consumed && trailer_off + 8 <= n {
                            let crc_le = u32::from_le_bytes(data[trailer_off..trailer_off + 4].try_into().unwrap());
                            let isize_le = u32::from_le_bytes(data[trailer_off + 4..trailer_off + 8].try_into().unwrap());
                            if isize_le == (raw_sz as u32) {
                                let cfg = PreflateConfig {
                                    max_chain_length: 4096,
                                    plain_text_limit: budget,
                                    verify_compression: true,
                                };
                                if let Some((raw, corr, universal)) = preflate_any(&data[data_off..trailer_off], &cfg) {
                                    let mut h = Crc32::new();
                                    h.update(&raw);
                                    if h.finalize() == crc_le {
                                        if expanded.capacity() == 0 {
                                            expanded.reserve(n);
                                        }
                                        let lit_len = data_off - lit_start;
                                        expanded.extend_from_slice(&data[lit_start..data_off]);
                                        let exp_s = expanded.len();
                                        expanded.extend_from_slice(&raw);
                                        exp_ranges.push((exp_s, expanded.len()));
                                        total_raw += raw.len();
                                        total_comp += infl_consumed;
                                        total_corr += corr.len();
                                        records.push(PrecompRec::Deflate {
                                            lit_len,
                                            corr,
                                            raw_len: raw.len(),
                                            comp_len: infl_consumed,
                                            universal,
                                        });
                                        lit_start = trailer_off;
                                        cur_min_i = trailer_off + 8;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            continue;
        }

        // 1. ZIP Local File Header: PK\x03\x04 (docx, xlsx, pptx, epub, jar, apk, odt, zip)
        if b0 == 0x50 && i + 30 < n && data[i + 1] == 0x4B && data[i + 2] == 0x03 && data[i + 3] == 0x04 {
            let flags = u16::from_le_bytes([data[i + 6], data[i + 7]]);
            let method = u16::from_le_bytes([data[i + 8], data[i + 9]]);
            let comp_sz_hdr = u32::from_le_bytes([data[i + 18], data[i + 19], data[i + 20], data[i + 21]]) as usize;
            let name_len = u16::from_le_bytes([data[i + 26], data[i + 27]]) as usize;
            let extra_len = u16::from_le_bytes([data[i + 28], data[i + 29]]) as usize;
            let data_off = i + 30 + name_len + extra_len;

            if (flags & 1) == 0 && method == 8 && data_off + 16 < n && quick_deflate_header_ok(&data[data_off..]) {
                let slice = if comp_sz_hdr > 0 && data_off + comp_sz_hdr <= n {
                    &data[data_off..data_off + comp_sz_hdr]
                } else {
                    &data[data_off..]
                };
                let budget = (max_expanded - expanded.len()).min(128 * 1024 * 1024);
                if let Some((raw_sz, infl_consumed)) = inflate_bounds(&mut raw_dec, false, slice, budget, &mut tmp) {
                    if raw_sz >= 128 && infl_consumed >= 32 && raw_sz > infl_consumed {
                        let cfg = PreflateConfig {
                            max_chain_length: 4096,
                            plain_text_limit: budget,
                            verify_compression: true,
                        };
                        if let Some((raw, corr, universal)) = preflate_any(&data[data_off..data_off + infl_consumed], &cfg) {
                            if expanded.capacity() == 0 {
                                expanded.reserve(n);
                            }
                            let lit_len = data_off - lit_start;
                            expanded.extend_from_slice(&data[lit_start..data_off]);
                            let exp_s = expanded.len();
                            expanded.extend_from_slice(&raw);
                            exp_ranges.push((exp_s, expanded.len()));
                            total_raw += raw.len();
                            total_comp += infl_consumed;
                            total_corr += corr.len();
                            records.push(PrecompRec::Deflate {
                                lit_len,
                                corr,
                                raw_len: raw.len(),
                                comp_len: infl_consumed,
                                universal,
                            });
                            lit_start = data_off + infl_consumed;
                            cur_min_i = lit_start;
                            continue;
                        }
                    }
                }
            }
            continue;
        }

        // 2. Zlib-поток (PDF /FlateDecode, git-объекты, zlib-блоки)
        if b0 == 0x78
            && matches!(data[i + 1], 0x01 | 0x5E | 0x9C | 0xDA)
            && quick_deflate_header_ok(&data[i + 2..])
        {
            let budget = (max_expanded - expanded.len()).min(128 * 1024 * 1024);
            if let Some((raw_sz, consumed)) = inflate_bounds(&mut zlib_dec, true, &data[i..], budget, &mut tmp) {
                if raw_sz >= 128 && consumed >= 38 && raw_sz > consumed {
                    let deflate_off = i + 2;
                    let deflate_len = consumed - 6;
                    let cfg = PreflateConfig {
                        max_chain_length: 4096,
                        plain_text_limit: budget,
                        verify_compression: true,
                    };
                    if let Some((raw, corr, universal)) = preflate_any(&data[deflate_off..deflate_off + deflate_len], &cfg) {
                        if expanded.capacity() == 0 {
                            expanded.reserve(n);
                        }
                        let lit_len = deflate_off - lit_start;
                        expanded.extend_from_slice(&data[lit_start..deflate_off]);
                        let exp_s = expanded.len();
                        expanded.extend_from_slice(&raw);
                        exp_ranges.push((exp_s, expanded.len()));
                        total_raw += raw.len();
                        total_comp += deflate_len;
                        total_corr += corr.len();
                        records.push(PrecompRec::Deflate {
                            lit_len,
                            corr,
                            raw_len: raw.len(),
                            comp_len: deflate_len,
                            universal,
                        });
                        lit_start = deflate_off + deflate_len;
                        cur_min_i = lit_start + 4;
                        continue;
                    }
                }
            }
        }
    }

    if records.is_empty() || (!has_wav && !has_jpeg && (total_raw < 1024 || total_raw <= total_comp + total_corr)) {
        return None;
    }

    expanded.extend_from_slice(&data[lit_start..n]);

    let mut meta = Vec::with_capacity(records.len() * 20 + total_corr + 8);
    write_varint(&mut meta, records.len());
    for rec in &records {
        match rec {
            PrecompRec::Deflate { lit_len, corr, raw_len, comp_len, universal } => {
                meta.push(if *universal { 4u8 } else { 0u8 });
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, corr.len());
                meta.extend_from_slice(corr);
                write_varint(&mut meta, *raw_len);
                write_varint(&mut meta, *comp_len);
            }
            PrecompRec::PngIdat {
                lit_len,
                zlib_hdr,
                adler32,
                idat_lens,
                corr,
                raw_len,
                comp_len,
                pixel_meta,
                universal,
            } => {
                let kind = match (*universal, pixel_meta.is_some()) {
                    (false, false) => 1u8,
                    (false, true) => 2u8,
                    (true, false) => 5u8,
                    (true, true) => 6u8,
                };
                meta.push(kind);
                write_varint(&mut meta, *lit_len);
                meta.extend_from_slice(zlib_hdr);
                meta.extend_from_slice(adler32);
                write_varint(&mut meta, idat_lens.len());
                for &cl in idat_lens {
                    write_varint(&mut meta, cl);
                }
                if let Some((w, h, ct)) = pixel_meta {
                    write_varint(&mut meta, *w as usize);
                    write_varint(&mut meta, *h as usize);
                    meta.push(*ct);
                }
                write_varint(&mut meta, corr.len());
                meta.extend_from_slice(corr);
                write_varint(&mut meta, *raw_len);
                write_varint(&mut meta, *comp_len);
            }
            PrecompRec::WavPcm { lit_len, channels, bps_bytes, data_len } => {
                meta.push(if *bps_bytes == 3 { 8u8 } else { 3u8 });
                write_varint(&mut meta, *lit_len);
                meta.push(*channels);
                write_varint(&mut meta, *data_len);
            }
            PrecompRec::JpegScan { lit_len, hdr_len, payload, orig_scan_len } => {
                meta.push(7u8);
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, *hdr_len);
                write_varint(&mut meta, payload.len());
                meta.extend_from_slice(payload);
                write_varint(&mut meta, *orig_scan_len);
            }
            PrecompRec::BmpRgb { lit_len, width, height, bpp, data_len } => {
                meta.push(9u8);
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, *width as usize);
                write_varint(&mut meta, *height as usize);
                meta.push(*bpp);
                write_varint(&mut meta, *data_len);
            }
            PrecompRec::ProgJpeg { lit_len, hdr_len, payload, orig_body_len } => {
                meta.push(10u8);
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, *hdr_len);
                write_varint(&mut meta, payload.len());
                meta.extend_from_slice(payload);
                write_varint(&mut meta, *orig_body_len);
            }
            PrecompRec::WavLpc { lit_len, channels, bps_bytes, data_len, payload } => {
                meta.push(11u8);
                write_varint(&mut meta, *lit_len);
                meta.push(*channels);
                meta.push(*bps_bytes);
                write_varint(&mut meta, *data_len);
                write_varint(&mut meta, payload.len());
                meta.extend_from_slice(payload);
            }
            PrecompRec::Mp3Stream { lit_len, orig_len, payload } => {
                meta.push(12u8);
                write_varint(&mut meta, *lit_len);
                write_varint(&mut meta, *orig_len);
                write_varint(&mut meta, payload.len());
                meta.extend_from_slice(payload);
            }
        }
    }

    Some((expanded, meta, records.len(), exp_ranges))
}

fn take_slice_checked<'a>(buf: &'a [u8], pos: &mut usize, len: usize, err: &str) -> Result<&'a [u8], String> {
    let end = pos.checked_add(len).ok_or_else(|| err.to_string())?;
    if end > buf.len() {
        return Err(err.to_string());
    }
    let slice = &buf[*pos..end];
    *pos = end;
    Ok(slice)
}

pub(crate) fn precomp_decode(expanded: &[u8], meta: &[u8], orig_len: usize) -> Result<Vec<u8>, String> {
    if is_cancelled() {
        return Err("Операция отменена пользователем".into());
    }
    let mut mpos = 0usize;
    let count = read_varint(meta, &mut mpos)?;
    let mut out = Vec::new();
    out.try_reserve_exact(orig_len)
        .map_err(|_| "Недостаточно памяти для восстановления Precomp".to_string())?;
    let mut epos = 0usize;

    for _ in 0..count {
        if is_cancelled() {
            return Err("Операция отменена пользователем".into());
        }
        if mpos >= meta.len() {
            return Err("Повреждённые метаданные Precomp".into());
        }
        let kind = meta[mpos];
        mpos += 1;

        if kind == 0 || kind == 4 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let corr_len = read_varint(meta, &mut mpos)?;
            let corr = take_slice_checked(meta, &mut mpos, corr_len, "Повреждённые метаданные Preflate")?;
            let raw_len = read_varint(meta, &mut mpos)?;
            let expected_comp_len = read_varint(meta, &mut mpos)?;

            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец потока Preflate")?;
            let raw_slice = take_slice_checked(expanded, &mut epos, raw_len, "Неожиданный конец потока Preflate")?;
            out.extend_from_slice(lit_slice);

            let re = if kind == 4 {
                crate::ns_deflate::reconstruct_universal(raw_slice, corr)?
            } else {
                recreate_whole_deflate_stream(raw_slice, corr)
                    .map_err(|e| format!("Ошибка восстановления Deflate (Preflate): {:?}", e))?
            };
            if re.len() != expected_comp_len {
                return Err(format!(
                    "Ошибка длины восстановления Deflate: {} != {}",
                    re.len(),
                    expected_comp_len
                ));
            }
            out.extend_from_slice(&re);
        } else if kind == 1 || kind == 2 || kind == 5 || kind == 6 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let hdr6 = take_slice_checked(meta, &mut mpos, 6, "Повреждённый заголовок PNG Precomp")?;
            let zlib_hdr = [hdr6[0], hdr6[1]];
            let adler32: [u8; 4] = hdr6[2..6].try_into().unwrap();

            let num_idat = read_varint(meta, &mut mpos)?;
            if num_idat > orig_len / 12 + 1 {
                return Err("Некорректное число IDAT-чанков в PNG Precomp".into());
            }
            let mut idat_lens = Vec::new();
            idat_lens
                .try_reserve_exact(num_idat)
                .map_err(|_| "Недостаточно памяти для IDAT PNG Precomp".to_string())?;
            let mut sum_idat = 0usize;
            for _ in 0..num_idat {
                let cl = read_varint(meta, &mut mpos)?;
                sum_idat = sum_idat
                    .checked_add(cl)
                    .ok_or("Переполнение суммарной длины IDAT")?;
                idat_lens.push(cl);
            }

            let pixel_meta = if kind == 2 || kind == 6 {
                let w = read_varint(meta, &mut mpos)?;
                let h = read_varint(meta, &mut mpos)?;
                let ct_slice = take_slice_checked(meta, &mut mpos, 1, "Повреждённый color_type PNG")?;
                Some((w, h, ct_slice[0]))
            } else {
                None
            };

            let corr_len = read_varint(meta, &mut mpos)?;
            let corr = take_slice_checked(meta, &mut mpos, corr_len, "Повреждённые коррекции PNG Preflate")?;
            let raw_len = read_varint(meta, &mut mpos)?;
            let expected_comp_len = read_varint(meta, &mut mpos)?;

            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец потока PNG Precomp")?;
            let exp_slice = take_slice_checked(expanded, &mut epos, raw_len, "Неожиданный конец потока PNG Precomp")?;
            out.extend_from_slice(lit_slice);

            let raw_owned: Option<Vec<u8>> = if let Some((w, h, ct)) = pixel_meta {
                Some(png_pixels_decode(exp_slice, w, h, ct)?)
            } else {
                None
            };
            let raw_slice: &[u8] = match &raw_owned {
                Some(v) => v.as_slice(),
                None => exp_slice,
            };

            let re = if kind == 5 || kind == 6 {
                crate::ns_deflate::reconstruct_universal(raw_slice, corr)?
            } else {
                recreate_whole_deflate_stream(raw_slice, corr)
                    .map_err(|e| format!("Ошибка восстановления PNG Deflate: {:?}", e))?
            };
            if re.len() != expected_comp_len {
                return Err(format!(
                    "Ошибка длины PNG Deflate: {} != {}",
                    re.len(),
                    expected_comp_len
                ));
            }
            let zlib_total = re
                .len()
                .checked_add(6)
                .ok_or_else(|| "Переполнение длины zlib PNG".to_string())?;
            let mut zlib_full = Vec::new();
            zlib_full
                .try_reserve_exact(zlib_total)
                .map_err(|_| "Недостаточно памяти для PNG zlib".to_string())?;
            zlib_full.extend_from_slice(&zlib_hdr);
            zlib_full.extend_from_slice(&re);
            zlib_full.extend_from_slice(&adler32);
            if zlib_full.len() != sum_idat {
                return Err("Сумма длин IDAT не совпадает с восстановленным zlib".into());
            }

            let mut zoff = 0usize;
            for cl in idat_lens {
                let part = take_slice_checked(&zlib_full, &mut zoff, cl, "Повреждённая длина IDAT")?;
                out.extend_from_slice(&(cl as u32).to_be_bytes());
                out.extend_from_slice(b"IDAT");
                out.extend_from_slice(part);
                let mut h = Crc32::new();
                h.update(b"IDAT");
                h.update(part);
                out.extend_from_slice(&h.finalize().to_be_bytes());
            }
        } else if kind == 3 || kind == 8 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let ch_slice = take_slice_checked(meta, &mut mpos, 1, "Повреждённый заголовок WAV Precomp")?;
            let channels = ch_slice[0];
            let data_len = read_varint(meta, &mut mpos)?;
            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец потока WAV Precomp")?;
            let enc_slice = take_slice_checked(expanded, &mut epos, data_len, "Неожиданный конец потока WAV Precomp")?;
            out.extend_from_slice(lit_slice);
            let decoded = if kind == 8 {
                wav_pcm24_decode(enc_slice, channels)?
            } else {
                wav_pcm16_decode(enc_slice, channels)?
            };
            out.extend_from_slice(&decoded);
        } else if kind == 9 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let w = read_varint(meta, &mut mpos)?;
            let h = read_varint(meta, &mut mpos)?;
            let bpp_slice = take_slice_checked(meta, &mut mpos, 1, "Повреждённый заголовок BMP Precomp")?;
            let bpp = bpp_slice[0] as usize;
            let data_len = read_varint(meta, &mut mpos)?;
            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец потока BMP Precomp")?;
            let enc_slice = take_slice_checked(expanded, &mut epos, data_len, "Неожиданный конец потока BMP Precomp")?;
            out.extend_from_slice(lit_slice);
            let decoded = bmp_rgb_decode(enc_slice, w, h, bpp)?;
            out.extend_from_slice(&decoded);
        } else if kind == 7 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let hdr_len = read_varint(meta, &mut mpos)?;
            let payload_len = read_varint(meta, &mut mpos)?;
            let payload = take_slice_checked(meta, &mut mpos, payload_len, "Повреждённый поток NS-JPEG")?;
            let expected_scan_len = read_varint(meta, &mut mpos)?;

            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец литералов NS-JPEG")?;
            out.extend_from_slice(lit_slice);
            if hdr_len > out.len() {
                return Err("Некорректная длина заголовка NS-JPEG".into());
            }
            let hdr_slice = &out[out.len() - hdr_len..];
            let info = crate::ns_jpeg::parse_baseline_jpeg_header_only(hdr_slice)?;
            let scan = crate::ns_jpeg::decompress_jpeg_scan(&info, payload)?;
            if scan.len() != expected_scan_len {
                return Err(format!(
                    "Ошибка длины восстановления NS-JPEG: {} != {}",
                    scan.len(),
                    expected_scan_len
                ));
            }
            out.extend_from_slice(&scan);
        } else if kind == 10 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let hdr_len = read_varint(meta, &mut mpos)?;
            let payload_len = read_varint(meta, &mut mpos)?;
            let payload = take_slice_checked(meta, &mut mpos, payload_len, "Повреждённый поток Progressive NS-JPEG")?;
            let expected_body_len = read_varint(meta, &mut mpos)?;

            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец литералов Progressive NS-JPEG")?;
            out.extend_from_slice(lit_slice);
            if hdr_len > out.len() {
                return Err("Некорректная длина заголовка Progressive NS-JPEG".into());
            }
            let hdr_slice = &out[out.len() - hdr_len..];
            let body = crate::ns_jpeg::decompress_prog_jpeg(hdr_slice, payload)?;
            if body.len() != expected_body_len {
                return Err(format!(
                    "Ошибка длины восстановления Progressive NS-JPEG: {} != {}",
                    body.len(),
                    expected_body_len
                ));
            }
            out.extend_from_slice(&body);
        } else if kind == 11 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let hdr2 = take_slice_checked(meta, &mut mpos, 2, "Повреждённый заголовок NS-WAV-LPC")?;
            let channels = hdr2[0];
            let bps_bytes = hdr2[1];
            let data_len = read_varint(meta, &mut mpos)?;
            let payload_len = read_varint(meta, &mut mpos)?;
            if data_len > orig_len {
                return Err("Повреждённый поток NS-WAV-LPC".into());
            }
            let payload = take_slice_checked(meta, &mut mpos, payload_len, "Повреждённый поток NS-WAV-LPC")?;
            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец литералов NS-WAV-LPC")?;
            out.extend_from_slice(lit_slice);
            let decoded = crate::ns_wav::decompress_wav_lpc(payload, data_len, channels, bps_bytes)?;
            out.extend_from_slice(&decoded);
        } else if kind == 12 {
            let lit_len = read_varint(meta, &mut mpos)?;
            let expected_mp3_len = read_varint(meta, &mut mpos)?;
            let payload_len = read_varint(meta, &mut mpos)?;
            if expected_mp3_len > orig_len {
                return Err("Повреждённый поток NS-MP3".into());
            }
            let payload = take_slice_checked(meta, &mut mpos, payload_len, "Повреждённый поток NS-MP3")?;
            let lit_slice = take_slice_checked(expanded, &mut epos, lit_len, "Неожиданный конец литералов NS-MP3")?;
            out.extend_from_slice(lit_slice);
            let decoded = crate::ns_mp3::decompress_mp3_stream(payload, expected_mp3_len)?;
            out.extend_from_slice(&decoded);
        } else {
            return Err(format!("Неизвестный тип записи Precomp: {}", kind));
        }
    }

    if epos < expanded.len() {
        out.extend_from_slice(&expanded[epos..]);
    }
    if out.len() != orig_len {
        return Err(format!("Ошибка длины Precomp: {} != {}", out.len(), orig_len));
    }
    Ok(out)
}

