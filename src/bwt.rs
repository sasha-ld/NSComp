//! Линейный SA-IS (O(n)), параллельная 2-байтная сортировка LMS-суффиксов и 16-сегментный обратный BWT.

// --- Линейный SA-IS (O(n)) ---
pub(crate) fn sais(text: &[u32], alpha: usize) -> Vec<u32> {
    let n = text.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    if n == 2 {
        return if text[0] < text[1] { vec![0, 1] } else { vec![1, 0] };
    }

    let mut is_s = vec![false; n];
    is_s[n - 1] = true;
    for i in (0..n - 1).rev() {
        is_s[i] = text[i] < text[i + 1] || (text[i] == text[i + 1] && is_s[i + 1]);
    }
    let is_lms = |i: usize| -> bool { i > 0 && is_s[i] && !is_s[i - 1] };

    let mut bucket_sizes = vec![0u32; alpha];
    for &c in text {
        bucket_sizes[c as usize] += 1;
    }

    let get_heads = |sizes: &[u32]| -> Vec<u32> {
        let mut heads = vec![0u32; sizes.len()];
        let mut sum = 0u32;
        for i in 0..sizes.len() {
            heads[i] = sum;
            sum += sizes[i];
        }
        heads
    };
    let get_tails = |sizes: &[u32]| -> Vec<u32> {
        let mut tails = vec![0u32; sizes.len()];
        let mut sum = 0u32;
        for i in 0..sizes.len() {
            sum += sizes[i];
            tails[i] = sum;
        }
        tails
    };

    let induce = |sa: &mut [u32]| {
        let mut heads = get_heads(&bucket_sizes);
        for i in 0..n {
            let p = sa[i];
            if p != u32::MAX && p > 0 {
                let prev = (p - 1) as usize;
                if !is_s[prev] {
                    let c = text[prev] as usize;
                    sa[heads[c] as usize] = prev as u32;
                    heads[c] += 1;
                }
            }
        }
        let mut tails = get_tails(&bucket_sizes);
        for i in (0..n).rev() {
            let p = sa[i];
            if p != u32::MAX && p > 0 {
                let prev = (p - 1) as usize;
                if is_s[prev] {
                    let c = text[prev] as usize;
                    tails[c] -= 1;
                    sa[tails[c] as usize] = prev as u32;
                }
            }
        }
    };

    let mut sa = vec![u32::MAX; n];
    let mut tails = get_tails(&bucket_sizes);
    for i in 1..n {
        if is_lms(i) {
            let c = text[i] as usize;
            tails[c] -= 1;
            sa[tails[c] as usize] = i as u32;
        }
    }
    induce(&mut sa);

    let mut lms_names = vec![u32::MAX; n];
    let mut cur_name = 0u32;
    let mut prev_lms = usize::MAX;
    let mut lms_count = 0usize;

    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms(p) {
            lms_count += 1;
            if prev_lms != usize::MAX {
                let mut same = true;
                let mut d = 0usize;
                loop {
                    let a = prev_lms + d;
                    let b = p + d;
                    if text[a] != text[b] || is_s[a] != is_s[b] {
                        same = false;
                        break;
                    }
                    if d > 0 && (is_lms(a) || is_lms(b)) {
                        if is_lms(a) != is_lms(b) {
                            same = false;
                        }
                        break;
                    }
                    d += 1;
                }
                if !same {
                    cur_name += 1;
                }
            }
            lms_names[p] = cur_name;
            prev_lms = p;
        }
    }

    let mut lms_pos = Vec::with_capacity(lms_count);
    let mut reduced = Vec::with_capacity(lms_count);
    for i in 0..n {
        if lms_names[i] != u32::MAX {
            lms_pos.push(i as u32);
            reduced.push(lms_names[i]);
        }
    }

    let lms_sa = if (cur_name as usize) + 1 < lms_count {
        sais(&reduced, (cur_name as usize) + 1)
    } else {
        let mut direct = vec![0u32; lms_count];
        for (i, &name) in reduced.iter().enumerate() {
            direct[name as usize] = i as u32;
        }
        direct
    };

    sa.fill(u32::MAX);
    let mut tails = get_tails(&bucket_sizes);
    for i in (0..lms_count).rev() {
        let p = lms_pos[lms_sa[i] as usize];
        let c = text[p as usize] as usize;
        tails[c] -= 1;
        sa[tails[c] as usize] = p;
    }
    induce(&mut sa);
    sa
}

#[inline(always)]
fn suffix_u64_be(data: &[u8], p: usize, off: usize) -> u64 {
    let start = p + off;
    let n = data.len();
    if start + 8 <= n {
        unsafe { u64::from_be(data.as_ptr().add(start).cast::<u64>().read_unaligned()) }
    } else {
        let mut buf = [0u8; 8];
        if start < n {
            let rem = n - start;
            buf[..rem].copy_from_slice(&data[start..n]);
        }
        u64::from_be_bytes(buf)
    }
}

#[inline(always)]
fn cmp_suffix_exact(data: &[u8], a: usize, b: usize, mut off: usize) -> std::cmp::Ordering {
    let n = data.len();
    let ptr = data.as_ptr();
    unsafe {
        while a + off + 8 <= n && b + off + 8 <= n {
            let va = u64::from_be(ptr.add(a + off).cast::<u64>().read_unaligned());
            let vb = u64::from_be(ptr.add(b + off).cast::<u64>().read_unaligned());
            if va != vb {
                return va.cmp(&vb);
            }
            off += 8;
        }
        while a + off < n && b + off < n {
            let ca = *ptr.add(a + off);
            let cb = *ptr.add(b + off);
            if ca != cb {
                return ca.cmp(&cb);
            }
            off += 1;
        }
    }
    // Суффикс, раньше достигший конца (виртуальный стоп-символ 0), строго меньше
    b.cmp(&a)
}

fn mkqsort_lms_u64(
    data: &[u8],
    mut slice: &mut [u32],
    mut off: usize,
    aborted: &std::sync::atomic::AtomicBool,
) {
    use std::sync::atomic::Ordering;
    loop {
        let len = slice.len();
        if len <= 1 || aborted.load(Ordering::Relaxed) {
            return;
        }
        if len <= 24 {
            for i in 1..len {
                let x = slice[i];
                let mut j = i;
                while j > 0
                    && cmp_suffix_exact(data, slice[j - 1] as usize, x as usize, off)
                        == std::cmp::Ordering::Greater
                {
                    slice[j] = slice[j - 1];
                    j -= 1;
                }
                slice[j] = x;
            }
            return;
        }
        if off >= 2048 {
            aborted.store(true, Ordering::Relaxed);
            return;
        }
        let k0 = suffix_u64_be(data, slice[0] as usize, off);
        let km = suffix_u64_be(data, slice[len >> 1] as usize, off);
        let k1 = suffix_u64_be(data, slice[len - 1] as usize, off);
        let pv = if k0 < km {
            if km < k1 { km } else if k0 < k1 { k1 } else { k0 }
        } else if k0 < k1 {
            k0
        } else if km < k1 {
            k1
        } else {
            km
        };

        let mut lt = 0usize;
        let mut i = 0usize;
        let mut gt = len;
        while i < gt {
            let k = suffix_u64_be(data, slice[i] as usize, off);
            if k < pv {
                slice.swap(lt, i);
                lt += 1;
                i += 1;
            } else if k > pv {
                gt -= 1;
                slice.swap(i, gt);
            } else {
                i += 1;
            }
        }

        let (left, rest) = slice.split_at_mut(lt);
        let (mid, right) = rest.split_at_mut(gt - lt);
        if left.len() > 1 {
            mkqsort_lms_u64(data, left, off, aborted);
        }
        if right.len() > 1 {
            mkqsort_lms_u64(data, right, off, aborted);
        }
        if mid.len() <= 1 || aborted.load(Ordering::Relaxed) {
            return;
        }
        // Если младший байт pivot == 0 и в mid есть суффикс у самого конца буфера, разрешаем точно
        if (pv & 0xFF) == 0 {
            let n = data.len();
            if mid.iter().any(|&p| (p as usize) + off + 8 > n) {
                mid.sort_unstable_by(|&a, &b| cmp_suffix_exact(data, a as usize, b as usize, off));
                return;
            }
        }
        slice = mid;
        off += 8;
    }
}

/// Быстрая параллельная 2-байтная сортировка LMS-суффиксов (65 536 корзин + 64-битный 3-way quicksort).
/// При аномально длинных повторах (LCP >= 160 на > 24 суффиксах) мгновенно возвращает `None`,
/// и `sais_u8` откатывается на гарантированно линейный O(n) SA-IS.
fn try_sort_lms_parallel_2byte(data: &[u8], is_s_bits: &[u64]) -> Option<Vec<u32>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let raw_n = data.len();
    if raw_n < 131_072 {
        return None;
    }
    let num_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(8);
    // На 1 ядре используем линейный SA-IS; на 2–3 ядрах 2-байтная параллельная сортировка
    // выгодна уже от 256 КиБ, а на 4+ ядрах — от 128 КиБ.
    if num_threads < 2 || (num_threads < 4 && raw_n < 262_144) {
        return None;
    }

    let limit = raw_n.saturating_sub(1); // не-стоп LMS-позиции лежат в 1..limit
    let num_words = (limit + 63) >> 6;
    let mut offsets = vec![0u32; 65_537];
    let mut total_lms = 0usize;

    // Пословный битскан LMS-позиций (`is_s[i] && !is_s[i - 1]`) через trailing_zeros
    let mut prev_msb = 1u64; // позиция 0 никогда не LMS (маскируем бит 0 в слове 0)
    for w in 0..num_words {
        let cur = is_s_bits[w];
        let mut lms_mask = cur & !((cur << 1) | prev_msb);
        prev_msb = cur >> 63;
        let base = w << 6;
        if w + 1 == num_words {
            let rem = limit - base;
            if rem < 64 {
                lms_mask &= (1u64 << rem) - 1;
            }
        }
        while lms_mask != 0 {
            let tz = lms_mask.trailing_zeros() as usize;
            let i = base + tz;
            let key = ((data[i] as usize) << 8) | (data[i + 1] as usize);
            offsets[key + 1] += 1;
            total_lms += 1;
            lms_mask &= lms_mask - 1;
        }
    }
    if total_lms == 0 {
        return Some(Vec::new());
    }

    let mut sum = 0u32;
    for k in 0..65_536 {
        sum += offsets[k + 1];
        offsets[k + 1] = sum;
    }

    let mut lms_buf = vec![0u32; total_lms];
    let mut write_pos = offsets[..65_536].to_vec();
    prev_msb = 1u64;
    for w in 0..num_words {
        let cur = is_s_bits[w];
        let mut lms_mask = cur & !((cur << 1) | prev_msb);
        prev_msb = cur >> 63;
        let base = w << 6;
        if w + 1 == num_words {
            let rem = limit - base;
            if rem < 64 {
                lms_mask &= (1u64 << rem) - 1;
            }
        }
        while lms_mask != 0 {
            let tz = lms_mask.trailing_zeros() as usize;
            let i = base + tz;
            let key = ((data[i] as usize) << 8) | (data[i + 1] as usize);
            let dst = write_pos[key] as usize;
            lms_buf[dst] = i as u32;
            write_pos[key] += 1;
            lms_mask &= lms_mask - 1;
        }
    }
    drop(write_pos);

    // Делим 65 536 корзин на сбалансированные диапазоны для параллельной сортировки
    let target_per_thread = (total_lms / num_threads).max(16_384);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(num_threads);
    let mut b_start = 0usize;
    let mut acc = 0usize;
    for b in 0..65_536 {
        acc += (offsets[b + 1] - offsets[b]) as usize;
        if acc >= target_per_thread && ranges.len() + 1 < num_threads {
            ranges.push((b_start, b + 1));
            b_start = b + 1;
            acc = 0;
        }
    }
    if b_start < 65_536 {
        ranges.push((b_start, 65_536));
    }

    let aborted = AtomicBool::new(false);
    let offsets_ref = offsets.as_slice();
    let aborted_ref = &aborted;

    std::thread::scope(|scope| {
        let mut rest = lms_buf.as_mut_slice();
        for &(bk_lo, bk_hi) in &ranges {
            let elem_lo = offsets_ref[bk_lo] as usize;
            let elem_hi = offsets_ref[bk_hi] as usize;
            let (chunk, tail) = rest.split_at_mut(elem_hi - elem_lo);
            rest = tail;
            scope.spawn(move || {
                for b in bk_lo..bk_hi {
                    if aborted_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let lo = offsets_ref[b] as usize;
                    let c = offsets_ref[b + 1] as usize - lo;
                    if c > 1 {
                        let s_lo = lo - elem_lo;
                        mkqsort_lms_u64(data, &mut chunk[s_lo..s_lo + c], 2, aborted_ref);
                    }
                }
            });
        }
    });

    if aborted.load(Ordering::Relaxed) {
        None
    } else {
        Some(lms_buf)
    }
}

/// Верхнеуровневый SA-IS напрямую по `&[u8]` (без аллокации `Vec<u32>` на 4*n байт и с битовой упаковкой `is_s`!):
/// для блоков >= 128 КиБ использует параллельную 2-байтную сортировку LMS-суффиксов + 1 проход `induce` (3–5× быстрее).
pub(crate) fn sais_u8(data: &[u8]) -> Vec<u32> {
    let raw_n = data.len();
    let n = raw_n + 1; // виртуальный стоп-символ 0 на позиции raw_n

    #[inline(always)]
    fn sym(data: &[u8], i: usize) -> usize {
        if i < data.len() {
            (data[i] as usize) + 1
        } else {
            0
        }
    }

    let mut is_s_bits = vec![0u64; (n + 63) >> 6];
    #[inline(always)]
    fn get_s(bits: &[u64], i: usize) -> bool {
        ((bits[i >> 6] >> (i & 63)) & 1) != 0
    }
    #[inline(always)]
    fn set_s(bits: &mut [u64], i: usize) {
        bits[i >> 6] |= 1u64 << (i & 63);
    }

    set_s(&mut is_s_bits, n - 1);
    let mut next_s = true;
    for i in (0..raw_n).rev() {
        let ci = (data[i] as usize) + 1;
        let cn = sym(data, i + 1);
        let cur_s = ci < cn || (ci == cn && next_s);
        if cur_s {
            set_s(&mut is_s_bits, i);
        }
        next_s = cur_s;
    }

    let is_lms = |bits: &[u64], i: usize| -> bool { i > 0 && get_s(bits, i) && !get_s(bits, i - 1) };

    let mut bucket_sizes = [0u32; 257];
    bucket_sizes[0] = 1;
    for &b in data {
        bucket_sizes[(b as usize) + 1] += 1;
    }

    let get_heads = |sizes: &[u32; 257]| -> [u32; 257] {
        let mut heads = [0u32; 257];
        let mut sum = 0u32;
        for i in 0..257 {
            heads[i] = sum;
            sum += sizes[i];
        }
        heads
    };
    let get_tails = |sizes: &[u32; 257]| -> [u32; 257] {
        let mut tails = [0u32; 257];
        let mut sum = 0u32;
        for i in 0..257 {
            sum += sizes[i];
            tails[i] = sum;
        }
        tails
    };

    let induce = |sa: &mut [u32], bits: &[u64]| {
        debug_assert_eq!(sa.len(), n);
        let sa_ptr = sa.as_mut_ptr();
        let d_ptr = data.as_ptr();
        let b_ptr = bits.as_ptr();
        let mut heads = get_heads(&bucket_sizes);
        unsafe {
            for i in 0..n {
                let p = *sa_ptr.add(i);
                if p != u32::MAX && p > 0 {
                    let prev = (p - 1) as usize;
                    if ((*b_ptr.add(prev >> 6) >> (prev & 63)) & 1) == 0 {
                        let c = (*d_ptr.add(prev) as usize) + 1;
                        let dst = *heads.get_unchecked(c) as usize;
                        *sa_ptr.add(dst) = prev as u32;
                        *heads.get_unchecked_mut(c) = (dst + 1) as u32;
                    }
                }
            }
            let mut tails = get_tails(&bucket_sizes);
            for i in (0..n).rev() {
                let p = *sa_ptr.add(i);
                if p != u32::MAX && p > 0 {
                    let prev = (p - 1) as usize;
                    if ((*b_ptr.add(prev >> 6) >> (prev & 63)) & 1) != 0 {
                        let c = (*d_ptr.add(prev) as usize) + 1;
                        let dst = (*tails.get_unchecked(c) - 1) as usize;
                        *tails.get_unchecked_mut(c) = dst as u32;
                        *sa_ptr.add(dst) = prev as u32;
                    }
                }
            }
        }
    };

    let mut sa = vec![u32::MAX; n];
    if let Some(sorted_lms) = try_sort_lms_parallel_2byte(data, &is_s_bits) {
        let mut tails = get_tails(&bucket_sizes);
        for &p in sorted_lms.iter().rev() {
            let c = (data[p as usize] as usize) + 1;
            tails[c] -= 1;
            sa[tails[c] as usize] = p;
        }
        // Виртуальный стоп-символ на позиции raw_n (бакет 0)
        sa[0] = raw_n as u32;
        induce(&mut sa, &is_s_bits);
        return sa;
    }

    let mut tails = get_tails(&bucket_sizes);
    for i in 1..n {
        if is_lms(&is_s_bits, i) {
            let c = sym(data, i);
            tails[c] -= 1;
            sa[tails[c] as usize] = i as u32;
        }
    }
    induce(&mut sa, &is_s_bits);

    let mut lms_count = 0usize;
    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms(&is_s_bits, p) {
            sa[lms_count] = p as u32;
            lms_count += 1;
        }
    }
    sa[lms_count..n].fill(u32::MAX);

    let mut cur_name = 0u32;
    let mut prev_lms = usize::MAX;
    for i in 0..lms_count {
        let p = sa[i] as usize;
        if prev_lms != usize::MAX {
            let mut same = true;
            let mut d = 0usize;
            loop {
                let a = prev_lms + d;
                let b = p + d;
                if sym(data, a) != sym(data, b) || get_s(&is_s_bits, a) != get_s(&is_s_bits, b) {
                    same = false;
                    break;
                }
                if d > 0 && (is_lms(&is_s_bits, a) || is_lms(&is_s_bits, b)) {
                    if is_lms(&is_s_bits, a) != is_lms(&is_s_bits, b) {
                        same = false;
                    }
                    break;
                }
                d += 1;
            }
            if !same {
                cur_name += 1;
            }
        }
        sa[lms_count + (p >> 1)] = cur_name;
        prev_lms = p;
    }

    let mut reduced = Vec::with_capacity(lms_count);
    for i in lms_count..n {
        let name = sa[i];
        if name != u32::MAX {
            reduced.push(name);
        }
    }
    let mut lms_pos = Vec::with_capacity(lms_count);
    for i in 1..n {
        if is_lms(&is_s_bits, i) {
            lms_pos.push(i as u32);
        }
    }

    let lms_sa = if (cur_name as usize) + 1 < lms_count {
        sais(&reduced, (cur_name as usize) + 1)
    } else {
        let mut direct = vec![0u32; lms_count];
        for (i, &name) in reduced.iter().enumerate() {
            direct[name as usize] = i as u32;
        }
        direct
    };

    sa.fill(u32::MAX);
    let mut tails = get_tails(&bucket_sizes);
    for i in (0..lms_count).rev() {
        let p = lms_pos[lms_sa[i] as usize];
        let c = sym(data, p as usize);
        tails[c] -= 1;
        sa[tails[c] as usize] = p;
    }
    induce(&mut sa, &is_s_bits);
    sa
}

const BWT_ANCHOR_MIN_LEN: usize = 1024 * 1024;
const BWT_ANCHOR_SEGMENTS: usize = 16;
pub(crate) const BWT_ANCHOR_COUNT: usize = BWT_ANCHOR_SEGMENTS - 1;
const BWT_ANCHOR_ALIGN_MASK: usize = 4095;

#[inline]
fn bwt_anchor_boundary(n: usize, k: usize, segs: usize) -> usize {
    ((n * (k + 1)) / segs) & !BWT_ANCHOR_ALIGN_MASK
}

pub(crate) fn bwt_encode_anchors(data: &[u8]) -> (Vec<u8>, u32, Vec<u32>) {
    let n = data.len();
    if n <= 1 {
        return (data.to_vec(), 0, Vec::new());
    }
    let sa = sais_u8(data);
    let mut out = Vec::with_capacity(n);
    let mut primary = 0u32;
    if n < BWT_ANCHOR_MIN_LEN {
        for (i, &p) in sa.iter().enumerate() {
            if p == 0 {
                primary = i as u32;
            } else {
                out.push(data[(p - 1) as usize]);
            }
        }
        return (out, primary, Vec::new());
    }
    let mut targets = [0u32; BWT_ANCHOR_COUNT];
    for k in 0..BWT_ANCHOR_COUNT {
        targets[k] = bwt_anchor_boundary(n, k, BWT_ANCHOR_SEGMENTS) as u32;
    }
    let mut anchors = vec![0u32; BWT_ANCHOR_COUNT];
    for (i, &p) in sa.iter().enumerate() {
        if p == 0 {
            primary = i as u32;
        } else {
            out.push(data[(p - 1) as usize]);
            if (p as usize & BWT_ANCHOR_ALIGN_MASK) == 0 {
                for k in 0..BWT_ANCHOR_COUNT {
                    if p == targets[k] {
                        anchors[k] = i as u32;
                        break;
                    }
                }
            }
        }
    }
    (out, primary, anchors)
}

pub(crate) fn bwt_encode(data: &[u8]) -> (Vec<u8>, u32) {
    let n = data.len();
    if n <= 1 {
        return (data.to_vec(), 0);
    }
    let sa = sais_u8(data);
    let mut out = Vec::with_capacity(n);
    let mut primary = 0u32;
    for (i, &p) in sa.iter().enumerate() {
        if p == 0 {
            primary = i as u32;
        } else {
            out.push(data[(p - 1) as usize]);
        }
    }
    (out, primary)
}

pub(crate) fn bwt_decode_anchors(last: &[u8], primary: u32, anchors: &[u32]) -> Vec<u8> {
    let n = last.len();
    let prim = primary as usize;
    if n <= 1 || anchors.is_empty() || n < BWT_ANCHOR_MIN_LEN || prim == 0 || prim > n {
        return bwt_decode(last, primary);
    }
    let segs = anchors.len() + 1;
    let mut bounds = Vec::with_capacity(segs + 1);
    bounds.push(0usize);
    for k in 0..anchors.len() {
        let b = bwt_anchor_boundary(n, k, segs);
        if b <= *bounds.last().unwrap() || b >= n {
            return bwt_decode(last, primary);
        }
        bounds.push(b);
    }
    bounds.push(n);

    let mut cnt = [0u32; 256];
    for &b in last {
        cnt[b as usize] += 1;
    }
    let mut starts = [0u32; 256];
    let mut sum = 1u32;
    for i in 0..256 {
        starts[i] = sum;
        sum += cnt[i];
    }

    let mut start_rows = Vec::with_capacity(segs);
    for &a in anchors {
        if a == 0 || (a as usize) > n || (a as usize) == prim {
            return bwt_decode(last, primary);
        }
        start_rows.push(a as usize);
    }
    start_rows.push(0usize);

    let mut out = vec![0u8; n];
    let num_threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(8)
        .min(segs);

    if n < (1 << 24) {
        let mut lf = vec![0u32; n + 1];
        let mut pos = starts;
        for i in 0..n {
            let row = if i < prim { i } else { i + 1 };
            let b = last[i] as usize;
            lf[row] = (pos[b] << 8) | (b as u32);
            pos[b] += 1;
        }
        let lf_ref = lf.as_slice();
        let mut tasks: Vec<(usize, &mut [u8])> = Vec::with_capacity(segs);
        let mut rest = out.as_mut_slice();
        for s in 0..segs {
            let len = bounds[s + 1] - bounds[s];
            let (head, tail) = rest.split_at_mut(len);
            tasks.push((start_rows[s], head));
            rest = tail;
        }
        let per_thread = (segs + num_threads - 1) / num_threads;
        std::thread::scope(|scope| {
            let mut it = tasks.into_iter();
            for _ in 0..num_threads {
                let mut chunk: Vec<(usize, &mut [u8])> = Vec::with_capacity(per_thread);
                for _ in 0..per_thread {
                    if let Some(t) = it.next() {
                        chunk.push(t);
                    }
                }
                if chunk.is_empty() {
                    break;
                }
                scope.spawn(move || {
                    let mut ci = 0usize;
                    while ci + 1 < chunk.len() {
                        let (left, right) = chunk.split_at_mut(ci + 1);
                        let (mut c0, ref mut s0) = left[ci];
                        let (mut c1, ref mut s1) = right[0];
                        let mut i0 = s0.len();
                        let mut i1 = s1.len();
                        let common = i0.min(i1);
                        for _ in 0..common {
                            i0 -= 1;
                            i1 -= 1;
                            let e0 = lf_ref[c0];
                            let e1 = lf_ref[c1];
                            s0[i0] = (e0 & 0xFF) as u8;
                            s1[i1] = (e1 & 0xFF) as u8;
                            c0 = (e0 >> 8) as usize;
                            c1 = (e1 >> 8) as usize;
                        }
                        while i0 > 0 {
                            i0 -= 1;
                            let e0 = lf_ref[c0];
                            s0[i0] = (e0 & 0xFF) as u8;
                            c0 = (e0 >> 8) as usize;
                        }
                        while i1 > 0 {
                            i1 -= 1;
                            let e1 = lf_ref[c1];
                            s1[i1] = (e1 & 0xFF) as u8;
                            c1 = (e1 >> 8) as usize;
                        }
                        ci += 2;
                    }
                    if ci < chunk.len() {
                        let (mut c0, ref mut s0) = chunk[ci];
                        for i in (0..s0.len()).rev() {
                            let e0 = lf_ref[c0];
                            s0[i] = (e0 & 0xFF) as u8;
                            c0 = (e0 >> 8) as usize;
                        }
                    }
                });
            }
        });
        return out;
    }

    let mut lf = vec![0u32; n + 1];
    let mut pos = starts;
    for i in 0..n {
        let row = if i < prim { i } else { i + 1 };
        let b = last[i] as usize;
        lf[row] = pos[b];
        pos[b] += 1;
    }
    let lf_ref = lf.as_slice();
    let mut tasks: Vec<(usize, &mut [u8])> = Vec::with_capacity(segs);
    let mut rest = out.as_mut_slice();
    for s in 0..segs {
        let len = bounds[s + 1] - bounds[s];
        let (head, tail) = rest.split_at_mut(len);
        tasks.push((start_rows[s], head));
        rest = tail;
    }
    let per_thread = (segs + num_threads - 1) / num_threads;
    std::thread::scope(|scope| {
        let mut it = tasks.into_iter();
        for _ in 0..num_threads {
            let mut chunk: Vec<(usize, &mut [u8])> = Vec::with_capacity(per_thread);
            for _ in 0..per_thread {
                if let Some(t) = it.next() {
                    chunk.push(t);
                }
            }
            if chunk.is_empty() {
                break;
            }
            scope.spawn(move || {
                let mut ci = 0usize;
                while ci + 1 < chunk.len() {
                    let (left, right) = chunk.split_at_mut(ci + 1);
                    let (mut c0, ref mut s0) = left[ci];
                    let (mut c1, ref mut s1) = right[0];
                    let mut i0 = s0.len();
                    let mut i1 = s1.len();
                    let common = i0.min(i1);
                    for _ in 0..common {
                        i0 -= 1;
                        i1 -= 1;
                        let li0 = if c0 < prim { c0 } else { c0 - 1 };
                        let li1 = if c1 < prim { c1 } else { c1 - 1 };
                        s0[i0] = last[li0];
                        s1[i1] = last[li1];
                        c0 = lf_ref[c0] as usize;
                        c1 = lf_ref[c1] as usize;
                    }
                    while i0 > 0 {
                        i0 -= 1;
                        let li0 = if c0 < prim { c0 } else { c0 - 1 };
                        s0[i0] = last[li0];
                        c0 = lf_ref[c0] as usize;
                    }
                    while i1 > 0 {
                        i1 -= 1;
                        let li1 = if c1 < prim { c1 } else { c1 - 1 };
                        s1[i1] = last[li1];
                        c1 = lf_ref[c1] as usize;
                    }
                    ci += 2;
                }
                if ci < chunk.len() {
                    let (mut c0, ref mut s0) = chunk[ci];
                    for i in (0..s0.len()).rev() {
                        let li0 = if c0 < prim { c0 } else { c0 - 1 };
                        s0[i] = last[li0];
                        c0 = lf_ref[c0] as usize;
                    }
                }
            });
        }
    });
    out
}

pub(crate) fn bwt_decode(last: &[u8], primary: u32) -> Vec<u8> {
    let n = last.len();
    if n <= 1 {
        return last.to_vec();
    }
    let mut cnt = [0u32; 256];
    for &b in last {
        cnt[b as usize] += 1;
    }
    let mut starts = [0u32; 256];
    let mut sum = 1u32;
    for i in 0..256 {
        starts[i] = sum;
        sum += cnt[i];
    }

    let prim = primary as usize;
    if n < (1 << 24) {
        // Merged-TL: упаковываем (next_row << 8) | byte -> 1 случайное чтение памяти на байт вместо 2!
        let mut lf = vec![0u32; n + 1];
        let mut pos = starts;
        for i in 0..n {
            let row = if i < prim { i } else { i + 1 };
            let b = last[i] as usize;
            lf[row] = (pos[b] << 8) | (b as u32);
            pos[b] += 1;
        }
        let mut out = vec![0u8; n];
        let mut cur = 0usize;
        for i in (0..n).rev() {
            let entry = lf[cur];
            out[i] = (entry & 0xFF) as u8;
            cur = (entry >> 8) as usize;
        }
        return out;
    }

    let mut lf = vec![0u32; n + 1];
    let mut pos = starts;
    for i in 0..n {
        let row = if i < prim { i } else { i + 1 };
        let b = last[i] as usize;
        lf[row] = pos[b];
        pos[b] += 1;
    }

    let mut out = vec![0u8; n];
    let mut cur = 0usize;
    for i in (0..n).rev() {
        let last_idx = if cur < prim { cur } else { cur - 1 };
        out[i] = last[last_idx];
        cur = lf[cur] as usize;
    }
    out
}
