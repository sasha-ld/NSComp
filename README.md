# NSComp (`NS12` Hybrid: `BWT-NS` + `LZ-DualProb` / `NSCA Stream`)

**English** | [Русский](README.ru.md)

A fast, lossless file archiver in pure Rust combining the **`BWT-NS` (*Numbers–Symbols Dual-Queue Transform*)** post-BWT scheme with barrier pruning (**A. Ksenofontov, 2026**), the **`LZ-DualProb`** binary engine, **`Precomp → BCJ(x64) → LRM`** (with XOR-bridged near-duplicate matching), and reversible container **`Precomp`**.

## At-a-Glance Comparison (`Silesia`, 12 files, 211.9 MB — Intel Core i5-12400, 6C/12T)

| Archiver / Preset | Compressed Size | vs `7-Zip -mx=9` | Compress | Decompress | Best For |
|---|---:|---:|---:|---:|---|
| `gzip -9` | 67 631 990 B | +38.7% | 15.9 s | 1.3 s | Baseline |
| **`NSComp v0.37 -m fast`** | **58 363 700 B** | +19.7% *(−13.7% vs gzip)* | **13.8 s** | **1.8 s** | Fast everyday compression |
| `7-Zip -mx=9` | 48 758 631 B | 0.0% | 42.4 s | 1.8 s | Mainstream LZMA2 baseline |
| `xz -9e -T0` | 48 456 100 B | −0.6% | 93.5 s | 2.1 s | Extreme LZMA2 |
| **`NSComp v0.37 -m normal`** | **41 595 192 B** | **−14.7%** | **60.5 s** | **11.3 s** | **Daily default (faster than `xz -9e`)** |
| **`NSComp v0.37 -m ultra`** | **37 733 175 B** | **−22.6%** | **258.9 s** | **121.4 s** | **Cold / long-term archival (max density)** |

> **Incompressible data (16 MiB random bytes, i5-12400):** `fast` — `+49 B` (`0.067s` / `0.027s`), `normal` — `+22 B` (`0.059s` / `0.028s`), `ultra` — `+22 B` (`0.054s` / `0.028s`, ~300 MiB/s).

## Key Features
- **Hybrid `NS12` Compression Engine (`v0.39.0`, 100% backward-compatible with `v0.18–v0.38` and `NS11`):**
  - **`NS-CM v3` Bit-Level Context-Mixing Codec (`mode = 15`, `Ultra` preset):** 24 orthogonal models (`Order-0..6/8/10`, `Sparse (p1,p3)/(p2,p4)/(p1,p2,p4)/(p1,p4)`, UTF-8/code/`NS-Text`-aware `Word-1/2/3/Skip`, `Case-Insensitive Order-4`, `XML/SGML Tag Hash` / 32-bit phase, `ICM-2/3`, auto-detected fixed record stride `L = 4..=255, 256, 512, 1024` with `Record-Delta/Delta2/Row3/2D/NW`, 4-way tagged `MatchModelV3` `head4/6/8/12` + `Match-Byte`) + 2-layer adaptive-rate Q20 mixer (`4 × LogMix24 → LogMix4`, bit-exact **AVX2 SIMD** + batched `_mm_prefetch`) + 3-stage SSE (`1024 + 4096 + 1024`) + built-in **x86-64/ARM64 BCJ**, composed **`NS-Text → NS-CM v3`**, deterministic **2-stripe (`>= 8 MiB`) & 4-stripe (`>= 24 MiB`)** parallelism, and automatic no-`Precomp` fallback on mixed archives!
  - **`NS-Img2D v2` 16-bit 2D Image Codec (`mode = 16`, `Normal` & `Ultra`):** auto-detects LE/BE 16-bit images, optional odd-header 1-byte phase shift, and row width (`64..=4096` via narrow `±6` and wide `±24` autocorrelation dips); direct 2D-context Range Coder without `BWT` featuring a 7-subpredictor Gauss–Markov self-correcting `ADAP` predictor (`W/N/AVG/Planar/MED/SmoothGrad/AVG4` + bias correction), `AVG`/`MED`/`W`, 24-level 2D EMA noise-energy contexts, and a 5-bit hybrid magnitude tree (with automatic `v1 BWT-NS` fallback when better on repetitive tables).
  - **`NS-Text v2` Dynamic Word Prefilter (`mode = 12`, `MODE_ASCII_V2` + `MODE_CYRILLIC_V2`):** expands large natural-text dictionaries to `64 Tier-1 + 7 560 Tier-2 + up to 31 752 Tier-3` (ASCII) and `24 Tier-1 + 4 284 Tier-2 + up to 31 752 Tier-3` + Cyrillic `TitleCase` (`MODE_CYRILLIC_V2`, **−10..−12%** on Russian UTF-8), feeding both `BWT-NS v4` and `NS-CM v2` — cuts **−120 KB** on `enwik8` in `normal` (beating **`bsc -b32 -e2`** and **`zpaq -m3`**).
  - **`BWT-NS v4 + AdapProb` (`mode = 13` 1-Way, `mode = 14` Multi-Ray, `v0.33.0`):** Order-3 + expanded Order-2 + `(prev, top)` `LogMix6 + 64-ctx SSE` on `rank0`, contextual `rank1_top` / `rank_oct_prev` / `rank_bits_cls`, `prev_run_b` + per-char run-length contexts, Order-2 `is_num`, stack SOA `SymTable` with `O(1)` unseen skip, and branchless 2-shift `AdapProb`/`SseRow`/`RangeCoder` — cuts another **−35 KB** on Silesia at equal-or-faster speed than `v3.2`!
  - **`BT4` Binary-Tree Matchfinder + Self-Verified `LZ-DualProb` (`v0.32.0`):** O(log N) binary-tree matchfinder (like LZMA2) with post-encode roundtrip verification — **1.6× faster** on tabular JSON (`ruleset_3.json`), **−37% faster** on `mozilla`!
  - **16-segment Parallel Inverse BWT & Parallel `SA-IS` (`v0.31–v0.32`):** **8.7×** faster inverse BWT on 32 MiB blocks via `bwt_decode_anchors`, `Delta16-ZigZag-Planar` (`shuf_code = 7`) for 16-bit medical/scientific imagery (`mr`/`x-ray`), and parallel 2-byte-bucketed `SA-IS`!
  - **Quantized LLM Weights (`GGUF`) → `NS-GGUF` (`mode = 9`):**
    - Self-detecting 3-point phase-verified multi-threaded block codec for **`Q4_K`** (144 B), **`Q5_K`** (176 B), **`Q6_K`** (210 B), **`Q8_0`** (34 B, sign+magnitude), and **`IQ4_XS`** (136 B) — works across **all chunks** of multi-GB `.gguf` models without requiring a `"GGUF"` header (`16.5–18.3 MiB/s/core`, **2×+ more bytes saved than `7-Zip`** on quantized `Q4_K_M` models!)
  - **Text / JSON / Code / Office / PDF / PNG / WAV / Float32 / x86-64 & ARM64 Code → `BWT-NS v3.1` (`mode = 7`, `mode = 8` Multi-Ray, `mode = 5`, `mode = 6`):**
    - BWT run-collapsing + `pos + 1` skip + tuned `NUM_CAP = 0` (Pre-LZP/XML) / `2` (text/JSON) / `3` (shuffled) / `5` (`BCJ-Planar` binary) + exact `barrier` pruning + `(pos - barrier) + ewma_gap[ch]` + **Order-2 Markov `last_after2[prev2, prev]` + Order-1 `last_after[prev]`** priority scoring
    - **Q20 Logistic Mixers (`LogMix2/3/4`) + 17-point SSE** (`v0.28.0`) + adaptive binary tree `rank_bits[oct][node]` + 3-bit `r0_hist`/`run_hist`/`num_hist` + character-class `run_digit`/`run_cont`
    - **Adaptive Multi-Ray `BWT-NS v3.1` (`mode = 8`, `v0.29.0`)**: splits large single-block streams into 2 or 4 inward-alternating rays with a shared 32-byte alphabet mask for 1.7×–3.0× faster single-file compression & decompression
    - **Content-Aware Chunking (`v0.29.0`)**: detects text↔binary transitions inside mixed streams so each section routes to its optimal coder (`BWT-NS v3.1` vs `LZ-DualProb`)
    - **`BCJ-Planar` (`mode = 5` x86-64 & `mode = 6` ARM64)**: bijectively extracts x86-64 `rel32` displacements (`E8/E9`, `0F 80..8F Jcc`, `48/4C 8D RIP-LEA`, `FF 15/25`, rejecting unlinked zero relocations & index tables via backward-call density) and **ARM64 `BL`/`B` (26-bit) + `ADRP` (21-bit)** into planar streams, all compressed with `BWT-NS v3.1` — beats `7-Zip` by **−6.74 MB (−5.50%)** on a 385 MB x86-64 DLL!
    - **`IEEE-754 Float32-Planar` (`v0.19`)**: bijective `rotate_left(1)` (aligning the full 8-bit exponent into 1 byte) + `Planar(4)` for neural weights, 3D meshes & scientific arrays, plus `Byte-Shuffle (stride 2/4/8/16)` + `Pre-BWT LZP(12)`
  - **Executables / Binaries / CUDA SASS / Tabular JSON → `LZ-DualProb GetOptimum` (`mode = 4`, `v0.25–v0.29`):**
    - **Full DP Optimal Parser (`GetOptimum`)** over a 512-byte lookahead window with **Q20 `LogMix2` + 17-pt SSE + Order-1 `lit_prev`** (`lz_flags |= 4`), cached 6-fractional-bit `DualProb` price tables, **4-slot 8-byte `head8`** (enabled in `Ultra` with a bounded 32 MiB ring `prev` window for 64 MiB blocks), **compound `Lit/Rep/Match + Lit + Rep0` bridges**, multi-window 128-bit GPU (`pos_states = 16`) detection, and **4-way FIFO `LRM` (with compressed LRM metadata `stream_flags |= 4` and XOR-bridging `stream_flags |= 16`)** — beats `7-Zip` on large GPU binaries (`18.dll`: **−3.18%**, **`340 MB/s`** decompression!) and tabular JSON (`12.json`: **−3.56%**)!
    - UTF-8-safe binary block detector (`is_binary_block`), extended bijective x86-64 filter, 4-slot repeat distance cache (`rep0..rep3` + 1-byte `rep0_short`), `pos & 3` / `pos & 15` alignment contexts, `match_byte` literal tree, `hash3 + hash4 + hash8` matchfinder, and `align_probs` LSB-first distance bits
  - **Shared 64-bit Adaptive Binary Range Coder (`DualProb`)** (`>> 4` fast + `>> 7` slow, 0 bytes of frequency tables)
  - **Transparent `GZIP / Deflate / Zlib / Multi-Chunk PNG / JPEG / WAV / BMP` Precomp (`v0.15`–`v0.29`):**
    - Automatically unpacks **`.gz` / `.tar.gz` / `.tgz` (`1F 8B 08`, incl. multi-member GZIP with `CRC32+ISIZE` verification)**, `Deflate` (`PK\x03\x04`: `.docx`, `.xlsx`, `.pptx`, `.epub`, `.jar`, `.apk`, `.zip`), `Zlib` (`78 01/5E/9C/DA`: `.pdf`, `zlib`), **multi-chunk `PNG` (`\x89PNG`)**, **Baseline `SOF0` + Progressive `SOF2` `JPEG`**, **`WAV PCM-16/24` (`RIFF/WAVE`)**, and **`BMP 24/32`** streams with **100% bit-for-bit verified reconstruction**
    - **Universal Bit-Exact `NS-Preflate` (`v0.20`, `src/ns_deflate.rs`)**: pure-Rust RFC-1951 dissector + `DualProb` LZ77 predictor fallback for streams unsupported by `preflate-rs` (Windows WIC, `zlib-ng min_len=3`, `libdeflate`, `zopfli`, `oxipng`)
    - **Bit-Exact Lossless `NS-JPEG` (`v0.21`–`v0.23`, `src/ns_jpeg.rs`)**: replaces **Baseline `SOF0` and Progressive `SOF2`** JPEG Huffman coding with 2D-context `DualProb` arithmetic coding on quantized 8×8 DCT coefficients (with full `DRI`/`RST`, `4:2:0` band buffer & byte-stuffing preservation) — shrinks real `.jpg` photos by **−11%..−37%** (`21.jpg`: `39.5 MB → 24.85 MB`, **−14.7 MB** where `7-Zip`/`WinRAR` save `0%`!)
    - **Bijective 2D PNG Image Transform (`v0.18`–`v0.29`)**: stitches multi-`IDAT` chunks, removes PNG scanline filters (preserving exact filter bytes), supports `Gray`, `RGB`, `RGBA` (`SubtractGreen + Planar + 2D MED`), **`Palette (ct=3)`** (exact 256-entry 2D neighbor-match bijection), and **`Gray+Alpha (ct=4)`** (`Planar + 2D MED`) (**−38%..−47%** beyond PNG / `7-Zip`!)
    - **Bijective WAV PCM-16/24 Audio Transform (`v0.19`–`v0.27`)**: exact `RIFF/WAVE` chunk parsing + Stereo Mid/Side + 2nd-order `Δ²` predictor + ZigZag + planar bytes
    - Multi-threaded candidate scanner + SWAR 8-byte/cycle **4-way FIFO Long-Range Matcher (`LRM`)** + lock-free `AtomicUsize` **work-stealing** + pipelined background chunk writer
- **Streaming Solid Multi-File Container (`NSCA Chunked`), Append, Multi-Volume Split & `NS1F` Streaming:**
  - Group-aligned **`1.5–2.25 GiB` solid chunks** with canonical size-descending file sorting (zero cross-chunk duplicate splitting, bounded RAM on multi-GB folders/ISOs with real Windows / Linux / macOS RAM detection), per-file **CRC32** verification, and `< 1 ms` TOC seek
  - **Crash-safe archive append (`nscomp u`):** appends new files/folders without recompressing existing chunks — for unencrypted archives it writes in `O(new data)` guarded by an `NSCJ` write-ahead rollback journal (`.nscomp-journal` + `sync_all`) so `nscomp r` restores the archive byte-for-byte after a `SIGKILL`/power loss (`--safe` offers full copy+`rename` atomic rewrite); for encrypted archives it atomically re-encrypts existing compressed chunks under a fresh `(salt, nonce_base)` so ChaCha20-Poly1305 nonces are never reused (no recompression, `O(archive size)` I/O). Existing `-rr` recovery records are automatically regenerated.
  - **Recovery Record (`-rr [1..10]`, `nscomp r`):** systematic `GF(2^8)` Cauchy Reed-Solomon ECC with per-sector `CRC32` erasure detection (`NSRR`). Protects plain archives, encrypted `-p` archives (repaired **without the password**!), and split multi-volume `.nsc.001/.002/...` archives directly in-place. When only the `NSRR` tail is damaged, `l`, `x`, and `t` remain readable while `nscomp r` repairs the metadata. *Per-stripe capacity note:* parity is accounted **per interleaved RS stripe** (`m` parity sectors per stripe, e.g. `m = 12` at `-rr 5%`, interleaved across up to `64` stripes per group), so a single long contiguous burst on a small multi-MB archive with few stripes can exceed `m` bad sectors in one stripe even if total damage is close to the configured `-rr` percentage.
  - **Split multi-volume archives (`-v MB`):** creates `.nsc.001`, `.nsc.002`, ... volumes with transparent random-`Seek` listing (`l`), integrity testing (`t`), in-place repair (`r` with `-rr`), and selective extraction (`x`)
  - **Framed streaming (`NS1F`, `nscomp c`/`d`):** supports `stdin`/`stdout` (`-`) and automatically streams single files `> 256 MiB` with bounded memory
  - Optional password protection (**`Argon2id` + `ChaCha20-Poly1305`**) encrypting **both filenames and every chunk** with independent nonces
  - Browse & extract **`.nsc` (incl. `.nsc.001`), `.zip`, `.7z`, `.tar`, `.tar.gz` / `.tgz`** archives
- **Speed/Ratio Presets (`v0.27–v0.36`, CLI `-m fast|normal|ultra` & Desktop GUI dropdown):** `Fast` (`4 MB` greedy `LZ-DualProb`, no precomp), `Normal` (`32 MB` fast balanced `BWT-NS v4 + NS-Text v2 + NS-Img2D v2 + GetOptimum`), `Ultra` (`64 MB` maximum ratio with **`NS-CM v3`** Context Mixing — note: `NS-CM v3` is symmetric and compute-intensive, so `Ultra` decompression on large text/binary files is significantly slower than `Normal`).
- **Minimalist Granite Desktop GUI (Tauri v2, Virtual Scroll for 100k+ files, Lucide icons, dark/light theme)** + **in-place append to open `.nsc` archives (including atomic `Safe` / `--safe` mode), `RR 1–10%` Recovery Record creation, one-click Repair (WAL + Reed-Solomon for `.nsc`/`.001` without password), and split multi-volume creation/browsing (`.nsc.001`)** + **native Windows 11 top-level Explorer Context Menu (`IExplorerCommand` COM DLL + Sparse MSIX, supporting `.nsc/.zip/.7z/.tar/.tar.gz/.tgz`)** + **selective 1-file/folder extraction with `< 1 ms` chunk seek** + one-click **Test Archive (CRC32 integrity without disk extraction)** + instant archive file search + compact WinRAR-style progress dialog (including live `NSRR` repair progress) + Windows Installer (`NSComp-Setup-0.39.0.exe`) + interactive `NS12` visualizer (`docs/visualizer.html`).

## Prior Art & How `BWT-NS` Differs
`BWT-NS` (*Numbers–Symbols Dual-Queue Transform*) belongs to the family of forward-looking post-BWT transforms:
- **Distance Coding** ([Edgar Binder, 2000; reviewed in Sebastian Deorowicz's dissertation, 2003, p. 51](https://web.archive.org/web/20230601000000/https://sun.aei.polsl.pl/~sdeor/pub/deo03.pdf#page=59)) already introduced looking forward after `BWT` and, in one variant, counting only unfilled positions.
- **Distance Coding with escapes** ([Travis Gagie & Giovanni Manzini, 2008](https://www.di.unipmn.it/TechnicalReports/TR-INF-2008-03-02-UNIPMN.pdf#page=12)) explored skipping expensive long distances by emitting the escaped symbol together with its preceding run length when it returns.

**How `BWT-NS` differs:** a close repeat claims an exact free slot in the short `numbers` window, while a distant repeat derives a free exact lower bound (**`barrier`**) from the upper edge of `numbers` and stores it alongside the symbol in the `symbols` waiting queue. At every intermediate step, symbols with `barrier >= pos` are pruned at zero bit cost (yielding 0-bit resolutions when `eligible.len() == 1`), and open candidates are ranked by `(pos - barrier) + ewma_gap[ch]` + Order-2/Order-1 Markov `last_after2[prev2, prev]` / `last_after[prev]`.

## Benchmarks (`v0.38.0` vs `zpaq`, `bsc`, `7-Zip`, `WinRAR`, and `ZIP`)

### Standard Corpora (`Silesia 212 MB` & `enwik8 100 MB`)

| Corpus | `7-Zip -mx=9` | `bsc -b32 -e2` | `zpaq -m4` | **`NSComp v0.38 normal` (32 MB)** | **`NSComp v0.38 ultra` (64 MB, `NS-CM v3`)** |
|---|---:|---:|---:|---:|---:|
| **Silesia** (212 MB, 12 files) | — | 46 536 916 B | 42 627 841 B | **41 596 008 B** (**−2.42%** vs `zpaq -m4`, **−10.62%** vs `bsc -e2`) | **37 733 991 B** (**−11.48%** vs `zpaq -m4`, **−18.92%** vs `bsc -e2`) |
| **`enwik8`** (100 MB XML) | 24 799 463 B | 21 983 674 B (`-b32`) / 21 480 530 B (`-b64`) | 20 740 609 B | **21 861 564 B** (1.749 bpb, beats `bsc -b32 -e2` & `zpaq -m3`, 29s / 8s) | **20 376 474 B** *(v0.35 benchmark: 1.630 bpb, **−1.76% vs `zpaq -m4`**)* |

> **Speed & determinism note (`v0.38–v0.39`):** the **−30% speedup** over `v0.35` applies to the `Normal` preset (Silesia on 2 cores: **~140s enc / ~23s dec**; on Intel Core i5-12400 6C/12T: **60.5s / 11.3s** — faster than `xz -9e`). `Ultra` uses the 24-model `NS-CM v3` mixer for maximum density (`~37.73 MB`, all 12/12 Silesia files `ultra <= normal`), and `v0.37–v0.39` nearly halve `Ultra` compression time vs `v0.36.0` (**643 → ~332s enc / 302 → ~246s dec** on 2 cores; `mozilla`: `315 → 95s`, `webster`: `140 → 76s` on 2 cores and **`50.6 → 26.9s` enc / `38.4 → 20.4s` dec (−47%)** on i5-12400 via deterministic 4-stripe parallelism on blocks `>= 24 MiB`). Deterministic multi-stripe parallelism (`2` stripes `>= 8 MiB`, `4` stripes `>= 24 MiB`) guarantees **100% bit-for-bit identical archives** (identical SHA-256) regardless of CPU core count.

### 26-File Mixed Real-World Corpus (`23.51 GiB`, default `Normal` preset)
Sizes reported in KiB (matching Windows Explorer) across 26 anonymized real-world files (`PDF`, `DOCX`, `XLSX`, `JSON`, `EXE`, `DLL`, `JPG`, `ISO`, `PST`):
- **Total:** `23.51 GiB` raw → **`11.90 GiB`** in `NSComp` vs `14.14 GiB` in `7-Zip` (**−2.24 GiB / −15.87%**), `13.69 GiB` in `WinRAR` (**−1.79 GiB / −13.10%**), and `21.12 GiB` in `ZIP` (**−9.23 GiB / −43.68%**).
- **Per-file wins:** **24 / 26** vs `7-Zip`, **24 / 26** vs `WinRAR`, **25 / 26** vs `ZIP`.

| File | Raw (KiB) | `ZIP` (KiB) | `WinRAR` (KiB) | `7-Zip` (KiB) | **`NSComp v0.30`** (KiB) | vs `7-Zip` |
|---|---:|---:|---:|---:|---:|---:|
| `1.pdf` | 22 391 | 19 712 | 18 875 | 18 572 | **15 763** | **−15.12%** |
| `2.pdf` | 75 092 | 75 110 | 48 780 | **48 565** | 48 891 | +0.67% |
| `3.pdf` | 30 537 | 28 922 | 28 803 | 28 799 | **25 647** | **−10.94%** |
| `4.pdf` | 20 467 | 17 918 | 17 180 | 16 946 | **14 537** | **−14.22%** |
| `5.docx` | 4 771 | 4 507 | 4 419 | 4 412 | **3 516** | **−20.31%** |
| `6.docx` | 8 333 | 8 072 | 8 054 | 8 046 | **4 432** | **−44.92%** |
| `7.json` | 66 923 | 13 101 | 10 401 | 9 320 | **7 664** | **−17.77%** |
| `8.json` | 17 528 | 2 112 | 1 757 | 1 508 | **1 389** | **−7.89%** |
| `9.json` | 37 544 | 2 956 | 2 198 | 2 200 | **1 921** | **−12.68%** |
| `10.json` | 32 984 | 2 398 | 2 090 | 2 143 | **1 765** | **−17.64%** |
| `11.json` | 33 177 | 738 | 352 | 422 | **239** | **−43.36%** |
| `12.json` | 17 238 | 2 226 | 1 721 | 1 516 | **1 462** | **−3.56%** |
| `13.xlsx` | 9 102 | 4 276 | 2 699 | 2 579 | **1 307** | **−49.32%** |
| `14.xlsx` | 13 545 | 1 237 | 746 | 616 | **400** | **−35.06%** |
| `15.xlsx` | 15 443 | 1 967 | 1 316 | 824 | **740** | **−10.19%** |
| `16.exe` | 335 768 | 335 710 | 335 768 | 335 633 | **305 281** | **−9.04%** |
| `17.exe` | 1 085 318 | 1 085 506 | 1 080 077 | 1 078 458 | **644 507** | **−40.24%** |
| `18.dll` | 763 272 | 279 493 | 136 551 | 117 568 | **113 830** | **−3.18%** |
| `19.dll` | 376 776 | 168 227 | 130 760 | 119 713 | **109 264** | **−8.73%** |
| `20.jpg` | 12 414 | 12 403 | 12 320 | 12 291 | **11 089** | **−9.78%** |
| `21.jpg` | 38 597 | 35 176 | 33 383 | 32 695 | **24 269** | **−25.77%** |
| `22.jpg` | 6 796 | 6 784 | 6 797 | 6 783 | **5 761** | **−15.07%** |
| `23.iso` | 8 543 886 | 8 368 248 | 8 248 317 | 8 234 778 | **8 041 590** | **−2.35%** |
| `24.pst` | 11 534 745 | 10 126 997 | 2 674 645 | 3 197 266 | **1 597 131** | **−50.05%** |
| `24.exe` | 818 728 | 816 679 | 817 890 | **816 580** | 818 359 | +0.22% |
| `25.exe` | 731 012 | 730 552 | 731 012 | 729 912 | **674 770** | **−7.55%** |
| **Total (26 files)** | **24 652 387** | **22 151 027** | **14 356 911** | **14 828 145** | **12 475 524** | **−15.87%** |

### Additional Multi-GB Workloads (vs `7-Zip`)

| Workload | Raw Size | `7-Zip` | **`NSComp v0.30.0`** | vs `7-Zip` |
|---|---:|---:|---:|---:|
| 7× Outlook `.pst` Mailboxes | `43.76 GiB` | `9.72 GiB` | **`5.52 GiB`** | **`−4.20 GiB` (−43.26%)** |
| Application Repository (`20 880` files) | `9.74 GiB` | `985.2 MiB` | **`893.1 MiB`** | **`−92.1 MiB` (−9.34%)** |
| Quantized LLM Weights (`Q4_K_M .gguf`) | `19.71 GiB` | `19.19 GiB` | **`18.66 GiB`** | **`−543.2 MiB`** *(2.02× more bytes saved)* |
| Multimodal Projector (`BF16 .gguf`) | `861.0 MiB` | `600.2 MiB` | **`563.4 MiB`** | **`−36.8 MiB` (−6.14%)** |

## Build & Run

Building the CLI and desktop GUI requires Rust 1.93 or later.

### CLI & Tests
```bash
cargo test --release
cargo build --release
./target/release/nscomp a archive.nsc ./folder file.json -b 32 -rr 3 -p secret
./target/release/nscomp a split.nsc ./big_folder -v 100
./target/release/nscomp u archive.nsc ./extra_file.txt -p secret
./target/release/nscomp u archive.nsc ./extra_file.txt --safe
./target/release/nscomp r archive.nsc
./target/release/nscomp r split.nsc.001
./target/release/nscomp l archive.nsc -p secret
./target/release/nscomp t archive.nsc -p secret
./target/release/nscomp x archive.nsc ./out_dir -p secret
./target/release/nscomp c input.json output.nsc -b 32
./target/release/nscomp d output.nsc restored.json
cat big.tar | ./target/release/nscomp c - - > big.tar.nsc
./target/release/nscomp t input.json -b 8
```

### Desktop GUI (Tauri v2)
```bash
cd gui/src-tauri
cargo build --release
```

## Documentation
- `docs/ALGORITHM.md` — public technical specification of `BWT-NS`, `NS12`, and `NSCA`
- `docs/visualizer.html` — interactive visualizer of the `numbers + symbols` algorithm
