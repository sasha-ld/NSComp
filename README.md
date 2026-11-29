# NSComp (`NS12` Hybrid: `BWT-NS` + `LZ-DualProb` / `NSCA Stream`)

**English** | [Русский](README.ru.md)

A fast, lossless file archiver in pure Rust built around an original forward-looking post-BWT transform **`BWT-NS` (*Numbers–Symbols Dual-Queue Transform*)** (proposed by **A. Ksenofontov, 2026**) paired with a hybrid **`LZ-DualProb`** binary engine.

## Key Features
- **Hybrid `NS12` Compression Engine (`v0.26`, 100% backward-compatible with `v0.18–v0.25` and `NS11`):**
  - **Text / JSON / Code / Office / PDF / PNG / WAV / Float32 / x86-64 & ARM64 Code → `BWT-NS v3` (`mode = 3`, `mode = 5`, `mode = 6`):**
    - BWT run-collapsing + `pos + 1` skip + tuned `NUM_CAP = 0` (Pre-LZP/XML) / `2` (text/JSON) / `3` (shuffled) / `5` (`BCJ-Planar` binary) + exact `barrier` pruning + `(pos - barrier) + ewma_gap[ch]` + **Order-2 Markov `last_after2[prev2, prev]` + Order-1 `last_after[prev]`** priority scoring
    - Adaptive binary tree `rank_bits[oct][node]` for tail ranks + dual-context `mix2` (`global + per-char`) for `has_run` and `is_num` + 3-bit `r0_hist`/`run_hist`/`num_hist` + character-class `run_digit`/`run_cont`
    - **`BCJ-Planar` (`mode = 5` x86-64 & `mode = 6` ARM64)**: bijectively extracts x86-64 `rel32` displacements (`E8/E9`, `0F 80..8F Jcc`, `48/4C 8D RIP-LEA`, `FF 15/25`) and **ARM64 `BL`/`B` (26-bit) + `ADRP` (21-bit)** into planar streams, all compressed with `BWT-NS v3` — beats `7-Zip` by **−6.74 MB (−5.50%)** on a 385 MB x86-64 DLL!
    - **`IEEE-754 Float32-Planar` (`v0.19`)**: bijective `rotate_left(1)` (aligning the full 8-bit exponent into 1 byte) + `Planar(4)` for neural weights, 3D meshes & scientific arrays, plus `Byte-Shuffle (stride 2/4/8/16)` + `Pre-BWT LZP(12)`
  - **Executables / Binaries / CUDA SASS / Tabular JSON → `LZ-DualProb GetOptimum` (`mode = 4`, `v0.25–v0.26`):**
    - **Full DP Optimal Parser (`GetOptimum`)** over a 512-byte lookahead window with exact 6-fractional-bit `DualProb` price tables, **4-slot 8-byte `head8`**, **compound `Lit/Rep/Match + Lit + Rep0` bridges**, multi-window 128-bit GPU (`pos_states = 16`) detection, and **8M-entry `LRM` over 1 GiB solid chunks** — beats `7-Zip -mx=9` even on 781 MB NVIDIA CUDA `18.dll` (**−3.95 MB**, **`340 MB/s`** decompression!) and on `12.json` (**−40.6 KB**)!
    - UTF-8-safe binary block detector (`is_binary_block`), extended bijective x86-64 filter, 4-slot repeat distance cache (`rep0..rep3` + 1-byte `rep0_short`), `pos & 3` / `pos & 15` alignment contexts, `match_byte` literal tree, `hash3 + hash4 + hash8` matchfinder, and `align_probs` LSB-first distance bits
  - **Shared 64-bit Adaptive Binary Range Coder (`DualProb`)** (`>> 4` fast + `>> 7` slow, 0 bytes of frequency tables)
  - **Transparent `Deflate / Zlib / Multi-Chunk PNG / Baseline JPEG / WAV PCM-16` Precomp (`v0.15`–`v0.21`):**
    - Automatically unpacks `Deflate` (`PK\x03\x04`: `.docx`, `.xlsx`, `.pptx`, `.epub`, `.jar`, `.apk`, `.zip`), `Zlib` (`78 01/5E/9C/DA`: `.pdf`, `zlib`), **multi-chunk `PNG` (`\x89PNG`)**, **Baseline `JPEG` (`SOF0`)**, and **`WAV PCM-16` (`RIFF/WAVE`)** streams with **100% bit-for-bit verified reconstruction**
    - **Universal Bit-Exact `NS-Preflate` (`v0.20`, `src/ns_deflate.rs`)**: pure-Rust RFC-1951 dissector + `DualProb` LZ77 predictor fallback for streams unsupported by `preflate-rs` (Windows WIC, `zlib-ng min_len=3`, `libdeflate`, `zopfli`, `oxipng`)
    - **Bit-Exact Lossless `NS-JPEG` (`v0.21`–`v0.23`, `src/ns_jpeg.rs`)**: replaces **Baseline `SOF0` and Progressive `SOF2`** JPEG Huffman coding with 2D-context `DualProb` arithmetic coding on quantized 8×8 DCT coefficients (with full `DRI`/`RST`, `4:2:0` band buffer & byte-stuffing preservation) — shrinks real `.jpg` photos by **−11%..−37%** (`21.jpg`: `39.5 MB → 24.85 MB`, **−14.7 MB** where `7-Zip`/`WinRAR` save `0%`!)
    - **Bijective 2D PNG Image Transform (`v0.18`)**: stitches multi-`IDAT` chunks, removes PNG scanline filters (preserving exact filter bytes), applies lossless `SubtractGreen (u8) + Planar + 2D MED` into `BWT-NS v2` (**−38%..−47%** beyond PNG / `7-Zip`!)
    - **Bijective WAV PCM-16 Audio Transform (`v0.19`)**: exact `RIFF/WAVE` chunk parsing + Stereo Mid/Side + 2nd-order `Δ²` predictor + ZigZag + `Hi/Lo` planar into `BWT-NS v2`
    - Multi-threaded candidate scanner + SWAR 8-byte/cycle **Long-Range Matcher (`LRM`)** + lock-free `AtomicUsize` **work-stealing** + pipelined background chunk writer
- **Streaming Solid Multi-File Container (`NSCA Chunked`) & Encryption:**
  - Streaming chunked solid packing & extraction (bounded RAM even on multi-GB folders/ISOs) with per-file **CRC32** verification and `< 1 ms` TOC seek
  - Optional password protection (**`Argon2id` + `ChaCha20-Poly1305`**) encrypting **both filenames and every chunk** with independent nonces
  - Browse & extract **`.nsc`, `.zip`, `.7z`, `.tar`, `.tar.gz` / `.tgz`** archives
- **Speed/Ratio Presets (`v0.27`, CLI `-m fast|normal|ultra` & Desktop GUI dropdown):** `Fast` (greedy `LZ-DualProb`, no precomp), `Normal` (balanced `Auto` + `BWT-NS v3` + fast `GetOptimum`), `Ultra` (full `GetOptimum + head8 + Rep0 bridges` for maximum ratio).
- **Transparent `GZIP / Deflate / Zlib / Multi-Chunk PNG / JPEG / WAV / BMP` Precomp (`v0.15`–`v0.27`):**
  - Supports **`.gz` / `.tar.gz` / `.tgz` (`1F 8B 08`, incl. multi-member GZIP with `CRC32+ISIZE` verification)**, `ZIP/Deflate`, `Zlib`, `PNG`, Baseline `SOF0` + Progressive `SOF2` `JPEG`, `WAV PCM-16/24`, and `BMP 24/32` with 100% bit-exact reconstruction.
- **Minimalist Granite Desktop GUI (Tauri v2, Lucide icons, dark/light theme)** + `Fast/Normal/Ultra` preset selector + one-click **Test Archive (CRC32 integrity without disk extraction)** + instant archive file search + cascading Explorer context menu (`NSComp ›`) + compact WinRAR-style progress dialog + Windows Installer (`NSComp-Setup-0.27.0.exe`) + interactive `NS12` visualizer (`docs/visualizer.html`).

## Prior Art & Originality
`BWT-NS` (*Numbers–Symbols Dual-Queue Transform*) belongs to the family of forward-looking post-BWT transforms (whose earliest known precursor is **Distance Coding**, Edgar Binder 2000 / Deorowicz 2002). Unlike Distance Coding — which encodes unbounded forward distances up to the full block size — `BWT-NS` replaces large distances with a bounded 256-entry waiting room (`symbols`), derives a free mathematical lower bound (`barrier`) that prunes impossible candidates (yielding 0-bit resolutions when `eligible.len() == 1`), and ranks remaining candidates via `(pos - barrier) + ewma_gap[ch]` + Order-2/Order-1 Markov `last_after2[prev2, prev]` / `last_after[prev]`.

## Benchmarks (`v0.26.0` vs `7-Zip -mx=9`, `-b 32`)

Across a 22-file mixed real-world corpus (`3.10 GB` total: JSON, PDF, DOCX, XLSX, EXE, DLL, JPG), **`NSComp v0.26.0`** achieves a **clean sweep of `22 / 22` (`100%`) wins** over **`7-Zip -mx=9`** and saves **`−288.7 MB` (`−15.24%`)** in total archive size (`1 605.3 MB` vs `1 894.0 MB`):

| File | Raw | `7-Zip` | **`NSComp v0.26`** | vs `7-Zip` |
|---|---:|---:|---:|---:|
| `11.json` | 33.97 MB | 431 KB | **155 KB** (`NS`) | **−64.11%** *(2.8× smaller)* |
| `6.docx` *(PNG-heavy)* | 8.53 MB | 8.24 MB | **5.04 MB** (`PNG-2D NS`) | **−38.78%** *(−3.19 MB!)* |
| `14.xlsx` | 13.87 MB | 630 KB | **437 KB** (`NS`) | **−30.73%** |
| `21.jpg` *(9250×13225)* | 39.52 MB | 33.48 MB | **24.85 MB** (`NS-JPEG`) | **−25.77%** *(−8.63 MB!)* |
| `17.exe` | 1 111.4 MB | 1 104.3 MB | **884.6 MB** (`LRM+PRE`) | **−19.90%** *(−219.8 MB)* |
| `7.json` | 68.53 MB | 9.54 MB | **7.66 MB** (`NS v3`) | **−19.76%** *(−1.89 MB)* |
| `5.docx` *(WIC PNG+JPG)* | 4.88 MB | 4.52 MB | **3.71 MB** (`NS-Preflate+JPEG`) | **−17.97%** *(−812 KB)* |
| `9.json` | 38.44 MB | 2.25 MB | **1.85 MB** (`NS`) | **−17.74%** |
| `10.json` | 33.78 MB | 2.19 MB | **1.81 MB** (`NS`) | **−17.37%** |
| `22.jpg` *(4000×5333)* | 6.96 MB | 6.95 MB | **5.90 MB** (`NS-JPEG`) | **−15.06%** *(−1.05 MB)* |
| `1.pdf` | 22.93 MB | 19.02 MB | **16.23 MB** (`NS+PRE+JPEG`) | **−14.63%** *(−2.78 MB)* |
| `4.pdf` | 20.96 MB | 17.35 MB | **14.98 MB** (`LZ+PRE+JPEG`) | **−13.68%** *(−2.37 MB)* |
| `3.pdf` | 31.27 MB | 29.49 MB | **26.28 MB** (`LZ+PRE+JPEG`) | **−10.90%** *(−3.21 MB)* |
| `20.jpg` *(6533×4355)* | 12.71 MB | 12.58 MB | **11.35 MB** (`NS-JPEG`) | **−9.78%** *(−1.23 MB)* |
| `16.exe` | 343.8 MB | 343.7 MB | **312.3 MB** (`LRM+PRE`) | **−9.13%** *(−31.4 MB)* |
| `8.json` | 17.95 MB | 1.54 MB | **1.41 MB** (`LZ-Opt`) | **−8.51%** *(−131 KB)* |
| `15.xlsx` | 15.81 MB | 843 KB | **778 KB** (`NS v3 cap=0`) | **−7.74%** *(−65.3 KB!)* |
| `19.dll` (x86-64) | 385.8 MB | 122.59 MB | **115.84 MB** (`BCJ-Planar NS v3`) | **−5.50%** *(−6.74 MB!)* |
| `13.xlsx` | 9.32 MB | 2.64 MB | **2.55 MB** (`NS+PRE`) | **−3.39%** |
| `18.dll` (CUDA) | 781.6 MB | 120.39 MB | **116.44 MB** (`LZ-Opt+LRM`) | **−3.28%** *(−3.95 MB, 340 MB/s!)* |
| `12.json` | 17.65 MB | 1.55 MB | **1.51 MB** (`LZ-Opt`) | **−2.62%** *(−40.6 KB!)* |
| `2.pdf` | 76.89 MB | 49.73 MB | **49.62 MB** (`NS+PRE+JPEG`) | **−0.21%** |

## Build & Run

### CLI & Tests
```bash
cargo test --release
cargo build --release
./target/release/nscomp c input.json output.nsc -b 32
./target/release/nscomp d output.nsc restored.json
./target/release/nscomp t input.json -b 8
```

### Desktop GUI (Tauri v2)
```bash
cd gui/src-tauri
cargo build --release
```

## Documentation
- `docs/ALGORITHM.md` — public technical specification of `BWT-NS`, `NS11`, and `NSCA`
- `docs/manual.html` — step-by-step visual guide (Russian)
- `docs/visualizer.html` — interactive visualizer of the `numbers + symbols` algorithm
