# NSComp (`NS12` Hybrid: `BWT-NS` + `LZ-DualProb` / `NSCA Stream`)

**English** | [Русский](README.ru.md)

A fast, lossless file archiver in pure Rust combining the **`BWT-NS` (*Numbers–Symbols Dual-Queue Transform*)** post-BWT scheme with barrier pruning (**A. Ksenofontov, 2026**), the **`LZ-DualProb`** binary engine, **`Precomp → BCJ(x64) → LRM`** (with XOR-bridged near-duplicate matching), and reversible container **`Precomp`**.

## Key Features
- **Hybrid `NS12` Compression Engine (`v0.30.0`, 100% backward-compatible with `v0.18–v0.29` and `NS11`):**
  - **Quantized LLM Weights (`GGUF`) → `NS-GGUF` (`mode = 9`, `v0.30.0`):**
    - Self-detecting multi-threaded block codec for **`Q4_K`** (144 B superblocks, deterministic `q_zero` nibble context) and **`Q6_K`** (210 B superblocks, signed `FP16` scale + ZigZag `i8` + reconstructed 6-bit weights) — works across **all chunks** of multi-GB `.gguf` models without requiring a `"GGUF"` header (`16.5–18.3 MiB/s/core`, **2×+ more bytes saved than `7-Zip`** on `Qwen3.6-35B-Q4_K_M`!)
  - **Text / JSON / Code / Office / PDF / PNG / WAV / Float32 / x86-64 & ARM64 Code → `BWT-NS v3.1` (`mode = 7`, `mode = 8` Multi-Ray, `mode = 5`, `mode = 6`):**
    - BWT run-collapsing + `pos + 1` skip + tuned `NUM_CAP = 0` (Pre-LZP/XML) / `2` (text/JSON) / `3` (shuffled) / `5` (`BCJ-Planar` binary) + exact `barrier` pruning + `(pos - barrier) + ewma_gap[ch]` + **Order-2 Markov `last_after2[prev2, prev]` + Order-1 `last_after[prev]`** priority scoring
    - **Q20 Logistic Mixers (`LogMix2/3/4`) + 17-point SSE** (`v0.28.0`) + adaptive binary tree `rank_bits[oct][node]` + 3-bit `r0_hist`/`run_hist`/`num_hist` + character-class `run_digit`/`run_cont`
    - **Adaptive Multi-Ray `BWT-NS v3.1` (`mode = 8`, `v0.29.0`)**: splits large single-block streams into 2 or 4 inward-alternating rays with a shared 32-byte alphabet mask for 1.7×–3.0× faster single-file compression & decompression
    - **Content-Aware Chunking (`v0.29.0`)**: detects text↔binary transitions inside mixed streams so each section routes to its optimal coder (`BWT-NS v3.1` vs `LZ-DualProb`)
    - **`BCJ-Planar` (`mode = 5` x86-64 & `mode = 6` ARM64)**: bijectively extracts x86-64 `rel32` displacements (`E8/E9`, `0F 80..8F Jcc`, `48/4C 8D RIP-LEA`, `FF 15/25`, rejecting unlinked zero relocations & index tables via backward-call density) and **ARM64 `BL`/`B` (26-bit) + `ADRP` (21-bit)** into planar streams, all compressed with `BWT-NS v3.1` — beats `7-Zip` by **−6.74 MB (−5.50%)** on a 385 MB x86-64 DLL!
    - **`IEEE-754 Float32-Planar` (`v0.19`)**: bijective `rotate_left(1)` (aligning the full 8-bit exponent into 1 byte) + `Planar(4)` for neural weights, 3D meshes & scientific arrays, plus `Byte-Shuffle (stride 2/4/8/16)` + `Pre-BWT LZP(12)`
  - **Executables / Binaries / CUDA SASS / Tabular JSON → `LZ-DualProb GetOptimum` (`mode = 4`, `v0.25–v0.29`):**
    - **Full DP Optimal Parser (`GetOptimum`)** over a 512-byte lookahead window with **Q20 `LogMix2` + 17-pt SSE + Order-1 `lit_prev`** (`lz_flags |= 4`), exact 6-fractional-bit `DualProb` price tables, **4-slot 8-byte `head8`** (enabled in both `Normal` and `Ultra` with a bounded 32 MiB ring `prev` window for 64 MiB blocks), **compound `Lit/Rep/Match + Lit + Rep0` bridges**, multi-window 128-bit GPU (`pos_states = 16`) detection, and **4-way FIFO `LRM` (with compressed LRM metadata `stream_flags |= 4`)** — beats `7-Zip -mx=9` even on 781 MB NVIDIA CUDA `18.dll` (**−3.95 MB**, **`340 MB/s`** decompression!) and on `12.json` (**−84.0 KB**)!
    - UTF-8-safe binary block detector (`is_binary_block`), extended bijective x86-64 filter, 4-slot repeat distance cache (`rep0..rep3` + 1-byte `rep0_short`), `pos & 3` / `pos & 15` alignment contexts, `match_byte` literal tree, `hash3 + hash4 + hash8` matchfinder, and `align_probs` LSB-first distance bits
  - **Shared 64-bit Adaptive Binary Range Coder (`DualProb`)** (`>> 4` fast + `>> 7` slow, 0 bytes of frequency tables)
  - **Transparent `GZIP / Deflate / Zlib / Multi-Chunk PNG / JPEG / WAV / BMP` Precomp (`v0.15`–`v0.29`):**
    - Automatically unpacks **`.gz` / `.tar.gz` / `.tgz` (`1F 8B 08`, incl. multi-member GZIP with `CRC32+ISIZE` verification)**, `Deflate` (`PK\x03\x04`: `.docx`, `.xlsx`, `.pptx`, `.epub`, `.jar`, `.apk`, `.zip`), `Zlib` (`78 01/5E/9C/DA`: `.pdf`, `zlib`), **multi-chunk `PNG` (`\x89PNG`)**, **Baseline `SOF0` + Progressive `SOF2` `JPEG`**, **`WAV PCM-16/24` (`RIFF/WAVE`)**, and **`BMP 24/32`** streams with **100% bit-for-bit verified reconstruction**
    - **Universal Bit-Exact `NS-Preflate` (`v0.20`, `src/ns_deflate.rs`)**: pure-Rust RFC-1951 dissector + `DualProb` LZ77 predictor fallback for streams unsupported by `preflate-rs` (Windows WIC, `zlib-ng min_len=3`, `libdeflate`, `zopfli`, `oxipng`)
    - **Bit-Exact Lossless `NS-JPEG` (`v0.21`–`v0.23`, `src/ns_jpeg.rs`)**: replaces **Baseline `SOF0` and Progressive `SOF2`** JPEG Huffman coding with 2D-context `DualProb` arithmetic coding on quantized 8×8 DCT coefficients (with full `DRI`/`RST`, `4:2:0` band buffer & byte-stuffing preservation) — shrinks real `.jpg` photos by **−11%..−37%** (`21.jpg`: `39.5 MB → 24.85 MB`, **−14.7 MB** where `7-Zip`/`WinRAR` save `0%`!)
    - **Bijective 2D PNG Image Transform (`v0.18`–`v0.29`)**: stitches multi-`IDAT` chunks, removes PNG scanline filters (preserving exact filter bytes), supports `Gray`, `RGB`, `RGBA` (`SubtractGreen + Planar + 2D MED`), **`Palette (ct=3)`** (exact 256-entry 2D neighbor-match bijection), and **`Gray+Alpha (ct=4)`** (`Planar + 2D MED`) (**−38%..−47%** beyond PNG / `7-Zip`!)
    - **Bijective WAV PCM-16/24 Audio Transform (`v0.19`–`v0.27`)**: exact `RIFF/WAVE` chunk parsing + Stereo Mid/Side + 2nd-order `Δ²` predictor + ZigZag + planar bytes
    - Multi-threaded candidate scanner + SWAR 8-byte/cycle **4-way FIFO Long-Range Matcher (`LRM`)** + lock-free `AtomicUsize` **work-stealing** + pipelined background chunk writer
- **Streaming Solid Multi-File Container (`NSCA Chunked`) & Encryption:**
  - Group-aligned **`1.5–2.25 GiB` solid chunks** with canonical size-descending file sorting (zero cross-chunk duplicate splitting, bounded RAM on multi-GB folders/ISOs), per-file **CRC32** verification, and `< 1 ms` TOC seek
  - Optional password protection (**`Argon2id` + `ChaCha20-Poly1305`**) encrypting **both filenames and every chunk** with independent nonces
  - Browse & extract **`.nsc`, `.zip`, `.7z`, `.tar`, `.tar.gz` / `.tgz`** archives
- **Speed/Ratio Presets (`v0.27–v0.29`, CLI `-m fast|normal|ultra` & Desktop GUI dropdown):** `Fast` (`4 MB` greedy `LZ-DualProb`, no precomp), `Normal` (`32 MB` balanced `Auto` + `BWT-NS v3.1` + `GetOptimum + head8`), `Ultra` (`64 MB` full `GetOptimum + head8 + Rep0 bridges` for maximum ratio).
- **Minimalist Granite Desktop GUI (Tauri v2, Virtual Scroll for 100k+ files, Lucide icons, dark/light theme)** + **native Windows 11 top-level Explorer Context Menu (`IExplorerCommand` COM DLL + Sparse MSIX, supporting `.nsc/.zip/.7z/.tar/.tar.gz/.tgz`)** + **selective 1-file/folder extraction with `< 1 ms` chunk seek** + one-click **Test Archive (CRC32 integrity without disk extraction)** + instant archive file search + compact WinRAR-style progress dialog + Windows Installer (`NSComp-Setup-0.30.0.exe`) + interactive `NS12` visualizer (`docs/visualizer.html`).

## Prior Art & How `BWT-NS` Differs
`BWT-NS` (*Numbers–Symbols Dual-Queue Transform*) belongs to the family of forward-looking post-BWT transforms:
- **Distance Coding** ([Edgar Binder, 2000; reviewed in Sebastian Deorowicz's dissertation, 2003, p. 51](https://sun.aei.polsl.pl/~sdeor/pub/deo03.pdf#page=59)) already introduced looking forward after `BWT` and, in one variant, counting only unfilled positions.
- **Distance Coding with escapes** ([Travis Gagie & Giovanni Manzini, 2008](https://www.di.unipmn.it/TechnicalReports/TR-INF-2008-03-02-UNIPMN.pdf#page=12)) explored skipping expensive long distances by emitting the escaped symbol together with its preceding run length when it returns.

**How `BWT-NS` differs:** a close repeat claims an exact free slot in the short `numbers` window, while a distant repeat derives a free exact lower bound (**`barrier`**) from the upper edge of `numbers` and stores it alongside the symbol in the `symbols` waiting queue. At every intermediate step, symbols with `barrier >= pos` are pruned at zero bit cost (yielding 0-bit resolutions when `eligible.len() == 1`), and open candidates are ranked by `(pos - barrier) + ewma_gap[ch]` + Order-2/Order-1 Markov `last_after2[prev2, prev]` / `last_after[prev]`.

## Benchmarks (`v0.26–v0.29` vs `7-Zip`)

### Real-World Multi-GB Benchmarks (`v0.29–v0.30`, 1-click Explorer Context Menu vs `7-Zip`)

| Workload | Raw Size | `7-Zip` | **`NSComp v0.30.0`** | vs `7-Zip` |
|---|---:|---:|---:|---:|
| **`skpress_2021.pst`** (Outlook mailbox) | `11.00 GiB` | `3.05 GiB` (`3 197 266 KB`) | **`1.52 GiB` (`1 597 476 KB`)** | **`−1.53 GiB` (−50.04%, 2.00× smaller!)** |
| **7× Outlook `.pst` Mailboxes** (`2018–2024`) | `43.76 GiB` | `9.72 GiB` (`10 192 744 KB`) | **`5.52 GiB` (`5 783 799 KB`)** | **`−4.20 GiB` (−43.26%!)** |
| **Rust + Tauri + Svelte Project** (`20 880` files) | `9.74 GiB` | `985.16 MiB` (`1 008 804 KB`) | **`893.11 MiB` (`914 543 KB`)** | **`−92.05 MiB` (−9.34%)** *(214.8 MiB/s CRC32)* |
| **`mmproj-Qwen3.6-35B-A3B-BF16.gguf`** (`BF16`) | `861.0 MiB` | `600.2 MiB` (`614 603 KB`) | **`563.4 MiB` (`576 878 KB`)** | **`−36.84 MiB` (−6.14%)** |
| **`Qwen3.6-35B-A3B-Q4_K_M.gguf`** (`Q4_K_M`) | `19.71 GiB` | `19.19 GiB` (`20 125 258 KB`) | **`18.66 GiB` (`19 569 018 KB`)** | **`−543.2 MiB`** *(1.05 GiB saved, **2.02×** `7-Zip`!)* |

### 22-File Mixed Real-World Corpus (`3.10 GB`, vs `7-Zip -mx=9`, `-b 32`)
Across 22 mixed real-world files (JSON, PDF, DOCX, XLSX, EXE, DLL, JPG), **`NSComp`** achieves a **clean sweep of `22 / 22` (`100%`) wins** over **`7-Zip -mx=9`** and saves **`−288.7 MB` (`−15.24%`)** in total archive size (`1 605.3 MB` vs `1 894.0 MB`, further improved in `v0.28–v0.29` with `Q20 LogMix + SSE`):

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

Building the CLI and desktop GUI requires Rust 1.93 or later.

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
- `docs/article_habr.md` — origin story of `NSComp` (from an Excel puzzle to a multi-engine archiver, Russian)
- `docs/ALGORITHM.md` — public technical specification of `BWT-NS`, `NS12`, and `NSCA`
- `docs/visualizer.html` — interactive visualizer of the `numbers + symbols` algorithm
