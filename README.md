# NSComp (`NS12` Hybrid: `BWT-NS` + `LZ-DualProb` / `NSCA Stream`)

**English** | [Русский](README.ru.md)

A fast, lossless file archiver in pure Rust built around an original forward-looking post-BWT transform **`BWT-NS` (*Numbers–Symbols Dual-Queue Transform*)** (proposed by **A. Ksenofontov, 2026**) paired with a hybrid **`LZ-DualProb`** binary engine.

## Key Features
- **Hybrid `NS12` Compression Engine (`v0.19`, 100% backward-compatible with `NS11`):**
  - **Text / JSON / Code / Office / PDF / PNG / WAV / Float32 / x86-64 & ARM64 Code → `BWT-NS v2` (`mode = 3`, `mode = 5`, `mode = 6`):**
    - BWT run-collapsing + `pos + 1` skip + `NUM_CAP = 5` + exact `barrier` pruning + `(pos - barrier) + ewma_gap[ch]` + Markov Order-1 `last_after[prev_ch]` bonus
    - **`BCJ-Planar` (`mode = 5` x86-64 & `mode = 6` ARM64)**: bijectively extracts x86-64 `rel32` displacements (`E8/E9`, `0F 80..8F Jcc`, `48/4C 8D RIP-LEA`, `FF 15/25`) and **ARM64 `BL`/`B` (26-bit) + `ADRP` (21-bit)** into planar streams, all compressed with `BWT-NS v2` — beats `7-Zip` even on 385 MB x86-64 DLLs!
    - **`IEEE-754 Float32-Planar` (`v0.19`)**: bijective `rotate_left(1)` (aligning the full 8-bit exponent into 1 byte) + `Planar(4)` for neural weights, 3D meshes & scientific arrays, plus `Byte-Shuffle (stride 2/4/8/16)` + `Pre-BWT LZP(12)`
  - **Executables / Binaries / PDB → `LZ-DualProb` (`mode = 4`):**
    - UTF-8-safe binary block detector (`is_binary_block`, never false-triggers on Russian/CJK UTF-8 text)
    - Extended bijective x86-64 filter (`E8/E9` + `0F 80..8F Jcc` + `48/4C 8D RIP-LEA` + `FF 15/25`)
    - 4-slot repeat distance cache (`rep0..rep3` + 1-byte `rep0_short`), `pos & 3` alignment contexts, `match_byte` literal tree, `hash3 + hash4` chains with adaptive depth, `align_probs` LSB-first distance bits, and 1-step lazy matching
  - **Shared 64-bit Adaptive Binary Range Coder (`DualProb`)** (`>> 4` fast + `>> 7` slow, 0 bytes of frequency tables)
  - **Transparent `Deflate / Zlib / Multi-Chunk PNG / Baseline JPEG / WAV PCM-16` Precomp (`v0.15`–`v0.21`):**
    - Automatically unpacks `Deflate` (`PK\x03\x04`: `.docx`, `.xlsx`, `.pptx`, `.epub`, `.jar`, `.apk`, `.zip`), `Zlib` (`78 01/5E/9C/DA`: `.pdf`, `zlib`), **multi-chunk `PNG` (`\x89PNG`)**, **Baseline `JPEG` (`SOF0`)**, and **`WAV PCM-16` (`RIFF/WAVE`)** streams with **100% bit-for-bit verified reconstruction**
    - **Universal Bit-Exact `NS-Preflate` (`v0.20`, `src/ns_deflate.rs`)**: pure-Rust RFC-1951 dissector + `DualProb` LZ77 predictor fallback for streams unsupported by `preflate-rs` (Windows WIC, `zlib-ng min_len=3`, `libdeflate`, `zopfli`, `oxipng`)
    - **Bit-Exact Lossless `NS-JPEG` (`v0.21`, `src/ns_jpeg.rs`)**: replaces Baseline `SOF0` JPEG Huffman coding with 2D-context `DualProb` arithmetic coding on quantized 8×8 DCT coefficients (with full `DRI`/`RST` & byte-stuffing preservation) — shrinks real `.jpg` photos by **−11%..−37%** (`21.jpg`: `39.5 MB → 24.85 MB`, **−14.7 MB** where `7-Zip`/`WinRAR` save `0%`!)
    - **Bijective 2D PNG Image Transform (`v0.18`)**: stitches multi-`IDAT` chunks, removes PNG scanline filters (preserving exact filter bytes), applies lossless `SubtractGreen (u8) + Planar + 2D MED` into `BWT-NS v2` (**−38%..−47%** beyond PNG / `7-Zip`!)
    - **Bijective WAV PCM-16 Audio Transform (`v0.19`)**: exact `RIFF/WAVE` chunk parsing + Stereo Mid/Side + 2nd-order `Δ²` predictor + ZigZag + `Hi/Lo` planar into `BWT-NS v2`
    - Multi-threaded candidate scanner + SWAR 8-byte/cycle **Long-Range Matcher (`LRM`)** + lock-free `AtomicUsize` **work-stealing** + pipelined background chunk writer
- **Streaming Solid Multi-File Container (`NSCA Chunked`) & Encryption:**
  - Streaming chunked solid packing & extraction (bounded RAM even on multi-GB folders/ISOs) with per-file **CRC32** verification and `< 1 ms` TOC seek
  - Optional password protection (**`Argon2id` + `ChaCha20-Poly1305`**) encrypting **both filenames and every chunk** with independent nonces
  - Browse & extract **`.nsc`, `.zip`, `.7z`, `.tar`, `.tar.gz` / `.tgz`** archives
- **Minimalist Granite Desktop GUI (Tauri v2, Lucide icons, dark/light theme)** + one-click **Test Archive (CRC32 integrity without disk extraction)** + instant archive file search + cascading Explorer context menu (`NSComp ›`) + compact WinRAR-style progress dialog + Windows Installer (`NSComp-Setup-0.22.0.exe`) + interactive `NS12` visualizer (`docs/visualizer.html`).

## Prior Art & Originality
`BWT-NS` (*Numbers–Symbols Dual-Queue Transform*) belongs to the family of forward-looking post-BWT transforms (whose earliest known precursor is **Distance Coding**, Edgar Binder 2000 / Deorowicz 2002). Unlike Distance Coding — which encodes unbounded forward distances up to the full block size — `BWT-NS` replaces large distances with a bounded 256-entry waiting room (`symbols`), derives a free mathematical lower bound (`barrier`) that prunes impossible candidates (yielding 0-bit resolutions when `eligible.len() == 1`), and ranks remaining candidates via `(pos - barrier) + ewma_gap[ch]` + Markov Order-1 `last_after[prev_ch]`.

## Benchmarks (`v0.18.0` vs `7-Zip`, `-b 32`)

Across a 20-file mixed real-world corpus (`~2.93 GB` total: JSON, PDF, DOCX, XLSX, EXE, DLL, JPG), **`NSComp v0.18.0`** beats **`7-Zip`** on **14 / 20 files** and saves **`−231.4 MB` (`−12.9%`)** in total archive size (`1 556.2 MB` vs `1 787.6 MB`), plus **−47.1%** on standalone PNG images (`icon.png`: `115.9 KB → 61.3 KB`):

| File | Raw | `7-Zip` | **`NSComp v0.18`** | vs `7-Zip` |
|---|---:|---:|---:|---:|
| `11.json` | 33.2 MB | 421 KB | **151 KB** (`NS`) | **−64.1%** *(2.8× smaller)* |
| `icon.png` *(PNG)* | 115.9 KB | ~116 KB | **61.3 KB** (`PNG-2D NS`) | **−47.1%** |
| `6.docx` *(PNG-heavy)* | 8.3 MB | 8 045 KB | **4 963 KB** (`PNG-2D NS`) | **−38.3%** *(−3.0 MB!)* |
| `14.xlsx` | 13.5 MB | 616 KB | **426 KB** (`NS`) | **−30.7%** |
| `17.exe` | 1 085 MB | 1 078 MB | **864 MB** (`LRM`) | **−19.9%** *(−220 MB)* |
| `7.json` | 66.9 MB | 9 320 KB | **7 519 KB** (`NS`, `0.899` b/B) | **−19.3%** |
| `9.json` | 37.5 MB | 2 199 KB | **1 798 KB** (`NS`) | **−18.3%** |
| `10.json` | 33.0 MB | 2 143 KB | **1 771 KB** (`NS`) | **−17.4%** |
| `16.exe` | 335.8 MB | 335.6 MB | **304.7 MB** (`LRM`) | **−9.2%** *(−31.6 MB)* |
| `19.dll` (x86-64) | 376.8 MB | 119.7 MB | **114.3 MB** (`BCJ-Planar NS` + `LZ`) | **−4.5%** *(−5.5 MB!)* |
| `13.xlsx` | 9.1 MB | 2 579 KB | **2 491 KB** (`NS+PRE`) | **−3.4%** |
| `1.pdf` | 22.4 MB | 18 571 KB | **18 104 KB** (`NS+PRE`) | **−2.5%** |
| `4.pdf` | 20.5 MB | 16 946 KB | **16 655 KB** (`NS+PRE`) | **−1.7%** |
| `3.pdf` | 30.5 MB | 28 799 KB | **28 743 KB** (`NS+PRE`) | **−0.2%** |
| `18.dll` (CUDA) | 763.3 MB | **117.6 MB** | 137.9 MB (`LZ`) | +17.3% |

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
