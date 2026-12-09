# BWT-NS (`Numbers + Symbols`), `NS-CM v3`, `NS-Img2D v2` & NSComp v0.36.0: Technical Specification

> **Post-BWT transform:** `BWT-NS v4` (*Numbers–Symbols Dual-Queue Transform with barrier pruning & `AdapProb`*), **A. Ksenofontov (2026)**.
> **Context Mixing:** `NS-CM v3` (24-model bit-level context mixer with 4-way tagged `MatchModelV3`, `4 × LogMix24 → LogMix4` adaptive-rate AVX2 vectorization, 3-stage SSE, built-in x64/ARM64 BCJ, and deterministic 2-stripe parallelism).
> **Stream & Container:** `NS12` (multi-engine block stream), `NS1F` (framed single-file/stdin/stdout stream), and `NSCA Chunked` (streaming solid multi-file container with `CRC32`, in-place append, split volumes `.001/.002/...`, and optional `Argon2id + ChaCha20-Poly1305` encryption).

---

## 1. Motivation & Prior Art

Classic BWT-based compressors (`bzip2`) follow the Burrows–Wheeler Transform with **Move-To-Front (`MTF`)** coding. MTF is fast and simple, but has two well-known structural weaknesses:

1. **Backward-only memory & alternation penalty:** On an alternating sequence like `abababab...`, MTF emits `1, 1, 1, 1...` instead of `0, 0, 0, 0...`.
2. **Head-of-line pollution:** A rare byte appearing inside a local BWT zone jumps to rank `0` in MTF, pushing active local bytes down until it drifts away.

**`BWT-NS`** belongs to the family of forward-looking post-BWT transforms:
- **Distance Coding** ([Edgar Binder, 2000; reviewed in Sebastian Deorowicz's Ph.D. dissertation, 2003, p. 51](https://web.archive.org/web/20230601000000/https://sun.aei.polsl.pl/~sdeor/pub/deo03.pdf#page=59)) already introduced looking forward after `BWT` and, in one variant, counting only still-unfilled positions.
- **Distance Coding with escapes** ([Travis Gagie & Giovanni Manzini, 2008](https://www.di.unipmn.it/TechnicalReports/TR-INF-2008-03-02-UNIPMN.pdf#page=12)) explored skipping expensive long distances by emitting the escaped symbol together with its preceding run length on return.

**How `BWT-NS` differs:**
- A nearby repeat claims an exact free slot in a short sliding window (`numbers`), pre-filling the future cell at 0-bit selection cost later.
- A distant repeat enters a bounded waiting room (`symbols`, up to 256 entries) together with a **free exact lower bound (`barrier`)** derived synchronously from the upper edge of `numbers`.
- At every intermediate position `pos`, symbols with `barrier >= pos` are pruned at zero bit cost (giving 0-bit resolution when `eligible.len() == 1`), and open candidates are ranked by `(pos - barrier) + ewma_gap[ch]` plus Order-2 / Order-1 Markov context (`last_after2[prev2, prev]`, `last_after[prev]`).

---

## 2. Full Compression Pipeline (`NS12` / `NS1F` + `NSCA Chunked`)

```text
Input Files / Folders (or stdin/stdout via NS1F)
   │
   ▼  1. NSCA Solid Grouping — ext_tier + canonical group/base_name + MinHash-32 NN
   │     (protected library families, opaque media/archives last), 1.5–2.25 GiB solid chunks,
   │     per-file CRC32, in-place append (`nscomp u`), optional split volumes (`-v MB` -> .001/.002/...)
   │
   ▼  2. Reversible Precomp (Auto / Ultra, 100% bit-exact verified)
   │     ├─ Deflate / Zlib / GZIP (preflate-rs + universal NS-Preflate fallback)
   │     ├─ Multi-chunk PNG (IDAT stitch + SubtractGreen/Planar/2D MED/Palette-2D)
   │     ├─ Baseline SOF0 & Progressive SOF2 JPEG (NS-JPEG 2D DCT arithmetic coding)
   │     └─ WAV PCM-16/24 (Mid/Side + Δ² + planar), MP3, BMP 24/32
   │
   ▼  3. Global x86-64 BCJ Filter (multi-block x64 PE, stream_flags |= 8)
   │     Normalizes E8/E9, 0F 80..8F Jcc, 48/4C 8D RIP-LEA, FF 15/25 BEFORE LRM
   │
   ▼  4. Long-Range Matcher (LRM, 4-way FIFO, 32 MiB table, stream_flags |= 1)
   │     ├─ Exact matches >= 128 B with 4-byte phase preservation & LZ-DP compressed meta (stream_flags |= 4)
   │     └─ Optional XOR-bridging for near-duplicate spans (dist >= bs/2, stream_flags |= 16),
   │        verified against exact LRM by finished stream size
   │
   ▼  5. Content-Aware Chunking & Parallel Block Encoding (work-stealing AtomicUsize)
   │     ├─ PureNoise           → mode 0  (RAW passthrough)
   │     ├─ Quantized LLM       → mode 9  (NS-GGUF: Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS, 3-point phase verified)
   │     ├─ 16-bit Images       → mode 16 (NS-Img2D: auto LE/BE + width 64..=4096 + MED/AVG/W + ZigZag + Planar → BWT-NS)
   │     ├─ Binaries / Dumps    → mode 4  (BT4 LZ-DualProb GetOptimum: 512 B DP window, head8, rep0..3, Q20 LogMix2 + SSE)
   │     ├─ Executable Code     → mode 5  (x86-64 BCJ-Planar) / mode 6 (ARM64 BCJ-Planar)
   │     ├─ Text / XML / Code   → mode 12 (NS-Text v2: ASCII_V2 / CYRILLIC_V2 / European → BWT-NS v4 or NS-CM v2)
   │     ├─ General BWT         → mode 13 (BWT-NS v4 1-Way) / mode 14 (BWT-NS v4 Multi-Ray)
   │     │                        with optional Pre-BWT LZP(12), Float32-Planar, Delta16-Planar, or Byte-Shuffle (2/4/8/16)
   │     └─ Ultra Context Mix   → mode 15 (NS-CM v2: 16 models, AVX2 LogMix16, BCJ x64/ARM64, 2-stripe >= 8 MiB)
   │
   ▼  6. Shared 64-bit Adaptive Binary Range Coder (`DualProb` / `AdapProb` / `StateMap` + `Q20 LogMix` + `SSE`)
   │
   ▼  7. Optional AEAD Encryption (`Argon2id` + `ChaCha20-Poly1305`) — per-chunk nonces + encrypted TOC
         (fresh random `(salt, nonce_base)` rotated automatically on encrypted `nscomp u` append)
```

---

## 3. How `BWT-NS v4` Works Step by Step

Given a BWT output block `bwt[0..n]` (computed with parallel 2-byte-bucketed `SA-IS` and decoded with 16-segment parallel inverse BWT `bwt_decode_anchors`):

### Step 3.1. BWT Run-Collapsing (RLE)
Adjacent identical bytes are collapsed into:
- `run_chars[0..m]` where **`run_chars[i] != run_chars[i + 1]`** for all `i`,
- `run_extra[0..m]` (`run_len - 1 >= 0`), encoded inline using bijective `RUNA` (digit 1) / `RUNB` (digit 2) conditioned on character class, `prev_run_b`, and per-char run history.

### Step 3.2. 32-Byte Alphabet Bitmask
A 256-bit (32-byte) bitmask records which bytes exist in the block. All present bytes start in `symbols` with `barrier = -1` (eligible from `pos = 0`), requiring no separate first-occurrence table.

### Step 3.3. Dual Queues: `numbers` (Near Window) + `symbols` (Wait Room with `barrier`)
We maintain:
- `fixed[0..m]`: array of already-predicted positions (`-1` = empty).
- `numbers`: sorted sliding window of the next free positions with adaptive capacity **`NUM_CAP`**:
  - `0` for `Pre-LZP` / XML-like streams (all repeats go via `symbols` + `barrier`),
  - `2` for natural text / JSON,
  - `3` for byte-shuffled streams,
  - `5` for `BCJ-Planar` binary substreams or large `NS-Text v2` blocks (sample-gated).
- **`pos + 1` exclusion:** Because `run_chars[pos] != run_chars[pos + 1]`, slot `pos + 1` can *never* equal `next_pos`. Both encoder and decoder skip `pos + 1` when indexing `numbers`.
- `symbols`: stack SOA table (`SymTable`) of `(byte, barrier)` pairs with `O(1)` unseen skip.

At each position `pos` in `0..m`:
1. **Resolve `ch = run_chars[pos]`:**
   - If `fixed[pos] >= 0`: `ch` was already predicted earlier (**0 bits**).
   - If `fixed[pos] < 0`: remove `pos` from `numbers`, collect all `eligible` entries in `symbols` with `barrier < pos` (entries with `barrier >= pos` are impossible and pruned for free).
   - **Priority ranking:** Both encoder and decoder track `ewma_gap[ch] = (ewma_gap[ch] * 3 + gap) / 4`, plus Order-1 `last_after[prev_ch]` and Order-2 `last_after2[prev2_ch, prev_ch]`. Base score is `(pos - barrier) + ewma_gap[ch]`, scaled down on Order-2 / Order-1 hits.
   - If `eligible.len() == 1`: emit **0 bits**. Otherwise encode `rank == 0` via Order-3 + expanded Order-2 + `(prev, top)` **`LogMix6 + 64-ctx SSE`**, and `rank > 0` via contextual `rank1_top` / `rank_oct_prev` / `rank_bits_cls` using branchless 2-shift **`AdapProb`** (`mode = 13/14`).
2. **Emit run length & next-position op:**
   - If `run_extra[pos] > 0`, emit `RUNA` / `RUNB` decisions.
   - Emit `next_op`:
     - If `next_pos` is in valid `numbers[0..=NUM_CAP]`: emit `NUM(k)`, pre-fill `fixed[next_pos] = ch`, remove `next_pos` from `numbers`.
     - Else if `next_pos` exists: emit `SYM`, push `(ch, last_checked_slot)` into `symbols`.
     - Else: emit `END` (retire `ch` permanently).

### Step 3.4. Adaptive Multi-Ray `BWT-NS v4` (`mode = 14`)
When a single large block (`>= 1–2 MiB`) has idle CPU cores available, the BWT output is split into 2 or 4 inward-alternating rays sharing one 32-byte alphabet mask, encoded and decoded in parallel for 1.7×–3.0× faster single-file throughput.

---

## 4. `NS-CM v3` Bit-Level Context Mixing (`mode = 15`, `Ultra` Preset)

In `Ultra` mode, `NS-CM v3` (backward-compatible with `v0.35.0` `NS-CM v1`) competes against `BWT-NS v4`, `NS-Text v2`, and `LZ-DualProb` via a 2-slice (`1/3`, `2/3`) probe:
- **24 Orthogonal Models:**
  - `Order-0..6`, `Order-8` (or `Record-Delta`), `Order-10` (or `Record-Row3 (pos - 3*L)`)
  - `Sparse (p1, p3)`, `Sparse (p2, p4)`, `Sparse (p1, p2, p4)`, `Sparse (p1, p4) + pos & 3`
  - `Word-1`, `Word-2`, `Word-3` (or `Record-Delta2`), `Word-Skip` (or causal 2D Record `(W, N, NE)`)
  - `Case-Insensitive Order-4` (or `Record-NW`)
  - `XML/SGML Tag Hash` (or 32-bit phase context on binaries)
  - `Line-column / XML-tag` (or fixed record column `pos % L` with UTF-8-safe harmonic-reduced `detect_record_len_v2`, `L = 4..=255, 256, 512, 1024`)
  - `ICM-2` and `ICM-3` (Order-2 / Order-3 Indirect Context Models)
  - `MatchModelV3` (2-way `head4`, 4-way `head6`/`head8`, 2-way `head12` with 8-bit tags eliminating ~99.6% false buffer lookups, backward extension up to 48 B, short-match upgrade) + `Match-Byte` / Class-Bigram context
- **2-Layer Q20 Adaptive-Rate Logistic Mixer & 3-Stage SSE:**
  - `4 × LogMix24 → LogMix4` (including record-column-indexed `mix_d` when `record_len > 0`) with decaying learning rate (`shift = 7 → 8 → 9 → 10`) and bit-exact **AVX2 SIMD** (`3 × __m256i`, exact scalar fallback elsewhere) + batched `_mm_prefetch` across all 18 `NibbleContextMap` buckets and `MatchModelV3`
  - 3-stage Secondary Symbol Estimation (`SSE`: `1024 + 4096 + 1024` states, including match-length-conditioned `sse3`)
- **Built-in Reversible Prefilters & Composed Pipelines:**
  - `CM_PREF_X64` / `CM_PREF_ARM64` directly inside `mode = 15` (sample-selected against `CM_PREF_NONE`)
  - `NS-Text v2 → NS-CM v3` (`mode = 12` wrapping `mode = 15` with `allow_record = false`) for natural prose, Russian/Cyrillic UTF-8, and XML
- **Deterministic 2-Stripe Parallelism (`CM_V2_STRIPED = 0x20`):**
  - Blocks `>= 8 MiB` are deterministically split into 2 record-aligned stripes (`[0..mid]`, `[mid..n]`), encoded and decoded in parallel across 2 threads.
  - Because the split depends only on block length and `record_len` (never on CPU core count), compressed output is **100% bit-for-bit identical on 1, 2, or N cores**.

---

## 5. Specialized Prefilters & Block Codecs

- **`NS-Text v2` (`mode = 12`):** bijective dynamic word prefilter supporting:
  - `MODE_ASCII (0)` & `MODE_ASCII_V2 (2)` (`64 Tier-1 + 7 560 Tier-2 + up to 31 752 Tier-3`, isolated from `0x00..=0x7F`),
  - `MODE_CYRILLIC (1)` & `MODE_CYRILLIC_V2 (3)` (`24 Tier-1 + 4 284 Tier-2 + up to 31 752 Tier-3` + Cyrillic `CAP_BYTE` TitleCase).
- **`NS-Img2D v2` (`mode = 16`, backward-compatible with v1):** auto-detects 16-bit LE/BE imagery, optional 1-byte odd-header `phase_shift`, and row width (`64..=4096` via narrow `±6` and wide `±24` SAD dip ratios). Selects on 3 slices between `v2` direct 2D-context Range Coder (`ADAP` 7-subpredictor Gauss–Markov weighted predictor `W/N/AVG/Planar/MED/SmoothGrad/AVG4` + bias correction, `AVG`, `MED`, `W`, 24-bin 2D EMA noise-energy estimator, 5-bit hybrid magnitude tree + adaptive mantissa) and `v1` `Planar → BWT-NS` fallback.
- **`NS-GGUF` (`mode = 9`):** self-detecting 3-point phase-verified block codec for quantized LLM weights across all multi-GB chunks without requiring a `"GGUF"` header:
  - `Q4_K` (144 B), `Q5_K` (176 B), `Q6_K` (210 B), `Q8_0` (34 B, sign+magnitude), `IQ4_XS` (136 B).
- **Entropy Coding:** shared 64-bit adaptive binary Range Coder with `DualProb16`, `AdapProb` (count-adaptive 2-shift), `StateMap`, `Q20 LogMix`, and 17-point `SSE` (`0` bytes of frequency tables in file).

---

## 6. Binary Format Summary

### `NS12` Compressed Stream
| Field | Size | Description |
|---|---|---|
| `magic` | 4 B | `"NS12"` (legacy `"NS11"` supported by decoder) |
| `orig_len` | 8 B (`u64` LE) | Original uncompressed stream length |
| `stream_flags` | 1 B | Bit `1` = LRM, Bit `2` = Precomp, Bit `4` = compressed LRM meta, Bit `8` = global x64 BCJ, Bit `16` = LRM XOR patches |
| *(if bit 2)* `precomp_hdr` | varint + bytes | Precomp metadata length, metadata bytes, expanded length |
| *(if bit 1)* `lrm_hdr` | varint + bytes | LRM metadata (raw or LZ-DP compressed), optional XOR patch stream (if bit 16), literals length |
| `blocks[]` | repeated | `[bn: u32 LE][comp_len: u32 LE][mode: u8][payload: comp_len B]` |

Block modes:
- `0` = RAW, `2` = LZP, `4` = BT4 LZ-DualProb (`GetOptimum`), `5` = x86-64 BCJ-Planar, `6` = ARM64 BCJ-Planar,
- `7` / `8` = BWT-NS v3.1 (1-Way / Multi-Ray), `10` / `11` = BWT-NS v3.2, `13` / `14` = BWT-NS v4 (1-Way / Multi-Ray),
- `9` = NS-GGUF (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS`), `12` = NS-Text v2 (`→ BWT-NS` or `→ NS-CM v2/v3`),
- `15` = NS-CM v1/v2/v3 (single or 2-stripe), `16` = NS-Img2D v1/v2.

### `NS1F` Framed Single-File / Pipe Stream
- Used automatically by `nscomp c`/`d` for `stdin`/`stdout` (`-`) and single files `> 256 MiB` to keep RAM bounded:
  - Header: `"NS1F"` (4 B)
  - Repeated frames: `[frame_len: u64 LE][NS12 frame bytes]` (when `frame_len > 0`)
  - Terminator: `0u64` (8 B)

### `NSCA` Multi-File Container (`Chunked`)
- Header: `"NSCA"` (4 B) + `flags` (1 B: `FLAG_CHUNKED (2) | FLAG_ENCRYPTED (1) | FLAG_RECOVERY (4)`) + optional `salt`/`nonce_base` (28 B) + `toc_offset` (`u64` LE) + `chunk_count` (`u32` LE).
- Chunks: sequence of `[chunk_len: u32 LE][NS12 payload (or ChaCha20-Poly1305 ciphertext)]` enabling `< 1 ms` selective seek extraction.
- Footer TOC: compressed (and optionally encrypted with nonce `u64::MAX`) entry table storing `path`, `is_dir`, `size`, `mtime`, `crc32`, and `(chunk_idx, chunk_offset)`.
- **Recovery Record (`-rr [1..10]`, `NSRR` trailer, `nscomp r`):** systematic **Cauchy Reed–Solomon over `GF(2^8)`** (`0x11D`, interleaved groups of up to `S <= 64` stripes, `m = ceil(223 * rr_pct / 100).clamp(2, 32)` parity sectors per stripe, 256/1024/4096 B sectors, duplicated 48 B `NSRR` headers + duplicated per-sector CRC32 erasure tables + full-archive CRC32 verification). Repairs bit flips, bad sectors, and contiguous burst damage (up to `m` sectors per stripe, i.e. `S × m` consecutive sectors per group) across the NSCA header, chunks, and TOC — including encrypted archives without requiring the password and split `.001/.002/...` volumes in-place — while keeping RAM bounded (`<= 10 MiB`). If only the `NSRR` tail is damaged, `l`/`x`/`t` remain readable while `nscomp r` repairs the metadata.
- **Crash-Safe Append (`nscomp u`):** unencrypted archives write a durable `NSCJ` Write-Ahead Rollback Journal (`<archive>.nscomp-journal`, storing old header + old tail with CRC32 + `sync_all`) before appending in-place at `old_toc_offset` (`O(new data)`); if killed by `SIGKILL`/power loss at any point, `nscomp r` rolls back the archive bit-for-bit. Passing `--safe` uses atomic temp-file replacement without in-place writes. Encrypted archives atomically re-encrypt existing compressed chunks under a fresh random `(salt, nonce_base)` without recompression (`O(total archive size)` I/O + ChaCha20) so nonces are never reused. Existing `NSRR` Recovery Records are automatically regenerated after append.
- **Multi-Volume Split (`-v MB`):** byte-level split into `<out>.001`, `<out>.002`, ..., `<out>.999`, transparently readable with full random `Seek` across volumes by `l`, `t`, `x`, and in-place `r` (when `-rr` is present).
- Integrity & safety: strict trailing-byte rejection, RangeDecoder EOF overrun protection, varint overflow rejection, path-traversal protection, and atomic transactional extraction with rollback.

### Encryption Security Model (`NSCA` `-p`)
- **KDF:** `Argon2id v0x13` (`m = 16 MiB`, `t = 2`, `p = 1`, 256-bit key) with a fresh 16-byte CSPRNG `salt` (`getrandom`) per archive (and regenerated on encrypted `nscomp u`). Note: `16 MiB / t=2` balances interactive desktop UX (~30 ms) with GPU/ASIC resistance; it is intentionally fixed for backward compatibility with `v0.35–v0.37` archives.
- **AEAD:** `ChaCha20-Poly1305` (128-bit Poly1305 authentication tag) with a fresh 12-byte random `nonce_base`; chunk `i` uses `derive_chunk_nonce(nonce_base, i)` and the TOC uses `derive_chunk_nonce(nonce_base, u64::MAX)`, preventing nonce reuse across chunks and across `nscomp u` appends.
- **What is encrypted (confidential & authenticated):** every compressed data chunk AND the entire Table of Contents (file names, directory structure, uncompressed file sizes, timestamps, per-file CRC32s, and chunk offsets).
- **What remains in cleartext (container framing):** 4-byte `"NSCA"` magic, 1-byte flags, 16-byte `salt`, 12-byte `nonce_base`, `toc_offset`, `chunk_count`, encrypted chunk length prefixes (`[chunk_len: u32 LE]`, required for `< 1 ms` seek without decrypting unrelated chunks), and optional `NSRR` Recovery Record metadata/parity.
- **Recovery Record (`-rr`) privacy:** `NSRR` parity sectors and per-sector CRC32 erasure tables are computed strictly over the **ciphertext** bytes of the container, never over plaintext. Consequently, `nscomp r` repairs damaged encrypted archives without requiring the password and without leaking plaintext content or structure.
