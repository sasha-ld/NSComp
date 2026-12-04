# BWT-NS (`Numbers + Symbols`) & NSComp v0.30.0: Technical Specification

> **Post-BWT transform:** `BWT-NS v3.1` (*Numbers–Symbols Dual-Queue Transform with barrier pruning*), **A. Ksenofontov (2026)**.
> **Stream & Container:** `NS12` (multi-engine block stream) + `NSCA Chunked` (streaming solid multi-file container with `CRC32` and optional `Argon2id + ChaCha20-Poly1305` encryption).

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

## 2. Full Compression Pipeline (`NS12` + `NSCA Chunked`)

```text
Input Files / Folders
   │
   ▼  1. NSCA Solid Grouping — ext_tier + canonical group/base_name + MinHash-32 NN
   │     (protected library families, opaque media/archives last), 1.5–2.25 GiB solid chunks, per-file CRC32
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
   │     ├─ PureNoise           → mode 0 (RAW passthrough)
   │     ├─ Quantized LLM       → mode 9 (NS-GGUF Q4_K / Q6_K, 3-point phase verified)
   │     ├─ Binaries / Dumps    → mode 4 (LZ-DualProb GetOptimum: 512 B DP window, head8, rep0..3, Q20 LogMix2 + SSE)
   │     ├─ Executable Code     → mode 5 (x86-64 BCJ-Planar) / mode 6 (ARM64 BCJ-Planar)
   │     └─ Text / JSON / XML   → mode 7 (BWT-NS v3.1 1-Way) / mode 8 (Adaptive Multi-Ray 2/4 rays)
   │        with optional Pre-BWT LZP(12), Float32-Planar, or Byte-Shuffle (2/4/8/16)
   │
   ▼  6. Shared 64-bit Adaptive Binary Range Coder (DualProb + Q20 LogMix + 17-pt SSE)
   │
   ▼  7. Optional AEAD Encryption (Argon2id + ChaCha20-Poly1305) — per-chunk nonces + encrypted TOC
```

---

## 3. How `BWT-NS v3.1` Works Step by Step

Given a BWT output block `bwt[0..n]`:

### Step 3.1. BWT Run-Collapsing (RLE)
Adjacent identical bytes are collapsed into:
- `run_chars[0..m]` where **`run_chars[i] != run_chars[i + 1]`** for all `i`,
- `run_extra[0..m]` (`run_len - 1 >= 0`), encoded inline using bijective `RUNA` (digit 1) / `RUNB` (digit 2) conditioned on character class and run history.

### Step 3.2. 32-Byte Alphabet Bitmask
A 256-bit (32-byte) bitmask records which bytes exist in the block. All present bytes start in `symbols` with `barrier = -1` (eligible from `pos = 0`), requiring no separate first-occurrence table.

### Step 3.3. Dual Queues: `numbers` (Near Window) + `symbols` (Wait Room with `barrier`)
We maintain:
- `fixed[0..m]`: array of already-predicted positions (`-1` = empty).
- `numbers`: sorted sliding window of the next free positions with adaptive capacity **`NUM_CAP`**:
  - `0` for `Pre-LZP` / XML-like streams (all repeats go via `symbols` + `barrier`),
  - `2` for natural text / JSON,
  - `3` for byte-shuffled streams,
  - `5` for `BCJ-Planar` binary substreams.
- **`pos + 1` exclusion:** Because `run_chars[pos] != run_chars[pos + 1]`, slot `pos + 1` can *never* equal `next_pos`. Both encoder and decoder skip `pos + 1` when indexing `numbers`.
- `symbols`: list of `(byte, barrier)` pairs for bytes whose `next_pos` fell beyond `numbers`.

At each position `pos` in `0..m`:
1. **Resolve `ch = run_chars[pos]`:**
   - If `fixed[pos] >= 0`: `ch` was already predicted earlier (**0 bits**).
   - If `fixed[pos] < 0`: remove `pos` from `numbers`, collect all `eligible` entries in `symbols` with `barrier < pos` (entries with `barrier >= pos` are impossible and pruned for free).
   - **Priority ranking:** Both encoder and decoder track `ewma_gap[ch] = (ewma_gap[ch] * 3 + gap) / 4`, plus Order-1 `last_after[prev_ch]` and Order-2 `last_after2[prev2_ch, prev_ch]`. Base score is `(pos - barrier) + ewma_gap[ch]`, scaled down on Order-2 / Order-1 hits.
   - If `eligible.len() == 1`: emit **0 bits**. Otherwise encode `rank` via an adaptive binary tree (`rank_bits[oct][node]`) conditioned on `eligible.len()` and rank history.
2. **Emit run length & next-position op:**
   - If `run_extra[pos] > 0`, emit `RUNA` / `RUNB` decisions.
   - Emit `next_op`:
     - If `next_pos` is in valid `numbers[0..=NUM_CAP]`: emit `NUM(k)`, pre-fill `fixed[next_pos] = ch`, remove `next_pos` from `numbers`.
     - Else if `next_pos` exists: emit `SYM`, push `(ch, last_checked_slot)` into `symbols`.
     - Else: emit `END` (retire `ch` permanently).

### Step 3.4. Adaptive Multi-Ray `BWT-NS v3.1` (`mode = 8`)
When a single large block (`>= 1–2 MiB`) has idle CPU cores available, the BWT output is split into 2 or 4 inward-alternating rays sharing one 32-byte alphabet mask, encoded and decoded in parallel for 1.7×–3.0× faster single-file throughput.

---

## 4. Entropy Coding (`DualProb` Range Coder + `Q20 LogMix` + `SSE`)

All modern block coders (`BWT-NS v3.1`, `LZ-DualProb`, `NS-JPEG`, `NS-GGUF`) share a 64-bit adaptive binary Range Coder with **zero frequency-table overhead**:
- **Dual-rate probability trackers (`DualProb`):** each bit context maintains a fast (`>> 4`) and slow (`>> 7`) probability estimate blended together for both quick local adaptation and long-term stability.
- **Logistic probability mixing (`Q20 LogMix2/3/4`):** combines 2 to 4 context predictions in log-odds (`stretch`/`squash`) space with online gradient weight updates.
- **17-point Secondary Symbol Estimation (`SSE`):** non-linear probability calibration table indexed by quantized mixed logit and local context.

---

## 5. Binary Format Summary

### `NS12` Compressed Stream
| Field | Size | Description |
|---|---|---|
| `magic` | 4 B | `"NS12"` |
| `orig_len` | 8 B (`u64` LE) | Original uncompressed stream length |
| `stream_flags` | 1 B | Bit `1` = LRM, Bit `2` = Precomp, Bit `4` = compressed LRM meta, Bit `8` = global x64 BCJ, Bit `16` = LRM XOR patches |
| *(if bit 2)* `precomp_hdr` | varint + bytes | Precomp metadata length, metadata bytes, expanded length |
| *(if bit 1)* `lrm_hdr` | varint + bytes | LRM metadata (raw or LZ-DP compressed), optional XOR patch stream (if bit 16), literals length |
| `blocks[]` | repeated | `[bn: u32 LE][comp_len: u32 LE][mode: u8][payload: comp_len B]` |

Block modes: `0` = RAW, `2` = LZP, `4` = LZ-DualProb, `5` = x86-64 BCJ-Planar, `6` = ARM64 BCJ-Planar, `7` = BWT-NS v3.1 (1-Way), `8` = BWT-NS v3.1 (Multi-Ray), `9` = NS-GGUF (`Q4_K`/`Q6_K`).

### `NSCA` Multi-File Container (`Chunked`)
- Header: `"NSCA"` (4 B) + `flags` (1 B: `FLAG_CHUNKED | FLAG_ENCRYPTED`) + optional `salt`/`nonce_base` (28 B) + `toc_offset` (`u64` LE) + `chunk_count` (`u32` LE).
- Chunks: sequence of `[chunk_len: u32 LE][NS12 payload (or ChaCha20-Poly1305 ciphertext)]` enabling `< 1 ms` selective seek extraction.
- Footer TOC: compressed (and optionally encrypted) entry table storing `path`, `is_dir`, `size`, `mtime`, `crc32`, and `(chunk_idx, chunk_offset)`.
- Integrity & safety: strict trailing-byte rejection on `NS12` and `NSCA`, varint overflow rejection, path-traversal protection, and atomic transactional extraction with rollback on write/lock failure.
