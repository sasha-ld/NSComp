# BWT-NS (`Numbers + Symbols`): Algorithm Specification & Architecture

> **Core post-BWT transform:** `BWT-NS v2` (*Numbers–Symbols Dual-Queue Transform*), proposed by **A. Ksenofontov (2026)**.
> **Container & Codec:** `NS12` (block stream, backward-compatible with `NS11`) + `NSCA Chunked` (streaming solid multi-file container with CRC32 & ChaCha20-Poly1305 encryption).

---

## 1. Motivation: Why Replace Move-To-Front (MTF)?

For 30 years, BWT-based compressors (most famously `bzip2`) have paired the Burrows–Wheeler Transform with **Move-To-Front (MTF)** coding. MTF is simple and effective, but it has two structural weaknesses:

1. **Backward-only memory & alternation penalty:** On an alternating sequence like `abababab...`, MTF emits `1, 1, 1, 1...` instead of `0, 0, 0, 0...`.
2. **Head-of-line pollution:** A single rare byte appearing inside a local BWT zone jumps straight to rank `0` in MTF, pushing active local bytes down until the rare byte drifts back out.

**`BWT-NS` (`numbers + symbols`)** flips the problem around: instead of asking *"how long ago did I see this byte?"*, it **looks forward** and predicts the exact future slot of the byte's next occurrence.

---

## 2. Full Compression Pipeline (`NS12` + `NSCA Chunked`)

```
Input Files / Folders
   │
   ▼  1. Streaming Solid Container (NSCA Chunked) — case-insensitive extension sort
   │     (incompressible media/archives last), streaming 128 MB solid chunks, CRC32 per file
   │
   ▼  2. Whole-File Long-Range Matcher (LRM) — content-defined anchors (v & 0x3F == 0)
   │     deduplicates exact repeats >= 128 B across block boundaries
   │
   ▼  3. Parallel Block Split (1..32 MB × CPU cores via std::thread::scope)
   │
   ▼  4. Noise Classifier (8 × 4 KB slices: Order-0 + Order-1 delta entropy + repeat anchor)
   │     ├─ PureNoise      → RAW (GB/s passthrough)
   │     ├─ MixedTailNoise → LZP-4 vs RAW (skips BWT on already-compressed installers)
   │     └─ Normal         → Prefilters + BWT-NS v2 vs LZP-4 vs RAW
   │
   ▼  5. Reversible Prefilters (1-byte flags)
   │     ├─ Extended bijective x86-64 filter (E8/E9 + 0F 80..8F Jcc + 48/4C 8D RIP-LEA + FF 15/25)
   │     └─ Pre-BWT LZP(min_match = 12) with rarest byte as escape (libbsc-style, 95% threshold)
   │
   ▼  6. Linear O(n) SA-IS BWT (+ 32-bit LF-mapping inverse)
   │
   ▼  7. BWT-NS v2 (NUM_CAP = 5 + barrier + ewma_gap + Markov Order-1 last_after[prev_ch])
   │
   ▼  8. 64-bit Adaptive Binary Range Coder (DualProb: >> 4 fast + >> 7 slow, ~728 B in L1)
   │
   ▼  9. Optional AEAD Encryption (Argon2id + ChaCha20-Poly1305) — per-chunk nonces + encrypted TOC
```

---

## 3. How `BWT-NS` Works Step by Step

Given a BWT output block `bwt[0..n]`:

### Step 3.1. BWT Run-Collapsing (RLE)
Adjacent identical bytes are collapsed into:
- `run_chars[0..m]` where **`run_chars[i] != run_chars[i + 1]`** for all `i`,
- `run_extra[0..m]` (`run_len - 1 >= 0`), encoded inline using bijective `RUNA` (digit 1) / `RUNB` (digit 2).

### Step 3.2. 32-Byte Alphabet Bitmask
A 256-bit (32-byte) bitmask records which bytes exist in the block. All present bytes are placed into `symbols` with `barrier = -1` (eligible from `pos = 0`), eliminating any separate first-occurrence table.

### Step 3.3. Dual Queues: `numbers` (Near Window) + `symbols` (Wait Room with `barrier`)
We maintain:
- `fixed[0..m]`: array of already-predicted positions (`-1` = empty).
- `numbers`: sorted sliding window of the next free positions (`NUM_CAP = 3`, i.e., **4 valid slots `0..3`**).
- **`pos + 1` exclusion:** Because `run_chars[pos] != run_chars[pos + 1]`, slot `pos + 1` can *never* equal `next_pos`. Both encoder and decoder skip `pos + 1` when indexing `numbers`, shifting all indices down by 1.
- `symbols`: list of `(byte, barrier)` pairs for bytes whose `next_pos` fell beyond `numbers`.

At each position `pos` in `0..m`:
1. **Resolve `ch = run_chars[pos]`:**
   - If `fixed[pos] >= 0`: `ch` was already predicted earlier (**0 bits!**).
   - If `fixed[pos] < 0`: remove `pos` from `numbers`, collect all `eligible` entries in `symbols` with `barrier < pos` (entries with `barrier >= pos` are mathematically impossible and pruned for free!).
   - **Zero-header `Bar + ewma_gap` ranking:** Both encoder and decoder track each byte's exponentially weighted moving average gap `ewma_gap[ch] = (ewma_gap[ch] * 3 + gap) / 4`. Candidates are ranked by `((pos - barrier) + ewma_gap[ch], lifo_order)` in **O(k)** time using packed `u64` keys (no sorting in encoder; register fast-path for `rank <= 3` in decoder).
   - If `eligible.len() == 1`: emit **0 bits**! Otherwise encode `rank` into 16 log-buckets (`0..7` exact, `8..15` + raw extra bits).
2. **Emit run length & next-position op:**
   - If `run_extra[pos] > 0`, emit bijective `RUNA/RUNB` tokens inline into `op_tokens`.
   - Emit `next_op` (`8`-symbol alphabet total: `RUNA`, `RUNB`, `TOK_SYM`, `TOK_END`, `NUM(0..3)`):
     - If `next_pos` is in valid `numbers[0..=3]`: emit `NUM(k)`, pre-fill `fixed[next_pos] = ch`, remove from `numbers`.
     - Else if `next_pos` exists: emit `TOK_SYM`, push `(ch, last_checked_slot)` into `symbols`.
     - Else: emit `TOK_END`.

---

## 4. Entropy Coding (`rANS-14`)

- **14-bit precision** (`M = 16 384`, `RANS_L = 1 << 23`) with largest-remainder frequency normalization and omitted last non-zero frequency (`M - sum_prev`).
- **Segmented adaptation:** Streams are split into `65 536` (Order-0) or `131 072` (contextual) token segments so each BWT zone gets its own probability model.
- **Contextual models (decoded on the fly via `RansCtxSegDecoder`):**
  - `sym_tokens` (16 symbols): **6 contexts** conditioned on `eligible.len()` (`<=2`, `3..4`, `5..8`, `9..16`, `17..32`, `>=33`).
  - `op_tokens` (8 symbols): **9 contexts** conditioned on `(prev_op_class, from_sym)`.

---

## 5. Security & Integrity (`NSCA` Container)

- **Per-file CRC32:** Stored in the TOC and verified on every extracted file.
- **Path traversal protection:** Rejects `..`, root paths, and drive prefixes on extraction.
- **Optional Password Encryption (`ChaCha20-Poly1305` + `Argon2id`):**
  - Random 16-byte salt + two independent 12-byte nonces (one for TOC, one for solid payload).
  - Encrypts **both filenames (TOC) and file contents** — without the password, neither file listing nor extraction is possible, and any tampering fails AEAD authentication.

---

## 6. Binary Format Summary

### `NSCA` Multi-File Container
| Offset / Field | Size | Description |
|---|---|---|
| `magic` | 4 B | `"NSCA"` |
| `flags` | 1 B | `0` = plain, `1` = encrypted (Argon2id + ChaCha20-Poly1305) |
| *(if encrypted)* `salt`, `nonce_toc`, `nonce_data` | 40 B | 16 B salt + 12 B TOC nonce + 12 B payload nonce |
| `toc_len` | 4 B (`u32` LE) | Byte length of compressed (and optionally encrypted) TOC |
| `toc_bytes` | `toc_len` B | `NS11`-compressed TOC (`count`, then `path, is_dir, size, mtime, crc32`) |
| `payload` | remainder | `NS11`-compressed (and optionally encrypted) solid file data |

### `NS11` Compressed Stream
| Field | Size | Description |
|---|---|---|
| `magic` | 4 B | `"NS11"` |
| `orig_len` | 8 B (`u64` LE) | Original uncompressed length |
| `lrm_flag` | 1 B | `0` = no LRM, `1` = LRM enabled (`meta_len`, `meta`, `lits_len`) |
| **Blocks** (repeated) | `9 + comp_len` B | `block_n (u32 LE)` + `comp_len (u32 LE)` + `mode (0=RAW, 1=BWT-NS, 2=LZP-4)` + `payload` |

### `NS12` Stream Flags and LRM

The stream starts with `"NS12"`, an eight-byte little-endian original length, and one flags byte.

| Mask | Meaning |
|---|---|
| `0x01` | LRM |
| `0x02` | Precomp |
| `0x04` | LZ-DualProb-compressed LRM metadata |
| `0x08` | Global x64 BCJ |
| `0x10` | LRM XOR patches |

With Precomp, the prefix carries its metadata length, metadata bytes, and expanded length. With LRM, it then carries the encoded metadata length, the decoded length if `0x04` is set, and the metadata bytes. If `0x10` is set, the metadata is followed by the encoded XOR length, decoded XOR length (zero for raw patches), and XOR bytes. Finally, the LRM prefix gives the literal count before the block stream. All lengths in this prefix are unsigned varints. Masks `0x04` and `0x10` require `0x01`.

The LRM metadata starts with a record count followed by triples of unsigned varints. A nonzero distance copies the specified literal count, then reproduces a match of `128 + length_delta` bytes. A zero distance reuses the most recent nonzero distance, applies 1–16 patch bytes as XOR differences, then copies `16 + length_delta` unchanged bytes from that distance. When the encoder finds XOR patches, it compares finished streams with and without XOR. The baseline uses exact LRM when the exact pass meets its savings threshold.
