#!/usr/bin/env bash
# Reproducible Silesia corpus benchmark & regression guard for NSComp.
# Usage:
#   ./scripts/bench_silesia.sh [SILESIA_DIR] [NSCOMP_BIN]
# Env overrides:
#   MODES="normal ultra"
#   MAX_GROWTH_PCT=0.5
#   BASELINE_NORMAL=41596008
#   BASELINE_ULTRA=37733991

set -euo pipefail

SILESIA_DIR="${1:-/tmp/silesia/files}"
BIN="${2:-./target/release/nscomp}"
MODES="${MODES:-normal ultra}"
MAX_GROWTH_PCT="${MAX_GROWTH_PCT:-0.5}"
BASELINE_NORMAL="${BASELINE_NORMAL:-41596008}"
BASELINE_ULTRA="${BASELINE_ULTRA:-37733991}"

if [ ! -x "$BIN" ]; then
  echo "Building release CLI..."
  cargo build --release --bin nscomp
fi

if [ ! -d "$SILESIA_DIR" ] || [ "$(ls -1 "$SILESIA_DIR" | wc -l)" -lt 12 ]; then
  echo "ERROR: Silesia files not found in $SILESIA_DIR" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

for mode in $MODES; do
  total_in=0
  total_out=0
  t_enc_ms=0
  t_dec_ms=0
  echo "=== Silesia ($mode) ==="
  for f in "$SILESIA_DIR"/*; do
    [ -f "$f" ] || continue
    name="$(basename "$f")"
    arc="$TMP_DIR/${name}.${mode}.nsc"
    dec="$TMP_DIR/${name}.${mode}.dec"

    t0=$(date +%s%3N)
    "$BIN" c -m "$mode" "$f" "$arc" >/dev/null
    t1=$(date +%s%3N)
    "$BIN" d "$arc" "$dec" >/dev/null
    t2=$(date +%s%3N)

    cmp -s "$f" "$dec"
    in_sz=$(stat -c%s "$f")
    out_sz=$(stat -c%s "$arc")
    enc_ms=$((t1 - t0))
    dec_ms=$((t2 - t1))

    total_in=$((total_in + in_sz))
    total_out=$((total_out + out_sz))
    t_enc_ms=$((t_enc_ms + enc_ms))
    t_dec_ms=$((t_dec_ms + dec_ms))

    printf "  %-12s %10d -> %10d B  (enc %6.2fs, dec %6.2fs) OK\n" \
      "$name" "$in_sz" "$out_sz" \
      "$(awk "BEGIN{printf \"%.2f\", $enc_ms/1000}")" \
      "$(awk "BEGIN{printf \"%.2f\", $dec_ms/1000}")"
    rm -f "$arc" "$dec"
  done

  enc_s="$(awk "BEGIN{printf \"%.2f\", $t_enc_ms/1000}")"
  dec_s="$(awk "BEGIN{printf \"%.2f\", $t_dec_ms/1000}")"
  echo "=== TOTAL $mode: $total_out B / $total_in B (enc ${enc_s}s, dec ${dec_s}s) ==="

  baseline=0
  if [ "$mode" = "normal" ]; then baseline="$BASELINE_NORMAL"; fi
  if [ "$mode" = "ultra" ]; then baseline="$BASELINE_ULTRA"; fi
  if [ "$baseline" -gt 0 ]; then
    limit="$(awk "BEGIN{printf \"%d\", $baseline * (1.0 + $MAX_GROWTH_PCT / 100.0)}")"
    delta_pct="$(awk "BEGIN{printf \"%+.3f\", ($total_out - $baseline) * 100.0 / $baseline}")"
    echo "    Baseline: $baseline B | Delta: ${delta_pct}% | Max allowed: $limit B (+${MAX_GROWTH_PCT}%)"
    if [ "$total_out" -gt "$limit" ]; then
      echo "REGRESSION: $mode total ($total_out B) exceeded +${MAX_GROWTH_PCT}% guard ($limit B)!" >&2
      exit 1
    fi
  fi
done
