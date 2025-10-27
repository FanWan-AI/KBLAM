#!/usr/bin/env bash
# Summarize per-shard and total counts for a synthetic generation run.
# Usage:
#   bash scripts/summarize_synthetic_run.sh            # use latest run
#   bash scripts/summarize_synthetic_run.sh <RUN_ID>   # use specific run id
set -o pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

RUN_ID="${1:-}"
# Resolve RUN_ID: arg > latest symlink > newest folder
if [[ -z "$RUN_ID" ]]; then
  if [[ -e logs/dataset_generation_logs/latest ]]; then
    RUN_ID="$(basename "$(readlink -f logs/dataset_generation_logs/latest)")"
  else
    newest_dir="$(ls -1dt logs/dataset_generation_logs/*/ 2>/dev/null | head -n1)"
    if [[ -n "$newest_dir" ]]; then
      RUN_ID="$(basename "$newest_dir")"
    fi
  fi
fi

if [[ -z "$RUN_ID" ]]; then
  echo "[Error] Cannot determine RUN_ID. Pass it explicitly or ensure logs/dataset_generation_logs/latest exists." >&2
  exit 2
fi

SHARDS_DIR="datasets/synthetic_data/${RUN_ID}/shards"
if [[ ! -d "$SHARDS_DIR" ]]; then
  echo "[Error] Shards directory not found: $SHARDS_DIR" >&2
  exit 3
fi

printf "Run ID: %s\n" "$RUN_ID"
printf "Path  : %s\n\n" "$SHARDS_DIR"

header_fmt="%-10s %12s %12s %12s %10s\n"
row_fmt="%-10s %12s %12s %12s %10s\n"
printf "$header_fmt" "SHARD" "RAW_ENTS" "QA_PAIRS" "EST_QA" "PROG_IDX"
printf "%s\n" "------------------------------------------------------------------"

total_raw=0
maybe_total_qa=0
has_any_qa=0
total_est_qa=0

shopt -s nullglob
for shard_path in "$SHARDS_DIR"/shard-*; do
  [[ -d "$shard_path" ]] || continue
  shard_name="$(basename "$shard_path")"

  raw_file="$shard_path/synthetic_data_raw.json"
  qa_file="$shard_path/synthetic_data_QA.json"

  raw_cnt=0
  if [[ -f "$raw_file" ]]; then
    # wc -l < file returns non-zero on error; ensure default 0
    raw_cnt=$(wc -l < "$raw_file" 2>/dev/null || echo 0)
  fi

  qa_display="-"
  if [[ -f "$qa_file" ]]; then
    qa_cnt=$(wc -l < "$qa_file" 2>/dev/null || echo 0)
    qa_display="$qa_cnt"
    has_any_qa=1
    maybe_total_qa=$(( maybe_total_qa + qa_cnt ))
  fi

  # Estimated QA = 3 per entity (desc/objectives/purpose)
  est_qa=$(( raw_cnt * 3 ))
  total_est_qa=$(( total_est_qa + est_qa ))

  # Progress index from progress*.json (instruction_index)
  prog_idx="-"
  for pf in "$shard_path"/progress*.json; do
    [[ -f "$pf" ]] || continue
    # Extract first number after "instruction_index":
    val=$(sed -n 's/.*"instruction_index"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$pf" | head -n1)
    if [[ -n "$val" ]]; then
      prog_idx="$val"
      break
    fi
  done

  total_raw=$(( total_raw + raw_cnt ))
  printf "$row_fmt" "$shard_name" "$raw_cnt" "$qa_display" "$est_qa" "$prog_idx"

done
shopt -u nullglob

printf "%s\n" "------------------------------------------------------------------"
if [[ "$has_any_qa" -eq 1 ]]; then
  printf "$row_fmt" "TOTAL" "$total_raw" "$maybe_total_qa" "$total_est_qa" "-"
else
  printf "$row_fmt" "TOTAL" "$total_raw" "-" "$total_est_qa" "-"
fi

# Helpful tip to pass a specific RUN_ID
printf "\nNote: to summarize another run, pass RUN_ID: bash %s %s\n" "scripts/summarize_synthetic_run.sh" "<RUN_ID>"
