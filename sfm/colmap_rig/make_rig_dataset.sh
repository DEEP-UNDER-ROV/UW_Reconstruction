#!/usr/bin/env bash
# usage: make_rig_dataset.sh <dataset_dir> <infra1_src> <infra2_src> [color_src]
# frames missing in any camera get dropped. COPY=1 to copy instead of symlink. SLICE=first:last to take a part.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  sed -n '2,3p' "$0"; exit 1
fi

DATASET=$1
NAMES=(infra1 infra2)
SRCS=("$2" "$3")
if [[ $# -eq 4 ]]; then NAMES+=(rgb); SRCS+=("$4"); fi

list_names() {
  find "$1" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) -printf '%f\n' | sort
}

common=$(mktemp)
trap 'rm -f "$common" "$common.tmp"' EXIT

for i in "${!NAMES[@]}"; do
  [[ -d "${SRCS[$i]}" ]] || { echo "not a directory: ${SRCS[$i]}"; exit 1; }
  echo "${NAMES[$i]}: $(list_names "${SRCS[$i]}" | wc -l) images in ${SRCS[$i]}"
  if [[ $i -eq 0 ]]; then
    list_names "${SRCS[$i]}" > "$common"
  else
    comm -12 "$common" <(list_names "${SRCS[$i]}") > "$common.tmp"
    mv "$common.tmp" "$common"
  fi
done

if [[ -n "${SLICE:-}" ]]; then
  a=${SLICE%%:*}; b=${SLICE##*:}
  sed -n "$((a + 1)),${b}p" "$common" > "$common.tmp" && mv "$common.tmp" "$common"
  echo "slice $SLICE"
fi
n=$(wc -l < "$common")
[[ $n -gt 0 ]] || { echo "no file name is shared by all cameras"; exit 1; }

for i in "${!NAMES[@]}"; do
  dropped=$(comm -23 <(list_names "${SRCS[$i]}") "$common" | tr '\n' ' ')
  [[ -z "$dropped" ]] || echo "${NAMES[$i]}: dropping unpaired $dropped"
  out="$DATASET/images/${NAMES[$i]}"
  rm -rf "$out"
  mkdir -p "$out"
  while IFS= read -r name; do
    if [[ "${COPY:-0}" == "1" ]]; then
      cp -f "${SRCS[$i]}/$name" "$out/$name"
    else
      ln -sfn "$(realpath "${SRCS[$i]}/$name")" "$out/$name"
    fi
  done < "$common"
done

echo "done: $DATASET/images/{$(IFS=,; echo "${NAMES[*]}")} with $n frames each"
