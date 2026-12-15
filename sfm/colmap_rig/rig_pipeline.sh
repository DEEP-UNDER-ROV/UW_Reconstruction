#!/usr/bin/env bash
# usage: rig_pipeline.sh <raw_dataset_dir>     (infra1/ infra2/ [color/] frames.csv)
#   MODE=tri|stereo   MEDIUM=water|air|pinax   WORK=<dir>   RIG_CONFIG=<file>
#   PINAX_DIR=<dir>   correctionMap_{left,right,color}.yaml + {infra1,infra2,color}_config.yaml
#   FROM/TO=check|layout|water|sparse|dense|mesh   MESH=poisson|delaunay|both
#   SLICE=first:last   only this part of the paired frames (python style, last excluded)
#   CLAHE=0|3          pinax only. contrast-enhance for matching: infra at the remap, colour as a copy used by sfm only
#   WATER=0|1|sparse   pinax + tri only. 1: colour images get the water removed for dense. sparse: for sfm too.
#   POISSON_TRIM=7   FUSION_MIN_PIXELS=5
#   FUSION_THIN=10     fusion only ranks overlapping images from the sparse points; keep every n-th to save memory
#   FUSION_BLOCK=150   fuse this many frames at a time without cache and merge (0 = one pass with cache)
#   DENSE_CACHE_GB=6   RAM colmap may use for cached images and depth maps in dense (its default is 32)
#   DENSE_SLICE=first:last[:step]   dense + mesh on this part of the best model only, in dense_<first>_<last>[_<step>]/
#   MATCHER OVERLAP REFINE_INTRINSICS REFINE_FOCAL REFINE_DISTORTION RIG_VERIFICATION USE_GPU go to run_colmap_rig.sh
#   MAPPER_ONLY=1 VOCAB=20 VOCAB_TREE IMAGE_LIST BA_GLOBAL_RATIO BA_GLOBAL_REFINEMENTS BA_GLOBAL_ITERATIONS MAX_MODELS SNAPSHOT_FREQ MAX_RUNTIME MAPPER_ARGS too
# water: focal x1.333 and refined. air: kalibr intrinsics, fixed. pinax: remap with the LUTs, virtual intrinsics fixed.
set -euo pipefail

[[ $# -eq 1 ]] || { sed -n '2,11p' "$0"; exit 1; }

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RAW=${1%/}
MODE=${MODE:-tri}
MEDIUM=${MEDIUM:-water}
WORK=${WORK:-${RAW}_${MODE}_${MEDIUM}}
FROM=${FROM:-check}
TO=${TO:-mesh}
MESH=${MESH:-poisson}
WATER=${WATER:-0}
CLAHE=${CLAHE:-0}
export SLICE=${SLICE:-}
POISSON_TRIM=${POISSON_TRIM:-7}
FUSION_MIN_PIXELS=${FUSION_MIN_PIXELS:-5}

STAGES=(check layout water sparse dense mesh)
stage_index() { for i in "${!STAGES[@]}"; do [[ "${STAGES[$i]}" == "$1" ]] && { echo "$i"; return; }; done; echo "bad stage: $1" >&2; exit 1; }
FROM_I=$(stage_index "$FROM")
TO_I=$(stage_index "$TO")
runs() { local i; i=$(stage_index "$1"); [[ $i -ge $FROM_I && $i -le $TO_I ]]; }
banner() { echo; echo "=== $1 ==="; }

case "$MODE" in
  tri)    CAMERAS=(infra1 infra2 color) ;;
  stereo) CAMERAS=(infra1 infra2) ;;
  *) echo "MODE must be tri or stereo"; exit 1 ;;
esac
case "$MEDIUM" in
  water) DEFAULT_CONFIG="$HERE/configs/d455_${MODE/tri/tristereo}_water_init_rig_config.json"; export REFINE_INTRINSICS=${REFINE_INTRINSICS:-1} ;;
  air)   DEFAULT_CONFIG="$HERE/configs/d455_${MODE/tri/tristereo}_air_rig_config.json";        export REFINE_INTRINSICS=${REFINE_INTRINSICS:-0} ;;
  pinax)
    PINAX_DIR=${PINAX_DIR:-$HERE/pinax}
    [[ -f "$PINAX_DIR/correctionMap_left.yaml" ]] || { echo "PINAX_DIR=$PINAX_DIR has no correctionMap_left.yaml"; exit 1; }
    DEFAULT_CONFIG="(built from $PINAX_DIR)"; export REFINE_INTRINSICS=${REFINE_INTRINSICS:-0} ;;
  *) echo "MEDIUM must be water, air or pinax"; exit 1 ;;
esac
RIG_CONFIG=${RIG_CONFIG:-$DEFAULT_CONFIG}

echo "raw data : $RAW"
echo "work dir : $WORK"
echo "mode     : $MODE, $MEDIUM, refine focal = ${REFINE_FOCAL:-$REFINE_INTRINSICS}, distortion = ${REFINE_DISTORTION:-$REFINE_INTRINSICS}"
echo "rig file : $RIG_CONFIG"
echo "water    : $WATER, clahe at remap: $CLAHE"

if runs check; then
  banner "1/6 frame check"
  python3 "$HERE/check_frames.py" "$RAW" --cameras "${CAMERAS[@]}"
fi

if runs layout; then
  banner "2/6 rig layout"
  if [[ "$MEDIUM" == "pinax" ]]; then
    LUTS=(--lut "infra1=$PINAX_DIR/correctionMap_left.yaml" --lut "infra2=$PINAX_DIR/correctionMap_right.yaml")
    [[ "$MODE" == "tri" ]] && LUTS+=(--lut "color=$PINAX_DIR/correctionMap_color.yaml")
    python3 "$HERE/pinax_remap.py" --dataset "$RAW" --output "$WORK" "${LUTS[@]}" --clahe-infra "$CLAHE" --slice "$SLICE"
    echo "$CLAHE" > "$WORK/clahe_infra.txt"
    if [[ "$CLAHE" != "0" && "$MODE" == "tri" ]]; then
      python3 "$HERE/clahe_rgb.py" "$WORK" --clip "$CLAHE"
    fi
    if [[ "$RIG_CONFIG" == "$DEFAULT_CONFIG" ]]; then
      python3 "$HERE/make_pinax_rig_config.py" --pinax-dir "$PINAX_DIR" --mode "$MODE" \
        --color-extrinsic "$HERE/T_color_infra1_factory.txt" --output "$WORK/rig_config.json"
    else
      cp "$RIG_CONFIG" "$WORK/rig_config.json"
    fi
  else
    SRC=("$RAW/infra1" "$RAW/infra2")
    [[ "$MODE" == "tri" ]] && SRC+=("$RAW/color")
    "$HERE/make_rig_dataset.sh" "$WORK" "${SRC[@]}"
    cp "$RIG_CONFIG" "$WORK/rig_config.json"
  fi
fi

IMG_SPARSE="$WORK/images"
IMG_DENSE="$WORK/images"
[[ -d "$WORK/images_sfm/rgb" ]] && IMG_SPARSE="$WORK/images_sfm"
if [[ "$WATER" != "0" ]]; then
  if [[ "$MEDIUM" != "pinax" || "$MODE" != "tri" ]]; then
    echo "WATER needs MEDIUM=pinax and MODE=tri (rectified stereo + colour), ignoring it"
    WATER=0
  else
    IMG_DENSE="$WORK/images_water"
    [[ "$WATER" == "sparse" ]] && IMG_SPARSE="$WORK/images_water"
  fi
fi

if runs water && [[ "$WATER" != "0" ]]; then
  banner "3/6 water removal"
  if [[ -f "$WORK/water/water_params.json" && -d "$WORK/images_water/rgb" ]]; then
    echo "found $WORK/images_water, skipping (delete it and water/ to redo)"
  else
    # infra already enhanced at the remap -> don't do it twice
    DONE_CLAHE=$(cat "$WORK/clahe_infra.txt" 2>/dev/null || echo 0)
    WATER_CLAHE=3; [[ "$DONE_CLAHE" != "0" ]] && WATER_CLAHE=0
    python3 "$HERE/water_correct.py" "$WORK" --save-range --clahe "$WATER_CLAHE"
  fi
fi

if runs sparse; then
  banner "4/6 sparse reconstruction"
  if [[ -d "$WORK/sparse/0" ]]; then
    echo "found $WORK/sparse/0, skipping (delete sparse/ to redo)"
  else
    [[ "${MAPPER_ONLY:-0}" == "1" ]] || rm -f "$WORK/database.db" "$WORK/vocab_done.txt"
    IMAGES="$IMG_SPARSE" "$HERE/run_colmap_rig.sh" "$WORK"
  fi
  TOTAL=$(find "$WORK/images/infra1" -maxdepth 1 \( -type f -o -type l \) | wc -l)
  python3 "$HERE/model_report.py" "$WORK/sparse" --total-frames "$TOTAL"
fi

if runs dense || runs mesh; then
  [[ -f "$WORK/sparse/best_model.txt" ]] || python3 "$HERE/model_report.py" "$WORK/sparse" >/dev/null
  BEST=$(cat "$WORK/sparse/best_model.txt")
  DENSE="$WORK/dense"
  DENSE_SLICE=${DENSE_SLICE:-}
  DENSE_CACHE_GB=${DENSE_CACHE_GB:-6}
  FUSION_BLOCK=${FUSION_BLOCK:-0}
  FUSION_THIN=${FUSION_THIN:-1}
  [[ -n "$DENSE_SLICE" ]] && DENSE="$WORK/dense_${DENSE_SLICE//:/_}"
fi

if runs dense; then
  banner "5/6 dense reconstruction from $BEST"
  if [[ ! -d "$DENSE/stereo" ]]; then
    UNDIST_LIST=()
    if [[ -n "$DENSE_SLICE" ]]; then
      mkdir -p "$DENSE/model_txt"
      colmap model_converter --input_path "$BEST" --output_path "$DENSE/model_txt" --output_type TXT
      python3 "$HERE/make_image_list.py" "$WORK" --slice "$DENSE_SLICE" \
        --model-images "$DENSE/model_txt/images.txt" --output "$DENSE/image_list.txt"
      UNDIST_LIST=(--image_list_path "$DENSE/image_list.txt")
    fi
    colmap image_undistorter --image_path "$IMG_DENSE" --input_path "$BEST" \
      --output_path "$DENSE" --output_type COLMAP ${UNDIST_LIST[@]+"${UNDIST_LIST[@]}"}
  fi
  if [[ -n "$DENSE_SLICE" && ! -f "$DENSE/stereo/sources_v2.txt" ]]; then
    # auto sources would pick images outside the list
    python3 "$HERE/dense_sources.py" "$DENSE" --images-txt "$DENSE/model_txt/images.txt" --list "$DENSE/image_list.txt"
    touch "$DENSE/stereo/sources_v2.txt"
  fi
  WANT=$(( $(wc -l < "$DENSE/stereo/patch-match.cfg") / 2 ))
  HAVE=$(find "$DENSE/stereo/depth_maps" -name '*.geometric.bin' 2>/dev/null | wc -l)
  echo "geometric depth maps: $HAVE, views in patch-match.cfg: $WANT"
  if [[ "$HAVE" -lt "$WANT" ]]; then
    colmap patch_match_stereo --workspace_path "$DENSE" --workspace_format COLMAP \
      --PatchMatchStereo.geom_consistency true --PatchMatchStereo.cache_size "$DENSE_CACHE_GB"
  fi
  FUSION_MASK=()
  if [[ -d "$WORK/masks" ]]; then
    if [[ ! -f "$DENSE/masks/done.txt" ]]; then
      python3 "$HERE/dense_masks.py" "$DENSE"
      touch "$DENSE/masks/done.txt"
    fi
    FUSION_MASK=(--StereoFusion.mask_path "$DENSE/masks")
  fi
  [[ -f "$DENSE/stereo/fusion_all.cfg" ]] || cp "$DENSE/stereo/fusion.cfg" "$DENSE/stereo/fusion_all.cfg"
  cp "$DENSE/stereo/fusion_all.cfg" "$DENSE/stereo/fusion.cfg"
  if [[ "$FUSION_THIN" -gt 1 && ! -d "$DENSE/sparse_full" ]]; then
    python3 "$HERE/filter_points.py" "$DENSE/sparse" "$DENSE/sparse_thin" \
      --min-frames 0 --min-dist 0 --sor-k 0 --radius 0 --every "$FUSION_THIN"
    rm -f "$DENSE/sparse_thin/points.ply"
    mv "$DENSE/sparse" "$DENSE/sparse_full"
    mv "$DENSE/sparse_thin" "$DENSE/sparse"
  fi
  if [[ "$FUSION_BLOCK" != "0" ]]; then
    MASK_OPT=()
    [[ ${#FUSION_MASK[@]} -gt 0 ]] && MASK_OPT=(--mask-path "$DENSE/masks")
    [[ -f "$DENSE/fused.ply" ]] || python3 "$HERE/fuse_blocks.py" "$DENSE" --output "$DENSE/fused.ply" \
      --block "$FUSION_BLOCK" --min-pixels "$FUSION_MIN_PIXELS" ${MASK_OPT[@]+"${MASK_OPT[@]}"}
    if [[ "$MODE" == "tri" && ! -f "$DENSE/fused_rgb.ply" ]]; then
      python3 "$HERE/fuse_blocks.py" "$DENSE" --output "$DENSE/fused_rgb.ply" --prefix rgb/ \
        --block "$FUSION_BLOCK" --min-pixels "$FUSION_MIN_PIXELS" ${MASK_OPT[@]+"${MASK_OPT[@]}"}
    fi
  else
    if [[ ! -f "$DENSE/fused.ply" ]]; then
      colmap stereo_fusion --workspace_path "$DENSE" --workspace_format COLMAP --input_type geometric \
        --StereoFusion.min_num_pixels "$FUSION_MIN_PIXELS" --StereoFusion.use_cache 1 --StereoFusion.cache_size "$DENSE_CACHE_GB" ${FUSION_MASK[@]+"${FUSION_MASK[@]}"} --output_path "$DENSE/fused.ply"
    fi
    # rgb only, infra greys wash out the colour
    if [[ "$MODE" == "tri" && ! -f "$DENSE/fused_rgb.ply" ]]; then
      grep '^rgb/' "$DENSE/stereo/fusion_all.cfg" > "$DENSE/stereo/fusion.cfg"
      colmap stereo_fusion --workspace_path "$DENSE" --workspace_format COLMAP --input_type geometric \
        --StereoFusion.min_num_pixels "$FUSION_MIN_PIXELS" --StereoFusion.use_cache 1 --StereoFusion.cache_size "$DENSE_CACHE_GB" ${FUSION_MASK[@]+"${FUSION_MASK[@]}"} --output_path "$DENSE/fused_rgb.ply"
      cp "$DENSE/stereo/fusion_all.cfg" "$DENSE/stereo/fusion.cfg"
    fi
  fi
fi

if runs mesh; then
  banner "6/6 mesh"
  [[ -f "$DENSE/fused.ply" ]] || { echo "missing $DENSE/fused.ply, run the dense stage first"; exit 1; }
  if [[ "$MESH" == "poisson" || "$MESH" == "both" ]]; then
    [[ -f "$DENSE/meshed-poisson.ply" ]] || colmap poisson_mesher --input_path "$DENSE/fused.ply" \
      --output_path "$DENSE/meshed-poisson.ply" --PoissonMeshing.trim "$POISSON_TRIM"
    if [[ -f "$DENSE/fused_rgb.ply" && ! -f "$DENSE/meshed-poisson-rgb.ply" ]]; then
      colmap poisson_mesher --input_path "$DENSE/fused_rgb.ply" \
        --output_path "$DENSE/meshed-poisson-rgb.ply" --PoissonMeshing.trim "$POISSON_TRIM"
    fi
  fi
  if [[ "$MESH" == "delaunay" || "$MESH" == "both" ]]; then
    [[ -f "$DENSE/meshed-delaunay.ply" ]] || colmap delaunay_mesher --input_path "$DENSE" --input_type dense \
      --output_path "$DENSE/meshed-delaunay.ply"
  fi
fi

banner "results"
for f in "$WORK"/sparse/best_model.txt "${DENSE:-$WORK/dense}"/fused.ply "${DENSE:-$WORK/dense}"/fused_rgb.ply \
         "${DENSE:-$WORK/dense}"/meshed-poisson.ply "${DENSE:-$WORK/dense}"/meshed-poisson-rgb.ply "${DENSE:-$WORK/dense}"/meshed-delaunay.ply; do
  [[ -f "$f" ]] && echo "$f"
done
exit 0
