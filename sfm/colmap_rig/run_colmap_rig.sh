#!/usr/bin/env bash
# usage: run_colmap_rig.sh <dataset_dir> [rig_config.json]
#   MATCHER=sequential|exhaustive  OVERLAP=15  USE_GPU=1
#   REFINE_INTRINSICS=0  REFINE_FOCAL / REFINE_DISTORTION override it  RIG_VERIFICATION=1
#   MAPPER_ONLY=1      reuse the existing database, run the mapper only
#   VOCAB=20           loop closure: also match every image to its N most similar ones (0 = off)
#   VOCAB_TREE=<file>  vocabulary tree, colmap downloads it when this is empty
#   IMAGE_LIST=<file>  map only the image names in this file
#   BA_GLOBAL_RATIO=1.3  BA_GLOBAL_REFINEMENTS=1  BA_GLOBAL_ITERATIONS=30  MAX_MODELS=3
#   SNAPSHOT_FREQ=100  MAX_RUNTIME=14400  MAPPER_ARGS="extra mapper flags"
set -euo pipefail

[[ $# -ge 1 ]] || { sed -n '2,4p' "$0"; exit 1; }

DATASET=$1
RIG_CONFIG=${2:-$DATASET/rig_config.json}
MATCHER=${MATCHER:-sequential}
OVERLAP=${OVERLAP:-15}
USE_GPU=${USE_GPU:-1}
RIG_VERIFICATION=${RIG_VERIFICATION:-1}
REFINE_INTRINSICS=${REFINE_INTRINSICS:-0}
REFINE_FOCAL=${REFINE_FOCAL:-$REFINE_INTRINSICS}
REFINE_DISTORTION=${REFINE_DISTORTION:-$REFINE_INTRINSICS}
MAPPER_ONLY=${MAPPER_ONLY:-0}
IMAGE_LIST=${IMAGE_LIST:-}
BA_GLOBAL_RATIO=${BA_GLOBAL_RATIO:-1.3}
BA_GLOBAL_REFINEMENTS=${BA_GLOBAL_REFINEMENTS:-1}
BA_GLOBAL_ITERATIONS=${BA_GLOBAL_ITERATIONS:-30}
MAX_MODELS=${MAX_MODELS:-3}
SNAPSHOT_FREQ=${SNAPSHOT_FREQ:-100}
MAX_RUNTIME=${MAX_RUNTIME:-14400}
MAPPER_ARGS=${MAPPER_ARGS:-}
VOCAB=${VOCAB:-0}
VOCAB_TREE=${VOCAB_TREE:-}

DB=$DATASET/database.db
IMAGES=${IMAGES:-$DATASET/images}
SPARSE=$DATASET/sparse

[[ -d "$IMAGES" ]] || { echo "missing $IMAGES"; exit 1; }
[[ -f "$RIG_CONFIG" ]] || { echo "missing $RIG_CONFIG"; exit 1; }
if [[ "$MAPPER_ONLY" == "1" ]]; then
  [[ -f "$DB" ]] || { echo "MAPPER_ONLY=1 but $DB is missing"; exit 1; }
elif [[ -f "$DB" ]]; then
  echo "$DB already exists, remove it to start clean"; exit 1
fi
mkdir -p "$SPARSE" "$DATASET/snapshots"

MASK_ARGS=()
if [[ -d "$DATASET/masks" ]]; then
  echo "using masks from $DATASET/masks"
  MASK_ARGS=(--ImageReader.mask_path "$DATASET/masks")
fi

if [[ "$MAPPER_ONLY" != "1" ]]; then
  colmap feature_extractor \
    --database_path "$DB" \
    --image_path "$IMAGES" \
    --ImageReader.single_camera_per_folder 1 \
    --ImageReader.camera_model OPENCV \
    --FeatureExtraction.use_gpu "$USE_GPU" \
    ${MASK_ARGS[@]+"${MASK_ARGS[@]}"}

  colmap rig_configurator \
    --database_path "$DB" \
    --rig_config_path "$RIG_CONFIG"

  if [[ "$MATCHER" == "exhaustive" ]]; then
    colmap exhaustive_matcher \
      --database_path "$DB" \
      --FeatureMatching.rig_verification "$RIG_VERIFICATION" \
      --FeatureMatching.use_gpu "$USE_GPU"
  else
    colmap sequential_matcher \
      --database_path "$DB" \
      --SequentialMatching.overlap "$OVERLAP" \
      --FeatureMatching.rig_verification "$RIG_VERIFICATION" \
      --FeatureMatching.use_gpu "$USE_GPU"
  fi
fi

# rig verification stays off here, it is the slow step
if [[ "$VOCAB" != "0" && ! -f "$DATASET/vocab_done.txt" ]]; then
  TREE_ARGS=()
  if [[ -n "$VOCAB_TREE" ]]; then
    [[ -s "$VOCAB_TREE" ]] || { echo "missing $VOCAB_TREE"; exit 1; }
    TREE_ARGS=(--VocabTreeMatching.vocab_tree_path "$VOCAB_TREE")
  fi
  [[ -n "$IMAGE_LIST" ]] && TREE_ARGS+=(--VocabTreeMatching.match_list_path "$IMAGE_LIST")
  colmap vocab_tree_matcher \
    --database_path "$DB" \
    --VocabTreeMatching.num_images "$VOCAB" \
    --FeatureMatching.skip_image_pairs_in_same_frame 1 \
    --FeatureMatching.rig_verification 0 \
    --FeatureMatching.use_gpu "$USE_GPU" \
    ${TREE_ARGS[@]+"${TREE_ARGS[@]}"}
  echo "$VOCAB" > "$DATASET/vocab_done.txt"
fi

# sensor_from_rig must stay 0 or the scale drifts
LIST_ARGS=()
[[ -n "$IMAGE_LIST" ]] && LIST_ARGS=(--Mapper.image_list_path "$IMAGE_LIST")

colmap mapper \
  --database_path "$DB" \
  --image_path "$IMAGES" \
  --output_path "$SPARSE" \
  --Mapper.ba_refine_sensor_from_rig 0 \
  --Mapper.ba_refine_focal_length "$REFINE_FOCAL" \
  --Mapper.ba_refine_principal_point 0 \
  --Mapper.ba_refine_extra_params "$REFINE_DISTORTION" \
  --Mapper.ba_global_frames_ratio "$BA_GLOBAL_RATIO" \
  --Mapper.ba_global_points_ratio "$BA_GLOBAL_RATIO" \
  --Mapper.ba_global_max_refinements "$BA_GLOBAL_REFINEMENTS" \
  --Mapper.ba_global_max_num_iterations "$BA_GLOBAL_ITERATIONS" \
  --Mapper.ba_global_ignore_redundant_points3D 1 \
  --Mapper.max_num_models "$MAX_MODELS" \
  --Mapper.snapshot_path "$DATASET/snapshots" \
  --Mapper.snapshot_frames_freq "$SNAPSHOT_FREQ" \
  --Mapper.max_runtime_seconds "$MAX_RUNTIME" \
  ${LIST_ARGS[@]+"${LIST_ARGS[@]}"} \
  $MAPPER_ARGS

[[ -d "$SPARSE/0" ]] && colmap model_analyzer --path "$SPARSE/0"
echo "models in $SPARSE"
