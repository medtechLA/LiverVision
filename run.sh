#!/usr/bin/env bash
# Required paper stages. Run from the repository root after installing both environments.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
GENERATOR_PYTHON="$REPO_ROOT/.venv-generator/bin/python"
NNUNET_PYTHON="$REPO_ROOT/.venv-segmentation/bin/python"
INITIAL_WEIGHTS_DIR="$REPO_ROOT/weights"
STAGE="${1:-}"
DATASET="${2:-}"

if [[ "$STAGE" == weights ]]; then
  for METHOD in siamese adc; do
    CHECKPOINT="$INITIAL_WEIGHTS_DIR/$METHOD/control_sd15.ckpt"
    if [[ -e "$CHECKPOINT" ]]; then
      "$GENERATOR_PYTHON" - "$CHECKPOINT" <<'PY'
import json, sys
from pathlib import Path
from livervision.io import file_sha256
path = Path(sys.argv[1])
receipt = json.loads(path.with_suffix('.json').read_text())
assert receipt['source_sha256'] == 'e1441589a6f3c5a53f5f54d0975a18a7feb7cdf0b0dee276dfc3331ae376a053'
assert receipt['output_sha256'] == file_sha256(path), 'Existing initialization changed'
PY
    else
      "$GENERATOR_PYTHON" -m livervision initialize --dataset dsad --method "$METHOD" \
        --weights "$INITIAL_WEIGHTS_DIR" --output "$CHECKPOINT"
    fi
  done
  exit 0
fi

case "$DATASET" in dsad|ols) ;; *) echo 'Usage: bash run.sh weights | {prepare|masks|generators|segmentation|results} {dsad|ols}' >&2; exit 2 ;; esac
: "${INPUT_DIR:?Set INPUT_DIR to the extracted paper-input directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new experiment output directory}"
PREPARED_MANIFEST="$OUTPUT_DIR/prepared/$DATASET/dataset.json"

case "$STAGE" in
  prepare)
    "$GENERATOR_PYTHON" -m livervision prepare --manifest "$INPUT_DIR/manifests/$DATASET.json" \
      --output "$OUTPUT_DIR/prepared/$DATASET"
    ;;
  masks)
    for FOLD in 0 1 2 3 4; do
      if [[ "$DATASET" == dsad ]]; then
        "$GENERATOR_PYTHON" -m livervision masks --manifest "$PREPARED_MANIFEST" --work "$OUTPUT_DIR" \
          --fold "$FOLD" --artifact "$INPUT_DIR/dsad_masks/fold_${FOLD}/masks.json"
      else
        "$GENERATOR_PYTHON" -m livervision masks --manifest "$PREPARED_MANIFEST" --work "$OUTPUT_DIR" --fold "$FOLD"
      fi
    done
    ;;
  generators)
    for FOLD in 0 1 2 3 4; do
      for METHOD in siamese sdcn adc; do
        for COMMAND in train-generator evaluate-generator generate; do
          "$GENERATOR_PYTHON" -m livervision "$COMMAND" --manifest "$PREPARED_MANIFEST" --work "$OUTPUT_DIR" \
            --weights "$INITIAL_WEIGHTS_DIR" --fold "$FOLD" --method "$METHOD"
        done
      done
      if [[ "$DATASET" == dsad ]]; then
        "$GENERATOR_PYTHON" -m livervision reference --manifest "$PREPARED_MANIFEST" --work "$OUTPUT_DIR" \
          --weights "$INITIAL_WEIGHTS_DIR" --fold "$FOLD"
      fi
    done
    ;;
  segmentation)
    for FOLD in 0 1 2 3 4; do
      for CONDITION in baseline siamese sdcn adc; do
        for COMMAND in prepare-segmentation plan-segmentation train-segmentation; do
          "$NNUNET_PYTHON" -m livervision "$COMMAND" --manifest "$PREPARED_MANIFEST" --work "$OUTPUT_DIR" \
            --fold "$FOLD" --condition "$CONDITION"
        done
      done
    done
    ;;
  results)
    "$NNUNET_PYTHON" -m livervision summarize --dataset "$DATASET" --work "$OUTPUT_DIR"
    "$NNUNET_PYTHON" - "$OUTPUT_DIR/$DATASET/results/coverage.json" <<'PY'
import json, sys
coverage = json.load(open(sys.argv[1]))
assert coverage['complete_segmentation_comparison'], 'Segmentation comparison is incomplete'
assert coverage['complete_generator_comparison'], 'Generator comparison is incomplete'
print('Complete: 20 segmentation models and 15 generator evaluations')
PY
    ;;
  *) echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
