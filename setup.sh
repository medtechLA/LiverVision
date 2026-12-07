#!/usr/bin/env bash
# Install the two required environments and prepare public starting weights.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"
python3.12 -m venv .venv-generator
.venv-generator/bin/pip install -r requirements-generator.txt
.venv-generator/bin/pip install --no-deps -e .
python3.12 -m venv .venv-segmentation
.venv-segmentation/bin/pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
.venv-segmentation/bin/pip install -r requirements-segmentation.txt
.venv-segmentation/bin/pip install --no-deps -e .
bash run.sh weights
