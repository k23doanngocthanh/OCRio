#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 <paddle_model_dir> <onnx_output_dir> [opset_version]" >&2
  exit 2
fi

PADDLE_MODEL_DIR="$1"
ONNX_MODEL_DIR="$2"
OPSET_VERSION="${3:-7}"

if [[ ! -d "$PADDLE_MODEL_DIR" ]]; then
  echo "Paddle model directory does not exist: $PADDLE_MODEL_DIR" >&2
  exit 1
fi

mkdir -p "$ONNX_MODEL_DIR"
paddlex \
  --paddle2onnx \
  --paddle_model_dir "$PADDLE_MODEL_DIR" \
  --onnx_model_dir "$ONNX_MODEL_DIR" \
  --opset_version "$OPSET_VERSION"

echo "ONNX model exported to: $ONNX_MODEL_DIR"
