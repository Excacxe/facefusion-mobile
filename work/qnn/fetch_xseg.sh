#!/usr/bin/env bash
# Fetch the upstream FaceFusion XSeg ONNX graph for local QAIRT conversion.
# XSeg is GPL-3.0. This script keeps the upstream artifact out of git; it must not be
# redistributed from this repository without preserving its licence and provenance.
set -euo pipefail

FF=${FF:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
OUT="$FF/work/onnx/xseg_1.onnx"
PART="$OUT.part"
URL="https://huggingface.co/facefusion/models-3.1.0/resolve/e2868ea5014dcfde10bd0e3a7146aae80e11eca6/xseg_1.onnx"
SHA256="c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3"

mkdir -p "$(dirname "$OUT")"
curl -fL --retry 2 -o "$PART" "$URL"
echo "$SHA256  $PART" | sha256sum -c -
mv "$PART" "$OUT"
echo "XSeg model saved to $OUT"
