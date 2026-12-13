#!/bin/bash
# Optional OpenCV Zoo YuNet and SFace models. No training data leaves the device.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/face_models
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
install_model() {
    local model="$1" sha="$2" name="${1##*/}"
    curl --fail --location --silent --show-error --max-time 240 \
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/$model" -o "$tmp/$name"
    (cd "$tmp" && printf '%s  %s\n' "$sha" "$name" | shasum -a 256 -c -)
    mv "$tmp/$name" data/face_models/
}
install_model face_detection_yunet/face_detection_yunet_2023mar.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
install_model face_recognition_sface/face_recognition_sface_2021dec.onnx 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79
