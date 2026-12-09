#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
checkout() {
    local name=$1 url=$2 rev=$3
    git clone --recurse-submodules "$url" "third_party/$name"
    git -C "third_party/$name" checkout --detach "$rev"
    git -C "third_party/$name" submodule update --init --recursive
}
checkout gaussian-splatting https://github.com/graphdeco-inria/gaussian-splatting.git 54c035f7834b564019656c3e3fcc3646292f727d
checkout vggt https://github.com/facebookresearch/vggt.git a288dd0f14786c93483e45524328726ab7b1b4ce
checkout vggt-omega https://github.com/facebookresearch/vggt-omega.git 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
checkout LightGlue https://github.com/jytime/LightGlue.git 2f23ca2ea9638cecad7f7220795210fc6b8353c3
checkout Difix3D https://github.com/nv-tlabs/Difix3D.git c76edc595586e16732c91ddee82f3a6d83a8a9cc
git -C third_party/gaussian-splatting apply ../../patches/gaussian-splatting.patch
git -C third_party/gaussian-splatting/submodules/diff-gaussian-rasterization apply ../../../../patches/rasterizer-near-cull.patch
python -m pip install -r env/requirements_cv3d.txt
# Editable installs keep vendor code and native extension locations explicit.
for package in simple-knn fused-ssim diff-gaussian-rasterization; do
    python -m pip install --no-build-isolation "third_party/gaussian-splatting/submodules/$package"
done
python -m pip install --no-deps -e third_party/vggt -e third_party/LightGlue
