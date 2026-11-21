#!/bin/bash
# clone the repos we depend on at the commits I used, and patch superflex
set -e
cd "$(dirname "$0")/.."
mkdir -p third_party && cd third_party

get() {  # url commit
    name=$(basename "$1" .git)
    [ -d "$name" ] || git clone "$1"
    git -C "$name" checkout -q "$2"
}

get https://github.com/GabrielTavernini/superflex.git 15b63b2
# only needed if you want to look at the other tracks' starting points
get https://github.com/qimaqi/ShapeSplat-Gaussian_MAE.git cd0ad1b
get https://github.com/unique1i/SceneSplat.git 07e2c94
get https://github.com/BardOfCodes/superfit.git 42b2633

# superflex builds its voxelisation backend with -std=c++17, recent torch headers want c++20
git -C superflex apply --check ../patches/superflex_cxx_flag.patch 2>/dev/null \
    && git -C superflex apply ../patches/superflex_cxx_flag.patch
echo done
