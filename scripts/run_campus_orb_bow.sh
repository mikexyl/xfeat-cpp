#!/usr/bin/env bash
set -euo pipefail
out=output/orb_bow_campus
ws=${SB_SLAM_WS:-$HOME/workspaces/sb_slam_ros2_ws}
lib="$ws/install/dbow2/lib"
# OpenCV 4.5 FileNode::operator[](i) traverses from the start on each call.
# Iterate the two YAML lists once in a build-only copy. The vocabulary is unchanged.
mkdir -p "$out/include/DBoW2"
cp "$ws"/src/DBoW2/include/DBoW2/*.h "$out/include/DBoW2/"
sed -i 's/for(unsigned int i = 0; i < fn.size(); ++i)/for (const auto entry : fn)/g; s/fn\[i\]/entry/g' \
    "$out/include/DBoW2/TemplatedVocabulary.h"
g++ -O3 -DNDEBUG -std=c++17 -fopenmp -I"$out/include" examples/campus_orb_bow.cpp \
    -o "$out/campus_orb_bow" -L"$lib" -Wl,-rpath,"$lib" -lDBoW2 $(pkg-config --cflags --libs opencv4)
export OMP_NUM_THREADS=8
if [[ "$#" -eq 0 ]]; then
    "$out/campus_orb_bow" "$ws/src/Kimera-VIO/vocabulary/ORBvoc.yml" "$out/manifest.txt" "$out"
    mkdir -p "$out/mit"
    "$out/campus_orb_bow" "$ws/src/Kimera-Multi-LCD/vocab/mit_voc.yml" "$out/manifest.txt" "$out/mit"
elif [[ "$1" == "--pr" ]]; then
    for dataset in campus graco; do
        mkdir -p "$out/mit/pr/$dataset"
        "$out/campus_orb_bow" "$ws/src/Kimera-Multi-LCD/vocab/mit_voc.yml" \
            "$out/pr/$dataset/manifest.txt" "$out/mit/pr/$dataset" --all-pairs
    done
else
    echo "usage: bash scripts/run_campus_orb_bow.sh [--pr]" >&2
    exit 1
fi
