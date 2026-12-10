#!/bin/sh
set -eu
bridge_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
build_dir=${1:-"$bridge_dir/../../../logs/perception-v1/issue46/native"}
mkdir -p "$build_dir"
case $(uname -s) in
    Darwin) suffix=dylib; link=-dynamiclib ;;
    Linux) suffix=so; link=-shared ;;
    *) exit 1 ;;
esac
pkg-config --exact-version=1.15.1 pcl_segmentation
libdir=$(pkg-config --variable=libdir pcl_segmentation)
temporary=$(mktemp -d "$build_dir/.build.XXXXXXXX")
trap 'rm -r "$temporary"' EXIT
output=libdexdemo_pose_pcl.$suffix
# pkg-config emits compiler arguments for PCL and its transitive dependencies.
${CXX:-c++} -std=c++17 -O2 -fPIC "$link" $(pkg-config --cflags pcl_segmentation) \
    "$bridge_dir/bridge.cpp" $(pkg-config --libs pcl_segmentation) \
    "-Wl,-rpath,$libdir" -o "$temporary/$output"
mv "$temporary/$output" "$build_dir/$output"
printf '%s\n' "$build_dir/$output"
