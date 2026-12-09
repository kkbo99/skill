#!/bin/sh
set -eu

bridge_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$bridge_dir/../../.." && pwd)
build_dir="$repo_root/logs/perception-v1/issue38/native"
source_dir="$build_dir/source"
tag=v1.10.0
commit=007a0b5b6e4d3bb6c54f2c65a12234e03adcd72f
mkdir -p "$build_dir"

if [ ! -d "$source_dir/.git" ]; then
    git clone --depth 1 --branch "$tag" https://github.com/OctoMap/octomap.git "$source_dir"
fi
if [ "$(git -C "$source_dir" rev-parse HEAD)" != "$commit" ] ||
   [ -n "$(git -C "$source_dir" status --porcelain --untracked-files=all)" ]; then
    printf '%s\n' "Expected an unmodified OctoMap $tag checkout at $commit in $source_dir" >&2
    exit 1
fi

case $(uname -s) in
    Darwin)
        library=libdexdemo_octomap.dylib
        link_flag=-dynamiclib
        library_id="-Wl,-install_name,@rpath/$library"
        ;;
    Linux)
        library=libdexdemo_octomap.so
        link_flag=-shared
        library_id="-Wl,-soname,$library"
        ;;
    *) printf '%s\n' "Unsupported OctoMap build platform" >&2; exit 1 ;;
esac

temp_dir=$(mktemp -d "$build_dir/.build.XXXXXXXX")
trap 'rm -r "$temp_dir"' EXIT HUP INT TERM
octomap_dir="$source_dir/octomap"
src="$octomap_dir/src"
"${CXX:-c++}" -std=c++17 -O2 -fPIC -fvisibility=hidden "$link_flag" \
    "$library_id" -I "$octomap_dir/include" "$bridge_dir/bridge.cpp" \
    "$src/AbstractOcTree.cpp" "$src/AbstractOccupancyOcTree.cpp" \
    "$src/Pointcloud.cpp" "$src/ScanGraph.cpp" "$src/OcTree.cpp" "$src/OcTreeNode.cpp" \
    "$src/math/Vector3.cpp" "$src/math/Quaternion.cpp" "$src/math/Pose6D.cpp" \
    -o "$temp_dir/$library"
cp "$octomap_dir/LICENSE.txt" "$build_dir/OCTOMAP-LICENSE.txt"
mv "$temp_dir/$library" "$build_dir/$library"
printf '%s\n' "$build_dir/$library"
