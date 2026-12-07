#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist
tag="${DEXDEMO_TAG:-v0.2}"
arch="$(docker image inspect -f "{{.Architecture}}" "dexterous-demo:$tag")"
docker save "dexterous-demo:$tag" | gzip > "dist/dexterous-demo-$tag-$arch.tar.gz"
(cd dist && shasum -a 256 "dexterous-demo-$tag-$arch.tar.gz" | tee "dexterous-demo-$tag-$arch.tar.gz.sha256")
