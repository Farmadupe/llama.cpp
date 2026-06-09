#!/usr/bin/env bash
# Build the instrumented server, fetch the source video (cached), then run the
# resize benchmark.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"

# Big Buck Bunny (Blender, CC-BY): long enough for 4096 frames, only used as a
# local pixel source.
VIDEO_URL="${VIDEO_URL:-https://download.blender.org/peach/bigbuckbunny_movies/BigBuckBunny_320x180.mp4}"
VIDEO="${VIDEO:-$here/video.mp4}"

# 1. build the instrumented server
bash "$here/compile.sh"

# 2. fetch the source video (cached)
if [ ! -s "$VIDEO" ]; then
    echo "downloading source video -> $VIDEO"
    curl -fL --retry 3 -o "$VIDEO" "$VIDEO_URL"
fi

# 3. run the benchmark
uv run "$here/benchmark.py" --video "$VIDEO" "$@"
