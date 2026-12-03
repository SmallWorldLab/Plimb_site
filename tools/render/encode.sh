#!/usr/bin/env bash
# Encode rendered PNG frames (BasicWriter: rgb_0000.png ...) to web H.264 and grab a poster frame.
#   tools/render/encode.sh FRAME_DIR OUT.mp4 POSTER.jpg [poster_frame] [fps]
set -euo pipefail
src=$1 out=$2 poster=$3 pf=${4:-0} fps=${5:-30}
ffmpeg -y -loglevel error -framerate "$fps" -i "$src/rgb_%04d.png" -c:v libx264 -preset slow -crf 23 \
  -pix_fmt yuv420p -movflags +faststart "$out"
ffmpeg -y -loglevel error -i "$src/$(printf 'rgb_%04d.png' "$pf")" -q:v 3 "$poster"
ls -la "$out" "$poster"
