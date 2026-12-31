#!/bin/bash
# try.sh photo.RAF [more photos]
# Packs the sensor data of each photo, unpacks it again, checks that every sample is the same, and prints the sizes.
# The packed file (photo.stilb) goes into the current folder. The photo itself is only read.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
bin="$here/target/release/rawcodec"; ext="$here/extract/extract"
[ -x "$bin" ] || (cd "$here" && cargo build --release)
[ -x "$ext" ] || c++ -std=c++17 -O2 "$here/extract/extract.cpp" -o "$ext" $(pkg-config --cflags libraw) $(pkg-config --libs-only-L --libs-only-l libraw)
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
size() { wc -c < "$1" | tr -d ' '; }
for photo in "$@"; do
  name="$(basename "${photo%.*}")"
  if ! "$ext" "$photo" "$tmp/a.pgm" > "$tmp/log"; then echo "$photo: cannot be read ($(tail -1 "$tmp/log"))"; continue; fi
  echo "$name: packing, this takes several minutes ..."
  "$bin" pack "$tmp/a.pgm" "$name.stilb"
  "$bin" unpack "$name.stilb" "$tmp/b.pgm"
  if cmp -s "$tmp/a.pgm" "$tmp/b.pgm"; then same="every sample is identical"; else same="NOT IDENTICAL, please report this"; fi
  a=$(size "$photo"); b=$(size "$name.stilb")
  echo "$name: camera file $a bytes, sensor data packed $b bytes ($((100 * b / a))%), $same"
done
