#!/bin/sh
# Builds the library the skill ships, for 64-bit Windows. Needs Blood 0.0.25 and Clang 16 or newer.
cd "$(dirname "$0")" || exit 1
to="${1:-../skills/ue5-human/scripts/engine/bake.dll}"
blood check && blood lint && blood build bake --emit cdylib -o "$to" && rm -f "${to%.dll}.lib"
