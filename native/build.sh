#!/bin/sh
# Builds the library the skill ships, for the computer this runs on: Windows, or a Mac with Apple's processor. For Linux use linux.sh, which calls this.
# Needs Blood 0.0.25 and Clang 16 or newer.
cd "$(dirname "$0")" || exit 1
case "$(uname -s)" in Darwin) name=libbake.dylib ;; Linux) name=libbake.so ;; *) name=bake.dll ;; esac
to="${1:-../skills/ue5-human/scripts/engine/$name}"
blood check && blood lint && blood build bake --emit cdylib -o "$to" && rm -f "${to%.dll}.lib"
