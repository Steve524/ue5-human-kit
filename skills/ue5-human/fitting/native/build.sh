#!/bin/sh
# Builds fitnative shared library. Needs Blood 0.0.25 and Clang 16 or newer.
cd "$(dirname "$0")" || exit 1
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) out=fitnative.dll ;;
    Darwin) out=libfitnative.dylib ;;
    *) out=libfitnative.so ;;
esac
to="${1:-../tools/$out}"
blood check && blood lint && blood build fitnative --emit cdylib -o "$to" && rm -f "${to%.dll}.lib"
