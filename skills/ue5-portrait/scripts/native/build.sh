#!/bin/sh
# Builds portraitnative shared library. Needs Blood 0.0.26 and Clang 16 or newer.
cd "$(dirname "$0")" || exit 1
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) out=portraitnative.dll ;;
    Darwin) out=libportraitnative.dylib ;;
    *) out=libportraitnative.so ;;
esac
to="${1:-../$out}"
blood check && blood lint && blood build portraitnative --emit cdylib -o "$to" && rm -f "${to%.dll}.lib"
