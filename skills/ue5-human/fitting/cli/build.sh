#!/bin/sh
# Builds standalone Blood CLI executables for fitting/tools/.
# Needs Blood 0.0.25 and Clang 16 or newer.
cd "$(dirname "$0")" || exit 1
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ext=.exe ;;
    *) ext="" ;;
esac
out="${1:-../tools}"
blood check && blood lint && \
    blood build fitcli.topology.main -o "$out/topology$ext" && \
    blood build fitcli.nape.main -o "$out/nape$ext" && \
    blood build fitcli.earmove.main -o "$out/earmove$ext" && \
    blood build fitcli.headwide.main -o "$out/headwide$ext" && \
    blood build fitcli.nosewide.main -o "$out/nosewide$ext"
