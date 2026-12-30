#!/bin/sh
# Builds standalone Blood CLI executables: for Windows into tools/, for the others into programs/. For Linux run it through the repository's native/linux.sh.
# Needs Blood 0.0.25 and Clang 16 or newer.
cd "$(dirname "$0")" || exit 1
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ext=.exe; out="${1:-../tools}"; fit="$out/.." ;;
    Darwin) ext=""; out="${1:-../programs/mac}"; fit="$out" ;;
    *) ext=""; out="${1:-../programs/linux}"; fit="$out" ;;
esac
mkdir -p "$out/hd"
blood check && blood lint && \
    blood build fitcli.topology.main -o "$out/topology$ext" && \
    blood build fitcli.nape.main -o "$out/nape$ext" && \
    blood build fitcli.earmove.main -o "$out/earmove$ext" && \
    blood build fitcli.headwide.main -o "$out/headwide$ext" && \
    blood build fitcli.nosewide.main -o "$out/nosewide$ext" && \
    blood build fitcli.jawline.main -o "$out/jawline$ext" && \
    blood build fitcli.despot.main -o "$out/despot$ext" && \
    blood build fitcli.neckflat.main -o "$out/neckflat$ext" && \
    blood build fitcli.outline.main -o "$out/outline$ext" && \
    blood build fitcli.trim.main -o "$out/trim$ext" && \
    blood build fitcli.checks.main -o "$out/checks_headless$ext" && \
    blood build fitcli.edges.main -o "$out/hd/edges$ext" && \
    blood build fitcli.sil2.main -o "$out/hd/sil2$ext" && \
    blood build fitcli.dress.main -o "$out/hd/dress$ext" && \
    blood build fitcli.court.main -o "$out/court$ext" && \
    blood build fitcli.sash.main -o "$out/sash$ext" && \
    blood build fitcli.facepush.main -o "$out/facepush$ext" && \
    blood build fitcli.seen.main -o "$out/seen$ext" && \
    blood build fitcli.likeface.main -o "$out/likeface$ext" && \
    blood build fitcli.hairseen.main -o "$out/hairseen$ext" && \
    blood build fitcli.dressfix.main -o "$out/dressfix$ext" && \
    blood build fitcli.feethide.main -o "$out/feethide$ext" && \
    blood build fitcli.fit.main -o "$fit/fit$ext"
