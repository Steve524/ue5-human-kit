#!/bin/sh
# Builds libbake.so for Linux as old as 2018 (glibc 2.27) and any 64-bit Intel or AMD processor. Needs Blood, Clang 16 or newer with lld, curl and dpkg.
# A build against the Linux it is made on would only load on one as new. Run it on a processor with AVX2, which Blood itself needs; libbake.so does not.
cd "$(dirname "$0")" || exit 1
old="${OLD_LINUX:-$HOME/.cache/ue5-human-kit/ubuntu-18.04}"
clang="${BLOOD_CC:-$(command -v clang)}"
if [ ! -d "$old/done" ]; then
    rm -rf "$old" && mkdir -p "$old" || exit 1
    for f in g/glibc/libc6_2.27-3ubuntu1 g/glibc/libc6-dev_2.27-3ubuntu1 g/gcc-7/libgcc-7-dev_7.3.0-16ubuntu3 g/gcc-8/libgcc1_8-20180414-1ubuntu2 l/linux/linux-libc-dev_4.15.0-20.21; do
        curl -fsSo "$old/one.deb" "http://archive.ubuntu.com/ubuntu/pool/main/${f}_amd64.deb" && dpkg -x "$old/one.deb" "$old" || exit 1
    done
    # these point at /lib of the computer they are installed on, which is this one
    find "$old" -type l -lname '/*' | while read -r l; do ln -sfn "$old$(readlink "$l")" "$l"; done
    mkdir "$old/done"
fi
mkdir -p "$old/bin"
# Blood asks for packed relocations, which nothing older than glibc 2.36 loads
cat > "$old/bin/clang" <<X
#!/bin/sh
for a; do shift; [ "\$a" = -Wl,-z,pack-relative-relocs ] || set -- "\$@" "\$a"; done
exec "$clang" --sysroot="$old" "\$@"
X
chmod +x "$old/bin/clang"
BLOOD_CC="$old/bin/clang" BLOOD_CPU=generic sh build.sh "$1"
