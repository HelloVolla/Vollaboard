#!/usr/bin/env bash
# Builds libtinyasr_jni.so for Android into app/src/main/jniLibs/.
# Needs Rust (rustup) with the Android targets and the Android NDK.
#
# Usage: rust/build.sh [abi ...]      (default: arm64-v8a)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
MIN_SDK=23
# The NDK CI installs (r27c, LTS). Elsewhere the newest installed NDK is used if this one is missing.
NDK_VERSION=27.2.12479018

# Android SDK: local.properties on a developer machine, ANDROID_HOME on CI.
SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [ -f "$ROOT/local.properties" ]; then
    SDK_DIR=$(grep '^sdk.dir=' "$ROOT/local.properties" | cut -d= -f2 || true)
fi
NDK="${ANDROID_NDK_HOME:-$SDK_DIR/ndk/$NDK_VERSION}"
if [ ! -d "$NDK" ]; then
    NDK=$(ls -d "$SDK_DIR"/ndk/*/ 2>/dev/null | sort -V | tail -1)
    NDK="${NDK%/}"
fi
echo "Using NDK: $NDK"
CLANG="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/clang"
CARGO="${CARGO:-$HOME/.cargo/bin/cargo}"

[ -x "$CLANG" ] || { echo "NDK clang not found: $CLANG" >&2; exit 1; }

ABIS=("$@")
[ ${#ABIS[@]} -eq 0 ] && ABIS=(arm64-v8a)

for ABI in "${ABIS[@]}"; do
    case "$ABI" in
        arm64-v8a) TRIPLE=aarch64-linux-android ;;
        x86_64)    TRIPLE=x86_64-linux-android ;;
        *) echo "unsupported ABI: $ABI" >&2; exit 1 ;;
    esac
    ENV_KEY=$(echo "$TRIPLE" | tr 'a-z-' 'A-Z_')
    echo "Building $ABI ($TRIPLE)"
    # 16 KB page alignment: required for Android 15+ devices with 16 KB pages.
    env "CARGO_TARGET_${ENV_KEY}_LINKER=$CLANG" \
        "CARGO_TARGET_${ENV_KEY}_RUSTFLAGS=-C link-arg=--target=${TRIPLE}${MIN_SDK} -C link-arg=-Wl,-z,max-page-size=16384" \
        "$CARGO" build --release --manifest-path "$HERE/tinyasr-jni/Cargo.toml" --target "$TRIPLE"
    mkdir -p "$ROOT/app/src/main/jniLibs/$ABI"
    cp "$HERE/tinyasr-jni/target/$TRIPLE/release/libtinyasr_jni.so" "$ROOT/app/src/main/jniLibs/$ABI/"
done
echo "Done: app/src/main/jniLibs/"
