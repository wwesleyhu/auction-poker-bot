#!/usr/bin/env bash
# Build GTO Wizard's 2024 bot (C++, MIT license) as the benchmark opponent, without Homebrew.
#
# Their Makefile hard-codes Homebrew LLVM on macOS; their CMake only needs a C++17 clang and Boost
# (asio + algorithm headers, plus the boost_system CMake package). So:
#   * cmake + ninja come from `uv tool install` (pip wheels),
#   * Boost 1.86.0 is built from the official source tarball (sha256 checked) into external/boost,
#   * the bot is configured with their own `build-pokerbot` preset and Apple clang.
# Boost 1.86 is used because it still ships the boost_system stub library their
# find_package(Boost REQUIRED system) asks for.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXT="$ROOT/external"
BOOST_VER=1.86.0
BOOST_TGZ=boost_1_86_0.tar.gz
BOOST_SHA=2575e74ffc3ef1cd0babac2c1ee8bdb5782a0ee672b1912da40e5b4b591ca01f
PREFIX="$EXT/boost"

export PATH="$HOME/.local/bin:$PATH"
command -v cmake >/dev/null || uv tool install cmake
command -v ninja >/dev/null || uv tool install ninja

if [[ ! -f "$PREFIX/lib/cmake/Boost-$BOOST_VER/BoostConfig.cmake" ]]; then
  mkdir -p "$EXT/boost-dl" && cd "$EXT/boost-dl"
  [[ -f $BOOST_TGZ ]] || curl -sSLf -o $BOOST_TGZ "https://archives.boost.io/release/$BOOST_VER/source/$BOOST_TGZ"
  echo "$BOOST_SHA  $BOOST_TGZ" | shasum -a 256 -c -
  [[ -d boost_1_86_0 ]] || tar xzf $BOOST_TGZ
  cd boost_1_86_0
  ./bootstrap.sh --with-libraries=system --prefix="$PREFIX"
  # bootstrap writes the prefix unquoted; quote it so b2 accepts paths with spaces
  sed -i '' -E 's#^(option.set [a-z-]+ : )(/.*) ;#\1"\2" ;#' project-config.jam
  ./b2 -j"$(sysctl -n hw.logicalcpu)" link=static variant=release install
fi

cd "$EXT/mitpoker-2024/csrc"
CC=/usr/bin/clang CXX=/usr/bin/clang++ cmake --preset build-pokerbot \
  -DCMAKE_PREFIX_PATH="$PREFIX" -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build --target pokerbot -j "$(sysctl -n hw.logicalcpu)"
echo "Bot dir for the official engine: external/mitpoker-2024/csrc"
