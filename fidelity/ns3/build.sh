#!/bin/sh
# Compile the comparison program against an already built ns-3.46.1 tree.
# usage: fidelity/ns3/build.sh [path-to-ns-3.46.1]
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=${1:-$here/../../ns-3.46.1}
[ -d "$root/build/lib" ] || { echo "ns-3 is not built in $root (run ./ns3 configure && ./ns3 build there)" >&2; exit 1; }
mkdir -p "$here/../.cache"
libs=""
for m in applications internet point-to-point traffic-control network stats bridge core; do libs="$libs -lns3.46.1-$m-default"; done
g++ -std=c++23 -O1 -I"$root/build/include" "$here/stack.cc" -o "$here/../.cache/ns3-stack" -L"$root/build/lib" -Wl,-rpath,"$root/build/lib" -Wl,--as-needed $libs
echo "built $here/../.cache/ns3-stack"
