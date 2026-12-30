#!/usr/bin/env bash
# Install the official Ubuntu x86-64 build next to the node, without sudo.
set -euo pipefail

if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "This installer targets Linux x86_64. Set QWEN_PE_LLAMA_SERVER to a native build instead." >&2
    exit 1
fi
variant=${1:-cpu}
case "$variant" in
    cpu|cuda12.8) ;;
    *) echo "Usage: bash tools/download_runtime.sh [cpu|cuda12.8]" >&2; exit 2 ;;
esac
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
target="$root/runtime/llama-b11068-linux"
if [[ -e "$target" || -L "$target" ]]; then
    echo "Already exists: $target. Move it outside runtime/ before installing another build." >&2
    exit 1
fi
mkdir -p "$root/runtime"
work=$(mktemp -d "$root/runtime/.llama-install.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/bin"

install_archive() {
    local name=$1 digest=$2
    curl -fL --retry 3 --output "$work/package.tar.gz" \
        "https://github.com/ggml-org/llama.cpp/releases/download/b11068/$name"
    (cd "$work" && echo "$digest  package.tar.gz" | sha256sum --check -)
    tar -xzf "$work/package.tar.gz" --strip-components=1 -C "$work/bin"
}

if [[ $variant == cpu ]]; then
    install_archive llama-b11068-bin-ubuntu-x64.tar.gz \
        626f4a8d217bfec1870708f94bf1e3f9e30fc306ef1ed931acd9726703b6f1e6
else
    install_archive llama-b11068-bin-ubuntu-cuda-12.8-x64.tar.gz \
        07184b44b44ceaa318563b4ffc670928767fb6b99e683580d18491f5384fac28
    install_archive cudart-llama-b11068-bin-ubuntu-cuda-12.8-x64.tar.gz \
        f621afca2e646b485ad82bd312ffe7f3c7bd5f4dcf0a059bdbd3ccd9dcc24fcd
fi
LD_LIBRARY_PATH="$work/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$work/bin/llama-server" --version
mv -T "$work/bin" "$target"
echo "Installed $target/llama-server ($variant). Restart ComfyUI."
