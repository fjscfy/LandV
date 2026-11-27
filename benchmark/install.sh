#!/usr/bin/env bash
set -euo pipefail

bench_dir="$(cd "$(dirname "$0")" && pwd)"
usage="Usage: bash benchmark/install.sh [all|video|lidar|cgq|ocpr]"
if [[ $# -gt 1 ]]; then
    echo "$usage" >&2
    exit 2
fi

install_env() {
    local env_dir="$bench_dir/../.venvs/$1"
    shift
    if [[ ! -x "$env_dir/bin/python" ]]; then
        "${PYTHON:-python3.10}" -m venv "$env_dir"
    fi
    "$env_dir/bin/python" -m pip install "$@"
}

case "${1:-all}" in
    all)
        # Pi3X and the Qwen judge use different PyTorch versions.
        install_env bench -r "$bench_dir/requirements-video.txt" -r "$bench_dir/requirements-cgq.txt"
        install_env ocpr -r "$bench_dir/requirements-ocpr.txt"
        ;;
    video|cgq) install_env bench -r "$bench_dir/requirements-$1.txt" ;;
    lidar) install_env bench 'numpy>=1.24,<2' 'scipy>=1.10,<1.16' ;;
    ocpr) install_env ocpr -r "$bench_dir/requirements-ocpr.txt" ;;
    -h|--help) echo "$usage" ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
