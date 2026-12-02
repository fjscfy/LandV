#!/usr/bin/env bash
# Install the optional SplatAD evaluator into its own Python environment.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
env_dir="$root/.venvs/reconstruction"
if ! command -v nvcc >/dev/null; then
    echo "Add the CUDA 12.4 toolkit's bin directory (nvcc) to PATH before installing." >&2
    exit 1
fi
if [[ ! -x "$env_dir/bin/python" ]]; then
    "${PYTHON:-python3.10}" -m venv "$env_dir"
fi
export PATH="$env_dir/bin:$PATH"
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10"'
python -m pip install --upgrade 'pip>=24,<27' 'setuptools>=61,<70' wheel ninja
python -m pip install --no-deps torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124

# Read the published renderer's dependency list, replacing its unpinned gsplat
# URL with the LiDAR-capable kernel revision used for these fits.
python -m pip install --no-deps 'neurad-studio @ git+https://github.com/georghess/neurad-studio.git@0d14d8e2a3d6c914b059823675748ec175a9ae88'
deps=$(mktemp)
trap 'rm -f "$deps"' EXIT
python - >"$deps" <<'PY'
from importlib.metadata import requires
from packaging.requirements import Requirement

for entry in requires("neurad-studio"):
    requirement = Requirement(entry)
    if requirement.name != "gsplat" and (not requirement.marker or requirement.marker.evaluate()):
        print(entry)
PY
python -m pip install -r "$deps" \
    'gsplat @ git+https://github.com/carlinds/splatad.git@6e31ad766d39e0c33f9034a2ed772d51364b2343' \
    'torch==2.4.0' 'torchvision==0.19.0' 'torchmetrics[image]==1.9.0' \
    'dataclass-wizard==0.29.3' 'numpy==1.24.2' 'numpy-quaternion==2023.0.4' 'scipy==1.15.3' 'ijson==3.4.0.post0' 'ultralytics==8.4.174'
export MAX_JOBS="${MAX_JOBS:-4}"
python -c 'from gsplat.cuda._backend import _C; assert _C is not None; from nerfstudio.configs.method_configs import method_configs; assert "splatad" in method_configs'
