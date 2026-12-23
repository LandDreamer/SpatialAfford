#!/usr/bin/env bash
# Source this file. SPATIALAFFORD_REPRO_ENV may override the virtualenv location.
set -euo pipefail

_spatialafford_env="${SPATIALAFFORD_REPRO_ENV:-.venv}"
if [[ ! -x "${_spatialafford_env}/bin/python" ]]; then
    echo "Missing reproduction environment: ${_spatialafford_env}" >&2
    return 1 2>/dev/null || exit 1
fi

source "${_spatialafford_env}/bin/activate"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# System CUDA/cuDNN libraries can silently override the versions bundled with the
# pinned PyTorch wheel. Put every wheel-provided NVIDIA library first.
_spatialafford_site="$(${VIRTUAL_ENV}/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
_spatialafford_cuda_libs=""
for _spatialafford_dir in "${_spatialafford_site}"/nvidia/*/lib; do
    [[ -d "${_spatialafford_dir}" ]] || continue
    _spatialafford_cuda_libs="${_spatialafford_cuda_libs:+${_spatialafford_cuda_libs}:}${_spatialafford_dir}"
done
_spatialafford_system_libs="${VIRTUAL_ENV}/system-libs/usr/lib/x86_64-linux-gnu"
if [[ -d "${_spatialafford_system_libs}" ]]; then
    _spatialafford_cuda_libs="${_spatialafford_cuda_libs:+${_spatialafford_cuda_libs}:}${_spatialafford_system_libs}"
fi
export LD_LIBRARY_PATH="${_spatialafford_cuda_libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

unset _spatialafford_env _spatialafford_site _spatialafford_cuda_libs
unset _spatialafford_dir _spatialafford_system_libs
