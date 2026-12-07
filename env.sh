# source this before anything: keeps all caches/env on project space (home quota is 10GB)
P=/projectnb/rlvn/students/alexiosk/final_proj
export CONDA_PKGS_DIRS=$P/.cache/conda_pkgs
export PIP_CACHE_DIR=$P/.cache/pip
export HF_HOME=$P/.cache/hf
export HF_DATASETS_CACHE=$P/.cache/hf/datasets
export HUGGINGFACE_HUB_CACHE=$P/.cache/hf/hub
export TORCH_HOME=$P/.cache/torch
export XDG_CACHE_HOME=$P/.cache/xdg
export MPLCONFIGDIR=$P/.cache/xdg/mpl
export SDL_VIDEODRIVER=dummy
export MUJOCO_GL=egl
source /projectnb/rlvn/students/alexiosk/miniconda3/etc/profile.d/conda.sh
[ -d $P/.env ] && conda activate $P/.env
