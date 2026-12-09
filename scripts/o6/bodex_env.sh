# Source from the isolated workspace after installation.
export O6_WORK="$PWD"
export CONDA_PREFIX="$O6_WORK/botool" CUDA_HOME="$O6_WORK/botool"
export PATH="$O6_WORK/boenv/bin:$CONDA_PREFIX/bin:$PATH"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CONDA_PREFIX/include"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${O6_GPU:?set one GPU index}" TORCH_CUDA_ARCH_LIST=8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
export PYTHONPATH="$O6_WORK/BODex/src:$O6_WORK/BODex/src/curobo/geom/cpp"
export SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+g06b9a3c
