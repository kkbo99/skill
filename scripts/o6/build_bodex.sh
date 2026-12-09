#!/usr/bin/env bash
set -eu
source ./bodex_env.sh
python compat.py
tools/bin/uv pip install --python boenv/bin/python --no-deps ./torch_scatter-*.whl
tools/bin/uv pip freeze --python boenv/bin/python > bo.freeze
python -c 'import torch,torch_scatter; print(torch.__version__,torch.cuda.get_device_name())'
(cd BODex/src/curobo/geom/cpp && sed "s/-std=c++11/-std=c++17/g" setup.py > setup_o6.py && python setup_o6.py build_ext --inplace) > coal-build.log 2>&1 &
coal=$!
(cd BODex && python setup.py build_ext --inplace) > cuda-build.log 2>&1 &
cuda=$!
wait "$coal"
wait "$cuda"
python -c 'import torch, coal_openmp_wrapper, curobo.curobolib.geom_cu'
