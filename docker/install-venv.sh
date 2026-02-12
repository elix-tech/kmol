#!/bin/env -S bash --login

cd /opt/src

echo " -o- Activate kmol environment"
conda activate kmol

echo " -o- Installing kmol package"
export TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX"
pip install --no-build-isolation .

cd /opt
rm -rf src
