#!/bin/bash

# 执行 build.sh
bash build.sh -e ascend -j32

# 卸载 mindspore 并选择 yes 自动确认
yes | pip uninstall mindspore

cd output

# 安装所有以 mindspore- 开头的包
pip install m*.whl

cd ..

#pytest -vra --disable-warnings tests/st/ops/test_ops_index_fill_scalar.py

#pytest -vra --disable-warnings tests/st/ops/test_ops_index_fill_tensor.py

# pytest -vra --disable-warnings tests/st/ops/test_ops_index_copy.py

pytest -vra -s --disable-warnings tests/st/ops/test_mint_range.py
