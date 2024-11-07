# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import os

from tests import mark_utils


@mark_utils.arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='allcards',
    essential_mark='unessential',
)
def test_all_gather_matmul():
    status = os.system(
        'export HCCL_DETERMINISTIC=true '
        '&& msrun --worker_num 8 --local_worker_num 8 --join True pytest -vra tests/st/ops/parallel/all_gather_matmul.py'
    )
    assert status == 0


@mark_utils.arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='allcards',
    essential_mark='unessential',
)
def test_matmul_reduce_scatter():
    status = os.system(
        'export HCCL_DETERMINISTIC=true '
        '&& msrun --worker_num 8 --local_worker_num 8 --join True pytest -vra tests/st/ops/parallel/matmul_reduce_scatter.py'
    )
    assert status == 0
