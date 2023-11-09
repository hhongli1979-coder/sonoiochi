# Copyright 2022 Huawei Technologies Co., Ltd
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
""" test fork. """
import platform
import pytest
import mindspore as ms
import mindspore.ops as ops
import mindspore.multiprocessing as mp
import numpy as np


def subprocess(mode, i, q):
    ms.set_context(mode=mode)
    x = q.get()
    y = ops.log(x)
    assert np.allclose(y.asnumpy(), np.log(2), 1e-3), "subprocess id:{i}"


@pytest.mark.level0
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_fork(mode):
    """
    Feature: Fork test
    Description: Test multiprocessing with fork
    Expectation: No exception
    """
    if platform.system() != 'Linux':
        return
    ms.set_context(mode=mode)
    x = ms.Tensor(2, dtype=ms.float32)
    y = ops.log(x)
    assert np.allclose(y.asnumpy(), np.log(2), 1e-3)

    mp.set_start_method('fork', force=True)
    processes = []
    for i in range(4):
        q = mp.Queue()
        p = mp.Process(target=subprocess, args=(mode, i, q))
        p.start()
        processes.append((p, i, q))

    for (p, i, q) in processes:
        q.put(ms.Tensor(2, dtype=ms.float32))
        p.join(5) # timeout:5s
        assert p.exitcode == 0, f"child process idx:{i}, exitcode:{p.exitcode}"
