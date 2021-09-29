# Copyright 2021 Huawei Technologies Co., Ltd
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
"""st for optimize."""

import pytest
import numpy as onp
import scipy as osp

import mindspore.numpy as mnp
import mindspore.scipy as msp
from mindspore import context

from .utils import to_tensor, match_array

context.set_context(mode=context.PYNATIVE_MODE)


def himmelblau(np, t="ms"):
    def ms_func(x, y):
        return (x ** 2 + y - 11.) ** 2 + (x + y ** 2 - 7.) ** 2

    def numpy_func(p):
        x, y = p
        return (x ** 2 + y - 11.) ** 2 + (x + y ** 2 - 7.) ** 2

    if t == "ms":
        func = ms_func
    else:
        func = numpy_func
    return func


def matyas(np, t="ms"):
    def ms_func(x, y):
        return 0.26 * (x ** 2 + y ** 2) - 0.48 * x * y

    def numpy_func(p):
        x, y = p
        return 0.26 * (x ** 2 + y ** 2) - 0.48 * x * y

    if t == "ms":
        func = ms_func
    else:
        func = numpy_func
    return func


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('maxiter, func, x0', [(100, himmelblau, onp.zeros(2)),
                                               (100, matyas, onp.ones(2))])
def test_bfgs(maxiter, func, x0):
    x0_tensor = to_tensor(x0)
    ms_res = msp.optimize.minimize(func(mnp, "ms"), x0_tensor, method='BFGS',
                                   options=dict(maxiter=maxiter, gtol=1e-6)).x
    scipy_res = osp.optimize.minimize(func(onp, "np"), x0, method='BFGS').x
    match_array(ms_res.asnumpy(), scipy_res, error=5)
