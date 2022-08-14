# Copyright 2020 Huawei Technologies Co., Ltd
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
""" test_clip_func """
import numpy as np

import mindspore as ms
import mindspore.context as context
import mindspore.ops.operations as P
import mindspore.ops.functional as F
from mindspore import Tensor
from mindspore.nn import Cell
from ....mindspore_test_framework.mindspore_test import mindspore_test
from ....mindspore_test_framework.pipeline.forward.compile_forward \
    import pipeline_for_compile_forward_ge_graph_for_case_by_case_config_input_list
from ....mindspore_test_framework.pipeline.forward.verify_exception \
    import pipeline_for_verify_exception_for_case_by_case_config

context.set_context(mode=context.GRAPH_MODE)


def test_clip_by_value():
    x = Tensor(np.random.randint(0, 10, [2, 3, 4]), ms.float32)

    min_int = 2
    min_float = 2.0
    min_tensor = Tensor(2, ms.float32)
    max_int = 8
    max_float = 8.0
    max_tensor = Tensor(8, ms.float32)
    
    for minn in [min_int, min_float, min_tensor]:
        for maxx in [max_int, max_float, max_tensor]:
            clip_result = F.clip_by_value(x, minn, maxx)
            assert (clip_result >= minn).all() and (clip_result <= maxx).all()


def test_clip_list_by_value():
    tensor_list = [Tensor(np.random.randint(0, 10, [2, 3, 4]), ms.float32),
                   Tensor(np.random.randint(0, 10, [2, 3, 4]), ms.float32),
                   Tensor(np.random.randint(0, 10, [2, 3, 4]), ms.float32),
                   Tensor(np.random.randint(0, 10, [2, 3, 4]), ms.float32),]
    clip_results = F.clip_list_by_value(tensor_list, 2, 8)
    for r in clip_results:
        assert (r >= 2).all() and (r <= 8).all()


def test_clip_by_norm():
    x = Tensor(np.random.randint(0, 10, [5, 5]), ms.float32)

    max_norm_tensor_int32 = Tensor(5, ms.int32)
    max_norm_tensor_float16 = Tensor(5, ms.float16)
    max_norm_tensor_float32 = Tensor(5, ms.float32)
    max_norm_tensor_float32_1D = Tensor([5], ms.float32)
    max_norm_tensor_float32_broadcast = Tensor([[5]], ms.float32)
    max_norm_value_float = 5.0
    max_norm_value_int = 5

    axis_None = None
    axis_int = 1
    axis_tuple = (0, 1)
    axis_list = [0, 1]
    axis_tuple_neg = (-2, -1)
    axis_list_neg = [-2, -1]

    norm_type_int = 2
    norm_type_float = 2.0
    norm_type_tensor_0D = Tensor(2, ms.float32)
    norm_type_tensor_1D = Tensor([2], ms.float32)

    max_norms = [max_norm_tensor_int32, max_norm_tensor_float16, max_norm_tensor_float32, 
                max_norm_tensor_float32_1D, max_norm_tensor_float32_broadcast, max_norm_value_float, max_norm_value_int]
    axises = [axis_None, axis_int, axis_tuple, axis_list, axis_tuple_neg, axis_list_neg]
    norm_types = [norm_type_int, norm_type_float, norm_type_tensor_0D, norm_type_tensor_1D]

    for max_norm in max_norms:
        for axis in axises:
            for norm_type in norm_types:
                clip_result, tensor_norm = F.clip_by_norm(x, max_norm, axis, norm_type)
                axis = tuple(axis) if isinstance(axis, list) else axis
                assert (F.sqrt((clip_result ** 2).sum(axis=axis)) <= 5).all()


def test_clip_list_by_norm():
    tensor_list = [Tensor(np.random.randint(0, 10, [5, 5]), ms.float32),
                   Tensor(np.random.randint(0, 10, [5, 5]), ms.float32),
                   Tensor(np.random.randint(0, 10, [5, 5]), ms.float32),
                   Tensor(np.random.randint(0, 10, [5, 5]), ms.float32),]

    max_norm = 5
    norm_type = 2
    clip_results, tensor_norm = F.clip_list_by_norm(tensor_list, max_norm, norm_type)
    for r in clip_results:
        assert (F.sqrt((r ** 2).sum()) <= max_norm).all()


class NetWorkClipByValueDimERR(Cell):
    """ NetWorkClipByValueDimERR definition """

    def __init__(self):
        super(NetWorkClipByValueDimERR, self).__init__()

    def construct(self, x):
        min_tensor = Tensor([2,3], ms.float32)
        result = F.clip_by_value(x, min_tensor, 8)
        return result


class NetWorkClipByNormAxisERR1(Cell):
    """ NetWorkClipByNormAxisERR1 definition """

    def __init__(self):
        super(NetWorkClipByNormAxisERR1, self).__init__()

    def construct(self, x):
        axis = (0, 1.0)
        result = F.clip_by_norm(x, 5, axis, 2)
        return result


class NetWorkClipByNormAxisERR2(Cell):
    """ NetWorkClipByNormAxisERR2 definition """

    def __init__(self):
        super(NetWorkClipByNormAxisERR2, self).__init__()

    def construct(self, x):
        axis = (0, 2)
        result = F.clip_by_norm(x, 5, axis, 2)
        return result


class NetWorkClipByNormAxisERR3(Cell):
    """ NetWorkClipByNormAxisERR3 definition """

    def __init__(self):
        super(NetWorkClipByNormAxisERR3, self).__init__()

    def construct(self, x):
        axis = (0, 0)
        result = F.clip_by_norm(x, 5, axis, 2)
        return result


class NetWorkClipByNormDimERR1(Cell):
    """ NetWorkClipByNormDimERR1 definition """

    def __init__(self):
        super(NetWorkClipByNormDimERR1, self).__init__()

    def construct(self, x):
        max_norm = Tensor([5, 6], ms.float32)
        result = F.clip_by_norm(x, max_norm, 2)
        return result


class NetWorkClipByNormDimERR2(Cell):
    """ NetWorkClipByNormDimERR2 definition """

    def __init__(self):
        super(NetWorkClipByNormDimERR2, self).__init__()

    def construct(self, x):
        norm_type = Tensor([2, 3], ms.float32)
        result = F.clip_by_norm(x, 5, norm_type)
        return result


test_cases_for_verify_exception = [
    ('ClipByValueDimERR', {
        'block': (NetWorkClipByValueDimERR(), {'exception': ValueError}),
        'desc_inputs': [Tensor(np.ones([5, 5], np.int32)), ],
    }),
    ('ClipByNormAxisERR1', {
        'block': (NetWorkClipByNormAxisERR1(), {'exception': ValueError}),
        'desc_inputs': [Tensor(np.ones([5, 5], np.int32)), ],
    }),
    ('ClipByNormAxisERR2', {
        'block': (NetWorkClipByNormAxisERR2(), {'exception': ValueError}),
        'desc_inputs': [Tensor(np.ones([5, 5], np.int32)), ],
    }),
    ('ClipByNormAxisERR3', {
        'block': (NetWorkClipByNormAxisERR3(), {'exception': ValueError}),
        'desc_inputs': [Tensor(np.ones([5, 5], np.int32)), ],
    }),
    ('ClipByNormDimERR1', {
        'block': (NetWorkClipByNormDimERR1(), {'exception': ValueError}),
        'desc_inputs': [Tensor(np.ones([5, 5], np.int32)), ],
    }),
    ('ClipByNormDimERR2', {
        'block': (NetWorkClipByNormDimERR2(), {'exception': ValueError}),
        'desc_inputs': [Tensor(np.ones([5, 5], np.int32)), ],
    }),
]


@mindspore_test(pipeline_for_verify_exception_for_case_by_case_config)
def test_check_exception():
    """
    Feature: test list getitem exception
    Description: test list getitem exception
    Expectation: throw errors
    """
    return test_cases_for_verify_exception