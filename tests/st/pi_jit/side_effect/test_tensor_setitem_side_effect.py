# Copyright 2025 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

'''test Tensor setitem side-effect'''

import mindspore
from mindspore import jit, nn, ops, Tensor
from tests.mark_utils import arg_mark
from tests.st.pi_jit.share.utils import assert_executed_by_graph_mode, assert_equal


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_kvcache_tensor_setitem_v1():
    """
    Feature: Tensor setitem side-effect.
    Description: Tensor setitem by slice.
    Expectation: No graph break, side-effect restored correctly.
    """

    class Attention(nn.Cell):
        def __init__(self):
            super().__init__()
            self.kvcache = ops.zeros((2, 3, 4), dtype=mindspore.float32)

        def construct(self, x: Tensor, start_pos: int) -> Tensor:
            B = x.shape[0]
            seq_len = x.shape[1]
            end_pos = start_pos + seq_len
            kv = x * 2
            self.kvcache[:B, start_pos:end_pos] = self.norm(kv)
            return kv

        def norm(self, x: Tensor) -> Tensor:
            return x + 1

    class Model(nn.Cell):
        def __init__(self):
            super().__init__()
            self.attn = Attention()

        def construct(self, x: Tensor, start_pos: int) -> Tensor:
            return x + self.attn(x, start_pos)

    model = Model()
    x = ops.randn((2, 3, 4), dtype=mindspore.float32)
    o1 = model(x, 0)

    compiled_model = Model()
    compiled_model.construct = jit(compiled_model.construct, capture_mode='bytecode', fullgraph=True)
    o2 = compiled_model(x, 0)

    assert_equal(o1, o2)
    assert_equal(model.attn.kvcache, compiled_model.attn.kvcache)
    assert_executed_by_graph_mode(compiled_model.construct)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_kvcache_tensor_setitem_and_getitem():
    """
    Feature: 1.Lift Tensor attribute to graph input; 2.Tensor setitem side-effect.
    Description: self.kvcache is a Tensor, test Tensor setitem + Tensor getitem.
    Expectation: No graph break, side-effect restored correctly.
    """

    class Attention(nn.Cell):
        def __init__(self):
            super().__init__()
            self.kvcache = ops.zeros((2, 3, 4), dtype=mindspore.float32)

        def construct(self, x: Tensor, start_pos: int) -> Tensor:
            B = x.shape[0]
            seq_len = x.shape[1]
            end_pos = start_pos + seq_len
            kv = x * 2
            self.kvcache[:B, start_pos:end_pos] = self.norm(kv)
            return kv + self.kvcache[:B, start_pos:end_pos]

        def norm(self, x: Tensor) -> Tensor:
            return x + 1

    class Model(nn.Cell):
        def __init__(self):
            super().__init__()
            self.attn = Attention()

        def construct(self, x: Tensor, start_pos: int) -> Tensor:
            return x + self.attn(x, start_pos)

    model = Model()
    x = ops.randn((1, 2, 4), dtype=mindspore.float32)
    o1 = model(x, 0)

    compiled_model = Model()
    compiled_model.construct = jit(compiled_model.construct, capture_mode='bytecode', fullgraph=True)
    o2 = compiled_model(x, 0)

    assert_equal(o1, o2)
    assert_equal(model.attn.kvcache, compiled_model.attn.kvcache)
    assert_executed_by_graph_mode(compiled_model.construct)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_kvcache_tensor_setitem_and_getitem_v2():
    """
    Feature: 1.Lift Tensor attribute to graph input; 2.Tensor setitem side-effect.
    Description: self.kvcache is a Dict[int, Tensor], test Tensor setitem + Tensor getitem.
    Expectation: No graph break, side-effect restored correctly.
    """

    class InferenceParams:
        def __init__(self, layer_num: int, batch_size: int, max_seq_len: int, hidden_dim: int):
            self.kvcache = {
                i: ops.zeros((batch_size, max_seq_len, hidden_dim), dtype=mindspore.float32) for i in range(layer_num)
            }

    class Attention(nn.Cell):
        def __init__(self, layer_id: int):
            super().__init__()
            self.layer_id = layer_id

        def construct(self, x: Tensor, inference_params: InferenceParams) -> Tensor:
            B = x.shape[0]
            seq_len = x.shape[1]
            kv = x * 2
            inference_params.kvcache[self.layer_id][:B, 0:seq_len] = self.norm(kv)
            return kv + inference_params.kvcache[self.layer_id][:B, 0:seq_len]

        def norm(self, x: Tensor) -> Tensor:
            return x + 1

    class Model(nn.Cell):
        def __init__(self):
            super().__init__()
            self.attn = Attention(layer_id=0)

        def construct(self, x: Tensor, inference_params: InferenceParams) -> Tensor:
            return x + self.attn(x, inference_params)

    model = Model()
    x = ops.randn((1, 2, 4), dtype=mindspore.float32)
    params_1 = InferenceParams(layer_num=1, batch_size=1, max_seq_len=4, hidden_dim=4)
    o1 = model(x, params_1)

    compiled_model = Model()
    compiled_model.construct = jit(compiled_model.construct, capture_mode='bytecode', fullgraph=True)
    params_2 = InferenceParams(layer_num=1, batch_size=1, max_seq_len=4, hidden_dim=4)
    o2 = compiled_model(x, params_2)

    assert_equal(o1, o2)
    assert_equal(params_1.kvcache, params_2.kvcache)
    assert_executed_by_graph_mode(compiled_model.construct)
