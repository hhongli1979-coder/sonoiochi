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
"""LLMBoost APIs."""

from mindspore import load_checkpoint
from mindspore.common import Tensor
from mindspore.nn import Cell

class LLMBoost(Cell):
    r"""
    Implements an LLM in a single kernel.
    it forwards the python function to the C++ binded object
    """
    def __init__(self, config):
        r"""
        initialize the parameters of the llm binder.
        config is simply the config object of the model
        """
        from mindspore._c_expression import LLMBoostBinder
        super().__init__()
        print("============================")
        print("Initializing pybind executor")
        print("==========-=================")
        self.training = False
        self.config = config
        self.binder = LLMBoostBinder(config.model_type)
        self.binder.init(config.to_dict())

    def construct(self, tokens: Tensor, batch_valid_length=None, batch_index=None):
        ret = self.binder.forward([tokens, batch_valid_length])
        return Tensor(ret[0])

    def load_ckpt(self, ckpt_filename):
        print("============================")
        print("LLMBoost::load_ckpt")
        print("============================")
        checkpoint_dictionary = load_checkpoint(ckpt_filename)
        self.binder.set_weights(checkpoint_dictionary)

    def add_flags(self, is_first_iteration=False, training=False):
        self.binder.add_flags(is_first_iteration)
