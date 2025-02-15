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

"""Defines custom autograd function with functional form."""

from mindspore._c_expression import FunctionBase as FunctionBase_
from mindspore.common.tensor import Tensor
from typing import Any

__all__ = ['Function']

class Function(FunctionBase_):
    @staticmethod
    def forward(ctx: Any, *args: Any, **kwars: Any) -> Any:
        raise NotImplementedError("forward function should be customized.")

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        raise NotImplementedError("backward function should be customized.")

    @classmethod
    def apply(cls, *args, **kwargs):
        return super().apply(cls, *args, **kwargs)
    
    def save_for_backward(self, *tensors: Tensor):
        self.to_save = tensors
    
    def mark_dirty(self, *args: Tensor):
        self.dirty_tensors = args

    def mark_non_differentiable(self, *args: Tensor):
        self.non_differentiable = args
