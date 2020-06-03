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

""" resolved ops """
import inspect

from mindspore.ops.operations.ops_resolver import ResolveOp

ops_selector = ResolveOp.new_ops_selector("mindspore.ops.operations", "mindspore.nn.composite_ops")
opt_selector = ResolveOp.new_ops_selector("mindspore.nn.optim", "mindspore.nn.composite_ops")
nn_selector = ResolveOp.new_ops_selector("mindspore.nn", "mindspore.nn.composite_ops")

@nn_selector
class BatchNorm2d:
    def __call__(self, *args):
        pass

@ops_selector
class ReLU:
    def __call__(self, *args):
        pass

@ops_selector
class ReduceMean:
    def __call__(self, *args):
        pass

@ops_selector
class BiasAdd:
    def __call__(self, *args):
        pass

@ops_selector
class FusedBatchNorm:
    def __call__(self, *args):
        pass

@ops_selector
class ApplyMomentum:
    def __call__(self, *args):
        pass

@ops_selector
class SoftmaxCrossEntropyWithLogits:
    def __call__(self, *args):
        pass

@ops_selector
class LogSoftmax:
    def __call__(self, *args):
        pass

@ops_selector('W')
class Tanh:
    def __call__(self, *args):
        pass

@ops_selector('W')
class Gelu:
    def __call__(self, *args):
        pass

@ops_selector('W')
class LayerNorm:
    def __call__(self, *args):
        pass

@ops_selector('W')
class Softmax:
    def __call__(self, *args):
        pass

@ops_selector
class LambUpdateWithLR:
    def __call__(self, *args):
        pass

@ops_selector
class LambNextMV:
    def __call__(self, *args):
        pass
