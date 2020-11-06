# Copyright 2019 Huawei Technologies Co., Ltd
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
# ==============================================================================
"""Built-in iterators.
"""
from mindspore.common.tensor import Tensor
import mindspore._c_dataengine as cde
from mindspore import log as logger


class Iterator:
    """
    The Iterator
    """

    def __init__(self, input_dataset, num_epochs=-1, output_numpy=False):
        if input_dataset.cpp_dataset is not None:
            self._runtime_context = cde.PythonRuntimeContext()
            self._runtime_context.Init()
            consumer = cde.PythonIteratorConsumer(num_epochs)
            consumer.Init(input_dataset.cpp_dataset)
            self._runtime_context.AssignConsumer(consumer)
            self._iterator = self._runtime_context.GetConsumer()
            self._transform_tensor = lambda t: t.as_array()
            if not output_numpy:
                self._transform_tensor = lambda t: Tensor(t)
        self._index = 0

    def __iter__(self):
        return self

    def _get_next(self):
        pass

    def __next__(self):
        data = self._get_next()
        if not data:
            if self._index == 0:
                logger.warning("No records available.")
            raise StopIteration
        self._index += 1
        return data


class DictIterator(Iterator):
    """
    The Iterator with dict type.
    """

    def _get_next(self):
        return {k: self._transform_tensor(t) for k, t in self._iterator.GetNextAsMap().items()}


class TupleIterator(Iterator):
    """
    The Iterator with list type.
    """

    def _get_next(self):
        return [self._transform_tensor(t) for t in self._iterator.GetNextAsList()]
