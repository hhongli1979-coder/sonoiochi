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

import mindspore._c_dataengine as cde
from mindspore import log as logger


class Iterator:
    """
The Iterator with dict type.
"""

    def __init__(self, input_dataset):
        if input_dataset.cpp_dataset is not None:
            self._runtime_context = cde.PythonRuntimeContext()
            self._runtime_context.Init()
            consumer = cde.PythonIteratorConsumer(-1)
            consumer.Init(input_dataset.cpp_dataset)
            self._runtime_context.AssignConsumer(consumer)
            self._iterator = self._runtime_context.GetConsumer()
        self._index = 0

    def __iter__(self):
        return self

    def __del__(self):
        print("DEL")


class DictIterator(Iterator):
    """
    The Iterator with dict type.
    """

    def __next__(self):
        data = {k: v.as_array() for k, v in self._iterator.GetNextAsMap().items()}
        if not data:
            if self._index == 0:
                logger.warning("No records available.")
            raise StopIteration
        self._index += 1
        return data


class TupleIterator(Iterator):
    """
    The Iterator with list type.
    """

    def __next__(self):
        data = [t.as_array() for t in self._iterator.GetNextAsList()]
        if not data:
            if self._index == 0:
                logger.warning("No records available.")
            raise StopIteration
        self._index += 1
        return data
