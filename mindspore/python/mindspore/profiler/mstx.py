# Copyright 2020-2024 Huawei Technologies Co., Ltd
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
""" mstx class """
import mindspore
import mindspore._c_expression as c_expression
from mindspore import log as logging


class mstx:

    def mark(self, message: str = ""):
        c_expression.mstx_mark(message)

    @staticmethod
    def range_start(message: str, stream=None) -> int:
        if not message:
            logging.warning("Invalid message for mstx.range_start func. Please input valid message string.")
            return 0
        if stream:
            if isinstance(stream, mindspore.hal.Stream):
                stream = stream.npu_stream
                return c_expression.mstx_range_start(message, stream)
            else:
                logging.warning("Invalid stream for mstx.range_start func. Please input valid stream.")
                return 0
        else:
            return c_expression.mstx_range_start(message)

    @staticmethod
    def range_end(range_id: int):
        if not isinstance(range_id, int):
            logging.warning(
                "Invalid message for mstx.range_start func. Please input return value from mstx.range_start."
            )
            return
        c_expression.mstx_range_end(range_id)

    @staticmethod
    def mstx_range(message: str, stream=None):
        def wrapper(func):
            def inner(*args, **kargs):
                range_id = mstx.range_start(message, stream)
                ret = func(*args, **kargs)
                mstx.range_end(range_id)
                return ret
            return inner
        return wrapper
