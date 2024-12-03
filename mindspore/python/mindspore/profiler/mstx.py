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
""" MSTX class for NPU profiling """
import mindspore
from mindspore import log as logging
import mindspore._c_expression as c_expression


class mstx:
    """MSTX class provides profiling tools for marking and tracing on NPU"""

    @staticmethod
    def mark(message: str = "", stream=None):
        """Add a marker point in profiling
        
        Args:
            message: Description for the marker
            stream: NPU stream for async execution
        """
        if stream:
            if isinstance(stream, mindspore.hal.Stream):
                stream = stream.device_stream
                c_expression.mstx_mark(message, stream)
            else:
                logging.warning("Invalid stream for mstx.mark func. Please input valid stream.")
        else:
            c_expression.mstx_mark(message)

    @staticmethod
    def range_start(message: str, stream=None) -> int:
        """Start a profiling range
        
        Args:
            message: Description for the range
            stream: NPU stream for async execution
            
        Returns:
            Range ID for range_end
        """
        if not message:
            logging.warning("Invalid message for mstx.range_start func. Please input valid message string.")
            return 0
        if stream:
            if isinstance(stream, mindspore.hal.Stream):
                stream = stream.device_stream
                return c_expression.mstx_range_start(message, stream)
            else:
                logging.warning("Invalid stream for mstx.range_start func. Please input valid stream.")
                return 0
        else:
            return c_expression.mstx_range_start(message)

    @staticmethod
    def range_end(range_id: int):
        """End a profiling range
        
        Args:
            range_id: Range ID from range_start
        """
        if not isinstance(range_id, int):
            logging.warning(
                "Invalid message for mstx.range_start func. Please input return value from mstx.range_start."
            )
            return
        c_expression.mstx_range_end(range_id)
