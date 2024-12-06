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

"""
wait to supply
"""

from mindspore.runtime.executor import launch_blocking
from mindspore.runtime.stream import Stream, synchronize, set_cur_stream, current_stream, default_stream,\
                                 communication_stream, StreamCtx
from mindspore.runtime.event import Event
from mindspore.runtime.memory import memory_stats, memory_reserved, max_memory_reserved, empty_cache,\
                                 reset_peak_memory_stats, memory_summary, memory_allocated,\
                                 max_memory_allocated, reset_max_memory_reserved, reset_max_memory_allocated
from .executor import launch_blocking

__all__ = [
    "launch_blocking", "Event", "communication_stream", "Stream", "synchronize",
    "set_cur_stream", "current_stream", "default_stream", "StreamCtx", "memory_stats", "memory_reserved", "max_memory_reserved", "empty_cache", "reset_peak_memory_stats",
    "memory_summary", "memory_allocated", "max_memory_allocated", "reset_max_memory_reserved",
    "reset_max_memory_allocated
]

__all__.sort()
