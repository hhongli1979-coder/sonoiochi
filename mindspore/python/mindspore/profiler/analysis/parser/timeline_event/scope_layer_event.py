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
# ============================================================================"""

from decimal import Decimal

from mindspore.profiler.parser.ascend_analysis.constant import Constant
from mindspore.profiler.analysis.parser.timeline_event.base_event import BaseEvent
from mindspore.profiler.analysis.parser.timeline_event.timeline_format_creator import TraceFormatCreator


class ScopeLayerEvent(BaseEvent):
    """Scope event class."""

    @BaseEvent.te.setter
    def te(self, value: Decimal):
        self._origin_data["te"] = value

    @property
    def dur(self) -> Decimal:
        return self.te - self.ts

    @property
    def pid(self) -> int:
        return int(Constant.SCOPE_LAYER_PID)

    @property
    def ph(self) -> str:
        return Constant.COMPLETE_EVENT

    def to_trace_format(self) -> dict:
        return TraceFormatCreator.create_x_event(self)
