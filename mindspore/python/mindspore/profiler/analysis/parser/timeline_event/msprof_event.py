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
from typing import Dict, List, Optional

from mindspore.profiler.parser.ascend_analysis.constant import Constant
from mindspore.profiler.analysis.parser.timeline_event.base_event import BaseEvent


class MsporfEvent(BaseEvent):
    """Msprof event class."""

    def __init__(self, data: Dict):
        super().__init__(data)
        self._pre: Optional[BaseEvent] = None
        self._next: List[BaseEvent] = []

    @property
    def te(self) -> Decimal:
        return self.ts + self.dur

    @property
    def pre(self) -> BaseEvent:
        return self._pre

    @pre.setter
    def pre(self, event: BaseEvent) -> None:
        self._pre = event

    @property
    def next(self) -> List[BaseEvent]:
        return self._next

    @next.setter
    def next(self, event: BaseEvent) -> None:
        self._next.append(event)

    def is_flow_start_event(self) -> bool:
        return self._origin_data.get("cat") == Constant.HOST_TO_DEVICE and \
            self._origin_data.get("ph") == Constant.START_FLOW

    def is_flow_end_event(self) -> bool:
        return self._origin_data.get("cat") == Constant.HOST_TO_DEVICE and \
            self._origin_data.get("ph") == Constant.END_FLOW

    def is_m_event(self) -> bool:
        return self._origin_data.get("ph") == Constant.META_EVENT

    def is_x_event(self) -> bool:
        return self._origin_data.get("ph") == Constant.COMPLETE_EVENT

    def is_i_event(self) -> bool:
        return self._origin_data.get("ph") == Constant.INSTANT_EVENT

    def is_c_event(self) -> bool:
        return self._origin_data.get("ph") == Constant.COUNTER_EVENT
