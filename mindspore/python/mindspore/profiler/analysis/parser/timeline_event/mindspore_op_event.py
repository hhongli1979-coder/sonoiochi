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

import struct
from enum import Enum
from decimal import Decimal
from typing import Dict, Optional, List

from mindspore.profiler.parser.ascend_analysis.constant import Constant
from mindspore.profiler.analysis.time_converter import TimeConverter
from mindspore.profiler.analysis.parser.timeline_event.base_event import BaseEvent
from mindspore.profiler.analysis.parser.timeline_event.timeline_format_creator import TraceFormatCreator


class MindSporeOpEnum(Enum):
    """MindSporeOp index enum"""
    START_NS = 0
    END_NS = 1
    SEQUENCE_NUMBER = 2
    PROCESS_ID = 3
    START_THREAD_ID = 4
    END_THREAD_ID = 5
    FORWARD_THREAD_ID = 6
    FLOW_ID = 7
    STEP_ID = 8
    LEVEL = 9
    IS_ASYNC = 10


class MindSporeOpEvent(BaseEvent):
    """MindSpore operation event class."""

    _tlv_type_dict = {
        Constant.OP_NAME: 3, Constant.INPUT_SHAPES: 5, Constant.INPUT_DTYPES: 4,
        Constant.CALL_STACK: 6, Constant.MODULE_HIERARCHY: 7, Constant.FLOPS: 8,
        Constant.CUSTOM_INFO: 9
    }
    _fix_data_format = "<3q6Qb?"

    def __init__(self, data: Dict):
        super().__init__(data)
        self.fix_size_data = struct.unpack(self._fix_data_format, self._origin_data.get(Constant.FIX_SIZE_BYTES))
        self._ts_cache = None
        self._te_cache = None
        self._dur_cache = None
        self._custom_info_cache = ""
        self._args_cache = None
        self._pre: Optional[BaseEvent] = None
        self._next: List[BaseEvent] = []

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
    def next(self, event: List[BaseEvent]) -> None:
        self._next = event

    @property
    def ts_raw(self) -> int:
        return self.fix_size_data[MindSporeOpEnum.START_NS.value]

    @property
    def te_raw(self) -> int:
        return self.fix_size_data[MindSporeOpEnum.END_NS.value]

    @property
    def ts(self) -> Decimal:
        if not self._ts_cache:
            self._ts_cache = TimeConverter.convert_syscnt_to_timestamp_us(
                self.fix_size_data[MindSporeOpEnum.START_NS.value]
            )
        return self._ts_cache

    @property
    def te(self) -> Decimal:
        if not self._te_cache:
            self._te_cache = TimeConverter.convert_syscnt_to_timestamp_us(
                self.fix_size_data[MindSporeOpEnum.END_NS.value]
            )
        return self._te_cache

    @property
    def dur(self) -> Decimal:
        if not self._dur_cache:
            self._dur_cache = self.te - self.ts
        return self._dur_cache

    @property
    def pid(self) -> int:
        return int(Constant.MINDSPORE_PID)

    @property
    def tid(self) -> int:
        return int(self.fix_size_data[MindSporeOpEnum.START_THREAD_ID.value])

    @property
    def flow_id(self) -> int:
        return int(self.fix_size_data[MindSporeOpEnum.FLOW_ID.value])

    @property
    def name(self) -> str:
        return str(self._origin_data.get(self._tlv_type_dict.get(Constant.OP_NAME), ""))

    @property
    def step(self) -> int:
        return int(self.fix_size_data[MindSporeOpEnum.STEP_ID.value])

    @property
    def level(self) -> int:
        return int(self.fix_size_data[MindSporeOpEnum.LEVEL.value])

    @property
    def ph(self) -> str:
        return Constant.COMPLETE_EVENT if self.dur > 0 else Constant.INSTANT_EVENT

    @property
    def custom_info(self) -> str:
        if not self._custom_info_cache:
            self._process_args()
        return self._custom_info_cache

    @property
    def args(self) -> Dict:
        if not self._args_cache:
            self._process_args()
        return self._args_cache

    def _process_args(self) -> None:
        self._args_cache = {
            Constant.SEQUENCE_NUMBER: int(self.fix_size_data[MindSporeOpEnum.SEQUENCE_NUMBER.value]),
            Constant.FORWARD_THREAD_ID: int(self.fix_size_data[MindSporeOpEnum.FORWARD_THREAD_ID.value])
        }
        for type_name, type_id in self._tlv_type_dict.items():
            if type_name == Constant.OP_NAME or type_id not in self._origin_data:
                continue
            value = self._origin_data.get(type_id)
            if type_name in {Constant.INPUT_SHAPES, Constant.INPUT_DTYPES, Constant.CALL_STACK}:
                self._args_cache[type_name] = value.replace("|", "\r\n")
            elif type_name == Constant.CUSTOM_INFO and value:
                custom_info = {pair.split(':')[0]: pair.split(':')[1] for pair in value.split(';')}
                self._args_cache[type_name] = custom_info
                self._custom_info_cache = custom_info.__str__()
            else:
                self._args_cache[type_name] = value

    def to_trace_format(self) -> dict:
        if self.ph == Constant.COMPLETE_EVENT:
            return TraceFormatCreator.create_x_event(self, "cpu_op")
        if self.ph == Constant.INSTANT_EVENT:
            return TraceFormatCreator.create_i_event(self)
