# Copyright 2023 Huawei Technologies Co., Ltd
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

from decimal import Decimal
from typing import Dict
from abc import ABC


class BaseEvent(ABC):
    """Base class for all event types."""

    def __init__(self, data: Dict):
        if not isinstance(data, dict):
            raise TypeError("Input data must be dict.")
        self._origin_data = data

    @property
    def origin_data(self) -> Dict:
        return self._origin_data

    @property
    def ts(self) -> Decimal:
        return Decimal(self._origin_data.get("ts", 0))

    @property
    def te(self) -> Decimal:
        return Decimal(self._origin_data.get("te", 0))

    @property
    def pid(self) -> int:
        return int(self._origin_data.get("pid", 0))

    @property
    def tid(self) -> int:
        return int(self._origin_data.get("tid", 0))

    @property
    def dur(self) -> Decimal:
        return Decimal(self._origin_data.get("dur", 0))

    @property
    def name(self) -> str:
        return self._origin_data.get("name", "")

    @property
    def flow_id(self) -> int:
        return int(self._origin_data.get("id"))

    @property
    def ph(self) -> str:
        return self._origin_data.get("ph")

    @property
    def cat(self) -> str:
        return self._origin_data.get("cat")

    @property
    def args(self) -> str:
        return self._origin_data.get("args")

    @property
    def unique_id(self) -> str:
        return f"{self.pid}-{self.tid}-{self.ts}"

    def to_trace_format(self) -> dict:
        return self._origin_data
