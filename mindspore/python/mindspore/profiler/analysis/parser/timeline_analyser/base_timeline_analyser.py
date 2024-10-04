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

from abc import ABC, abstractmethod
from typing import List, Dict, Any

from mindspore.profiler.analysis.parser.timeline_event.timeline_event_recorder import TimelineProcessEvents


class BaseTimelineAnalyser(ABC):
    """Base class for all trace analysers."""

    def __init__(self):
        self.process_events: Dict[int, TimelineProcessEvents] = {}

    @abstractmethod
    def analyse(self, data: Any) -> None:
        """Analyse the input data and populate the events list."""
        pass

    def get_chrome_trace_events(self) -> List[Dict]:
        """Return the chrome trace events."""
        if not self.process_events:
            return []
        for process in self.process_events.values():
            return process.get_all_events_by_timeline_format()

    def get_process_event(self) -> Dict[int, TimelineProcessEvents]:
        return self.process_events
