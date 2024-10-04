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

from typing import List, Dict

from mindspore.profiler.analysis.parser.timeline_event.msprof_event import MsporfEvent
from mindspore.profiler.analysis.parser.timeline_analyser.ms_scope_layer_analyser import is_scope_data
from mindspore.profiler.analysis.parser.timeline_analyser.base_timeline_analyser import BaseTimelineAnalyser
from mindspore.profiler.analysis.parser.timeline_event.timeline_event_recorder import TimelineProcessEvents


class AscendMsprofTimelineAnalyser(BaseTimelineAnalyser):
    """Analyser for Ascend MsProf trace data."""

    def __init__(self):
        super().__init__()
        self.msprof_timeline_raw_data = None
        self.cann_to_npu_flow_dict: Dict[int, Dict[str, List[MsporfEvent]]] = {}
        self.scope_data: List[MsporfEvent] = []

    def analyse(self, msprof_timeline_data: List[Dict]) -> None:
        """Analyse MsProf timeline data and generate events."""
        if not msprof_timeline_data:
            return
        self.msprof_timeline_raw_data = msprof_timeline_data
        flow_dict, x_event_dict = {}, {}
        for data in msprof_timeline_data:
            msprof_event = MsporfEvent(data)
            pid = msprof_event.pid
            if msprof_event.is_flow_start_event():
                flow_dict.setdefault(msprof_event.flow_id, {}).setdefault("start", msprof_event)
            elif msprof_event.is_flow_end_event():
                flow_dict.setdefault(msprof_event.flow_id, {}).setdefault("end", msprof_event)
            elif msprof_event.is_x_event():
                if is_scope_data(msprof_event):
                    self.scope_data.append(msprof_event)
                x_event_dict[msprof_event.unique_id] = msprof_event
                self.process_events.setdefault(pid, TimelineProcessEvents(pid)).add_event(msprof_event)
            elif msprof_event.is_i_event():
                self.process_events.setdefault(pid, TimelineProcessEvents(pid)).add_event(msprof_event)
            elif msprof_event.is_m_event():
                self.process_events.setdefault(pid, TimelineProcessEvents(pid)).add_metadata(msprof_event.origin_data)

        for flow in flow_dict.values():
            flow_start = flow.get("start")
            flow_end = flow.get("end")
            if flow_start and flow_end:
                hardware_event = x_event_dict.get(flow_end.unique_id)
                if not hardware_event:
                    continue
                (self.cann_to_npu_flow_dict.setdefault(flow_start.tid, {}).
                 setdefault(str(flow_start.ts), []).append(hardware_event))
                self.process_events[hardware_event.pid].add_cross_pid_flow_event(hardware_event)

    def get_cann_to_npu_flow(self) -> Dict[int, Dict[str, List[MsporfEvent]]]:
        """Return the CANN to NPU flow dictionary."""
        return self.cann_to_npu_flow_dict

    def get_scope_data(self) -> List[MsporfEvent]:
        """Return the scope data."""
        return self.scope_data
    
    def get_chrome_trace_events(self) -> List[Dict]:
        """Return the chrome trace events."""
        return self.msprof_timeline_raw_data
