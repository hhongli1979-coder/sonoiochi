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

from typing import List

from mindspore.profiler.analysis.parser.timeline_event.cpu_op_event import CpuOpEvent
from mindspore.profiler.analysis.parser.timeline_analyser.ms_scope_layer_analyser import is_scope_data
from mindspore.profiler.analysis.parser.timeline_analyser.base_timeline_analyser import BaseTimelineAnalyser
from mindspore.profiler.analysis.parser.timeline_event.timeline_format_creator import TraceFormatCreator
from mindspore.profiler.analysis.parser.timeline_event.timeline_event_recorder import TimelineProcessEvents
from mindspore.profiler.parser.ascend_analysis.constant import Constant


class CpuOpAnalyser(BaseTimelineAnalyser):
    """Analyser for CPU OP data."""

    def __init__(self):
        super().__init__()
        self.scope_data: List[CpuOpEvent] = []

    def analyse(self, cpu_info_lines: List[str]) -> None:
        """Analyse CPU info lines and generate events."""
        if not cpu_info_lines:
            return
        process = TimelineProcessEvents(Constant.CPU_OP_PID)
        self.process_events[Constant.CPU_OP_PID] = process
        for line in cpu_info_lines:
            op_list = line.strip().split(';')
            op_full_name, op_type, time_info = op_list[0], op_list[1], op_list[-1]

            for time in time_info.split(" "):
                start_time, dur, tid = time.split(",")
                event = CpuOpEvent({
                    'name': op_full_name,
                    'tid': int(tid),
                    'ts': str(start_time),
                    'dur': str(dur),
                    'args': {'type': op_type}
                })
                if is_scope_data(event):
                    self.scope_data.append(event)
                process.add_event(event)

        meta_events = TraceFormatCreator.create_cpu_op_m_event(process.get_all_tids())
        for m_event in meta_events:
            process.add_metadata(m_event)

    def get_scope_data(self) -> List[CpuOpEvent]:
        """Return the scope data."""
        return self.scope_data
