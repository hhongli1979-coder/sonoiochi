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
from collections import defaultdict

from mindspore import log as logger
from mindspore.profiler.parser.ascend_analysis.constant import Constant
from mindspore.profiler.analysis.parser.timeline_event.timeline_event_recorder import TimelineProcessEvents
from mindspore.profiler.analysis.parser.timeline_event.mindspore_op_event import MindSporeOpEvent
from mindspore.profiler.analysis.parser.timeline_analyser.base_timeline_analyser import BaseTimelineAnalyser
from mindspore.profiler.analysis.parser.timeline_event.timeline_format_creator import TraceFormatCreator


class FrameworkOpAnalyser(BaseTimelineAnalyser):
    """Analyser for framework op data."""

    _KERNEL_LAUNCH_KEYWORDS = ('KernelLaunch', 'LaunchTask')

    def __init__(self):
        super().__init__()
        self.kernel_launch_ops: Dict[int, List[MindSporeOpEvent]] = defaultdict(list)
        self.mindspore_flow_events: List[Dict] = []

    def analyse(self, mindspore_operations: List[MindSporeOpEvent]) -> None:
        """Analyse MindSpore operations and generate events."""
        if not mindspore_operations:
            logger.warning('No MindSpore framework op found. Skip framework timeline analyse')
            return
        process = TimelineProcessEvents(Constant.MINDSPORE_PID)
        self.process_events[Constant.MINDSPORE_PID] = process
        mindspore_flow_operations = defaultdict(list)
        for operation in mindspore_operations:
            if operation.ts_raw == 0:  # Filter abnormal data
                continue
            if operation.name == Constant.FLOW_OP:
                mindspore_flow_operations[operation.flow_id].insert(0, operation)
                continue

            if operation.flow_id != Constant.INVALID_FLOW_ID:
                mindspore_flow_operations[operation.flow_id].append(operation)

            if any(keyword in operation.name for keyword in self._KERNEL_LAUNCH_KEYWORDS):
                process.add_cross_pid_flow_event(operation)

            process.add_event(operation)

        meta_events = TraceFormatCreator.create_mindspore_m_event(process.get_all_tids())
        for m_event in meta_events:
            process.add_metadata(m_event)

        self._create_flow_events(mindspore_flow_operations)

    def _create_flow_events(self, flow_operations: Dict[int, List[MindSporeOpEvent]]) -> None:
        """Create flow events for connected operations."""
        for flow_id, flow_pair in flow_operations.items():
            if len(flow_pair) != 2:
                msg = (f'Mindspore op flow expected 2 operations with the flow id {flow_id}, '
                       f'but got {len(flow_pair)} op')
                logger.warning(msg)
                continue
            flow_pair[1].pre = flow_pair[0]
            flow_pair[0].next.append(flow_pair[1])
            self.mindspore_flow_events.extend(
                TraceFormatCreator.create_mindspore_to_self_flow(flow_pair[0], flow_pair[1]))

    def get_mindspore_to_self_flow(self) -> List[Dict]:
        """Return the MindSpore flow events."""
        return self.mindspore_flow_events
