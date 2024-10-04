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

from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Union

from decimal import Decimal
from mindspore.profiler.parser.ascend_analysis.constant import Constant
from mindspore.profiler.analysis.parser.timeline_analyser.base_timeline_analyser import BaseTimelineAnalyser
from mindspore.profiler.analysis.parser.timeline_event.timeline_format_creator import TraceFormatCreator
from mindspore.profiler.analysis.parser.timeline_event.timeline_event_recorder import TimelineProcessEvents
from mindspore.profiler.analysis.parser.timeline_event.base_event import BaseEvent
from mindspore.profiler.analysis.parser.timeline_event.cpu_op_event import CpuOpEvent
from mindspore.profiler.analysis.parser.timeline_event.scope_layer_event import ScopeLayerEvent
from mindspore.profiler.analysis.parser.timeline_event.mindspore_op_event import MindSporeOpEvent
from mindspore.profiler.analysis.parser.timeline_event.msprof_event import MsporfEvent


class ScopeLayerAnalyser(BaseTimelineAnalyser):
    """Analyser for scope layer data."""

    def __init__(self):
        super().__init__()
        self.process_thread_map: Dict[str, set] = defaultdict(set)

    def analyse(self, event_list: List[Union[MindSporeOpEvent, MsporfEvent, CpuOpEvent]]) -> None:
        """Analyse scope data and generate events."""
        if not event_list:
            return
        process = TimelineProcessEvents(Constant.SCOPE_LAYER_PID)
        self.process_events[Constant.SCOPE_LAYER_PID] = process
        event_list.sort(key=lambda x: x.ts)
        layers = []

        for event in event_list:
            scope_data = self._parse_scope_data(event)
            if not scope_data:
                continue
            scope_names, start_time, end_time = scope_data[0], scope_data[1], scope_data[2]
            if layers and start_time < layers[0].te:
                continue
            merge = True
            for layer_depth, layer_name in enumerate(scope_names):
                if layer_depth >= len(layers):
                    layers.append(ScopeLayerEvent({"name": layer_name, "tid": layer_depth,
                                                   "ts": start_time, "te": end_time}))
                    continue
                if merge and layers[layer_depth].name == layer_name:
                    layers[layer_depth].te = end_time
                else:
                    process.add_event(layers[layer_depth])
                    layers[layer_depth] = ScopeLayerEvent(
                        {"name": layer_name, "tid": layer_depth, "ts": start_time, "te": end_time})
                    merge = False

        for layer in layers:
            process.add_event(layer)

        meta_events = TraceFormatCreator.create_scope_m_event(process.get_all_tids())
        for m_event in meta_events:
            process.add_metadata(m_event)

    @staticmethod
    def _parse_scope_data(
            event: Union[MindSporeOpEvent, MsporfEvent, CpuOpEvent]
    ) -> Optional[Tuple[List[str], Decimal, Decimal]]:
        """
        Parse scope data from the given event.

        Args:
            event (BaseEvent): The event to parse.

        Returns:
            Optional[Tuple[List[str], int, int]]: A tuple containing the scope name list,
            start time, and end time if valid scope data is found; None otherwise.
        """
        # The pre of a hardware op is the mindSpore framework launch op.
        if not isinstance(event, CpuOpEvent) and event.pre:
            event_scope_name = event.name.split('/')[:-1]
            parent_scope_name = event.pre.name.split('::')[-1].split('/')[:-1]
            if event_scope_name and parent_scope_name:
                scope_name = parent_scope_name if len(parent_scope_name) > len(event_scope_name) else event_scope_name
            else:
                scope_name = event_scope_name or parent_scope_name
        else:
            scope_name = event.name.split('/')[:-1]

        if scope_name:
            return scope_name, event.ts, event.te

        return None


def is_scope_data(event: BaseEvent) -> bool:
    """Determine if the event represents scope data based on specific conditions. """

    if isinstance(event, (CpuOpEvent, MsporfEvent)):
        scope_full_name = event.name
        return scope_full_name and scope_full_name.startswith(Constant.TOP_SCOPE_NAMES)

    if isinstance(event, MindSporeOpEvent):
        scope_full_name = event.name.split('::')[-1]
        return scope_full_name and scope_full_name.startswith(Constant.TOP_SCOPE_NAMES)

    return False
