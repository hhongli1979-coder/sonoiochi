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

from typing import List, Dict, Any
from decimal import Decimal

from mindspore import log as logger
from mindspore.profiler.common.constant import TimelineLayer
from mindspore.profiler.analysis.parser.timeline_event.timeline_format_creator import TraceFormatCreator
from mindspore.profiler.analysis.parser.timeline_event.timeline_event_recorder import TimelineEventRecorder
from mindspore.profiler.analysis.parser.timeline_event.msprof_event import MsporfEvent
from mindspore.profiler.analysis.parser.timeline_event.mindspore_op_event import MindSporeOpEvent
from mindspore.profiler.analysis.parser.timeline_event.base_event import BaseEvent
from mindspore.profiler.analysis.parser.timeline_analyser.ms_cpu_op_analyser import CpuOpAnalyser
from mindspore.profiler.analysis.parser.timeline_analyser.ms_framework_op_analyser import (
    FrameworkOpAnalyser,
)
from mindspore.profiler.analysis.parser.timeline_analyser.ascend_msprof_timeline_analyser import (
    AscendMsprofTimelineAnalyser,
)
from mindspore.profiler.analysis.parser.timeline_analyser.ms_scope_layer_analyser import (
    ScopeLayerAnalyser,
    is_scope_data
)


class AscendTimelineAnalyser:
    """Main timeline analyser that coordinates all sub-analysers."""

    def __init__(self):
        self.cpu_op_analyser = CpuOpAnalyser()
        self.framework_analyser = FrameworkOpAnalyser()
        self.ascend_msprof_analyser = AscendMsprofTimelineAnalyser()
        self.scope_analyser = ScopeLayerAnalyser()
        self.scope_data = []
        self.trace_view = []
        self.fwk_dispatch_device_kernels = []
        self.trace_event_recoder = TimelineEventRecorder()

    def analyse(self, data: Dict[str, Any]) -> None:
        """
        Analyse all timeline data and return a list of events.

        Args:
            data (Dict[str, Any]): Input data containing various timeline information.

        Returns:
            List[Dict]: A list of chrome trace events, it can be saved to a trace view json file.
        """
        self.framework_analyser.analyse(data.get("mindspore_op_list", []))
        self.cpu_op_analyser.analyse(data.get("cpu_op_lines", []))
        self.ascend_msprof_analyser.analyse(data.get("msprof_timeline", []))

        self.trace_event_recoder.add_process_events(self.framework_analyser.get_process_event())
        self.trace_event_recoder.add_process_events(self.cpu_op_analyser.get_process_event())
        self.trace_event_recoder.add_process_events(self.ascend_msprof_analyser.get_process_event())

        # link the mindspore and device event
        mindspore_to_npu_flow = self._link_timeline_data(
            self.trace_event_recoder.get_process_data_by_name(TimelineLayer.MINDSPORE.value).get_cross_pid_flow_event(),
            self.ascend_msprof_analyser.get_cann_to_npu_flow(),
        )

        # analyse the scope layer data
        scope_data = (
                self.cpu_op_analyser.get_scope_data() +
                self.ascend_msprof_analyser.get_scope_data() +
                self.scope_data
        )
        self.scope_analyser.analyse(scope_data)
        self.trace_event_recoder.add_process_events(self.scope_analyser.get_process_event())

        self.trace_view.extend(mindspore_to_npu_flow)                                  # mindspore to npu flow
        self.trace_view.extend(self.framework_analyser.get_mindspore_to_self_flow())   # mindspore to mindspore flow
        self.trace_view.extend(self.framework_analyser.get_chrome_trace_events())      # mindspore chrome trace events
        self.trace_view.extend(self.cpu_op_analyser.get_chrome_trace_events())         # cpu op chrome trace events
        self.trace_view.extend(self.scope_analyser.get_chrome_trace_events())          # scope chrome trace events
        self.trace_view.extend(self.ascend_msprof_analyser.get_chrome_trace_events())  # msprof chrome trace events

    def _link_timeline_data(
            self,
            fwk_launch_op_list: Dict[int, List[BaseEvent]],
            acl_to_npu_flow_dict: Dict[int, Dict[str, List[BaseEvent]]],
    ) -> List[Dict]:
        """
        Link MindSpore operations with NPU events.

        Args:
            fwk_launch_op_list (Dict[str, List[BaseEvent]]): Framework launch operations.
            acl_to_npu_flow_dict (Dict[str, Dict[str, List[BaseEvent]]]): ACL to NPU flow dictionary.

        Returns:
            List[Dict]: A list of linked MindSpore to NPU flow events.
        """
        if not acl_to_npu_flow_dict:
            logger.error("Cannot find connection between CANN layer and Ascend Hardware layer.")
            return []
        if not fwk_launch_op_list:
            logger.warning(
                "Cannot find launch op in MindSpore framework. Please verify if it's in graph mode.")
        elif set(acl_to_npu_flow_dict.keys()) != set(fwk_launch_op_list.keys()):
            logger.warning(
                "The number of launch op threads in MindSpore framework is inconsistent with the CANN layer.")

        mindspore_to_npu_flow = []
        for tid, cann_to_npu_events in acl_to_npu_flow_dict.items():
            mindspore_launch_op_sorted = sorted(fwk_launch_op_list.get(tid, []), key=lambda x: x.ts)
            cann_to_npu_events_sorted = sorted(cann_to_npu_events.items(), key=lambda x: Decimal(x[0]))

            index = 0
            for acl_start_time, device_data_list in cann_to_npu_events_sorted:
                acl_start_time = Decimal(acl_start_time)
                while index < len(mindspore_launch_op_sorted):
                    fwk_launch_op = mindspore_launch_op_sorted[index]
                    if fwk_launch_op.ts > acl_start_time:
                        break
                    if acl_start_time <= fwk_launch_op.te:
                        for hardware_event in device_data_list:
                            hardware_event.pre = fwk_launch_op
                            fwk_launch_op.next.append(hardware_event)
                            if not is_scope_data(hardware_event) and is_scope_data(fwk_launch_op):
                                self.scope_data.append(hardware_event)
                            mindspore_to_npu_flow.extend(
                                TraceFormatCreator.create_mindspore_to_npu_flow(fwk_launch_op, hardware_event)
                            )
                        break
                    index += 1

        return mindspore_to_npu_flow

    def get_trace_view_data(self) -> List[Dict]:
        return self.trace_view

    def get_trace_event_recoder(self) -> TimelineEventRecorder:
        return self.trace_event_recoder
