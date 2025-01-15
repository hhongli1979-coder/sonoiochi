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
"""Parser for analyzing the relationship between framework and CANN data."""
from typing import Dict, Any

from mindspore.profiler.analysis.parser.base_parser import BaseParser
from mindspore.profiler.analysis.parser.timeline_assembly_factory.ascend_timeline_assembler import (
    AscendTimelineAssembler
)
from mindspore.profiler.common.log import ProfilerLogger

from mindspore.profiler.analysis.parser.timeline_assembly_factory.trace_view_container import TraceViewContainer
from mindspore.profiler.common.constant import ProfilerStepNameConstant
from mindspore.profiler.common.constant import TimelineLayerName


class FrameworkCannRelationParser(BaseParser):
    """FrameworkCannRelationParser"""

    def __init__(self, **kwargs):
        """Initialize the AscendTraceAnalyser."""
        super().__init__()
        self.assembler = AscendTimelineAssembler(**kwargs)
        self._ascend_ms_dir = kwargs.get("ascend_ms_dir")
        ProfilerLogger.init(kwargs.get("ascend_ms_dir"))
        self._logger = ProfilerLogger.get_instance()

    def _parse(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Parse the relation of framework and cann data."""
        self.assembler.assemble(data)
        self._logger.info("FrameworkCannRelationParser assemble done")
        trace_view_container = self.assembler.get_trace_view_container()
        self._logger.info("FrameworkCannRelationParser get trace view container done")
        data.update({
            "trace_view_container": trace_view_container,
        })
        return data

    @classmethod
    def generate_step_id_dict_by_trace_container(cls, trace_container: TraceViewContainer):
        """
        Generate the step id to time dict.
        """
        # Retrieve all events from the trace container for the Mindspore timeline layer
        events = trace_container.get_pool_by_name(TimelineLayerName.MINDSPORE.value).get_all_events()

        # Filter events that contain "ProfilerStep" and create a dictionary mapping (start_ts, end_ts) to step ID
        step_id_to_time_dict = {}
        for event in events:
            event_name = event.name
            if ProfilerStepNameConstant.PROFILER_STEP in event_name:
                step_id_to_time_dict[event.name.split("#")[-1]] = (event.ts, event.dur + event.ts)

        return step_id_to_time_dict
