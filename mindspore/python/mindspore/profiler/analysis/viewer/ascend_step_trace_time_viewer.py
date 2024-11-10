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
import os
import numpy as np

from mindspore import log as logger
from mindspore.profiler.analysis.viewer.base_viewer import BaseViewer
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.constant import TimelineLayerName, OverlapAnalysisTidName


class AscendStepTraceTimeViewer(BaseViewer):
    """Ascend Step Trace Time Viewer"""
    STEP_TRACE_TIME_FILE_NAME = "step_trace_time.csv"
    STEP_TRACE_TIME_HEADERS = [
        "Step",
        "Computing",
        "Communication(Not Overlapped)",
        "Overlapped",
        "Communication",
        "Free",
        "Stage",
        "Bubble",
        "Communication(Not Overlapped and Exclude Receive)",
        "Preparing",
    ]

    def __init__(self, **kwargs):
        super().__init__()
        self._save_path = os.path.join(
            kwargs.get("ascend_profiler_output_path"),
            self.STEP_TRACE_TIME_FILE_NAME
        )
        self.timeline_trace = None
        self.overlap_data = None

    def save(self, data):
        try:
            self._check_input_data(data)
            self._write_data()
        except Exception as e:
            logger.error("Failed to save step trace time data: %s", e, exec_info=True)

    def _write_data(self):
        pass
    def _check_input_data(self, data):
        self.timeline_trace = data.get("trace_event_recorder", None)

        if self.timeline_trace is None:
            raise ValueError("trace is empty")
        
        self.overlap_data = self.timeline_trace.get_process_data_by_name(TimelineLayerName.OVERLAP_ANALYSIS.value)
        print(f"overlap_data = {self.overlap_data}")
        self.computing_data = self.overlap_data.get_events_by_name(OverlapAnalysisTidName.COMPUTING.value)
        print(f"computing_data = {self.computing_data}")