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
"""msprof timeline file parser"""
import os
import json
from json import JSONDecodeError
from collections import defaultdict
from typing import List, Dict, Tuple

from mindspore.profiler.common.validator.validate_path import validate_and_normalize_path
from mindspore.profiler.parser.ascend_analysis.function_event import CANNEvent
from mindspore.profiler.parser.ascend_analysis.file_manager import FileManager


class MsprofTimelineParser:
    """Msprof timeline file parser."""

    ACL_TO_NPU = "acl_to_npu"
    START_FLOW = "s"
    END_FLOW = "f"
    TIMELINE = "timeline"

    def __init__(self, source_path: str):
        prof_path = validate_and_normalize_path(source_path)
        self._timeline_path = os.path.join(prof_path, self.TIMELINE)
        self._timeline_file_list = []
        self.__init_timeline_files()

    def get_acl_to_npu_data(self, timeline_data: List = None) -> Dict[Tuple, List[CANNEvent]]:
        """Get all the flow events in msprof json file."""
        if not timeline_data:
            timeline_data = self.get_all_timeline_data()
        acl_to_npu_data = self.__init_acl_to_npu(timeline_data)
        return acl_to_npu_data

    def get_all_timeline_data(self) -> List[Dict]:
        """Read and concat all timeline data."""
        timeline_data = []
        for timeline_file in self._timeline_file_list:
            data = self.__json_load(FileManager.read_file_content(timeline_file, "rt"))
            timeline_data.extend(data)
        return timeline_data

    def __init_acl_to_npu(self, timeline_data: List) -> Dict[Tuple, List[CANNEvent]]:
        """Get all the acl to npu flow events."""
        flow_start_dict, flow_end_dict = {}, {}
        cann_event_list: List[CANNEvent] = []
        for data in timeline_data:
            cann_event = CANNEvent(data)
            cann_event_list.append(cann_event)
            if cann_event.is_flow_start_event():
                flow_start_dict[cann_event.id] = (cann_event.ts, cann_event.tid)
            elif cann_event.is_flow_end_event():
                flow_end_dict[cann_event.unique_id] = cann_event.id
        acl_to_npu_dict = defaultdict(list)
        for cann_event in cann_event_list:
            if not cann_event.is_x_event():
                continue
            corr_id = flow_end_dict.get(cann_event.unique_id)
            acl_ts_tid = flow_start_dict.get(corr_id)
            if corr_id is not None and acl_ts_tid is not None:
                acl_to_npu_dict[acl_ts_tid].append(cann_event)
        return acl_to_npu_dict

    def __init_timeline_files(self) -> List[str]:
        """Find all the msprof timeline files under source_path."""
        if not os.path.exists(self._timeline_path) or not os.path.isdir(self._timeline_path):
            raise RuntimeError("Failed to find the msprof timeline files.")
        for fname in os.listdir(self._timeline_path):
            if fname.startswith("msprof"):
                self._timeline_file_list.append(os.path.join(self._timeline_path, fname))

    def __json_load(self, data: str) -> List:
        """Read msprof json file as json object."""
        if not data:
            return []
        try:
            data = json.loads(data)
        except JSONDecodeError as err:
            raise RuntimeError("Invalid CANN trace data.") from err
        if not isinstance(data, list):
            return []
        if data and not isinstance(data[0], dict):
            return []
        return data
