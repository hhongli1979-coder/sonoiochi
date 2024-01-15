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
"""MindSpore framework oprange file parser"""

import os
from typing import List
from collections import defaultdict

from mindspore import log as logger
from mindspore.profiler.common.validator.validate_path import validate_and_normalize_path
from mindspore.profiler.parser.ascend_analysis.file_manager import FileManager
from mindspore.profiler.parser.ascend_analysis.tlv_decoder import TLVDecoder
from mindspore.profiler.parser.ascend_analysis.function_event import MindSporeOpEvent
from mindspore.profiler.parser.ascend_analysis.function_event import MindsporeOpRoot
from mindspore.profiler.parser.ascend_analysis.trace_event_manager import TraceEventManager


class FwkFileParser:
    """Framework-side operator file parser."""

    _op_range = "FRAMEWORK/op_range_{}"
    _op_range_struct_size = 57

    def __init__(self, source_path: str, rank_id: int):
        """
            source_path: The path of PROF_* directory
        """
        self.rank_id = rank_id
        self._op_range_path = None
        self.root_event = MindsporeOpRoot()
        self.__init_framework_path(source_path)

    def get_op_range_data(self) -> List[MindSporeOpEvent]:
        """Read and decode all the mindspore oprange data."""
        op_range_list = []
        if os.path.exists(self._op_range_path):
            op_range_bytes = FileManager.read_file_content(self._op_range_path, "rb")
            op_range_list = TLVDecoder.decode(op_range_bytes, MindSporeOpEvent, self._op_range_struct_size)
        else:
            logger.error("Failed to find op_range data.")
        self.__build_tree(op_range_list)
        return op_range_list

    def get_fwk_trace_data(self, mindspore_op_data: List[MindSporeOpEvent] = None):
        """Generate chrome trace format json data from decoded oprange data."""
        if not mindspore_op_data:
            mindspore_op_data = self.get_op_range_data()
        tid_map = defaultdict(list)
        fwk_x_event_list = [None] * len(mindspore_op_data)
        index = 0

        for mindspore_op in mindspore_op_data:
            tid_map[mindspore_op.pid].append(mindspore_op.tid)
            fwk_x_event_list[index] = TraceEventManager.create_x_event(mindspore_op, "cpu_op")
            index += 1
        fwk_m_event_list = []
        for pid, tid_list in tid_map.items():
            fwk_m_event_list.extend(TraceEventManager.create_m_event(pid, tid_list))
        return fwk_x_event_list + fwk_m_event_list

    def __build_tree(self, op_range_list: List[MindSporeOpEvent]):
        """Build tree for mindspore op events"""
        op_data_by_tid = defaultdict(list)
        for op_data in op_range_list:
            op_data_by_tid[op_data.tid].append(op_data)

        for tid in op_data_by_tid:
            self.__build_sub_tree(op_data_by_tid[tid])

    def __build_sub_tree(self, op_data_list: List[MindSporeOpEvent]):
        """Build sub-tree for particular thread id mindspore op events"""
        op_data_sorted = sorted(op_data_list, key=lambda x: (x.ts, -x.dur))
        last_event = self.root_event
        for event in op_data_sorted:
            while last_event:
                if last_event != self.root_event and event.ts > last_event.end_us:
                    last_event = last_event.parent
                    continue
                last_event.children.append(event)
                event.parent = last_event
                last_event = event
                break
        # update max_end_us
        for event in op_data_sorted:
            if event.children:
                continue
            par = event.parent
            cur = event
            while par:
                par.max_end_us = max(par.max_end_us, cur.max_end_us)
                cur = par
                par = cur.parent

    def __init_framework_path(self, source_path: str):
        """Init the oprange data path."""
        source_path = validate_and_normalize_path(source_path)
        if not os.path.exists(source_path):
            raise FileNotFoundError("Input source_path does not exist!")
        device_name = os.path.basename(source_path)
        if not device_name.startswith("device") and not os.path.isdir(source_path):
            raise RuntimeError("Input source_path is invalid!")
        prof_path = os.path.dirname(source_path)
        prof_root = os.path.dirname(prof_path)
        self._op_range_path = os.path.join(prof_root, self._op_range.format(self.rank_id))
