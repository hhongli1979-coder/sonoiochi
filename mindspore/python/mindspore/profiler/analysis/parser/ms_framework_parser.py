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
from typing import List, Dict, Any, Optional

from mindspore import log as logger
from mindspore.profiler.analysis.parser.base_parser import BaseParser
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.tlv_decoder import TLVDecoder
from mindspore.profiler.analysis.parser.timeline_event.mindspore_op_event import MindSporeOpEvent


class FrameworkParser(BaseParser):
    """FrameworkParser for parsing MindSpore framework profiling data."""

    _OP_RANGE_FILE_NAME = "op_range_{}"
    _CPU_OP_TIMESTAMP_FILE_NAME = "cpu_op_execute_timestamp_{}.txt"
    _OP_RANGE_STRUCT_SIZE = 74

    def __init__(self, next_parser: Optional[BaseParser] = None, **kwargs):
        super().__init__(next_parser)
        self._step_list = kwargs.get("model_iteration_dict")
        self._framework_path = kwargs.get("framework_path")
        self._rank_id = kwargs.get("rank_id")
        self._op_range_path = os.path.join(self._framework_path, self._OP_RANGE_FILE_NAME.format(self._rank_id))
        self._cpu_op_path = os.path.join(self._framework_path, self._CPU_OP_TIMESTAMP_FILE_NAME.format(self._rank_id))

    def _parse(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Parse MindSpore framework profiling data."""
        mindspore_op_list = self._parse_op_range_data()
        cpu_op_lines = self._parse_cpu_op_data()
        data.update({
            "mindspore_op_list": mindspore_op_list,
            "cpu_op_lines": cpu_op_lines
        })
        return data

    def _parse_op_range_data(self) -> List[MindSporeOpEvent]:
        """Read and decode all the MindSpore oprange data."""
        if not os.path.exists(self._op_range_path):
            logger.warning("Failed to find op_range data. Skipping parse host profiler data.")
            return []

        try:
            op_range_bytes = FileManager.read_file_content(self._op_range_path, "rb")
            op_range_list = TLVDecoder.decode(op_range_bytes, MindSporeOpEvent, self._OP_RANGE_STRUCT_SIZE)
            return self._filter_op_range_list(op_range_list)
        except RuntimeError as err:
            logger.error(f"Failed to read file {self._op_range_path}. Error: {err}")
            return []

    def _filter_op_range_list(self, op_range_list: List[MindSporeOpEvent]) -> List[MindSporeOpEvent]:
        """Filter op_range_list based on step_list if available."""
        if not self._step_list or not isinstance(self._step_list, list):
            return op_range_list

        first_step = min(op.step for op in op_range_list)
        adjusted_step_list = [step - 1 + first_step for step in self._step_list]
        return [op for op in op_range_list if op.step in adjusted_step_list]

    def _parse_cpu_op_data(self) -> List[str]:
        """Parse CPU op timestamp data."""
        if not os.path.exists(self._cpu_op_path):
            return []
        try:
            return FileManager.read_txt_file(self._cpu_op_path)
        except RuntimeError as err:
            logger.warning(f"Failed to read file {self._cpu_op_path}. Error: {err}")
            return []
