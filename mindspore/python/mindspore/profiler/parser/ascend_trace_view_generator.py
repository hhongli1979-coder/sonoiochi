# Copyright 2022 Huawei Technologies Co., Ltd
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
"""The generator of trace_view json file in kernel by kernel mode."""

import os
from typing import Optional

from mindspore import log as logger
from mindspore.profiler.common.validator.validate_path import validate_and_normalize_path
from mindspore.profiler.parser.ascend_analysis.fwk_cann_parser import FwkCANNParser


class AscendTraceViewGenerator:
    """
    Generate the timeline file that is parsed jointly on the frame side and the device side
    """

    def __init__(self, source_path: str, rank_id: int):
        if not self.__check_source_path(source_path):
            logger.error("Invalid source_path for AscendTraceViewGenerator!")
            return
        self.kernels = []
        self._rank_id = rank_id
        self._source_path = source_path
        self._fwk_cann_parser = FwkCANNParser(self._source_path, self._rank_id)

    def parse(self, save_dir: Optional[str] = None):
        """
        Generate trace_view_{rank_id}.json timeline file.

        Args:
            save_dir(Optional[str]): default value is profiling data root path.
        """
        prof_path = os.path.dirname(self._source_path)
        prof_root = os.path.dirname(prof_path)
        if not save_dir:
            save_dir = prof_root
        self._fwk_cann_parser.generate_trace_view(save_dir)
        self.kernels = self._fwk_cann_parser.kernels

    def __check_source_path(self, source_path: str) -> bool:
        """Check input source path."""
        source_path = validate_and_normalize_path(source_path)
        base_name = os.path.basename(source_path)
        if not base_name.startswith("device"):
            return False
        return True
