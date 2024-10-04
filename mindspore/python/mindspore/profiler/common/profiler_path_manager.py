# Copyright 2022-2024 Huawei Technologies Co., Ltd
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
"""Profiler Path Manager"""
import os
import socket
from datetime import datetime, timezone

from mindspore import log as logger
from mindspore.profiler.common.singleton import Singleton
from mindspore.profiler.platform.prof_context import ProfContext
from mindspore.profiler.common.path_manager import PathManager


@Singleton
class ProfilerPathManager:
    """Profiler Path Manager"""

    _ASCEND_MS_DIR = "{}_{}_{}_ascend_ms"

    def __init__(self):
        self._prof_ctx = ProfContext()
        self._output_path = self._prof_ctx.output_path

        # initialize ascend_ms_dir
        self._prof_ctx.ascend_ms_dir = self._ASCEND_MS_DIR.format(
            socket.gethostname(),
            os.getpid(),
            # save time with microseconds
            datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")[:-3],
        )

        self._create_profiler_paths()

    def _create_profiler_paths(self):
        PathManager.make_dir_safety(self._prof_ctx.ascend_ms_dir)
        PathManager.make_dir_safety(self._prof_ctx.framework_path)
        logger.info(
            "Profiler ascend_ms_dir initialized: %s", self._prof_ctx.ascend_ms_dir
        )
