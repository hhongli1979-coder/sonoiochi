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
from mindspore.profiler.common.profiler_context import ProfilerContext
from mindspore.profiler.common.path_manager import PathManager


@Singleton
class ProfilerPathManager:
    """
    ProfilerPathManager is responsible for creating and managing all paths used by profiler.
    """

    _ASCEND_MS_DIR = "{}_{}_{}_ascend_ms"

    _ANALYSIS_CACHE = {}

    def __init__(self):
        self._prof_ctx = ProfilerContext()
        self._output_path = self._prof_ctx.output_path

        # initialize ascend_ms_dir
        self._prof_ctx.ascend_ms_dir = self._get_ascend_ms_dir()

        self._create_profiler_paths()

    @staticmethod
    def clean_analysis_cache():
        """
        Clean the profiler analysis cache.
        """
        pass

    def create_output_path(self):
        PathManager.make_dir_safety(self._prof_ctx.ascend_profiler_output_path)

    def reset_ascend_ms_dir(self):
        self._prof_ctx.ascend_ms_dir = self._get_ascend_ms_dir()

    def _create_profiler_paths(self):
        PathManager.make_dir_safety(self._prof_ctx.ascend_ms_dir)
        PathManager.make_dir_safety(self._prof_ctx.framework_path)
        logger.info(
            "Profiler ascend_ms_dir initialized: %s", self._prof_ctx.ascend_ms_dir
        )

    def _get_ascend_ms_dir(self) -> str:
        return self._ASCEND_MS_DIR.format(
            socket.gethostname(),
            os.getpid(),
            # save time with microseconds
            datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")[:-3],
        )
