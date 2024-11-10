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
import json
import shutil
from functools import lru_cache
from typing import Dict, List, Optional

from mindspore import log as logger
from mindspore.profiler.common.command_executor import CommandExecutor

class MsprofCmdTool:
    """Msprof Tool for managing profiling commands and environment."""

    _MSPROF_CMD = "msprof"
    _ASCEND_MARK = "Ascend"
    _HIAI_MSPROF_TAIL = "Ascend/latest/tools/profiler/bin"
    _MSPROF_PY_PATH = "tools/profiler/profiler_tool/analysis/msprof/msprof.py"
    _MSPROF_INFO_PATH = "tools/profiler/profiler_tool/analysis/interface/get_msprof_info.py"

    def __init__(self, msprof_profile_path: str):
        self._msprof_profile_path = msprof_profile_path
        self._check_environment()

    def run_ms_export_cmd(self) -> None:
        """Run msprof export command."""
        CommandExecutor.execute(
            [
                self._MSPROF_CMD,
                "--export=on",
                f"--output={self._msprof_profile_path}"
            ]
        )

    def run_ms_py_export_cmd(self, model_id: int, iter_list: List[int]) -> None:
        """
        Export timeline and summary data for the specified model and iterations.

        Args:
            model_id: The ID of the model to export data for.
            iter_list: A list of iteration IDs to export data for.
        """
        script_path = self._get_msprof_script_path(self._MSPROF_PY_PATH)
        if not script_path:
            raise FileNotFoundError(
                "Cannot find msprof.py path. Please check the CANN environment."
            )

        export_cmd = ["python3", script_path]
        iter_param = self._get_iteration_params(model_id, iter_list)

        for export_type in ("timeline", "summary"):
            cmd = (
                export_cmd
                + ["export", export_type, "-dir", self._msprof_profile_path]
                + iter_param
            )
            CommandExecutor.execute(cmd)

    def run_ms_analyze_cmd(self) -> None:
        """Run msprof analyze command."""
        CommandExecutor.execute(
            [
                self._MSPROF_CMD,
                "--analyze=on",
                "--rule=communication,communication_matrix",
                f"--output={self._msprof_profile_path}",
            ]
        )
  
    @lru_cache(maxsize=1)
    def get_msprof_info(self):
        """Get the msprof info"""
        msprof_info = self._setup_msprof_info()
        return msprof_info

    def _check_environment(self) -> None:
        """Ensure msprof command and python3 are available in the environment."""
        if not shutil.which(self._MSPROF_CMD):
            logger.warning(
                "The msprof command was not found. Searching in environment variables..."
            )
            msprof_path = self._find_msprof_path()

            if msprof_path:
                os.environ["PATH"] = f"{msprof_path}:{os.environ.get('PATH', '')}"
                logger.info("The msprof command has been added to the PATH.")
            else:
                raise FileNotFoundError("The msprof command was not found.")

        if not shutil.which("python3"):
            logger.warning("The python3 command was not found.")
            raise FileNotFoundError("The python3 command was not found.")

    def _find_msprof_path(self) -> Optional[str]:
        """Find msprof path in environment variables."""
        if os.environ.get("ASCEND_TOOLKIT_HOME"):
            temp_path = os.path.join(os.environ.get("ASCEND_TOOLKIT_HOME"), "bin")
            if os.path.isdir(temp_path) and self._MSPROF_CMD in os.listdir(temp_path):
                return temp_path

        for path in os.environ.get("PATH", "").split(":"):
            if self._ASCEND_MARK in path:
                prefix = path.split(self._ASCEND_MARK)[0]
                temp_path = os.path.join(prefix, self._HIAI_MSPROF_TAIL)
                if os.path.isdir(temp_path) and self._MSPROF_CMD in os.listdir(temp_path):
                    return temp_path

        return None

    def _setup_msprof_info(self) -> Dict:
        """Get msprof information."""
        script_path = self._get_msprof_script_path(self._MSPROF_INFO_PATH)
        if not script_path:
            logger.warning("Cannot find get_msprof_info.py path. ")
            return {}

        host_dir = os.path.join(self._msprof_profile_path, "host")
        cmd = ["python3", script_path, "-dir", host_dir]
        command_outs = CommandExecutor.execute(cmd)[0]

        try:
            return json.loads(command_outs)
        except json.JSONDecodeError as err:
            logger.warning(f"Failed to decode msprof info. Error:{err}")
            return {}

    def _get_msprof_script_path(self, script_path: str) -> str:
        """Get the full path of a msprof script."""
        msprof_path = shutil.which(self._MSPROF_CMD)
        if not msprof_path:
            return ""
        pre_path = msprof_path.split("bin")[0]
        full_script_path = os.path.join(pre_path, script_path)
        return full_script_path if os.path.exists(full_script_path) else ""

    @staticmethod
    def _get_iteration_params(model_id: int, iter_list: List[int]) -> List[str]:
        """Get iteration parameters for msprof.py script."""
        iter_param = []
        if isinstance(model_id, int) and model_id >= 0:
            iter_param.extend(["--model-id", str(model_id)])
        if iter_list and isinstance(iter_list, list):
            iter_list.sort()
            iter_param.extend(
                [
                    "--iteration-id",
                    str(iter_list[0]),
                    "--iteration-count",
                    str(len(iter_list)),
                ]
            )
        return iter_param
