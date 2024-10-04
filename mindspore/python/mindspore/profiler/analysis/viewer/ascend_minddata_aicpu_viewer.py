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
import glob
import warnings

from base_viewer import BaseViewer
from mindspore import log as logger
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.profiler_context import ProfilerContext


class AscendMinddataAicpuViewer(BaseViewer):
    """Ascend Minddata Aicpu Viewer"""

    minddata_aicpu_file_name = "minddata_aicpu_{}.csv"
    aicpu_mi_file_name = "aicpu_mi_*.csv"
    data_preprocess_bin_file_name = "DATA_PREPROCESS.*"

    def __init__(self):
        super().__init__()
        self._prof_context = ProfilerContext()
        self._output_path = self._prof_context.output_path
        self._msprof_path = self._prof_context.msprof_path
        self._rank_id = self._prof_context.rank_id
        self._device_id = self._prof_context.device_id
        self._minddata_aicpu_path = os.path.join(
            self._output_path, self.minddata_aicpu_file_name.format(self._rank_id)
        )
        self._minddata_aicpu_data = []

    def save(self, data=None):
        try:
            self._read_data()
            self._write_data()
        except Exception as e:
            logger.error("Failed to save minddata aicpu data: %s", e)

    def _read_data(self):
        if self._is_legacy_version(
            os.path.join(self._msprof_path, f"device_{self._device_id}")
        ):
            warnings.warn(
                "The aicpu data is legacy version, please use the new version of CANN and driver."
            )
            self._read_legacy_data()
        else:
            self._read_new_data()

    def _read_legacy_data(self):
        warnings.warn("The aicpu data is legacy version, don't support read data.")

    def _read_new_data(self):
        aicpu_file = glob.glob(
            os.path.join(
                self._msprof_path, "mindstudio_profiler_output", self.aicpu_mi_file_name
            )
        )
        if not aicpu_file:
            return

        aicpu_data = FileManager.read_csv_file(aicpu_file[0])
        for line in aicpu_data:
            self._minddata_aicpu_data.append(
                [line[1], line[2][:-2], line[3][:-2], line[4]]
            )

    def _is_legacy_version(self, device_dir):
        """
        Check whether the aicpu data is legacy.

        Args
            device_dir (str): the device directory. eg: PROF_XXX/device_*
        Returns:
            bool, True if the aicpu data is legacy, False otherwise.
        """
        legacy_files = glob.glob(
            os.path.join(device_dir, "data", self.data_preprocess_bin_file_name)
        )
        return len(legacy_files) > 0

    def _write_data(self):
        if not self._minddata_aicpu_data:
            return

        FileManager.create_csv_file(
            self._minddata_aicpu_path,
            self._minddata_aicpu_data,
            None,
        )
