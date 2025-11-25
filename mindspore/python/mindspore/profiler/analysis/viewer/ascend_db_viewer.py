# Copyright 2025 Huawei Technologies Co., Ltd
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
"""Db viewer"""
import os
import glob
import shutil

from mindspore.profiler.analysis.viewer.base_viewer import BaseViewer
from mindspore.profiler.common.log import ProfilerLogger
from mindspore.profiler.common.constant import ExportType
from mindspore.profiler.common.profiler_db_manager import MindSporeDb


class AscendDbViewer(BaseViewer):
    """Db viewer"""

    TABLE_RANK_DEVICE_MAP = "RANK_DEVICE_MAP"
    SQL_INTEGER_TYPE = "INTEGER"
    COLUMNS_RANK_DEVICE_MAP = [("rankId", SQL_INTEGER_TYPE), ("deviceId", SQL_INTEGER_TYPE)]

    def __init__(self, **kwargs):
        super().__init__()
        self._output_path = kwargs.get("ascend_profiler_output_path")
        self._msprof_profile_output_path = kwargs.get("msprof_profile_output_path")
        self._ascend_ms_dir = kwargs.get("ascend_ms_dir")
        self._export_type = kwargs.get("export_type")
        self._rank_id = kwargs.get("rank_id")
        self._device_id = kwargs.get("device_id")
        ProfilerLogger.init(self._ascend_ms_dir)
        self._logger = ProfilerLogger.get_instance()

    def save(self, data=None):
        """
        Save db data.
        """
        self._logger.info("AscendDbViewer start")
        try:
            if ExportType.Db.value not in self._export_type:
                self._remove_db_file()
            else:
                self._move_db_file()
                self._create_db_connection()
                self._save_rank_info_to_db()
        except Exception as e: # pylint: disable=W0703
            self._logger.error("Failed to save db data, error: %s", e, exc_info=True)
        self._logger.info("AscendDbViewer end")

    def _remove_db_file(self):
        """
        Remove the db file in the output path.
        """
        if not self._msprof_profile_output_path:
            return
        db_files = glob.glob(os.path.join(
            os.path.dirname(self._msprof_profile_output_path),
            'msprof*.db'
        ))
        for db_file in db_files:
            if os.path.isfile(db_file):
                os.remove(db_file)

    def _move_db_file(self):
        """
        Copy the db file to the output path.
        """
        if not self._msprof_profile_output_path:
            return
        db_files = glob.glob(os.path.join(
            os.path.dirname(self._msprof_profile_output_path),
            'msprof*.db'
        )) + glob.glob(os.path.join(
            os.path.dirname(self._msprof_profile_output_path),
            "analyze",
            "communication_analyzer.db"
        ))
        for db_file in db_files:
            if os.path.isfile(db_file):
                db_file_name = os.path.basename(db_file)
                if db_file_name == "communication_analyzer.db":
                    new_file_name = os.path.join(self._output_path, db_file_name)
                    shutil.copy(db_file, new_file_name)
                else:
                    new_file_name = f"ascend_mindspore_profiler_{self._rank_id}.db" if self._rank_id \
                        else "ascend_mindspore_profiler.db"
                    new_file_path = os.path.join(self._output_path, new_file_name)
                    shutil.move(db_file, new_file_path)
                    MindSporeDb().init(new_file_path)

    def _create_db_connection(self):
        if not MindSporeDb().create_connect_db():
            raise RuntimeError(f"Failed to connect to db file: {MindSporeDb().get_db_path()}")

    def _save_rank_info_to_db(self):
        """
        Save rank info to db.
        """
        # The method will automatically check if the table exists
        MindSporeDb().create_table_with_headers(self.TABLE_RANK_DEVICE_MAP,
                                                self.COLUMNS_RANK_DEVICE_MAP)
        # Need to clear existing data written by msprof in the table first
        MindSporeDb().clear_table_data(self.TABLE_RANK_DEVICE_MAP)
        MindSporeDb().insert_data_into_table(self.TABLE_RANK_DEVICE_MAP,
                                             [[self._rank_id, self._device_id]])
