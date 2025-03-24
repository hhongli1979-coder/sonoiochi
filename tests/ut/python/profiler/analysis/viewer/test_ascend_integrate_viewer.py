# Copyright 2024-2025 Huawei Technologies Co., Ltd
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
"""test ascend integrate viewer"""
import os
import shutil
import unittest
from unittest import mock
from tempfile import TemporaryDirectory

from mindspore.profiler.analysis.viewer.ascend_integrate_viewer import AscendIntegrateViewer
from mindspore.profiler.common.file_manager import FileManager

# pylint: disable=protected-access
class TestAscendIntegrateViewer(unittest.TestCase):
    def setUp(self):
        self.output_path = TemporaryDirectory().name
        self.framework_path = TemporaryDirectory().name
        self.analyze_json_path = TemporaryDirectory().name
        self.msprof_profile_output_path = TemporaryDirectory().name
        self.ascend_ms_dir = TemporaryDirectory().name

        # Create temporary folders and files
        os.makedirs(self.output_path, exist_ok=True)
        os.makedirs(self.framework_path, exist_ok=True)
        os.makedirs(self.analyze_json_path, exist_ok=True)
        os.makedirs(self.msprof_profile_output_path, exist_ok=True)
        os.makedirs(self.ascend_ms_dir, exist_ok=True)

        # Create some test CSV files
        self.csv_files = ["l2_cache_1.csv", "api_statistic_2.csv", "op_statistic_3.csv", "static_op_mem_4.csv"]
        for file in self.csv_files:
            with open(os.path.join(self.msprof_profile_output_path, file), 'w') as f:
                f.write("test content")

        # Create an AICPU CSV file
        self.aicpu_file = "aicpu_12345.csv"
        with open(os.path.join(self.msprof_profile_output_path, self.aicpu_file), 'w') as f:
            f.write("test content")

        self.viewer = AscendIntegrateViewer(
            ascend_profiler_output_path=self.output_path,
            framework_path=self.framework_path,
            analyze_json_path=self.analyze_json_path,
            msprof_profile_output_path=self.msprof_profile_output_path,
            ascend_ms_dir=self.ascend_ms_dir
        )

    def tearDown(self):
        # Clean up temporary folders
        for path in [self.output_path, self.framework_path, self.analyze_json_path, self.msprof_profile_output_path,
                     self.ascend_ms_dir]:
            if os.path.exists(path):
                shutil.rmtree(path)

    @mock.patch.object(FileManager, 'copy_file')
    def test_should_copy_csv_files_when_execute(self, mock_copy_file):
        """Test the _copy_csv_files method."""
        csv_names = ["l2_cache", "api_statistic", "op_statistic", "static_op_mem"]
        self.viewer._copy_csv_files(csv_names, self.msprof_profile_output_path)
        mock_copy_file.assert_called()

    @mock.patch.object(FileManager, 'copy_file')
    def test_should_copy_ai_cpu_csv_file_when_execute(self, mock_copy_file):
        """Test the _copy_ai_cpu_csv_file method."""
        self.viewer._copy_ai_cpu_csv_file()
        mock_copy_file.assert_called()

    @mock.patch.object(FileManager, 'copy_file')
    def test_should_save_when_execute(self, mock_copy_file):
        """Test the save method."""
        self.viewer.save()
        mock_copy_file.assert_called()

    def test_should_copy_msprof_csv_files_when_execute(self):
        """Test the _copy_msprof_csv_files method."""
        self.viewer._copy_msprof_csv_files()
        for csv_name in self.viewer.CSV_PREFIX_NAME:
            dst_file = os.path.join(self.output_path, csv_name + ".csv")
            self.assertTrue(os.path.exists(dst_file))

    def test_should_copy_ai_cpu_csv_file_to_output_path_when_execute(self):
        """Tests whether the _copy_ai_cpu_csv_file method copies files to the output path correctly."""
        self.viewer._copy_ai_cpu_csv_file()
        dst_file = os.path.join(self.output_path, "data_preprocess.csv")
        self.assertTrue(os.path.exists(dst_file))

if __name__ == "__main__":
    unittest.main()
