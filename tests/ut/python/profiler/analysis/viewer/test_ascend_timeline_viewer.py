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
"""test ascend timeline viewer"""
import os
import shutil
import unittest
from unittest import mock
from tempfile import TemporaryDirectory

from mindspore.profiler.analysis.viewer.ascend_timeline_viewer import AscendTimelineViewer
from mindspore.profiler.common.file_manager import FileManager

class TestAscendTimelineViewer(unittest.TestCase):
    def setUp(self):
        self.ascend_profiler_output_path = TemporaryDirectory().name
        self.ascend_ms_dir = TemporaryDirectory().name

        # Create temporary directories
        os.makedirs(self.ascend_profiler_output_path, exist_ok=True)
        os.makedirs(self.ascend_ms_dir, exist_ok=True)

        self.viewer = AscendTimelineViewer(
            ascend_profiler_output_path=self.ascend_profiler_output_path,
            ascend_ms_dir=self.ascend_ms_dir
        )

    def tearDown(self):
        # Clean up temporary directories
        for path in [self.ascend_profiler_output_path, self.ascend_ms_dir]:
            if os.path.exists(path):
                shutil.rmtree(path)

    # pylint: disable=protected-access
    @mock.patch.object(FileManager, 'create_json_file')
    def test_should_save_data_when_execute(self, mock_create_json_file):
        """Test the _save_data method."""
        timeline_data = [
            {"name": "event1", "start_time": 100, "end_time": 200},
            {"name": "event2", "start_time": 300, "end_time": 400}
        ]
        self.viewer._save_data(timeline_data)
        mock_create_json_file.assert_called_once_with(self.viewer._save_path, timeline_data)

    @mock.patch.object(FileManager, 'create_json_file')
    def test_should_save_execute(self, mock_create_json_file):
        """Test the save method."""
        data = {
            "trace_view_container": mock.Mock(get_trace_view=lambda: [
                {"name": "event1", "start_time": 100, "end_time": 200},
                {"name": "event2", "start_time": 300, "end_time": 400}
            ])
        }
        self.viewer.save(data)
        mock_create_json_file.assert_called_once()

    @mock.patch.object(FileManager, 'create_json_file')
    def test_should_save_with_empty_data_when_execute(self, mock_create_json_file):
        """Test the save method with empty data."""
        data = {}
        self.viewer.save(data)
        mock_create_json_file.assert_not_called()

if __name__ == "__main__":
    unittest.main()
