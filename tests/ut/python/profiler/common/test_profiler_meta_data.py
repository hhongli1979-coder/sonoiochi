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
"""test profiler meta data"""
import os
import unittest
from unittest.mock import patch, MagicMock

from mindspore.profiler.common.profiler_meta_data import ProfilerMetaData
from mindspore.profiler.common.constant import DeviceTarget
from mindspore.profiler.common.profiler_context import ProfilerContext
import mindspore.communication as comm
import mindspore.communication._comm_helper as comm_helper


class TestProfilerMetaData(unittest.TestCase):
    """Unit tests for ProfilerMetaData class with mocked ProfilerContext"""

    def setUp(self):
        """Initialize test environment before each test"""
        ProfilerMetaData.metadata = {}  # Reset metadata before each test
        self.test_metadata = {"key1": "value1", "key2": "value2"}
        self.test_save_path = "/fake/path/profiler_metadata.json"
        self.mock_group_info = {
            "comm1": {
                "group_name": "group1",
                "group_rank": 0,
                "global_ranks": [0, 1, 2]
            }
        }

        # Create a mock ProfilerContext
        self.mock_profiler_context = MagicMock(spec=ProfilerContext)
        self.mock_profiler_context.ascend_ms_dir = "/fake/path"
        self.mock_profiler_context.device_target = DeviceTarget.NPU.value

    def tearDown(self):
        """Clean up after each test"""
        ProfilerMetaData.metadata = {}

    @patch('mindspore.profiler.common.profiler_meta_data.ProfilerContext')
    @patch('mindspore.profiler.common.file_manager.FileManager.create_json_file')
    def test_should_dump_metadata_when_execute(self, mock_create_json, mock_profiler_context):
        """Test dumping metadata to file with mocked ProfilerContext"""
        # Configure the mock ProfilerContext
        mock_profiler_context.return_value = self.mock_profiler_context

        ProfilerMetaData.set_metadata(self.test_metadata)
        ProfilerMetaData.dump_metadata()

        mock_create_json.assert_called_once_with(
            os.path.join("/fake/path", "profiler_metadata.json"),
            self.test_metadata
        )
        self.assertEqual(ProfilerMetaData.get_metadata(), {})

    @patch('mindspore.profiler.common.profiler_meta_data.ProfilerContext')
    @patch('mindspore.profiler.common.file_manager.FileManager.create_json_file')
    def test_should_dump_empty_metadata_when_execute(self, mock_create_json, mock_profiler_context):
        """Test dumping when metadata is empty with mocked ProfilerContext"""
        mock_profiler_context.return_value = self.mock_profiler_context

        ProfilerMetaData.dump_metadata()
        mock_create_json.assert_not_called()

    @patch('mindspore.profiler.common.profiler_meta_data.ProfilerContext')
    @patch.object(comm_helper, '_get_group_map')
    @patch.object(comm, 'get_comm_name')
    @patch.object(comm, 'get_local_rank')
    @patch.object(comm, 'get_process_group_ranks')
    def test_should_add_group_info_success_when_execute(self, mock_get_ranks, mock_get_local_rank,
                                                        mock_get_comm_name, mock_get_group_map,
                                                        mock_profiler_context):
        """Test successfully adding group info with mocked ProfilerContext"""
        # Configure all mocks
        mock_profiler_context.return_value = self.mock_profiler_context
        mock_get_group_map.return_value = {"group1": None}
        mock_get_comm_name.return_value = "comm1"
        mock_get_local_rank.return_value = 0
        mock_get_ranks.return_value = [0, 1, 2]

        # Mock GlobalComm values
        with patch.object(comm.GlobalComm, 'INITED', True), \
                patch.object(comm.GlobalComm, 'BACKEND', comm_helper.Backend.HCCL):
            ProfilerMetaData.add_group_info_to_metadata()

            self.assertEqual(ProfilerMetaData.metadata["parallel_group_info"],
                             self.mock_group_info)

    @patch('mindspore.profiler.common.profiler_meta_data.ProfilerContext')
    def test_should_add_group_info_wrong_device_when_execute(self, mock_profiler_context):
        """Test not adding group info when device is not NPU"""
        # Configure mock with CPU device
        self.mock_profiler_context.device_target = DeviceTarget.CPU.value
        mock_profiler_context.return_value = self.mock_profiler_context

        ProfilerMetaData.add_group_info_to_metadata()
        self.assertEqual(ProfilerMetaData.metadata, {})

    @patch('mindspore.profiler.common.profiler_meta_data.ProfilerContext')
    def test_should_add_group_info_not_inited_when_execute(self, mock_profiler_context):
        """Test not adding group info when communication not initialized"""
        mock_profiler_context.return_value = self.mock_profiler_context

        with patch.object(comm.GlobalComm, 'INITED', False):
            ProfilerMetaData.add_group_info_to_metadata()
            self.assertEqual(ProfilerMetaData.metadata, {})

    @patch('mindspore.profiler.common.profiler_meta_data.ProfilerContext')
    @patch.object(comm_helper, '_get_group_map', side_effect=Exception("Test error"))
    @patch('mindspore.log.error')
    def test_should_add_group_info_exception_when_execute(self, mock_logger, mock_get_group_map,
                                                          mock_profiler_context):
        """Test exception handling when adding group info"""
        mock_profiler_context.return_value = self.mock_profiler_context

        with patch.object(comm.GlobalComm, 'INITED', True), \
                patch.object(comm.GlobalComm, 'BACKEND', comm_helper.Backend.HCCL):
            ProfilerMetaData.add_group_info_to_metadata()
            mock_logger.assert_called_once()
            self.assertEqual(ProfilerMetaData.metadata, {})


if __name__ == '__main__':
    unittest.main()
