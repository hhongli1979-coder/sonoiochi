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
"""test ascend op memory viewer"""
import os
import shutil
import unittest
from unittest import mock
from tempfile import TemporaryDirectory

from mindspore.profiler.parser.ascend_analysis.tlv_decoder import TLVDecoder
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.analysis.viewer.ascend_op_memory_viewer import AscendOpMemoryViewer, OpMemoryEvent


# pylint: disable=protected-access
class TestAscendOpMemoryViewer(unittest.TestCase):
    def setUp(self):
        self.framework_path = TemporaryDirectory().name
        self.ascend_profiler_output_path = TemporaryDirectory().name
        self.ascend_ms_dir = TemporaryDirectory().name

        # Create necessary directories
        os.makedirs(self.framework_path, exist_ok=True)
        os.makedirs(self.ascend_profiler_output_path, exist_ok=True)
        os.makedirs(self.ascend_ms_dir, exist_ok=True)

        # Create empty mock frame binary file
        self.fwk_binary_file_name = "mindspore.memory_usage"
        self.fwk_binary_file_path = os.path.join(self.framework_path, self.fwk_binary_file_name)
        open(self.fwk_binary_file_path, "wb").close()  # Create empty file

        self.viewer = AscendOpMemoryViewer(
            profile_memory=True,
            framework_path=self.framework_path,
            ascend_profiler_output_path=self.ascend_profiler_output_path,
            ascend_ms_dir=self.ascend_ms_dir,
            activities=["CPU"]
        )

    def tearDown(self):
        # Clean up temporary folders
        for path in [self.framework_path, self.ascend_profiler_output_path, self.ascend_ms_dir]:
            if os.path.exists(path):
                shutil.rmtree(path)

    @mock.patch.object(FileManager, 'read_file_content')
    def test_should_read_fwk_binary_file_when_execute(self, mock_read_file_content):
        """Test the _read_fwk_binary_file method"""
        mock_read_file_content.return_value = b''  # Empty binary data is sufficient for testing
        self.viewer._read_fwk_binary_file()
        mock_read_file_content.assert_called_once_with(self.fwk_binary_file_path, mode="rb")

    @mock.patch.object(TLVDecoder, 'decode')
    def test_should_read_fwk_binary_file_with_decoder_when_execute(self, mock_decode):
        """Tests the interaction of the _read_fwk_binary_file method with the TLVDecoder"""
        mock_decode.return_value = [OpMemoryEvent({})]  # Empty event is sufficient for testing
        self.viewer._read_fwk_binary_file()
        mock_decode.assert_called()  # Just verify the decoder was called

    @mock.patch.object(FileManager, 'create_csv_file')
    def test_should_write_data_when_execute(self, mock_create_csv_file):
        """Test the _write_data method"""
        # Minimal test data
        self.viewer._op_memory_data = [["TestOp", 1024, 1000, 2000, 1500, 1000, 500,
                                        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, "Stream1", "NPU:0"]]
        self.viewer._write_data()
        mock_create_csv_file.assert_called_once()

    @mock.patch.object(FileManager, 'create_csv_file')
    def test_should_save_when_execute(self, mock_create_csv_file):
        """Test the save method"""
        self.viewer.save()
        mock_create_csv_file.assert_called_once()

    def test_should_calculate_op_memory_data_when_execute(self):
        """Test the _calculate_op_memory_data method"""
        # Create minimal event data
        event = {
            "fix_size_bytes": (1024).to_bytes(8, byteorder='little'),
            "dynamic_size_bytes": (2048).to_bytes(8, byteorder='little'),
            "total_allocated_bytes": (3072).to_bytes(8, byteorder='little'),
            "device_id": (0).to_bytes(4, byteorder='little')
        }
        self.viewer._op_memory_events = [event]
        self.viewer._calculate_op_memory_data()

        # Verify the calculated data structure
        self.assertEqual(len(self.viewer._op_memory_data), 1)
        self.assertEqual(len(self.viewer._op_memory_data[0]), 14)  # Verify column count


if __name__ == "__main__":
    unittest.main()
