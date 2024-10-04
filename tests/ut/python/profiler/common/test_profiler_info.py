"""Test profiler info."""
import os
import json
import shutil
import unittest
from unittest.mock import patch, MagicMock
import tempfile
from configparser import ConfigParser

def mock_singleton_decorator(cls):
    return cls

mock_singleton = MagicMock()
mock_file_manager = MagicMock()
mock_path_manager = MagicMock()

class MockMsprofCmdTool:
    def __init__(self, profile_path):
        self.profile_path = profile_path

    def get_msprof_info(self):
        """Mock implementation that returns predefined data"""
        return {
            "data": {
                "host_info": {
                    "cpu_info": [{"Frequency": "100.0"}]
                }
            }
        }

@patch('mindspore.profiler.common.singleton.Singleton', mock_singleton_decorator)
@patch('mindspore.profiler.common.file_manager.FileManager', mock_file_manager)
@patch('mindspore.profiler.common.path_manager.PathManager', mock_path_manager)
class TestProfilerInfo(unittest.TestCase):
    """Test cases for ProfilerInfo."""

    def setUp(self):
        """Create temporary test directory and files."""
        from mindspore.profiler.common.profiler_info import ProfilerInfo
        self.ProfilerInfo = ProfilerInfo

        self.temp_dir = tempfile.mkdtemp(prefix='test_profiler_info_')
        self.profiler_info = self.ProfilerInfo()

        # 设置 FileManager 的行为
        mock_file_manager.read_json_file.return_value = {
            "collectionTimeBegin": "1000",
            "clockMonotonicRaw": "1000000"
        }

        # 创建 host_start.log
        self.host_start_path = os.path.join(self.temp_dir, "host_start.log")
        config = ConfigParser()
        config.add_section("Host")
        config.set("Host", "clock_monotonic_raw", "1000000")
        config.set("Host", "cntvct", "2000000")
        with open(self.host_start_path, "w") as f:
            config.write(f)

        # 创建 start_info 文件
        self.start_info_path = os.path.join(self.temp_dir, "start_info")
        start_info_data = {
            "collectionTimeBegin": "1000",
            "clockMonotonicRaw": "1000000"
        }
        with open(self.start_info_path, "w") as f:
            json.dump(start_info_data, f)

        # 重置所有 mock
        mock_file_manager.reset_mock()
        mock_path_manager.reset_mock()

    def tearDown(self):
        """Clean up temporary files."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_load_time_parameters_should_success_when_files_valid(self):
        """Test load_time_parameters with valid files."""
        valid_msprof_info = {
            "data": {
                "host_info": {
                    "cpu_info": [{"Frequency": "100.0"}]
                }
            }
        }
        with patch('mindspore.profiler.common.profiler_info.MsprofCmdTool') as mock_tool:
            mock_instance = mock_tool.return_value
            mock_instance.get_msprof_info.return_value = valid_msprof_info
            self.profiler_info.load_time_parameters(self.temp_dir, self.temp_dir)

            params = self.profiler_info.time_parameters
            self.assertEqual(params["freq"], 100.0)
            self.assertEqual(params["cntvct"], 2000000)
            self.assertEqual(params["localtime_diff"], 1000000)

    def test_load_time_parameters_should_raise_exception_when_paths_empty(self):
        """Test load_time_parameters with empty paths."""
        with self.assertRaises(ValueError):
            self.profiler_info.load_time_parameters("", "")

    def test_load_time_parameters_should_raise_exception_when_msprof_info_invalid(self):
        """Test load_time_parameters with invalid msprof info."""
        invalid_msprof_info = {"data": "invalid"}
        with patch('mindspore.profiler.common.profiler_info.MsprofCmdTool') as mock_tool:
            mock_instance = mock_tool.return_value
            mock_instance.get_msprof_info.return_value = invalid_msprof_info
            with self.assertRaises(RuntimeError) as cm:
                self.profiler_info.load_time_parameters(self.temp_dir, self.temp_dir)
            self.assertIn("must be a dictionary", str(cm.exception))

    def test_read_host_start_log_should_raise_exception_when_file_invalid(self):
        """Test _read_host_start_log with invalid file."""
        invalid_config = os.path.join(self.temp_dir, "host_start.log")
        with open(invalid_config, "w") as f:
            f.write("[Invalid]\nkey=value")

        with self.assertRaises(ValueError) as cm:
            self.profiler_info._read_host_start_log(self.temp_dir)
        self.assertIn("'Host' section not found", str(cm.exception))

    def test_read_start_info_should_raise_exception_when_data_invalid(self):
        """Test _read_start_info with invalid data."""
        invalid_info = os.path.join(self.temp_dir, "start_info")
        with open(invalid_info, "w") as f:
            json.dump({"collectionTimeBegin": "invalid"}, f)

        with self.assertRaises(ValueError) as cm:
            self.profiler_info._read_start_info(self.temp_dir)
        self.assertIn("Invalid data in start info file", str(cm.exception))

    def test_get_freq_from_msprof_should_raise_exception_when_freq_invalid(self):
        """Test _get_freq_from_msprof with invalid frequency."""
        invalid_msprof_info = {
            "data": {
                "host_info": {
                    "cpu_info": [{"Frequency": "invalid"}]
                }
            }
        }
        with patch('mindspore.profiler.common.profiler_info.MsprofCmdTool') as mock_tool:
            mock_instance = mock_tool.return_value
            mock_instance.get_msprof_info.return_value = invalid_msprof_info
            with self.assertRaises(ValueError) as cm:
                self.profiler_info._get_freq_from_msprof(self.temp_dir)
            self.assertIn("Convert frequency to float failed", str(cm.exception))

if __name__ == "__main__":
    unittest.main()
